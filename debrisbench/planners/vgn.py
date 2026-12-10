"""Volumetric Grasping Network (Breyer et al., CoRL 2020) with its released weights.

VGN maps a 40^3 truncated signed distance volume of a 30 cm cube to a grasp quality,
orientation and width for every voxel. It was trained in simulation on piles and
packed scenes of household objects for the Franka Panda hand, the gripper the
benchmark models. The network definition is taken from the official repository
(third_party/vgn). Volume construction and grasp selection follow its code.

The benchmark workspace is 60 cm wide, so it is covered by overlapping 30 cm cubes.
As in the original work the volume is fused from six depth views.

Frames. VGN's grasp frame has z along the approach and y along the closing axis, as
the benchmark's does, with its origin between the fingers at their root. The two
grippers are aligned there, so the benchmark TCP, which is at the fingertips, lies one
finger length further along the approach axis.

Grid positions. The reference implementation places grid index i at i voxels. Decoded
that way, the detections on isolated upright cans lie 6.4 mm from the axis of the can in
x and y on average. `grid_offset=0.85` shifts them by that distance, 0 reproduces the
reference.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from debrisbench.env import Grasp
from debrisbench.planners.collision import open_gripper_hits
from debrisbench.scene import backproject

ROOT = Path(__file__).resolve().parents[2] / "third_party"
SIZE, RES = 0.30, 40  # cube side (m) and voxels per side
VOXEL = SIZE / RES
TABLE = 0.05  # height of the support surface inside the cube, as in VGN's scenes


def _load_network(weights: Path, device: str):
    import torch

    src = ROOT / "vgn" / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from vgn.networks import ConvNet

    net = ConvNet().to(device)
    net.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    return net.eval()


class VGNPlanner:
    cameras = tuple(f"scan{k}" for k in range(6))

    def __init__(
        self,
        threshold: float = 0.90,  # quality threshold of the original implementation
        grid_offset: float = 0.85,  # horizontal position of grid index i, in voxels: (i + grid_offset) * voxel
        stride: float = 0.15,  # spacing of the overlapping cubes
        border: float = 0.03,  # predictions closer than this to a cube face are left to the neighboring cube
        collision_filter: bool = False,  # discard grasps whose open gripper intersects the observed points (VGN+CF)
        max_hits: int = 1,  # observed points tolerated inside the gripper volume (of a 40k-point subsample)
        max_grasps: int = 30,
        device: str = "cpu",
        weights: str | Path = ROOT / "vgn" / "data" / "models" / "vgn_conv.pth",
    ):
        import open3d as o3d
        import torch

        self.threshold, self.grid_offset, self.stride, self.border = threshold, grid_offset, stride, border
        self.collision_filter, self.max_hits, self.max_grasps = collision_filter, max_hits, max_grasps
        self.device = device
        self.net = _load_network(Path(weights), device)
        self.rng = np.random.default_rng(0)
        self._o3d, self._torch = o3d, torch
        torch.set_num_threads(1)

    # ------------------------------------------------------------------ volume

    def _volume(self, views: list[dict], origin: np.ndarray) -> np.ndarray:
        """TSDF grid (1, 40, 40, 40) of the cube whose lower corner is at `origin`."""
        o3d = self._o3d
        integ = o3d.pipelines.integration
        vol = integ.UniformTSDFVolume(length=SIZE, resolution=RES, sdf_trunc=4 * VOXEL, color_type=integ.TSDFVolumeColorType.NoColor)
        T_world_task = np.eye(4)
        T_world_task[:3, 3] = origin
        for v in views:
            depth = np.ascontiguousarray(v["depth"], dtype=np.float32)
            h, w = depth.shape
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(np.empty_like(depth)), o3d.geometry.Image(depth), depth_scale=1.0, depth_trunc=2.0,
                convert_rgb_to_intensity=False,
            )
            K = v["K"]
            intr = o3d.camera.PinholeCameraIntrinsic(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
            vol.integrate(rgbd, intr, np.linalg.inv(v["T_wc"]) @ T_world_task)
        cloud = vol.extract_voxel_point_cloud()
        points, dist = np.asarray(cloud.points), np.asarray(cloud.colors)
        grid = np.zeros((1, RES, RES, RES), dtype=np.float32)
        if len(points):
            idx = np.clip(np.floor(points / VOXEL).astype(int), 0, RES - 1)
            grid[0, idx[:, 0], idx[:, 1], idx[:, 2]] = dist[:, 0]
        return grid

    def _detect(self, grid: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, float, float]]:
        """Grasps in one cube: (position in the cube, rotation matrix, width, score)."""
        torch = self._torch
        with torch.no_grad():
            qual, rot, width = self.net(torch.from_numpy(grid).unsqueeze(0).to(self.device))
        qual, rot, width = qual.cpu().squeeze().numpy(), rot.cpu().squeeze().numpy(), width.cpu().squeeze().numpy()
        tsdf = grid.squeeze()
        qual = ndimage.gaussian_filter(qual, sigma=1.0, mode="nearest")
        outside = tsdf > 0.5
        inside = np.logical_and(1e-3 < tsdf, tsdf < 0.5)
        valid = ndimage.binary_dilation(outside, iterations=2, mask=np.logical_not(inside))
        qual[~valid] = 0.0
        qual[np.logical_or(width < 1.33, width > 9.33)] = 0.0
        # Local maxima of the quality volume. The threshold is applied when the grasps are
        # chosen, so that the planner can fall back to lower maxima if none reaches it.
        qual[qual < 0.05] = 0.0
        peaks = np.where(qual == ndimage.maximum_filter(qual, size=4), qual, 0.0)
        out = []
        for i, j, k in np.argwhere(peaks > 0):
            R = Rotation.from_quat(rot[:, i, j, k]).as_matrix()
            index = np.array([i + self.grid_offset, j + self.grid_offset, k], dtype=float)
            out.append((index * VOXEL, R, float(width[i, j, k]) * VOXEL, float(qual[i, j, k])))
        return out

    # ------------------------------------------------------------------ planning

    def plan(self, obs: dict) -> list[Grasp]:
        views, half, gripper = obs["views"], obs["workspace_half"], obs["gripper"]
        clouds = []
        for v in views:
            pts, ok = backproject(v["depth"], v["K"], v["T_wc"])
            clouds.append(pts[ok & (pts[..., 2] > -0.01)][::3])
        cloud = np.concatenate(clouds)
        above = cloud[(cloud[:, 2] > 0.008) & (np.abs(cloud[:, 0]) < half) & (np.abs(cloud[:, 1]) < half)]
        if len(above) < 100:
            return []
        starts = np.arange(-half, half - SIZE + 1e-9, self.stride)
        found = []
        for x0 in starts:
            for y0 in starts:
                inside = (above[:, 0] > x0) & (above[:, 0] < x0 + SIZE) & (above[:, 1] > y0) & (above[:, 1] < y0 + SIZE)
                if inside.sum() < 50:
                    continue
                origin = np.array([x0, y0, -TABLE])
                for pos, R, width, score in self._detect(self._volume(views, origin)):
                    # Leave predictions near a cube face to the overlapping neighbor, except at the workspace edge.
                    lo_ok = (pos[:2] > self.border) | np.isclose([x0, y0], -half)
                    hi_ok = (pos[:2] < SIZE - self.border) | np.isclose([x0 + SIZE, y0 + SIZE], half)
                    if lo_ok.all() and hi_ok.all():
                        found.append((pos + origin, R, width, score))
        found.sort(key=lambda g: -g[3])

        tree = None
        if self.collision_filter:
            scene_points = cloud if len(cloud) <= 40000 else cloud[self.rng.choice(len(cloud), 40000, replace=False)]
            tree = cKDTree(scene_points)
        seg, K, T = views[0]["seg"], views[0]["K"], views[0]["T_wc"]
        grasps: list[Grasp] = []
        confident = False  # a feasible grasp above the threshold exists
        for pos, R, width, score in found:
            if score < self.threshold and confident:
                break  # below the threshold: only used when nothing above it is feasible
            approach = R[:, 2]
            tcp = pos + gripper.finger_length * approach
            if approach[2] > -0.1 or tcp[2] < -0.004 or max(abs(tcp[0]), abs(tcp[1])) > half:
                continue
            tcp[2] = max(tcp[2], 0.001)
            if any(np.linalg.norm(tcp - g.pos) < 0.02 for g in grasps):
                continue  # duplicate from an overlapping cube
            if tree is not None:
                local = scene_points[tree.query_ball_point(tcp - 0.06 * approach, r=0.16)]
                if open_gripper_hits(local, tcp, R, gripper.stroke, gripper) > self.max_hits:
                    continue
            # For the log only: the object seen at the fingertip position in the first view.
            p_cam = (tcp - T[:3, 3]) @ T[:3, :3]
            px, py = int(round(p_cam[0] / p_cam[2] * K[0, 0] + K[0, 2])), int(round(p_cam[1] / p_cam[2] * K[1, 1] + K[1, 2]))
            target = int(seg[py, px]) if 0 <= py < seg.shape[0] and 0 <= px < seg.shape[1] else -1
            confident = confident or score >= self.threshold
            grasps.append(Grasp(tcp, R, gripper.stroke, score=score, target=target,
                                info={"pred_width": width, "tilt_deg": float(np.rad2deg(np.arccos(np.clip(-approach[2], -1, 1))))}))
            if len(grasps) >= self.max_grasps:
                break
        return grasps
