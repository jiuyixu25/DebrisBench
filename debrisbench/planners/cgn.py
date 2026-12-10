"""Contact-GraspNet as an off-the-shelf 6-DoF grasp planner.

Contact-GraspNet (Sundermeyer et al., ICRA 2021) predicts parallel-jaw grasps from a
single-view point cloud. It was trained in simulation on household object meshes
(ACRONYM) for the Franka Panda gripper. The released weights are used unchanged, through
the PyTorch port in third_party/contact_graspnet_pytorch.

Frames. The network returns the pose of the Panda hand frame in the camera frame:
x is the closing axis, z the approach axis, and the origin lies 0.1034 m behind the
line through the two finger contacts. This is mapped to the benchmark gripper by
putting its fingertips `tip_offset` beyond that contact line.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from debrisbench.env import Grasp
from debrisbench.planners.collision import open_gripper_hits

REPO = Path(__file__).resolve().parents[2] / "third_party" / "contact_graspnet_pytorch"
PANDA_CONTACT_DEPTH = 0.1034  # hand frame to contact line, meters


def _fps_cpu(xyz, npoint: int):
    """Farthest point sampling on the CPU, a drop-in for the port's GPU version that is several times faster."""
    import torch

    pts = xyz.detach().cpu().numpy().astype(np.float32)
    batch, n, _ = pts.shape
    out = np.zeros((batch, npoint), dtype=np.int64)
    for b in range(batch):
        p = pts[b]
        dist = np.full(n, 1e10, dtype=np.float32)
        far = int(np.random.randint(n))
        for i in range(npoint):
            out[b, i] = far
            d = p - p[far]
            np.minimum(dist, np.einsum("ij,ij->i", d, d), out=dist)
            far = int(dist.argmax())
    return torch.from_numpy(out).to(xyz.device)


def _load_estimator(repo: Path):
    import numpy
    import torch

    for p in (repo, repo / "Pointnet_Pointnet2_pytorch"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    # The port imports its training-data renderer at module level. Inference never
    # calls it, and installing pyrender would downgrade PyOpenGL and break MuJoCo's
    # EGL renderer, so an empty stand-in module is registered instead.
    sys.modules.setdefault("pyrender", types.ModuleType("pyrender"))
    if not hasattr(numpy, "in1d"):  # removed from NumPy, still used by the port
        numpy.in1d = numpy.isin
    from contact_graspnet_pytorch import config_utils
    from contact_graspnet_pytorch.contact_grasp_estimator import GraspEstimator
    from models import pointnet2_utils

    pointnet2_utils.farthest_point_sample = _fps_cpu

    ckpt_dir = repo / "checkpoints" / "contact_graspnet"
    cfg = config_utils.load_config(str(ckpt_dir), batch_size=1, arg_configs=[])
    # Return every predicted grasp with its score. The planner applies the confidence threshold itself.
    cfg["TEST"]["first_thres"] = cfg["TEST"]["second_thres"] = 0.0
    estimator = GraspEstimator(cfg)
    # The checkpoint holds tensors and a few numpy scalars. Exactly those are allowed, so that
    # the file can be read without enabling arbitrary unpickling.
    scalar = numpy._core.multiarray.scalar
    allowed = [(scalar, "numpy.core.multiarray.scalar"), numpy.dtype, type(numpy.dtype("float64")), type(numpy.dtype("int64"))]
    with torch.serialization.safe_globals(allowed):
        state = torch.load(ckpt_dir / "checkpoints" / "model.pt", map_location="cpu", weights_only=True)
    estimator.model.load_state_dict(state["model"])
    estimator.model.eval()
    return estimator


class ContactGraspNetPlanner:
    cameras = ("side0",)  # one oblique view

    def __init__(
        self,
        tip_offset: float = 0.010,  # fingertips beyond the predicted contact line
        min_score: float = 0.15,  # confidence threshold of the released configuration
        tile: float = 0.36,  # side of the square region given to the network per pass
        collision_filter: bool = False,  # discard grasps whose open gripper intersects the observed points (CGN+CF)
        max_hits: int = 1,  # observed points tolerated inside the gripper volume (of a 40k-point subsample)
        max_grasps: int = 30,  # candidates returned, best first
        max_tilt_deg: float = 80.0,  # largest angle between approach and straight down
        repo: str | Path = REPO,
    ):
        import torch

        self.tip_offset, self.min_score, self.max_tilt, self.tile = tip_offset, min_score, np.deg2rad(max_tilt_deg), tile
        self.collision_filter, self.max_hits, self.max_grasps = collision_filter, max_hits, max_grasps
        self.rng = np.random.default_rng(0)
        torch.manual_seed(0)
        self.estimator = _load_estimator(Path(repo))
        self._torch = torch

    def plan(self, obs: dict) -> list[Grasp]:
        view = obs["views"][0]
        depth, K, T_wc, seg = view["depth"], view["K"], view["T_wc"], view["seg"]
        half, gripper = obs["workspace_half"], obs["gripper"]
        h, w = depth.shape
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        pc_cam = np.stack([(u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth], axis=-1)
        pw = pc_cam @ T_wc[:3, :3].T + T_wc[:3, 3]
        valid = (depth > 0.05) & (pw[..., 2] > -0.01)
        above = valid & (pw[..., 2] > 0.008)  # points on objects, not on the ground
        on_pile = above & (np.abs(pw[..., 0]) < half) & (np.abs(pw[..., 1]) < half)
        if on_pile.sum() < 200:
            return []
        # The network sees a fixed number of points, so it is given square regions of
        # side `tile` that together cover the pile: one region if the pile fits, an
        # overlapping grid otherwise.
        lo, hi = pw[on_pile][:, :2].min(axis=0) - 0.03, pw[on_pile][:, :2].max(axis=0) + 0.03

        def tile_centers(a: float, b: float) -> np.ndarray:
            if b - a <= self.tile:
                return np.array([0.5 * (a + b)])
            n = int(np.ceil((b - a - self.tile) / (self.tile * 2 / 3))) + 1
            return np.linspace(a + self.tile / 2, b - self.tile / 2, n)

        poses, scores, contacts, openings = [], [], [], []
        np.random.seed(int(self.rng.integers(2**31)))  # the port subsamples with the global numpy RNG
        for cx in tile_centers(lo[0], hi[0]):
            for cy in tile_centers(lo[1], hi[1]):
                inside = (np.abs(pw[..., 0] - cx) < self.tile / 2) & (np.abs(pw[..., 1] - cy) < self.tile / 2)
                if (inside & above).sum() < 200:
                    continue
                with self._torch.no_grad():
                    out = self.estimator.predict_grasps(pc_cam[inside & valid].astype(np.float32), convert_cam_coords=True, forward_passes=1)
                if len(np.atleast_1d(out[1])) == 0:
                    continue
                poses.append(out[0].reshape(-1, 4, 4))
                scores.append(np.atleast_1d(out[1]))
                contacts.append(np.atleast_2d(out[2])[:, :3])
                openings.append(np.atleast_1d(out[3]))
        if not scores:
            return []
        poses, scores, contacts, openings = (np.concatenate(a) for a in (poses, scores, contacts, openings))

        # For the log only: the object under each contact point, from the instance mask.
        cu = np.clip(np.round(contacts[:, 0] / contacts[:, 2] * K[0, 0] + K[0, 2]).astype(int), 0, w - 1)
        cv = np.clip(np.round(contacts[:, 1] / contacts[:, 2] * K[1, 1] + K[1, 2]).astype(int), 0, h - 1)
        target = seg[cv, cu]

        Rw = T_wc[:3, :3] @ poses[:, :3, :3]
        tw = poses[:, :3, 3] @ T_wc[:3, :3].T + T_wc[:3, 3]
        contact_z = (contacts @ T_wc[:3, :3].T + T_wc[:3, 3])[:, 2]
        scene_points = pw[valid]
        tree = None
        if self.collision_filter:
            if len(scene_points) > 40000:  # a subsample is enough to detect a blocked gripper
                scene_points = scene_points[self.rng.choice(len(scene_points), 40000, replace=False)]
            tree = cKDTree(scene_points)
        grasps = []
        confident = False  # a feasible grasp above the threshold exists
        for k in np.argsort(-scores):
            if scores[k] < self.min_score and confident:
                break  # below the threshold: only used when nothing above it is feasible
            if contact_z[k] < 0.008:
                continue  # a grasp on the ground
            closing, approach = Rw[k][:, 0], Rw[k][:, 2]
            if np.arccos(np.clip(-approach[2], -1, 1)) > self.max_tilt:
                continue
            tcp = tw[k] + (PANDA_CONTACT_DEPTH + self.tip_offset) * approach
            if tcp[2] < 0.001:
                # On a low piece the fingertips would end below the ground: stop them just above it.
                back = (0.001 - tcp[2]) / max(-approach[2], 1e-6)
                if back > 0.02:
                    continue
                tcp = tcp - back * approach
            palm = tcp - gripper.finger_length * approach
            half_span = gripper.palm_half_length * np.abs(closing[2])
            if max(abs(tcp[0]), abs(tcp[1])) > half or palm[2] - half_span < 0.005:
                continue  # outside the workspace, or the hand would be in the ground
            R = np.stack([np.cross(closing, approach), closing, approach], axis=1)
            if tree is not None:
                local = scene_points[tree.query_ball_point(tcp - 0.06 * approach, r=0.16)]
                if open_gripper_hits(local, tcp, R, gripper.stroke, gripper) > self.max_hits:
                    continue
            if len(grasps) >= self.max_grasps:
                break
            confident = confident or scores[k] >= self.min_score
            grasps.append(
                Grasp(tcp, R, gripper.stroke, score=float(scores[k]),
                      target=int(target[k]), info={"pred_width": float(openings[k]), "tilt_deg": float(np.rad2deg(np.arccos(np.clip(-approach[2], -1, 1))))})
            )
        return grasps
