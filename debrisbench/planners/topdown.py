"""TD-M: top-down grasps from one depth image and instance masks.

For every mask the planner tries vertical grasps over sixteen closing directions. A grasp is
kept if the object fits between the open fingers and the two fingers can descend beside it far
enough to engage its sides. There is nothing to train.
"""

from __future__ import annotations

import numpy as np

from debrisbench.env import Grasp
from debrisbench.scene import backproject


class HeightMap:
    """Maximum observed height over a square grid centered on the workspace."""

    def __init__(self, points: np.ndarray, half: float, cell: float = 0.003):
        self.half, self.cell = half, cell
        self.n = int(np.ceil(2 * half / cell))
        self.z = np.zeros((self.n, self.n), dtype=np.float32)  # unobserved cells count as ground
        ij = np.floor((points[:, :2] + half) / cell).astype(int)
        ok = (ij >= 0).all(axis=1) & (ij < self.n).all(axis=1)
        np.maximum.at(self.z, (ij[ok, 0], ij[ok, 1]), points[ok, 2].astype(np.float32))

    def max_in_rect(self, center: np.ndarray, u: np.ndarray, v: np.ndarray, hu: float, hv: float) -> float:
        """Highest cell inside the rectangle with half sizes (hu, hv) along axes (u, v)."""
        a = np.arange(-hu, hu + 1e-9, self.cell)
        b = np.arange(-hv, hv + 1e-9, self.cell)
        xy = center[None, None, :] + a[:, None, None] * u[None, None, :] + b[None, :, None] * v[None, None, :]
        ij = np.clip(np.floor((xy + self.half) / self.cell).astype(int), 0, self.n - 1)
        return float(self.z[ij[..., 0], ij[..., 1]].max())


def height_map(obs: dict) -> HeightMap:
    """Height map of the workspace and a margin around it, from all depth images of an observation."""
    cloud = []
    for v in obs["views"]:
        points, valid = backproject(v["depth"], v["K"], v["T_wc"])
        cloud.append(points[valid & (points[..., 2] > -0.02)])
    return HeightMap(np.concatenate(cloud), obs["workspace_half"] + 0.12)


class TopDownPlanner:
    cameras = ("top",)

    def __init__(
        self,
        n_yaw: int = 16,  # closing directions
        max_depth: float = 0.045,  # how far the fingertips go below the object top (m)
        min_engage: float = 0.004,  # least overlap of the pads with the sides of the object (m)
        clearance: float = -0.006,  # fingertip target relative to the support surface: below it, so that the guarded move stops on it
        width_margin: float = 0.010,  # opening beyond the object width, per side
        per_object: int = 2,  # grasps proposed per mask
        min_pixels: int = 40,
    ):
        self.n_yaw, self.max_depth, self.min_engage = n_yaw, max_depth, min_engage
        self.clearance, self.width_margin, self.per_object, self.min_pixels = clearance, width_margin, per_object, min_pixels

    def plan(self, obs: dict) -> list[Grasp]:
        view = obs["views"][0]
        points, valid = backproject(view["depth"], view["K"], view["T_wc"])
        seg, half = view["seg"], obs["workspace_half"]
        valid &= points[..., 2] > -0.02
        hmap = HeightMap(points[valid], half + 0.12)
        on_objects = valid & (seg >= 0)
        pile_top = max(float(np.percentile(points[on_objects][:, 2], 99)) if on_objects.any() else 0.0, 0.05)
        grasps: list[Grasp] = []
        for i in np.unique(seg[on_objects]):
            pts = points[valid & (seg == i)]
            if len(pts) < self.min_pixels or np.abs(pts[:, :2].mean(axis=0)).max() > half:
                continue
            grasps += sorted(self._object_grasps(int(i), pts, hmap, obs["gripper"], pile_top), key=lambda g: -g.score)[: self.per_object]
        return sorted(grasps, key=lambda g: -g.score)

    def _object_grasps(self, idx: int, pts: np.ndarray, hmap: HeightMap, g, pile_top: float) -> list[Grasp]:
        xy = pts[:, :2]
        centroid = xy.mean(axis=0)
        out = []
        for yaw in np.arange(self.n_yaw) * np.pi / self.n_yaw:
            u = np.array([np.cos(yaw), np.sin(yaw)])  # closing axis
            v = np.array([-u[1], u[0]])  # finger-width axis, along the object
            along = (xy - centroid) @ v
            lo, hi = np.percentile(along, [2, 98])
            length = hi - lo
            offsets = [0.0] if length < 0.08 else [0.0, -0.25 * length, 0.25 * length]
            for off in offsets:
                c = centroid + (0.5 * (lo + hi) + off) * v
                slab = np.abs((xy - c) @ v) < g.finger_width / 2 + 0.003
                if slab.sum() < 12:
                    continue
                s = (xy[slab] - c) @ u
                s_lo, s_hi = np.percentile(s, [1, 99])
                width = s_hi - s_lo
                if width > g.stroke - 0.006:
                    continue
                opening = min(width + 2 * self.width_margin, g.stroke)
                c = c + 0.5 * (s_lo + s_hi) * u
                z_top = float(np.percentile(pts[slab, 2], 95))
                finger_offset = opening / 2 + g.finger_thickness / 2
                floor = max(
                    hmap.max_in_rect(c + finger_offset * u, u, v, g.finger_thickness / 2 + 0.001, g.finger_width / 2 + 0.001),
                    hmap.max_in_rect(c - finger_offset * u, u, v, g.finger_thickness / 2 + 0.001, g.finger_width / 2 + 0.001),
                )
                z_tcp = max(floor + self.clearance, z_top - self.max_depth)
                under_palm = hmap.max_in_rect(c, u, v, g.palm_half_length, g.palm_width / 2)
                z_tcp = max(z_tcp, under_palm - g.finger_length + 0.002)
                engage = z_top - z_tcp - g.pad_tip_offset
                if engage < self.min_engage:
                    continue
                score = (
                    min(engage, 0.035) / 0.035
                    + 0.5 * (1.0 - width / g.stroke)
                    + 0.5 * min(z_top / pile_top, 1.0)
                    + 0.5 * (1.0 - abs(off) / max(length / 2, 1e-6))
                )
                out.append(Grasp.top_down(c, z_tcp, yaw, opening, score=float(score), target=idx,
                                          info={"z_top": z_top, "engage": float(engage), "obj_width": float(width)}))
        return out
