"""TD-D and TD-D+F: top-down grasps from one depth image, without masks.

The planner builds a height map from an overhead depth image. At many places on the pile and
for twelve closing directions it reads the height profile across the gripper and looks for a
ridge that fits between the open fingers, with free space for a finger on either side.

TD-D ranks these candidates by a hand-crafted score and proposes the forty best. With a
predictor (TD-D+F) every ridge that fits is a candidate, at every depth, and the one with the
highest predicted success comes first. The predictor also needs the pad friction, which the
planner infers from the outcomes of its own grasps (`feedback`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from debrisbench.env import Grasp
from debrisbench.planners.predictor import FRICTION_GRID, PATCH, Predictor, friction_prior, grasp_crops, grasp_scalars, update_belief
from debrisbench.planners.topdown import HeightMap, height_map


class HeightMapPlanner:
    cameras = ("top",)

    def __init__(
        self,
        predictor: str | Path | None = None,  # weights of the predictor (TD-D+F), None for TD-D
        reject_below: float = 0.0,  # reject option: propose no grasp with a lower predicted success probability (0.5 in the paper)
        belief: list[float] | None = None,  # belief over FRICTION_GRID to start from, e.g. that of the last pile of a site
        n_yaw: int = 12,  # closing directions
        stride: float = 0.012,  # spacing of the candidate centers (m)
        depths: tuple[float, ...] = (0.045, 0.030, 0.020, 0.012, 0.006),  # fingertip depth below the local top (m)
        clearance: float = -0.006,  # fingertip target relative to the support surface: below it, so that the guarded move stops on it
        width_margin: float = 0.010,  # opening beyond the ridge width, per side
        min_height: float = 0.006,  # cells lower than this are ground
        cut_floor: float = 0.004,  # lowest height at which a ridge is measured: below it lies the noise of the height map
        min_parallel: float = 0.5,  # TD-D: least share of a ridge that spans the whole finger width
        min_distance: float = 0.025,  # distance between proposed grasps (non-maximum suppression)
        max_grasps: int = 40,  # grasps proposed
        pool_size: int = 2000,  # TD-D+F: at most this many candidates go to the predictor, the best by the hand-crafted score
        every_fit: bool = False,  # take every ridge that fits as a candidate without a predictor too (first round of training data, oracle)
    ):
        self.predictor = Predictor.load(predictor) if predictor else None
        self.every_fit = every_fit or predictor is not None
        self.reject_below = reject_below
        self.n_yaw, self.stride, self.depths, self.clearance, self.width_margin = n_yaw, stride, depths, clearance, width_margin
        self.min_height, self.cut_floor = min_height, cut_floor
        self.min_parallel = 0.0 if self.every_fit else min_parallel
        self.min_distance, self.max_grasps, self.pool_size = min_distance, max_grasps, pool_size
        self.pool: dict | None = None  # all candidates of the last plan and the inputs of the predictor (scripts/collect_trials.py)
        self.belief = None
        if self.predictor:
            self.belief = friction_prior() if belief is None else np.asarray(belief, dtype=float) / np.sum(belief)

    # ------------------------------------------------------------------ planning

    def plan(self, obs: dict) -> list[Grasp]:
        hmap = height_map(obs)
        pile_top = max(float(hmap.z.max()), 0.05)
        candidates = self._candidates(hmap, pile_top, obs["workspace_half"], obs["gripper"])
        candidates.sort(key=lambda g: -g.score)
        if self.every_fit:
            grasps = self._rank(candidates[: self.pool_size], hmap, pile_top, obs["gripper"])
        else:
            grasps = [candidates[j] for j in self._apart(candidates, range(len(candidates)))]
        return name_targets(grasps, obs["views"][0])

    def _rank(self, pool: list[Grasp], hmap: HeightMap, pile_top: float, gripper) -> list[Grasp]:
        """Order the candidates by their predicted success.

        All of them are scored once. The best that lie apart are scored again, averaged over the mirrored copies of the
        crops, and that sets their order. Without a predictor the hand-crafted score stands in.
        """
        self.pool = None
        if not pool:
            return []
        crops, scalars = self._inputs(pool, hmap, pile_top, gripper)
        first = self._success(crops, scalars, mirror=False)[0] if self.predictor else np.array([g.score for g in pool], dtype=np.float32)
        keep = self._apart(pool, np.argsort(-first, kind="stable"))
        if self.predictor:
            success, tables = self._success(crops[keep], scalars[keep])
            friction = round(float(np.exp(self.belief @ np.log(FRICTION_GRID))), 4)
            for j, p, table in zip(keep, success, tables):
                pool[j].score = float(p)
                pool[j].info.update(by_friction=table.tolist(), friction=friction)
            keep = [keep[i] for i in np.argsort(-success, kind="stable") if success[i] >= self.reject_below]
        self.pool = {"grasps": pool, "crops": crops, "scalars": scalars, "proposed": keep}
        return [pool[j] for j in keep]

    def _success(self, crops: np.ndarray, scalars: np.ndarray, mirror: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Success probability of each grasp, its expectation under the belief over the friction, and the table behind it."""
        table = np.round(self.predictor(crops, scalars, mirror=mirror).astype(float), 4)
        return table[:, :, 0] @ self.belief, table

    def feedback(self, grasp: Grasp, result) -> None:
        """Update the belief over the pad friction with the outcome of an executed grasp (`result.outcome`)."""
        if self.belief is not None and "by_friction" in grasp.info:
            self.belief = update_belief(self.belief, grasp.info["by_friction"], result.outcome)

    def carry_over(self) -> dict:
        """What the planner has learned on this pile and starts the next pile of the same site with."""
        return {} if self.belief is None else {"belief": [round(float(b), 6) for b in self.belief]}

    def _apart(self, grasps: list[Grasp], order) -> list[int]:
        """Non-maximum suppression in position: indices of the first `max_grasps` in `order` that lie apart."""
        keep: list[int] = []
        for j in order:
            if all(np.linalg.norm(grasps[j].pos[:2] - grasps[k].pos[:2]) > self.min_distance for k in keep):
                keep.append(int(j))
            if len(keep) >= self.max_grasps:
                break
        return keep

    def _inputs(self, grasps: list[Grasp], hmap: HeightMap, pile_top: float, gripper) -> tuple[np.ndarray, np.ndarray]:
        """What the predictor is given for each grasp."""
        xy = np.array([g.pos[:2] for g in grasps]).reshape(-1, 2)
        yaw = np.array([g.info["yaw"] for g in grasps])
        tip = np.array([g.pos[2] for g in grasps])
        crops = [np.zeros((0, 2, PATCH, PATCH), dtype=np.float32)]
        crops += [grasp_crops(hmap.z, hmap.half, hmap.cell, xy[i:i + 512], yaw[i:i + 512], tip[i:i + 512]) for i in range(0, len(grasps), 512)]
        scalars = grasp_scalars([g.width for g in grasps], [g.info["engage"] for g in grasps], [g.info["obj_width"] for g in grasps],
                                [g.info["parallel"] for g in grasps], [g.info["z_top"] for g in grasps], tip, pile_top, gripper.stroke)
        return np.concatenate(crops), scalars

    # ------------------------------------------------------------------ candidates

    def _candidates(self, hmap: HeightMap, pile_top: float, half: float, g) -> list[Grasp]:
        """Grasps on the ridges of the height map, over a grid of centers and all closing directions."""
        cell, n, z = hmap.cell, hmap.n, hmap.z
        step = max(int(round(self.stride / cell)), 1)
        ii, jj = np.meshgrid(np.arange(0, n, step), np.arange(0, n, step), indexing="ij")
        ii, jj = ii.ravel(), jj.ravel()
        centers = np.stack([ii, jj], axis=1)[z[ii, jj] > self.min_height] * cell - hmap.half + cell / 2
        centers = centers[np.abs(centers).max(axis=1) < half]
        if len(centers) == 0:
            return []
        reach = g.stroke / 2 + g.finger_thickness + 0.006
        s = np.arange(-reach, reach + 1e-9, cell)  # samples along the closing axis
        band = np.arange(-g.finger_width / 2, g.finger_width / 2 + 1e-9, cell)  # across the finger width
        mid = len(s) // 2
        grasps: list[Grasp] = []
        for yaw in np.arange(self.n_yaw) * np.pi / self.n_yaw:
            u = np.array([np.cos(yaw), np.sin(yaw)])
            v = np.array([-u[1], u[0]])
            xy = centers[:, None, None, :] + s[None, :, None, None] * u + band[None, None, :, None] * v
            idx = np.clip(np.floor((xy + hmap.half) / cell).astype(int), 0, n - 1)
            heights = z[idx[..., 0], idx[..., 1]]  # (centers, len(s), len(band))
            # The ridge must fill the whole finger width (minimum over the band), while
            # anything in the band can block a finger (maximum over the band).
            prof_min, prof_max = heights.min(axis=2), heights.max(axis=2)
            top = prof_min[:, mid - 1 : mid + 2].max(axis=1)
            for c, lo_prof, hi_prof, z_top in zip(centers, prof_min, prof_max, top):
                if z_top >= self.min_height:
                    grasps += self._ridge_grasps(c, u, v, yaw, s, lo_prof, hi_prof, float(z_top), g, hmap, pile_top)
        return grasps

    def _ridge_grasps(self, c, u, v, yaw, s, prof_min, prof_max, z_top, g, hmap, pile_top) -> list[Grasp]:
        """The grasps on the ridge under `c`: at the first depth that fits, or with `every_fit` at every depth that does."""
        found: list[Grasp] = []
        for depth in self.depths:
            grasp = self._ridge_grasp(c, u, v, yaw, s, prof_min, prof_max, z_top, g, hmap, pile_top, depth)
            if grasp is False:
                break
            if grasp is None:
                continue
            if not self.every_fit:
                return [grasp]
            if all(abs(grasp.pos[2] - f.pos[2]) > 0.002 or abs(grasp.width - f.width) > 0.002 for f in found):
                found.append(grasp)
        return found

    def _ridge_grasp(self, c, u, v, yaw, s, prof_min, prof_max, z_top, g, hmap, pile_top, depth):
        """The grasp at one fingertip depth, None if nothing fits there, False if the ridge belongs to a neighboring center."""
        mid = len(s) // 2
        ds = s[1] - s[0]

        def interval(above):
            lo = hi = mid
            while lo > 0 and above[lo - 1]:
                lo -= 1
            while hi < len(s) - 1 and above[hi + 1]:
                hi += 1
            return lo, hi

        z_cut = max(z_top - depth, self.cut_floor)  # height at which the ridge is measured
        if prof_min[mid] <= z_cut:
            return None
        lo, hi = interval(prof_max > z_cut)  # full extent of what lies between the fingers
        width = s[hi] - s[lo] + ds
        if lo == 0 or hi == len(s) - 1 or width > g.stroke - 0.006:
            return None  # the ridge is wider than the gripper at this depth
        core_lo, core_hi = interval(prof_min > z_cut)  # part that spans the whole finger width
        parallel = (s[core_hi] - s[core_lo] + ds) / width  # 1 when the two sides are parallel to the fingers
        if parallel < self.min_parallel:
            return None
        opening = min(width + 2 * self.width_margin, g.stroke)
        center_s = 0.5 * (s[lo] + s[hi])
        if abs(center_s) > 0.5 * self.stride + ds:
            return False
        pos = c + center_s * u
        off = opening / 2 + g.finger_thickness / 2
        floor = max(
            hmap.max_in_rect(pos + off * u, u, v, g.finger_thickness / 2 + 0.001, g.finger_width / 2 + 0.001),
            hmap.max_in_rect(pos - off * u, u, v, g.finger_thickness / 2 + 0.001, g.finger_width / 2 + 0.001),
        )
        z_tcp = max(floor + self.clearance, z_top - depth)
        under_palm = hmap.max_in_rect(pos, u, v, g.palm_half_length, g.palm_width / 2)
        z_tcp = max(z_tcp, under_palm - g.finger_length + 0.002)
        engage = z_top - z_tcp - g.pad_tip_offset
        if engage < 0.004:
            return None
        score = (
            min(engage, 0.035) / 0.035
            + 0.5 * (1.0 - width / g.stroke)
            + 0.5 * min(z_top / pile_top, 1.0)
            + 0.5 * parallel
        )
        return Grasp.top_down(
            pos, z_tcp, yaw, opening, score=float(score),
            info={"z_top": z_top, "engage": float(engage), "obj_width": float(width), "parallel": float(parallel), "yaw": float(yaw)},
        )


def name_targets(grasps: list[Grasp], view: dict) -> list[Grasp]:
    """For the log only: the object under each grasp, from the masks of the simulator. Real images have none."""
    if view.get("seg") is None:
        return grasps
    seg, K, T = view["seg"], view["K"], view["T_wc"]
    for g in grasps:
        p_cam = (np.array([g.pos[0], g.pos[1], g.info["z_top"]]) - T[:3, 3]) @ T[:3, :3]
        px = int(round(p_cam[0] / p_cam[2] * K[0, 0] + K[0, 2]))
        py = int(round(p_cam[1] / p_cam[2] * K[1, 1] + K[1, 2]))
        if 0 <= py < seg.shape[0] and 0 <= px < seg.shape[1]:
            g.target = int(seg[py, px])
    return grasps
