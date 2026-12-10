"""A planner in thirty lines, to show what the benchmark asks of one: it closes on the highest things it sees.

    python scripts/evaluate.py --planner examples/highest_point.py:HighestPoint --n 5

A planner has `cameras`, the views it needs, and `plan(obs)`, which returns grasps, best first (an empty list ends the
episode). It may have `feedback(grasp, result)`, which is called with the outcome of the grasp that was executed.
"""

import numpy as np

from debrisbench.env import Grasp
from debrisbench.scene import backproject


class HighestPoint:
    cameras = ("top",)  # one overhead depth image. "side0" to "side3" are oblique views, "scan0" to "scan5" a ring of six.

    def __init__(self, depth: float = 0.03, radius: float = 0.03, candidates: int = 6):
        self.depth, self.radius, self.candidates = depth, radius, candidates

    def plan(self, obs: dict) -> list[Grasp]:
        view, half = obs["views"][0], obs["workspace_half"]
        points, valid = backproject(view["depth"], view["K"], view["T_wc"])  # world coordinates of every pixel (m), the floor is at z = 0
        pts = points[valid & (np.abs(points[..., :2]).max(axis=-1) < half) & (points[..., 2] > 0.008)]
        grasps = []
        while len(pts) > 20 and len(grasps) < self.candidates:
            top = pts[np.argmax(pts[:, 2])]
            dist = np.linalg.norm(pts[:, :2] - top[:2], axis=1)
            near = pts[(dist < self.radius) & (pts[:, 2] > top[2] - 0.015)]
            # Close across the narrow direction of the patch around the top: the eigenvector of its smaller spread.
            spread = np.cov((near[:, :2] - near[:, :2].mean(axis=0)).T) if len(near) > 5 else np.eye(2)
            narrow = np.linalg.eigh(spread)[1][:, 0]
            z = max(float(top[2]) - self.depth, 0.004)  # the force guard stops the fingers if something is in the way
            grasps.append(Grasp.top_down(near[:, :2].mean(axis=0), z, float(np.arctan2(narrow[1], narrow[0])), obs["gripper"].stroke, score=float(top[2])))
            pts = pts[dist > 2 * self.radius]  # the next candidate is the highest point elsewhere
        return grasps
