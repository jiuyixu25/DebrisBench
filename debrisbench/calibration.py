"""Touch-based calibration: the hand-eye calibration error, inferred from where guarded approaches stop.

A planner plans in the frame of its camera. If the hand-eye calibration is in error, the
gripper ends a few millimeters from where the planner wanted it, and grasps that fit closely
fail. The error does not show in the depth image, but every approach measures it: the fingers
stop on the pile, and the height at which they stop is the height of the pile under them. The
height map gives that height under every displacement of the gripper, so the stop height tells
displacements apart: on a flat floor only the vertical one, on a pile the horizontal ones too.

`TouchCalibration` keeps a belief over translations and yaws on a grid and updates it by Bayes'
rule. `TouchCalibrated` wraps any planner of vertical grasps: the planner itself is unchanged, and
every grasp carries the current estimate as `correction`, which the robot takes out of its
command. The robot reports `touch`: whether the approach was stopped, and how far short of its
target (debrisbench/env.py).
"""

from __future__ import annotations

from dataclasses import replace
from math import erf

import numpy as np

from debrisbench.env import Grasp, yaw_matrix
from debrisbench.planners.topdown import HeightMap, height_map

GRID_XY = np.round(np.arange(-0.012, 0.0121, 0.002), 4)  # horizontal translations (m)
GRID_Z = np.round(np.arange(-0.010, 0.0101, 0.002), 4)  # vertical translations (m)
GRID_YAW = np.deg2rad(np.arange(-2.0, 2.01, 0.5))  # yaws about the center of the workspace (rad)
PRIOR_XY, PRIOR_Z, PRIOR_YAW = 0.005, 0.004, float(np.deg2rad(1.0))  # standard deviations of the prior (m, m, rad)
STOP_SIGMA = 0.0015  # standard deviation of a stop around the predicted contact (m)
OUTLIERS, OUTLIER_RANGE = 0.15, 0.030  # share and half width (m) of the uniform component: pieces that yield or that the map misses
# The highest of the many noisy cells under a finger lies above the ground. By how much is read off every image
# (`ground_bias`) and comes to 3.7 mm for the camera of the benchmark, for which the planners set their fingertip targets.
NOMINAL_BIAS = 0.0037


def contact_heights(hmap: HeightMap, grasp: Grasp, gripper, shifts: np.ndarray) -> np.ndarray:
    """Height of the TCP at which a vertical approach of `grasp` first meets the pile, for each horizontal shift.

    The fingers meet whatever is highest under their footprints. The palm, `finger_length` above
    the fingertips, meets whatever is highest under its own.
    """
    g, cell = gripper, hmap.cell
    u = np.asarray(grasp.R[:2, 1], dtype=float)  # closing axis
    u = u / max(np.linalg.norm(u), 1e-9)
    v = np.array([-u[1], u[0]])

    def highest(centers: list[float], half_along: float, half_across: float) -> np.ndarray:
        a = np.arange(-half_along, half_along + 1e-9, cell)
        b = np.arange(-half_across, half_across + 1e-9, cell)
        along = (np.asarray(centers)[:, None] + a[None, :]).ravel()
        pts = along[:, None, None] * u[None, None, :] + b[None, :, None] * v[None, None, :]  # (along, across, 2)
        xy = np.asarray(grasp.pos[:2], dtype=float)[None, None, None, :] + shifts[:, None, None, :] + pts[None]
        ij = np.clip(np.floor((xy + hmap.half) / cell).astype(int), 0, hmap.n - 1)
        return hmap.z[ij[..., 0], ij[..., 1]].reshape(len(shifts), -1).max(axis=1)

    off = grasp.width / 2 + g.finger_thickness / 2
    fingers = highest([-off, off], g.finger_thickness / 2 + 0.001, g.finger_width / 2 + 0.001)
    palm = highest([0.0], g.palm_half_length, g.palm_width / 2)
    return np.maximum(fingers, palm - g.finger_length).astype(float)


def ground_bias(hmap: HeightMap, half: float, gripper, opening: float = 0.06, band: float = 0.005, stride: float = 0.02) -> float | None:
    """By how much the height map overstates bare ground under the fingers of a vertical approach (m).

    The contact height under the two fingers is read over a grid of places. The lowest of them
    are bare ground: the median of those within `band` of the lowest twentieth is returned, or
    None if fewer than twenty such places are in view.
    """
    fingers = replace(gripper, palm_length=0.001, palm_width=0.001)  # the fingers alone
    line = np.arange(-half + 0.03, half - 0.03 + 1e-9, stride)
    places = np.array([(x, y) for x in line for y in line])
    values = np.concatenate([contact_heights(hmap, Grasp.top_down((0.0, 0.0), 0.0, yaw, opening), fingers, places) for yaw in (0.0, np.pi / 2)])
    ground = values[values < np.percentile(values, 5) + band]
    return float(np.median(ground)) if len(ground) >= 20 else None


class TouchCalibration:
    """Belief over the calibration error (x, y, z, yaw) on a grid: yaws outermost, then horizontal shifts, then heights."""

    def __init__(self):
        self.shifts = np.array([(x, y) for x in GRID_XY for y in GRID_XY])
        a, s, z = np.meshgrid(np.arange(len(GRID_YAW)), np.arange(len(self.shifts)), np.arange(len(GRID_Z)), indexing="ij")
        self.grid = np.column_stack([self.shifts[s.ravel()], GRID_Z[z.ravel()], GRID_YAW[a.ravel()]])  # (hypotheses, 4)
        log_prior = -0.5 * ((self.grid[:, :2] ** 2).sum(axis=1) / PRIOR_XY**2 + self.grid[:, 2] ** 2 / PRIOR_Z**2)
        log_prior = log_prior - 0.5 * self.grid[:, 3] ** 2 / PRIOR_YAW**2
        self.log_belief = log_prior - np.logaddexp.reduce(log_prior)
        self.bias = NOMINAL_BIAS  # how far below the height map a stop is expected

    def estimate(self) -> np.ndarray:
        """Posterior mean (x, y, z, yaw): what the robot takes out of its commands."""
        return np.exp(self.log_belief) @ self.grid

    def spread(self) -> np.ndarray:
        """Posterior standard deviation of (x, y, z, yaw)."""
        b = np.exp(self.log_belief)
        return np.sqrt(b @ (self.grid - b @ self.grid) ** 2)

    def update(self, hmap: HeightMap, grasp: Grasp, gripper, touch: dict) -> None:
        """Weight every hypothesis by the likelihood of where the approach of `grasp` stopped."""
        k = np.zeros(4) if grasp.correction is None else np.asarray(grasp.correction, dtype=float)
        p = np.asarray(grasp.pos[:2], dtype=float)
        # Where the gripper landed relative to the planned place under every hypothesis, and the contact height that the map gives there.
        landed = [yaw_matrix(a - k[3]) @ (p - k[:2]) - p + self.shifts for a in GRID_YAW]
        contact = np.repeat(np.concatenate([contact_heights(hmap, grasp, gripper, shifts) for shifts in landed]), len(GRID_Z)) - self.bias
        target = float(grasp.pos[2]) + (self.grid[:, 2] - k[2])  # true height of the commanded target
        if touch["guard"]:  # the approach was stopped: a Gaussian around the contact height, with uniform outliers
            r = (target + touch["short"]) - contact
            density = (1.0 - OUTLIERS) * np.exp(-0.5 * (r / STOP_SIGMA) ** 2) / (STOP_SIGMA * np.sqrt(2 * np.pi))
            density += OUTLIERS / (2 * OUTLIER_RANGE) * (np.abs(r) < OUTLIER_RANGE)
            log_like = np.log(density + 1e-12)
        else:  # the target was reached: nothing was in the way down to it
            free = 0.5 * (1.0 + np.vectorize(erf)((target - contact) / STOP_SIGMA / np.sqrt(2.0)))
            log_like = np.log((1.0 - OUTLIERS) * free + OUTLIERS * 0.5 + 1e-12)
        self.log_belief = self.log_belief + log_like
        self.log_belief -= np.logaddexp.reduce(self.log_belief)


class TouchCalibrated:
    """Any planner of vertical grasps, on a robot that calibrates itself by touch.

    A robot keeps its calibration from one pile to the next: pass on the `calibration` of the last pile (`carry_over`).
    """

    def __init__(self, planner, calibration: TouchCalibration | None = None):
        self.planner, self.cameras = planner, planner.cameras
        self.calibration = calibration or TouchCalibration()
        self.bias: float | None = None

    def plan(self, obs: dict) -> list[Grasp]:
        grasps = self.planner.plan(obs)
        self._hmap, self._gripper = height_map(obs), obs["gripper"]
        correction = self.calibration.estimate()
        bias = ground_bias(self._hmap, obs["workspace_half"], obs["gripper"])
        self.bias = bias if bias is not None else self.bias  # no bare ground in view: the last reading stands
        if self.bias is not None:
            self.calibration.bias = self.bias
            correction[2] += self.bias - NOMINAL_BIAS  # under a noisier image the fingers go lower, so that they still reach the ground
        for g in grasps:
            g.correction = correction
        return grasps

    def feedback(self, grasp: Grasp, result) -> None:
        if hasattr(self.planner, "feedback"):
            self.planner.feedback(grasp, result)
        if result.touch is not None and abs(float(grasp.R[2, 2]) + 1.0) < 1e-6:  # vertical approaches only
            self.calibration.update(self._hmap, grasp, self._gripper, result.touch)

    def carry_over(self) -> dict:
        inner = self.planner.carry_over() if hasattr(self.planner, "carry_over") else {}
        return {**inner, "calibration": self.calibration}
