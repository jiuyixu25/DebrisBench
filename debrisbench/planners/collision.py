"""Point-cloud collision check for an open parallel-jaw gripper."""

from __future__ import annotations

import numpy as np


def open_gripper_hits(points: np.ndarray, pos: np.ndarray, R: np.ndarray, width: float, gripper, tol: float = 0.002) -> int:
    """Number of observed points inside the fingers or palm of the gripper at a grasp pose.

    `points` are world-frame scene points, `pos`/`R` the TCP pose (columns of R: finger
    width, closing and approach axes) and `width` the opening between the pads. The
    volumes are shrunk by `tol` so that sensor noise on a surface that the fingers
    merely graze does not count.
    """
    local = (points - pos) @ R  # coordinates in the gripper frame
    near = np.abs(local).max(axis=1) < 0.20
    x, y, z = local[near].T
    g = gripper
    in_x = np.abs(x) < g.finger_width / 2 - tol
    in_fingers = (
        in_x
        & (z < -tol)
        & (z > -g.finger_length)
        & (np.abs(y) > width / 2 + tol)
        & (np.abs(y) < width / 2 + g.finger_thickness - tol)
    )
    in_palm = (
        (np.abs(x) < g.palm_width / 2 - tol)
        & (z < -g.finger_length - tol)
        & (z > -g.finger_length - g.palm_depth)
        & (np.abs(y) < g.palm_half_length - tol)
    )
    return int(in_fingers.sum() + in_palm.sum())
