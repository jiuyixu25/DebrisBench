"""The predictor of TD-D+F: will a candidate grasp succeed, slip or miss?

A small network looks at the height map around the grasp, aligned with the gripper, at two
scales, together with seven numbers of the grasp. Everything it sees comes from the depth
image that the planner already uses. It is trained on the planner's own candidates, tried in
the simulator on development piles (scripts/collect_trials.py, scripts/train_predictor.py).

A depth image does not show how well the pads grip: dust and moisture scale the friction by an
unknown factor. The network takes that factor as a further input. In training it is the factor
of the scene. In use it is unknown, and the planner keeps a belief over a grid of factors that
it updates by Bayes' rule with the outcome of every grasp it executes (`update_belief`). The
three predicted probabilities are the likelihood.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

PATCH = 32  # cells per side of each of the two crops
FINE, COARSE = 0.004, 0.008  # their resolution in meters: crops of 12.8 cm and 25.6 cm around the grasp
HEIGHT_UNIT = 0.05  # heights are relative to the fingertip target, in units of 5 cm
SCALARS = ("opening", "engagement", "ridge_width", "parallel", "top", "tip", "relative_top")
OUTCOMES = ("success", "slip", "miss")  # a miss is a collision or an empty grasp
FRICTION_GRID = tuple(float(f) for f in np.geomspace(0.2, 1.0, 9))  # pad-friction factors of the belief
NOMINAL_WEIGHT = 0.5  # share of the prior on the nominal friction, the last factor of the grid
UNIFORM_MIX = 0.05  # share of a uniform distribution in the likelihood, so that no single grasp rules out a factor


# --------------------------------------------------------------------------------------
# Belief over the pad friction
# --------------------------------------------------------------------------------------


def friction_prior() -> np.ndarray:
    """Belief before any grasp: `NOMINAL_WEIGHT` on the nominal factor, the rest spread evenly over the grid."""
    belief = np.full(len(FRICTION_GRID), (1.0 - NOMINAL_WEIGHT) / len(FRICTION_GRID))
    belief[-1] += NOMINAL_WEIGHT
    return belief


def outcome_index(outcome: str) -> int:
    """Column of an attempt's outcome ("success", "slip", "empty", "collision") in a table of predicted probabilities."""
    return {"success": 0, "slip": 1}.get(outcome, 2)


def update_belief(belief: np.ndarray, table: np.ndarray, outcome: str) -> np.ndarray:
    """Posterior after a grasp with predicted probabilities `table` (factors, outcomes) ended in `outcome`."""
    table = np.asarray(table, dtype=float)
    likelihood = (1.0 - UNIFORM_MIX) * table[:, outcome_index(outcome)] + UNIFORM_MIX / table.shape[1]
    posterior = np.asarray(belief, dtype=float) * likelihood
    return posterior / posterior.sum()


# --------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------


def grasp_crops(z: np.ndarray, half: float, cell: float, xy: np.ndarray, yaw: np.ndarray, z_tip: np.ndarray) -> np.ndarray:
    """Height map around each grasp in the frame of the gripper, as an array (n, 2, PATCH, PATCH).

    Rows run along the closing axis and columns along the finger-width axis. The first
    channel is the fine crop. The second covers twice the distance, each of its cells
    holding the highest of the four fine samples it spans. Heights are relative to the
    fingertip target `z_tip`.
    """
    xy, yaw, z_tip = np.atleast_2d(xy), np.atleast_1d(yaw), np.atleast_1d(z_tip)
    u = np.stack([np.cos(yaw), np.sin(yaw)], axis=1)  # closing axis
    v = np.stack([-u[:, 1], u[:, 0]], axis=1)  # finger-width axis
    n_cells = z.shape[0]

    def sample(side: int) -> np.ndarray:
        s = (np.arange(side) - (side - 1) / 2) * FINE
        pts = xy[:, None, None, :] + s[None, :, None, None] * u[:, None, None, :] + s[None, None, :, None] * v[:, None, None, :]
        ij = np.clip(np.floor((pts + half) / cell).astype(int), 0, n_cells - 1)
        return z[ij[..., 0], ij[..., 1]]

    fine = sample(PATCH)
    coarse = sample(2 * PATCH).reshape(len(xy), PATCH, 2, PATCH, 2).max(axis=(2, 4))
    crops = np.stack([fine, coarse], axis=1) - z_tip[:, None, None, None]
    return np.clip(crops / HEIGHT_UNIT, -1.0, 3.0).astype(np.float32)


def grasp_scalars(opening, engagement, ridge_width, parallel, z_top, z_tip, pile_top: float, stroke: float) -> np.ndarray:
    """The seven numbers of each grasp, scaled to order one."""
    z_top, z_tip = np.asarray(z_top, dtype=float), np.asarray(z_tip, dtype=float)
    cols = [np.asarray(opening) / stroke, np.asarray(engagement) / 0.045, np.asarray(ridge_width) / stroke, np.asarray(parallel),
            z_top / 0.10, z_tip / 0.10, np.minimum(z_top / max(pile_top, 1e-6), 1.0)]
    return np.stack([np.broadcast_to(c, z_top.shape) for c in cols], axis=-1).astype(np.float32)


# --------------------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------------------


def build_net():
    """Three convolution stages on the two crops, then two fully connected layers that also take the scalars and the
    logarithm of the friction factor: 62,811 parameters. Returns the logits of OUTCOMES."""
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(2, 24, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(24, 48, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(48, 96, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            )
            self.head = nn.Sequential(nn.Linear(96 + len(SCALARS) + 1, 96), nn.ReLU(), nn.Dropout(0.1), nn.Linear(96, len(OUTCOMES)))

        def answer(self, features, scalars, friction):
            """The head on convolution features that are already computed: they do not depend on the friction."""
            return self.head(torch.cat([features, scalars, torch.log(friction)[:, None]], dim=1))

        def forward(self, crops, scalars, friction):
            return self.answer(self.conv(crops), scalars, friction)

    return Net()


FLIPS = ([], [2], [3], [2, 3])  # a grasp is the same grasp when the gripper is mirrored or turned by half a turn


def outcome_probabilities(net, crops, scalars, factors=FRICTION_GRID, flips=FLIPS):
    """Probabilities (grasps, factors, outcomes), averaged over the mirrored copies of the crops, as a torch tensor."""
    import torch

    grid = torch.tensor(list(factors), dtype=torch.float32, device=crops.device)
    n, k = len(crops), len(grid)

    def repeat(t):
        return t[:, None, :].expand(n, k, t.shape[1]).reshape(n * k, t.shape[1])

    logits = 0.0
    for dims in flips:  # the convolutions run once per copy, the head once per factor
        logits = logits + net.answer(repeat(net.conv(torch.flip(crops, dims))), repeat(scalars), grid.repeat(n)).reshape(n, k, -1)
    return torch.softmax(logits / len(flips), dim=2)


class Predictor:
    """A trained network, loaded once per process."""

    _cache: dict[str, "Predictor"] = {}

    def __init__(self, weights: str | Path):
        import torch

        torch.set_num_threads(1)
        self.net = build_net()
        self.net.load_state_dict(torch.load(str(weights), map_location="cpu", weights_only=True))
        self.net.eval()

    @classmethod
    def load(cls, weights: str | Path) -> "Predictor":
        key = str(Path(weights).resolve())
        if key not in cls._cache:
            cls._cache[key] = cls(weights)
        return cls._cache[key]

    def __call__(self, crops: np.ndarray, scalars: np.ndarray, mirror: bool = True, chunk: int = 512) -> np.ndarray:
        """Probability of each outcome of each grasp under every factor of FRICTION_GRID: (grasps, factors, outcomes).

        `mirror=False` looks at one copy of the crops only, for a first pass over many candidates.
        """
        import torch

        if len(crops) == 0:
            return np.zeros((0, len(FRICTION_GRID), len(OUTCOMES)), dtype=np.float32)
        with torch.no_grad():
            parts = [outcome_probabilities(self.net, torch.from_numpy(crops[i:i + chunk]), torch.from_numpy(scalars[i:i + chunk]),
                                           flips=FLIPS if mirror else FLIPS[:1]).numpy() for i in range(0, len(crops), chunk)]
        return np.concatenate(parts)
