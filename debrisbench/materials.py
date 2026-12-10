"""Material classes of construction and demolition debris and their physical properties.

Densities are handbook values for the bulk material. `pad_friction` is the sliding
friction coefficient between the object and a rubber finger pad, `friction` the
coefficient of contacts between objects and with the ground. Dust on the pads is modeled
by `dust_friction_scale` in the scene configuration, not here.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    name: str
    density: float  # kg/m^3, of the solid collision volume
    friction: float  # object-object / object-ground sliding friction
    pad_friction: float  # object-rubber pad sliding friction
    rgb: tuple[float, float, float]  # base color, 0..1
    rgb_jitter: float  # per-object uniform color jitter amplitude


MATERIALS: dict[str, Material] = {
    # Fractured concrete: rough, porous.
    "concrete": Material("concrete", 2300.0, 0.80, 0.90, (0.58, 0.57, 0.55), 0.06),
    # Fired clay brick.
    "brick": Material("brick", 1900.0, 0.75, 0.90, (0.62, 0.30, 0.22), 0.07),
    # Softwood lumber offcuts.
    "wood": Material("wood", 500.0, 0.50, 0.80, (0.74, 0.58, 0.38), 0.07),
    # Steel reinforcement bar.
    "metal": Material("metal", 7850.0, 0.45, 0.65, (0.36, 0.30, 0.27), 0.04),
    # PVC pipe. The collision shape is a solid cylinder, so this is the effective
    # density of a hollow pipe (wall about 1/8 of the outer diameter).
    "plastic": Material("plastic", 610.0, 0.35, 0.60, (0.80, 0.80, 0.78), 0.05),
    # Glazed ceramic tile.
    "tile": Material("tile", 2300.0, 0.45, 0.60, (0.85, 0.82, 0.74), 0.08),
}

CLASSES: tuple[str, ...] = tuple(MATERIALS)
