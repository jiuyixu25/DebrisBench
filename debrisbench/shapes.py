"""Procedural generation of construction-debris objects.

The six classes of the benchmark tiers are single convex bodies: a convex polytope
(stored as a triangle mesh) or a cylinder primitive. Convexity keeps contact simulation
exact in MuJoCo, which collides meshes through their convex hulls. Fractured mineral
debris, sawn timber and bar or pipe offcuts are close to convex in practice.

Pieces that are not convex are compounds: several convex parts fixed to each other in
one rigid body, each simulated exactly (bent reinforcement bars and stirrups, pipe
elbows and tees, timber members nailed across each other, concrete with a protruding
bar). They make up the non-convex mix of N20 and X20.

All lengths are in meters. Objects are expressed in a body frame centered at the
center of mass.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np
import trimesh
from scipy.optimize import linprog
from scipy.spatial import HalfspaceIntersection

from debrisbench.materials import CLASSES, MATERIALS

# --------------------------------------------------------------------------------------
# Convex polytope helpers. A polytope is the set {x : A x <= b}.
# --------------------------------------------------------------------------------------


def box_halfspaces(half: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Half-space description of an axis-aligned box with the given half extents."""
    half = np.asarray(half, dtype=float)
    return np.vstack([np.eye(3), -np.eye(3)]), np.concatenate([half, half])


def chebyshev_center(A: np.ndarray, b: np.ndarray) -> tuple[np.ndarray | None, float]:
    """Center and radius of the largest ball inscribed in {x : A x <= b}."""
    norms = np.linalg.norm(A, axis=1)
    cost = np.array([0.0, 0.0, 0.0, -1.0])
    res = linprog(
        cost,
        A_ub=np.hstack([A, norms[:, None]]),
        b_ub=b,
        bounds=[(None, None)] * 3 + [(0.0, None)],
        method="highs",
    )
    if not res.success or res.x[3] <= 1e-7:
        return None, 0.0
    return res.x[:3], float(res.x[3])


def polytope_mesh(A: np.ndarray, b: np.ndarray) -> trimesh.Trimesh | None:
    """Triangle mesh of the polytope {x : A x <= b}, or None if it is empty or flat."""
    center, radius = chebyshev_center(A, b)
    if center is None or radius < 1e-4:
        return None
    halfspaces = np.hstack([A, -b[:, None]])
    vertices = HalfspaceIntersection(halfspaces, center).intersections
    if len(vertices) < 4:
        return None
    mesh = trimesh.convex.convex_hull(vertices)
    if not mesh.is_volume:
        return None
    return mesh


def random_unit_vectors(rng: np.random.Generator, n: int) -> np.ndarray:
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


_SPHERE_DIRS: np.ndarray | None = None


def _sphere_directions(n: int = 4000) -> np.ndarray:
    """Roughly uniform directions on the upper unit hemisphere (Fibonacci lattice)."""
    global _SPHERE_DIRS
    if _SPHERE_DIRS is None or len(_SPHERE_DIRS) != n:
        i = np.arange(n) + 0.5
        z = i / n
        phi = i * np.pi * (3.0 - np.sqrt(5.0))
        r = np.sqrt(1.0 - z * z)
        _SPHERE_DIRS = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)
    return _SPHERE_DIRS


def min_caliper_width(vertices: np.ndarray, face_normals: np.ndarray | None = None) -> float:
    """Smallest distance between two parallel planes that enclose the point set.

    This is the narrowest opening a parallel-jaw gripper would need to span the
    object in its best direction. For a convex polytope the minimum is reached with
    one plane on a face or with the planes on two edges. The face normals cover the
    first case exactly and a dense direction lattice approximates the second.
    """
    dirs = _sphere_directions()
    if face_normals is not None and len(face_normals):
        dirs = np.vstack([dirs, face_normals])
    proj = vertices @ dirs.T
    return float((proj.max(axis=0) - proj.min(axis=0)).min())


def oriented_extents(mesh: trimesh.Trimesh) -> tuple[float, float, float]:
    """Extents of the minimum-volume oriented bounding box, in descending order."""
    ext = np.sort(np.asarray(mesh.bounding_box_oriented.primitive.extents))[::-1]
    return float(ext[0]), float(ext[1]), float(ext[2])


# --------------------------------------------------------------------------------------
# Object record
# --------------------------------------------------------------------------------------


@dataclass
class DebrisObject:
    """One piece of debris: geometry, material class and derived descriptors."""

    cls: str  # material class, a key of MATERIALS
    subtype: str  # shape family, e.g. "rubble", "fragment", "offcut"
    kind: str  # "mesh", "cylinder" or "compound"
    vertices: np.ndarray | None = None  # (V, 3) for meshes
    faces: np.ndarray | None = None  # (F, 3) for meshes
    size: tuple[float, float] | None = None  # (radius, half length) for cylinders
    volume: float = 0.0  # m^3
    mass: float = 0.0  # kg
    extents: tuple[float, float, float] = (0.0, 0.0, 0.0)  # oriented bbox, descending
    min_width: float = 0.0  # minimum caliper width
    rgb: tuple[float, float, float] = (0.5, 0.5, 0.5)
    meta: dict = field(default_factory=dict)
    # Compounds (kind "compound"): the convex parts, each a dict with `kind` ("mesh", "cylinder" or "capsule"), the material
    # class `cls` and color `rgb` of the part, and its geometry in the body frame: `vertices` and `faces` of a mesh, or
    # `size` (radius, half length), `pos` and `quat` (wxyz) of a cylinder or capsule, whose axis is its local z.
    parts: list | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        if self.vertices is not None:
            d["vertices"] = np.round(self.vertices, 6).tolist()
            d["faces"] = np.asarray(self.faces).tolist()
        if self.parts is None:
            del d["parts"]
        else:
            d["parts"] = [{k: (np.round(v, 6).tolist() if isinstance(v, np.ndarray) else v) for k, v in part.items()} for part in self.parts]
        return d

    @staticmethod
    def from_dict(d: dict) -> "DebrisObject":
        d = dict(d)
        if d.get("vertices") is not None:
            d["vertices"] = np.asarray(d["vertices"], dtype=float)
            d["faces"] = np.asarray(d["faces"], dtype=int)
        for key in ("size", "extents", "rgb"):
            if d.get(key) is not None:
                d[key] = tuple(d[key])
        if d.get("parts") is not None:
            d["parts"] = [{k: (np.asarray(v, dtype=int if k == "faces" else float) if k in ("vertices", "faces", "pos", "quat") else v)
                           for k, v in part.items()} for part in d["parts"]]
        return DebrisObject(**d)

    def as_trimesh(self) -> trimesh.Trimesh:
        if self.kind == "mesh":
            return trimesh.Trimesh(self.vertices, self.faces, process=False)
        if self.kind == "compound":
            return trimesh.util.concatenate([part_mesh(part) for part in self.parts])
        radius, half_len = self.size
        return trimesh.creation.cylinder(radius=radius, height=2 * half_len, sections=24)


def part_mesh(part: dict) -> trimesh.Trimesh:
    """Triangle mesh of one part of a compound, in the body frame."""
    if part["kind"] == "mesh":
        return trimesh.Trimesh(part["vertices"], part["faces"], process=False)
    radius, half_len = part["size"]
    if part["kind"] == "capsule":
        mesh = trimesh.creation.capsule(height=2 * half_len, radius=radius, count=[8, 16])
    else:
        mesh = trimesh.creation.cylinder(radius=radius, height=2 * half_len, sections=24)
    T = trimesh.transformations.quaternion_matrix(part["quat"])
    T[:3, 3] = part["pos"]
    mesh.apply_transform(T)
    return mesh


def _jitter_rgb(rng: np.random.Generator, cls: str) -> tuple[float, float, float]:
    mat = MATERIALS[cls]
    # A common brightness shift plus a smaller per-channel shift.
    shift = rng.uniform(-mat.rgb_jitter, mat.rgb_jitter)
    chan = rng.uniform(-0.4 * mat.rgb_jitter, 0.4 * mat.rgb_jitter, size=3)
    rgb = np.clip(np.array(mat.rgb) + shift + chan, 0.03, 0.97)
    return tuple(float(c) for c in rgb)


def _from_mesh(rng, cls: str, subtype: str, mesh: trimesh.Trimesh, **meta) -> DebrisObject:
    mesh = mesh.copy()
    mesh.apply_translation(-mesh.center_mass)
    volume = float(mesh.volume)
    return DebrisObject(
        cls=cls,
        subtype=subtype,
        kind="mesh",
        vertices=np.asarray(mesh.vertices, dtype=float),
        faces=np.asarray(mesh.faces, dtype=int),
        volume=volume,
        mass=volume * MATERIALS[cls].density,
        extents=oriented_extents(mesh),
        min_width=min_caliper_width(np.asarray(mesh.vertices), np.asarray(mesh.face_normals)),
        rgb=_jitter_rgb(rng, cls),
        meta=meta,
    )


def _from_cylinder(rng, cls: str, subtype: str, radius: float, length: float, **meta) -> DebrisObject:
    volume = float(np.pi * radius * radius * length)
    ext = sorted([length, 2 * radius, 2 * radius], reverse=True)
    return DebrisObject(
        cls=cls,
        subtype=subtype,
        kind="cylinder",
        size=(float(radius), float(length / 2)),
        volume=volume,
        mass=volume * MATERIALS[cls].density,
        extents=(ext[0], ext[1], ext[2]),
        min_width=float(min(2 * radius, length)),
        rgb=_jitter_rgb(rng, cls),
        meta=meta,
    )


def equivalent_diameter(volume: float) -> float:
    """Diameter of the sphere with the same volume."""
    return float((6.0 * volume / np.pi) ** (1.0 / 3.0))


# --------------------------------------------------------------------------------------
# Shape families
# --------------------------------------------------------------------------------------

# Nominal clay brick (UK/EU format), meters.
BRICK_SIZE = np.array([0.215, 0.1025, 0.065])

# Sawn softwood sections (thickness, width), meters. The last two are laths.
WOOD_SECTIONS = (
    (0.019, 0.038),
    (0.019, 0.064),
    (0.038, 0.038),
    (0.038, 0.064),
    (0.038, 0.089),
    (0.012, 0.030),
    (0.006, 0.025),
)

REBAR_RADII = (0.005, 0.006, 0.008)  # 10, 12 and 16 mm bars
PIPE_RADII = (0.0125, 0.016, 0.020, 0.025)  # 25 to 50 mm PVC pipe


def concrete_rubble(rng: np.random.Generator, scale: float = 1.0) -> DebrisObject:
    """Irregular concrete chunk: a box whose corners and edges are broken off."""
    target = rng.uniform(0.035, 0.085) * scale  # equivalent diameter
    aspect = np.sort(rng.uniform(0.5, 1.0, size=3))[::-1]
    half = 0.5 * aspect / aspect[0]
    A, b = box_halfspaces(half)
    n_cuts = int(rng.integers(6, 15))
    normals = random_unit_vectors(rng, n_cuts)
    support = (np.abs(normals) * half).sum(axis=1)  # box support function
    offsets = rng.uniform(0.45, 0.85, size=n_cuts) * support
    mesh = polytope_mesh(np.vstack([A, normals]), np.concatenate([b, offsets]))
    mesh.apply_scale(target / equivalent_diameter(mesh.volume))
    return _from_mesh(rng, "concrete", "rubble", mesh)


def brick_fragment(rng: np.random.Generator, scale: float = 1.0) -> DebrisObject:
    """Piece of a clay brick broken along one to three planes. It keeps some flat faces."""
    half = 0.5 * BRICK_SIZE
    min_extent, max_extent = 0.025, 0.135
    for _ in range(200):
        A, b = box_halfspaces(half)
        keep = rng.uniform(-0.8 * half, 0.8 * half)  # point the kept piece contains
        for _ in range(int(rng.choice([1, 2, 3], p=[0.25, 0.45, 0.30]))):
            # Bricks break mostly across their length, so bias the normal to x.
            normal = rng.normal(size=3) * np.array([1.0, 0.5, 0.35])
            normal /= np.linalg.norm(normal)
            point = rng.uniform(-0.75 * half, 0.75 * half)
            if normal @ (keep - point) > 0:
                normal = -normal
            A = np.vstack([A, normal])
            b = np.append(b, normal @ point)
        mesh = polytope_mesh(A, b)
        if mesh is None:
            continue
        ext = oriented_extents(mesh)
        if ext[2] < min_extent or ext[0] > max_extent:
            continue
        mesh.apply_scale(scale)
        return _from_mesh(rng, "brick", "fragment", mesh)
    raise RuntimeError("brick_fragment: rejection sampling failed")


def wood_offcut(rng: np.random.Generator, scale: float = 1.0) -> DebrisObject:
    """Sawn timber offcut or lath with square, mitered or snapped ends."""
    section = int(rng.integers(len(WOOD_SECTIONS)))
    thick, width = WOOD_SECTIONS[section]
    is_lath = thick < 0.015
    length = rng.uniform(0.12, 0.34) if is_lath else rng.uniform(0.07, 0.30)
    half = np.array([length / 2, width / 2, thick / 2])
    A, b = box_halfspaces(half)
    for sign in (1.0, -1.0):
        mode = rng.choice(["square", "miter", "snap"], p=[0.25, 0.30, 0.45] if is_lath else [0.45, 0.35, 0.20])
        axis = 1 if rng.random() < 0.7 else 2  # tilt in the width or thickness plane
        end = sign * half[0]
        if mode == "miter":
            ang = np.deg2rad(rng.uniform(10, 40)) * rng.choice([-1.0, 1.0])
            normal = np.zeros(3)
            normal[0], normal[axis] = sign * np.cos(ang), np.sin(ang)
            A = np.vstack([A, normal])
            b = np.append(b, normal[0] * end * rng.uniform(0.80, 0.95))
        elif mode == "snap":
            tip = end * rng.uniform(0.85, 1.0)
            for side in (1.0, -1.0):
                ang = np.deg2rad(rng.uniform(20, 55))
                normal = np.zeros(3)
                normal[0], normal[axis] = sign * np.cos(ang), side * np.sin(ang)
                offset_point = np.zeros(3)
                offset_point[0] = tip
                offset_point[axis] = rng.uniform(-0.3, 0.3) * half[axis]
                A = np.vstack([A, normal])
                b = np.append(b, normal @ offset_point)
    mesh = polytope_mesh(A, b)
    mesh.apply_scale(scale)
    return _from_mesh(rng, "wood", "lath" if is_lath else "offcut", mesh, section=section)


def rebar_offcut(rng: np.random.Generator, scale: float = 1.0) -> DebrisObject:
    """Straight steel reinforcement bar offcut."""
    radius = float(rng.choice(REBAR_RADII)) * scale
    length = rng.uniform(0.10, 0.34) * scale
    return _from_cylinder(rng, "metal", "rebar", radius, length)


def pipe_offcut(rng: np.random.Generator, scale: float = 1.0) -> DebrisObject:
    """PVC pipe offcut (collides as a solid cylinder)."""
    radius = float(rng.choice(PIPE_RADII)) * scale
    length = rng.uniform(0.08, 0.28) * scale
    return _from_cylinder(rng, "plastic", "pipe", radius, length)


def tile_shard(rng: np.random.Generator, scale: float = 1.0) -> DebrisObject:
    """Flat shard of ceramic tile: a convex polygon extruded to the tile thickness."""
    thick = rng.choice([0.008, 0.010])
    side = rng.uniform(0.05, 0.13)
    half = np.array([side / 2, side * rng.uniform(0.6, 1.0) / 2, thick / 2])
    A, b = box_halfspaces(half)
    n_cuts = int(rng.integers(2, 6))
    ang = rng.uniform(0, 2 * np.pi, size=n_cuts)
    normals = np.stack([np.cos(ang), np.sin(ang), np.zeros(n_cuts)], axis=1)
    support = (np.abs(normals) * half).sum(axis=1)
    offsets = rng.uniform(0.35, 0.85, size=n_cuts) * support
    mesh = polytope_mesh(np.vstack([A, normals]), np.concatenate([b, offsets]))
    mesh.apply_scale(scale)
    return _from_mesh(rng, "tile", "shard", mesh)


def control_block(rng: np.random.Generator, scale: float = 1.0) -> DebrisObject:
    """Regular cuboid of household-product size (control object, not debris)."""
    half = 0.5 * scale * np.array([rng.uniform(0.04, 0.07), rng.uniform(0.04, 0.07), rng.uniform(0.08, 0.16)])
    return _from_mesh(rng, "wood", "block", polytope_mesh(*box_halfspaces(half)), upright=True)


def control_can(rng: np.random.Generator, scale: float = 1.0) -> DebrisObject:
    """Regular can-sized cylinder (control object, not debris)."""
    return _from_cylinder(rng, "plastic", "can", rng.uniform(0.025, 0.035) * scale, rng.uniform(0.08, 0.14) * scale, upright=True)


# --------------------------------------------------------------------------------------
# Compounds: pieces that are not convex
# --------------------------------------------------------------------------------------


def _rod(cls: str, kind: str, radius: float, p0, p1) -> dict:
    """A cylinder or capsule from `p0` to `p1` (for a capsule these are the centers of its round ends)."""
    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    length = float(np.linalg.norm(p1 - p0))
    T = trimesh.geometry.align_vectors([0.0, 0.0, 1.0], (p1 - p0) / length)
    volume = np.pi * radius**2 * length + (4.0 / 3.0 * np.pi * radius**3 if kind == "capsule" else 0.0)
    return {"kind": kind, "cls": cls, "size": (float(radius), length / 2), "pos": 0.5 * (p0 + p1),
            "quat": np.asarray(trimesh.transformations.quaternion_from_matrix(T), dtype=float), "volume": float(volume)}


def _block(cls: str, mesh: trimesh.Trimesh) -> dict:
    return {"kind": "mesh", "cls": cls, "vertices": np.asarray(mesh.vertices, dtype=float), "faces": np.asarray(mesh.faces, dtype=int),
            "volume": float(mesh.volume)}


def _from_parts(rng, cls: str, subtype: str, parts: list[dict], **meta) -> DebrisObject:
    """A rigid body of several convex parts, expressed in a frame at its center of mass.

    Mass and center of mass add up over the parts, as the simulator does: where two parts overlap, the overlap counts twice.
    """
    masses = np.array([part["volume"] * MATERIALS[part["cls"]].density for part in parts])
    centers = np.array([part_mesh(part).center_mass if part["kind"] == "mesh" else part["pos"] for part in parts])
    com = (masses[:, None] * centers).sum(axis=0) / masses.sum()
    rgb = _jitter_rgb(rng, cls)
    for part in parts:
        if part["kind"] == "mesh":
            part["vertices"] = part["vertices"] - com
        else:
            part["pos"] = part["pos"] - com
        part["rgb"] = rgb if part["cls"] == cls else _jitter_rgb(rng, part["cls"])
    hull = trimesh.convex.convex_hull(np.vstack([part_mesh(part).vertices for part in parts]))
    return DebrisObject(
        cls=cls, subtype=subtype, kind="compound", volume=float(sum(part["volume"] for part in parts)), mass=float(masses.sum()),
        extents=oriented_extents(hull), min_width=min_caliper_width(np.asarray(hull.vertices), np.asarray(hull.face_normals)),
        rgb=rgb, meta=meta, parts=parts,
    )


def bent_rebar(rng: np.random.Generator, scale: float = 1.0) -> DebrisObject:
    """Reinforcement bar bent to an L, a U or a closed stirrup."""
    radius = float(rng.choice(REBAR_RADII)) * scale
    form = str(rng.choice(["L", "U", "stirrup"], p=[0.5, 0.3, 0.2]))
    if form == "L":
        a, b = rng.uniform(0.06, 0.20, size=2) * scale
        ang, lift = np.deg2rad(rng.uniform(60, 135)), np.deg2rad(rng.uniform(-20, 20))  # bend, and a twist out of the plane
        corners = [np.array([a, 0.0, 0.0]), np.zeros(3), b * np.array([np.cos(ang) * np.cos(lift), np.sin(ang) * np.cos(lift), np.sin(lift)])]
    else:
        w, h1, h2 = rng.uniform(0.06, 0.15) * scale, rng.uniform(0.05, 0.14) * scale, rng.uniform(0.05, 0.14) * scale
        if form == "stirrup":
            h2 = h1
        corners = [np.array([0.0, h1, 0.0]), np.zeros(3), np.array([w, 0.0, 0.0]), np.array([w, h2, 0.0])]
        if form == "stirrup":
            corners.append(corners[0])
    parts = [_rod("metal", "capsule", radius, p0, p1) for p0, p1 in zip(corners[:-1], corners[1:])]
    return _from_parts(rng, "metal", "bent", parts, form=form)


def pipe_fitting(rng: np.random.Generator, scale: float = 1.0) -> DebrisObject:
    """PVC pipe with an elbow or a tee (collides as solid cylinders)."""
    radius = float(rng.choice(PIPE_RADII)) * scale
    form = str(rng.choice(["elbow", "tee"], p=[0.7, 0.3]))
    x, y = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    if form == "elbow":
        a, b = rng.uniform(0.05, 0.14, size=2) * scale
        ang = np.deg2rad(90.0 if rng.random() < 0.7 else 135.0)
        d = np.cos(ang) * x + np.sin(ang) * y
        # Either leg starts a radius behind the corner, so that the two close it.
        parts = [_rod("plastic", "cylinder", radius, -radius * x, a * x), _rod("plastic", "cylinder", radius, -radius * d, b * d)]
    else:
        a, b = rng.uniform(0.10, 0.22) * scale, rng.uniform(0.04, 0.10) * scale
        parts = [_rod("plastic", "cylinder", radius, -a / 2 * x, a / 2 * x), _rod("plastic", "cylinder", radius, np.zeros(3), (radius + b) * y)]
    return _from_parts(rng, "plastic", "fitting", parts, form=form)


def nailed_timber(rng: np.random.Generator, scale: float = 1.0) -> DebrisObject:
    """Two sawn timber members nailed flat on each other at an angle: a cross, a T or an L."""
    members = []
    for _ in range(2):
        thick, width = WOOD_SECTIONS[int(rng.integers(len(WOOD_SECTIONS)))]
        members.append(np.array([rng.uniform(0.10, 0.28), width, thick]) * scale / 2)  # half extents
    (la, _, ta), (lb, _, tb) = members
    lower = polytope_mesh(*box_halfspaces(members[0]))
    upper = polytope_mesh(*box_halfspaces(members[1]))
    ang = np.deg2rad(rng.uniform(40, 90))
    T = trimesh.transformations.rotation_matrix(ang, [0.0, 0.0, 1.0])
    along = rng.uniform(-0.8, 0.8) * lb * np.array([np.cos(ang), np.sin(ang), 0.0])  # where along itself the upper member is nailed
    T[:3, 3] = np.array([rng.uniform(-0.8, 0.8) * la, 0.0, ta + tb - 0.0005]) + along
    upper.apply_transform(T)
    return _from_parts(rng, "wood", "nailed", [_block("wood", lower), _block("wood", upper)])


def reinforced_concrete(rng: np.random.Generator, scale: float = 1.0) -> DebrisObject:
    """Concrete chunk with a reinforcement bar that sticks out of it on one or both sides."""
    lump = concrete_rubble(rng, scale).as_trimesh()
    radius = float(rng.choice(REBAR_RADII[:2])) * scale
    d = random_unit_vectors(rng, 1)[0]
    through = rng.uniform(-0.2, 0.2, size=3) * np.ptp(lump.vertices, axis=0)  # a point of the lump that the bar passes
    reach = (lump.vertices - through) @ d
    out = rng.uniform(0.04, 0.12) * scale
    back = rng.uniform(0.02, 0.08) * scale if rng.random() < 0.4 else -0.3 * float(-reach.min())  # sticks out behind, or ends inside
    bar = _rod("metal", "capsule", radius, through + (float(reach.min()) - back) * d, through + (float(reach.max()) + out) * d)
    return _from_parts(rng, "concrete", "reinforced", [_block("concrete", lump), bar])


COMPOUNDS: dict[str, Callable[..., DebrisObject]] = {
    "concrete": reinforced_concrete,
    "wood": nailed_timber,
    "metal": bent_rebar,
    "plastic": pipe_fitting,
}
# Share of the pieces of a class that are compounds in the non-convex mix: bars and pipes all, concrete and timber half.
COMPOUND_SHARE: dict[str, float] = {"concrete": 0.5, "wood": 0.5, "metal": 1.0, "plastic": 1.0}

GENERATORS: dict[str, Callable[..., DebrisObject]] = {
    "concrete": concrete_rubble,
    "brick": brick_fragment,
    "wood": wood_offcut,
    "metal": rebar_offcut,
    "plastic": pipe_offcut,
    "tile": tile_shard,
}

# Share of each class in a pile, by object count.
MIXED: dict[str, float] = {"concrete": 0.25, "brick": 0.20, "wood": 0.25, "metal": 0.10, "plastic": 0.10, "tile": 0.10}


def sample_object(rng: np.random.Generator, cls: str, scale: float = 1.0) -> DebrisObject:
    return GENERATORS[cls](rng, scale=scale)


def sample_debris_set(
    rng: np.random.Generator, n: int, mix: str | dict[str, float] = "mixed", scale: float = 1.0
) -> list[DebrisObject]:
    """Draw `n` objects: "mixed" debris, "nonconvex" debris with compounds, or a dictionary with the share of each class.

    The mix "control" returns regular blocks and cans instead of debris. They resemble the
    objects that learned grasp planners are trained on.
    """
    if mix == "control":
        return [(control_block if rng.random() < 0.5 else control_can)(rng, scale=scale) for _ in range(n)]
    nonconvex = mix == "nonconvex"  # the classes of the mixed set, with the shares of `COMPOUND_SHARE` as compounds
    weights = MIXED if isinstance(mix, str) else mix
    probs = np.array([weights.get(c, 0.0) for c in CLASSES], dtype=float)
    probs /= probs.sum()
    classes = rng.choice(len(CLASSES), size=n, p=probs)
    if nonconvex:
        return [COMPOUNDS[c](rng, scale=scale) if rng.random() < COMPOUND_SHARE.get(c, 0.0) else sample_object(rng, c, scale=scale)
                for c in (CLASSES[k] for k in classes)]
    return [sample_object(rng, CLASSES[c], scale=scale) for c in classes]
