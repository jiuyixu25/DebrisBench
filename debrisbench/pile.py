"""Generation and storage of debris pile scenes.

A pile is built the way debris ends up on a site floor: objects are dumped in small
batches into a container, the container is taken away, and the pile relaxes under
gravity. The arrangements are

* ``pile``: a 30 cm square container. Objects overlap and rest on each other.
* ``heap``: a 22 cm square container. A taller, denser heap with long pieces leaning on it.
* ``scattered``: no container. Objects lie flat on the ground without overlap, which
  isolates grasping from clutter.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import mujoco
import numpy as np

from debrisbench.scene import Scene, SceneConfig, quat_from_matrix
from debrisbench.shapes import DebrisObject, sample_debris_set

CONTAINER_HALF = {"pile": 0.15, "heap": 0.11}


@dataclass
class PileConfig:
    n_objects: int = 20
    arrangement: str = "pile"
    mix: str = "mixed"
    scale: float = 1.0  # multiplies every object dimension
    batch: int = 4  # objects released together
    seed: int = 0
    rubble: int = 0  # fixed lumps scattered on the floor before the pile is built (0: a flat floor)


@dataclass
class SceneSpec:
    """A fully specified start state: the objects and their settled poses."""

    objects: list[DebrisObject]
    poses: np.ndarray  # (n, 7) position and wxyz quaternion
    pile: PileConfig
    meta: dict = field(default_factory=dict)
    floor: list | None = None  # fixed lumps on the ground (rubble_floor), None for a flat floor

    def save(self, path: str | Path) -> None:
        payload = {
            "pile": asdict(self.pile),
            "meta": self.meta,
            "poses": np.round(self.poses, 6).tolist(),
            "objects": [o.to_dict() for o in self.objects],
        }
        if self.floor:
            payload["floor"] = np.round(np.asarray(self.floor), 6).tolist()
        else:
            del payload["pile"]["rubble"]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload))

    @staticmethod
    def load(path: str | Path) -> "SceneSpec":
        payload = json.loads(Path(path).read_text())
        return SceneSpec(
            objects=[DebrisObject.from_dict(o) for o in payload["objects"]],
            poses=np.asarray(payload["poses"], dtype=float).reshape(-1, 7),
            pile=PileConfig(**payload["pile"]),
            meta=payload.get("meta", {}),
            floor=payload.get("floor"),
        )

    def instantiate(self, cfg: SceneConfig | None = None) -> Scene:
        """Compile the scene with every object at its stored pose and at rest.

        A scene can fix conditions of its own (`meta["conditions"]`, fields of SceneConfig), such as the factor by which
        its dust scales the pad friction. They belong to the scene and replace what the caller gives.
        """
        if self.meta.get("conditions"):
            cfg = replace(cfg or SceneConfig(), **self.meta["conditions"])
        scene = Scene(self.objects, cfg, floor=self.floor)
        scene.set_object_poses(self.poses)
        park_gripper(scene)
        mujoco.mj_forward(scene.model, scene.data)
        return scene


def park_gripper(scene: Scene) -> None:
    """Move the open gripper well above the workspace, pointing down."""
    R_down = np.diag([1.0, -1.0, -1.0])  # approach axis along world -z
    scene.teleport_gripper([0.0, -2.0, 0.5], R_down, opening=scene.cfg.gripper.stroke)


def rubble_floor(rng: np.random.Generator, n: int, half: float) -> list[tuple]:
    """An uneven floor: `n` fixed lumps scattered over the workspace, 2 to 5 cm across and 4 to 14 mm high.

    Each is the cap of an ellipsoid sunk into the ground: (x, y, yaw, the three radii, height of the center).
    They stand for the rubble that is trodden into a site floor. They do not move and are not to be cleared.
    """
    lumps = []
    for _ in range(n):
        x, y = rng.uniform(-half, half, size=2)
        rx, ry = rng.uniform(0.010, 0.025, size=2)
        height = rng.uniform(0.004, 0.014)
        rz = rng.uniform(1.0, 2.0) * height  # a full half ellipsoid, or a flatter cap of a larger one
        lumps.append((float(x), float(y), float(rng.uniform(0, np.pi)), float(rx), float(ry), float(rz), float(height - rz)))
    return lumps


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def _object_points(obj: DebrisObject) -> np.ndarray:
    return obj.vertices if obj.kind == "mesh" else np.asarray(obj.as_trimesh().vertices)


def _upright_rotation(rng: np.random.Generator, pts: np.ndarray) -> np.ndarray:
    """Rotation that sets the object's longest axis vertical, with random yaw."""
    _, _, vt = np.linalg.svd(pts - pts.mean(axis=0), full_matrices=False)
    axis = vt[0]
    helper = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(helper, axis)
    x /= np.linalg.norm(x)
    y = np.cross(axis, x)
    R_align = np.stack([x, y, axis])  # rows: maps the principal axis to z
    ang = rng.uniform(0, 2 * np.pi)
    Rz = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1.0]])
    return Rz @ R_align


def _fit_rotation(rng: np.random.Generator, pts: np.ndarray, half: float) -> np.ndarray:
    """Random rotation under which the object's footprint fits inside the container.

    Long pieces only fit a narrow container when they stand steeply, so rotations are
    rejection-sampled. If that fails, the longest axis is set upright.
    """
    for _ in range(300):
        R = _random_rotation(rng)
        ext = np.ptp(pts @ R.T, axis=0)
        if ext[0] < 2 * half - 0.02 and ext[1] < 2 * half - 0.02:
            return R
    return _upright_rotation(rng, pts)


def _lying_rotation(rng: np.random.Generator, pts: np.ndarray, upright: bool = False) -> np.ndarray:
    """Rotation that lays the object's longest axis flat, with random roll and yaw.

    With `upright`, the longest axis is set vertical instead (random yaw).
    """
    if upright:
        return _upright_rotation(rng, pts)
    _, _, vt = np.linalg.svd(pts - pts.mean(axis=0), full_matrices=False)
    axis = vt[0]
    helper = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 1.0, 0])
    y = np.cross(axis, helper)
    y /= np.linalg.norm(y)
    R_align = np.stack([axis, y, np.cross(axis, y)])  # rows: principal axis -> x
    roll, yaw = rng.uniform(0, 2 * np.pi, size=2)
    Rx = np.array([[1.0, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]])
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
    return Rz @ Rx @ R_align


def _scatter(scene: Scene, rng: np.random.Generator, objects: list[DebrisObject], area_half: float) -> None:
    """Lay objects flat at non-overlapping places and let them come to rest."""
    boxes: list[tuple[np.ndarray, np.ndarray]] = []  # footprint center and half size
    for i in rng.permutation(len(objects)):
        pts = _object_points(objects[i])
        stand = bool(objects[i].meta.get("upright")) and rng.random() < 0.7
        for attempt in range(400):
            R = _lying_rotation(rng, pts, upright=stand)
            rotated = pts @ R.T
            half_xy = np.ptp(rotated, axis=0)[:2] / 2 + 0.012
            lim = np.maximum(area_half - half_xy, 0.0)
            xy = rng.uniform(-lim, lim)
            if all(np.any(np.abs(xy - c) > half_xy + h) for c, h in boxes) or attempt == 399:
                break
        boxes.append((xy, half_xy))
        scene.set_object_pose(i, [xy[0], xy[1], (0.025 if scene.floor else 0.01) - rotated[:, 2].min()], quat_from_matrix(R))


def _dump(scene: Scene, rng: np.random.Generator, objects: list[DebrisObject], half: float, batch: int) -> None:
    """Release objects in batches into the container, then take the container away."""
    cfg = scene.cfg
    dt = scene.model.opt.timestep
    ceiling = cfg.wall_height - 0.15  # objects must be released below the container rim

    released: list[int] = []

    def release_height() -> float:
        mujoco.mj_forward(scene.model, scene.data)
        top = float(scene.data.xipos[scene.obj_body[released], 2].max()) + 0.06 if released else 0.0
        return top + 0.10

    z, in_batch = release_height(), 0
    for i in rng.permutation(len(objects)):
        pts = _object_points(objects[i])
        R = _fit_rotation(rng, pts, half)
        ext = np.ptp(pts @ R.T, axis=0)
        if in_batch >= batch or z + ext[2] > ceiling:
            scene.step(int(0.7 / dt))
            z, in_batch = release_height(), 0
        lim = np.maximum(half - 0.005 - ext[:2] / 2, 0.0)
        xy = rng.uniform(-lim, lim)
        scene.set_object_pose(i, [xy[0], xy[1], z + ext[2] / 2], quat_from_matrix(R))
        z += ext[2] + 0.02
        in_batch += 1
        released.append(int(i))
    scene.step(int(0.7 / dt))
    scene.settle(max_time=3.0)
    scene.remove_container()


def generate_pile(pile: PileConfig, cfg: SceneConfig | None = None, min_keep: float = 0.9, tries: int = 6) -> SceneSpec:
    """Sample objects, lay them out and return the settled scene.

    Objects that come to rest outside the workspace are left out of the scene. The
    layout is redrawn (same objects) until at least `min_keep` of them stay inside.
    After `tries` attempts the best layout is returned.
    """
    cfg = cfg or SceneConfig()
    rng = np.random.default_rng(pile.seed)
    objects = sample_debris_set(rng, pile.n_objects, pile.mix, pile.scale)
    floor = rubble_floor(np.random.default_rng([pile.seed, 7919]), pile.rubble, cfg.workspace_half) if pile.rubble else None
    best: SceneSpec | None = None
    for attempt in range(tries):
        spec = _layout(objects, pile, cfg, np.random.default_rng([pile.seed, attempt]), floor)
        spec.meta["attempt"] = attempt
        if best is None or len(spec.objects) > len(best.objects):
            best = spec
        if len(spec.objects) >= min_keep * len(objects) and spec.meta["at_rest"]:
            break
    return best


def _layout(objects: list[DebrisObject], pile: PileConfig, cfg: SceneConfig, rng: np.random.Generator, floor: list | None = None) -> SceneSpec:
    if pile.arrangement == "scattered":
        scene = Scene(objects, cfg, floor=floor)
        park_gripper(scene)
        _scatter(scene, rng, objects, cfg.workspace_half - 0.02)
    else:
        scene = Scene(objects, cfg, container_half=CONTAINER_HALF[pile.arrangement], floor=floor)
        park_gripper(scene)
        _dump(scene, rng, objects, CONTAINER_HALF[pile.arrangement], pile.batch)
    settle_time = scene.settle(max_time=6.0)

    poses = scene.object_poses()
    pos = poses[:, :3]
    w = cfg.workspace_half
    inside = (np.abs(pos[:, 0]) < w) & (np.abs(pos[:, 1]) < w) & (pos[:, 2] > -0.01) & (pos[:, 2] < 1.0)
    lin, ang = scene.object_speeds()
    meta = {
        "requested": pile.n_objects,
        "dropped_out_of_bounds": int((~inside).sum()),
        "settle_time": round(float(settle_time), 3),
        "at_rest": bool(lin[inside].max(initial=0.0) < 0.02 and ang[inside].max(initial=0.0) < 0.5),
        "height": round(float(_pile_height(scene, inside)), 4),
    }
    scene.close()
    keep = np.flatnonzero(inside)
    return SceneSpec([objects[i] for i in keep], poses[keep], pile, meta, floor)


def _pile_height(scene: Scene, mask: np.ndarray) -> float:
    """Highest point of the selected objects above the ground."""
    top = 0.0
    for i in np.flatnonzero(mask):
        pts = _object_points(scene.objects[i])
        R = scene.data.xmat[scene.obj_body[i]].reshape(3, 3)
        top = max(top, float((pts @ R.T)[:, 2].max() + scene.data.xpos[scene.obj_body[i], 2]))
    return top
