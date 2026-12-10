"""MuJoCo scene for debris clearing: ground, debris bodies, a floating parallel-jaw
gripper and RGB-D cameras.

Frames
------
World: z up, the workspace is the square |x|, |y| <= `workspace_half` on the ground
plane z = 0.

Gripper (body "hand"): the origin is the tool center point (TCP), midway between the
two fingertips. +z is the approach direction (palm to fingertips), +y is the closing
axis and +x is the finger-width axis. A grasp pose is the world pose of this frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from debrisbench.materials import MATERIALS
from debrisbench.shapes import DebrisObject
from debrisbench.textures import SURFACE, texture_assets

GRAVEYARD = np.array([50.0, 50.0, 1.0])  # removed objects are parked around here


@dataclass
class GripperConfig:
    """Parallel-jaw gripper. The defaults model the Franka Hand: 80 mm stroke, short
    rubber pads at the fingertips and a palm much wider than the stroke."""

    stroke: float = 0.080  # maximum opening between the pads
    finger_length: float = 0.0535  # palm face to fingertip
    finger_thickness: float = 0.012  # along the closing axis, pad included
    finger_width: float = 0.020  # along the finger-width axis
    pad_length: float = 0.018  # rubber pad length along the finger
    pad_tip_offset: float = 0.001  # bare fingertip below the pad
    pad_thickness: float = 0.002
    palm_depth: float = 0.066  # along the approach axis, behind the fingers
    palm_width: float = 0.063  # along the finger-width axis
    palm_length: float | None = 0.205  # along the closing axis (None fits it to the stroke)
    grip_force: float = 70.0  # maximum force per finger, N
    close_speed: float = 0.10  # free closing speed per finger, m/s
    mass: float = 0.73  # kg, palm and fingers

    @property
    def palm_half_length(self) -> float:
        if self.palm_length is not None:
            return self.palm_length / 2
        return self.stroke / 2 + self.finger_thickness + 0.004


@dataclass
class CameraConfig:
    name: str
    pos: tuple[float, float, float]
    lookat: tuple[float, float, float]
    fovy: float = 42.0  # vertical field of view, degrees (Intel RealSense D415 color)
    width: int = 640
    height: int = 480


def default_cameras() -> list[CameraConfig]:
    """An overhead camera, four oblique corner cameras and a six-view scanning ring."""
    cams = [CameraConfig("top", (0.0, 0.0, 0.95), (0.0, 0.0, 0.0))]
    radius, height = 0.62, 0.62
    for k, az in enumerate(np.deg2rad([45, 135, 225, 315])):
        cams.append(
            CameraConfig(f"side{k}", (radius * np.cos(az), radius * np.sin(az), height), (0.0, 0.0, 0.03), fovy=48.0)
        )
    # Six views on a circle, 30 degrees off vertical, for planners that fuse a scan.
    for k in range(6):
        az = 2 * np.pi * k / 6
        cams.append(CameraConfig(f"scan{k}", (0.475 * np.cos(az), 0.475 * np.sin(az), 0.82), (0.0, 0.0, 0.0), fovy=50.0))
    return cams


@dataclass
class SceneConfig:
    workspace_half: float = 0.30
    timestep: float = 0.002
    impratio: float = 10.0
    noslip_iterations: int = 0
    ground_friction: float = 0.8
    dust: float = 0.0  # 0 clean, 1 fully dust-covered: blends colors toward dust gray
    dust_friction_scale: float = 1.0  # multiplies pad friction (dusty debris is slippery)
    pad_torsion: float = 0.008  # torsional friction of a pad contact (m): resistance to pivoting in the grasp
    density_scale: float = 1.0  # multiplies the density of every object
    gripper: GripperConfig = field(default_factory=GripperConfig)
    cameras: list[CameraConfig] = field(default_factory=default_cameras)
    wall_height: float = 1.5  # removable container used while a pile is being built
    offscreen: tuple[int, int] = (1280, 960)

    def __post_init__(self):
        if isinstance(self.gripper, dict):  # e.g. from a command line
            self.gripper = GripperConfig(**self.gripper)


DUST_RGB = np.array([0.62, 0.60, 0.56])


def _fmt(values) -> str:
    return " ".join(f"{float(v):.6g}" for v in np.ravel(values))


def _look_at_xyaxes(pos, lookat) -> str:
    """MJCF `xyaxes` for a camera at `pos` looking at `lookat` (camera looks along -z)."""
    forward = np.asarray(lookat, dtype=float) - np.asarray(pos, dtype=float)
    forward /= np.linalg.norm(forward)
    up_hint = np.array([0.0, 0.0, 1.0]) if abs(forward[2]) < 0.999 else np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up_hint)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return _fmt(np.concatenate([right, up]))


def _gripper_xml(g: GripperConfig) -> tuple[str, str, str, str]:
    """Bodies, equality, tendon and actuator XML for the floating gripper."""
    back = g.finger_thickness - g.pad_thickness  # finger body behind the pad
    half_palm_y = g.palm_half_length
    finger_mass = 0.08
    palm_mass = g.mass - 2 * finger_mass
    kp = 30000.0
    damping = g.grip_force / g.close_speed  # saturated finger force against damping -> close_speed
    fingers = []
    for name, sign in (("left", 1.0), ("right", -1.0)):
        fingers.append(f"""
      <body name="finger_{name}" pos="0 0 0" gravcomp="1">
        <joint name="finger_{name}" type="slide" axis="0 {sign:g} 0" range="0 {g.stroke / 2:.5f}"
               armature="0.5" damping="{damping:g}"/>
        <geom name="pad_{name}" class="gripper" type="box"
              pos="0 {sign * g.pad_thickness / 2:.5f} {-(g.pad_tip_offset + g.pad_length / 2):.5f}"
              size="{g.finger_width / 2:.5f} {g.pad_thickness / 2:.5f} {g.pad_length / 2:.5f}"
              rgba="0.08 0.08 0.08 1" mass="0.01" friction="1.0 0.005 0.0001"/>
        <geom name="fingerback_{name}" class="gripper" type="box"
              pos="0 {sign * (g.pad_thickness + back / 2):.5f} {-g.finger_length / 2:.5f}"
              size="{g.finger_width / 2:.5f} {back / 2:.5f} {g.finger_length / 2:.5f}"
              rgba="0.55 0.57 0.60 1" mass="{finger_mass - 0.01:.4f}"/>
      </body>""")
    bodies = f"""
    <body name="hand_target" mocap="true" pos="0 0 0.5" quat="0 1 0 0"/>
    <body name="hand" pos="0 0 0.5" quat="0 1 0 0" gravcomp="1">
      <freejoint name="hand"/>
      <site name="tcp" pos="0 0 0" size="0.003" rgba="1 0 0 0"/>
      <geom name="palm" class="gripper" type="box"
            pos="0 0 {-(g.finger_length + g.palm_depth / 2):.5f}"
            size="{g.palm_width / 2:.5f} {half_palm_y:.5f} {g.palm_depth / 2:.5f}"
            rgba="0.25 0.27 0.30 1" mass="{palm_mass:.4f}"/>
      <!-- One invisible gram that touches nothing. The reported episodes were run with it. -->
      <geom name="tag" class="gripper" type="box" pos="0.0140 0 -0.0400" size="0.0030 0.1000 0.0400"
            rgba="0 0 0 0" mass="0.001" contype="0" conaffinity="0"/>
      <geom name="wrist" class="gripper" type="cylinder"
            pos="0 0 {-(g.finger_length + g.palm_depth + 0.04):.5f}" size="0.03 0.04"
            rgba="0.75 0.76 0.78 1" mass="0.001"/>{''.join(fingers)}
    </body>"""
    equality = """
    <weld name="hand_weld" body1="hand_target" body2="hand" solref="0.01 1" solimp="0.95 0.99 0.001"/>
    <joint name="finger_couple" joint1="finger_left" joint2="finger_right" polycoef="0 1 0 0 0"
           solref="0.005 1" solimp="0.95 0.99 0.001"/>"""
    tendon = """
    <fixed name="opening"><joint joint="finger_left" coef="0.5"/><joint joint="finger_right" coef="0.5"/></fixed>"""
    actuator = f"""
    <position name="gripper" tendon="opening" kp="{kp:g}"
              ctrlrange="-0.01 {g.stroke / 2:.5f}" forcerange="{-2 * g.grip_force:g} {2 * g.grip_force:g}"/>"""
    return bodies, equality, tendon, actuator


def build_mjcf(objects: list[DebrisObject], cfg: SceneConfig, container_half: float | None = None, floor: list | None = None) -> str:
    """MJCF for a scene containing `objects` (all parked high above the workspace).

    If `container_half` is given, a removable open-top container with that half width
    is added around the origin. It is only used while a pile is being generated.
    `floor` lists fixed lumps on the ground (pile.rubble_floor): an uneven floor.
    """
    assets, bodies, pairs = [], [], []
    for i, obj in enumerate(objects):
        # A single convex body is one geom named after the object, a compound has one geom per part ("obj3", "obj3_1", ...).
        parts = obj.parts if obj.kind == "compound" else [{"kind": obj.kind, "cls": obj.cls, "rgb": obj.rgb, "vertices": obj.vertices, "size": obj.size}]
        geoms = []
        for k, part in enumerate(parts):
            name = f"obj{i}" if k == 0 else f"obj{i}_{k}"
            mat = MATERIALS[part["cls"]]
            rgb = (1.0 - cfg.dust) * np.array(part["rgb"]) + cfg.dust * DUST_RGB
            common = (
                f'name="{name}" class="debris" material="surf_{SURFACE[part["cls"]]}" rgba="{_fmt(rgb)} 1" '
                f'density="{mat.density * cfg.density_scale:g}" '
                f'friction="{mat.friction:g} 0.005 0.0008"'
            )
            if part["kind"] == "mesh":
                mesh = f"mesh{i}" if k == 0 else f"mesh{i}_{k}"
                assets.append(f'<mesh name="{mesh}" vertex="{_fmt(part["vertices"])}"/>')
                geoms.append(f'<geom {common} type="mesh" mesh="{mesh}"/>')
            elif obj.kind == "compound":
                geoms.append(f'<geom {common} type="{part["kind"]}" size="{_fmt(part["size"])}" pos="{_fmt(part["pos"])}" quat="{_fmt(part["quat"])}"/>')
            else:
                # Rolling friction lets bars and pipes come to rest on the flat ground.
                geoms.append(f'<geom {common} type="cylinder" size="{_fmt(part["size"])}" condim="6"/>')
            mu = mat.pad_friction * cfg.dust_friction_scale
            for pad in ("pad_left", "pad_right"):
                pairs.append(
                    f'<pair geom1="{pad}" geom2="{name}" condim="4" friction="{mu:g} {mu:g} {cfg.pad_torsion:g} 0.0001 0.0001" '
                    f'solref="0.006 1" solimp="0.95 0.99 0.001"/>'
                )
        bodies.append(
            f'<body name="obj{i}" pos="{0.3 * (i % 10)} 5 {1.0 + 0.3 * (i // 10)}">'
            f'<freejoint name="obj{i}"/>{"".join(geoms)}</body>'
        )

    cams = "\n    ".join(
        f'<camera name="{c.name}" pos="{_fmt(c.pos)}" xyaxes="{_look_at_xyaxes(c.pos, c.lookat)}" fovy="{c.fovy:g}"/>'
        for c in cfg.cameras
    )
    container = ""
    if container_half is not None:
        h, wh, t = container_half, cfg.wall_height / 2, 0.02
        layout = [
            ((h + t, 0, wh), (t, h + 2 * t, wh)),
            ((-h - t, 0, wh), (t, h + 2 * t, wh)),
            ((0, h + t, wh), (h + 2 * t, t, wh)),
            ((0, -h - t, wh), (h + 2 * t, t, wh)),
        ]
        walls = "".join(
            f'<geom name="wall{k}" type="box" pos="{_fmt(p)}" size="{_fmt(s)}" rgba="0.3 0.5 0.8 0.12" '
            f'contype="1" conaffinity="1" friction="0.3 0.005 0.0001"/>'
            for k, (p, s) in enumerate(layout)
        )
        container = f'<body name="container" mocap="true" pos="0 0 0">{walls}</body>'
    lumps = "".join(
        f'<geom name="lump{k}" type="ellipsoid" size="{_fmt((rx, ry, rz))}" pos="{_fmt((x, y, z))}" euler="0 0 {yaw:.6g}" '
        f'rgba="0.47 0.45 0.42 1" contype="1" conaffinity="1" friction="{cfg.ground_friction:g} 0.005 0.0008" solref="0.01 1"/>'
        for k, (x, y, yaw, rx, ry, rz, z) in enumerate(floor or [])
    )
    g_bodies, g_equality, g_tendon, g_actuator = _gripper_xml(cfg.gripper)
    newline = "\n    "
    return f"""<mujoco model="debris_scene">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{cfg.timestep:g}" integrator="implicitfast" cone="elliptic" impratio="{cfg.impratio:g}"
          noslip_iterations="{cfg.noslip_iterations}"/>
  <size memory="200M"/>
  <visual>
    <global offwidth="{cfg.offscreen[0]}" offheight="{cfg.offscreen[1]}"/>
    <!-- No multisampling: with it, some graphics drivers blend object ids and depth at object
         edges, and observations then differ from one machine to the next. -->
    <quality shadowsize="4096" offsamples="0"/>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.35 0.35 0.35" specular="0 0 0"/>
    <map znear="0.02" zfar="20"/>
  </visual>
  <default>
    <default class="debris"><geom contype="1" conaffinity="1" condim="3" solref="0.01 1"/></default>
    <default class="gripper"><geom contype="1" conaffinity="0" condim="3" friction="0.6 0.005 0.0001"/></default>
  </default>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.86 0.87 0.88" rgb2="0.70 0.71 0.72" width="128" height="768"/>
    <texture name="ground" type="2d" file="tex_floor.png"/>
    <material name="ground" texture="ground" texrepeat="5 5" rgba="0.50 0.48 0.45 1" reflectance="0"/>
    <texture name="rough" type="cube" file="tex_rough.png"/>
    <texture name="grain" type="cube" file="tex_grain.png"/>
    <texture name="smooth" type="cube" file="tex_smooth.png"/>
    <material name="surf_rough" texture="rough" specular="0.02" shininess="0.02"/>
    <material name="surf_grain" texture="grain" specular="0.05" shininess="0.05"/>
    <material name="surf_smooth" texture="smooth" specular="0.35" shininess="0.4"/>
    {newline.join(assets)}
  </asset>
  <worldbody>
    <light name="sun" directional="true" pos="0.5 -0.4 2" dir="-0.35 0.25 -1" diffuse="0.75 0.74 0.70" castshadow="true"/>
    <light name="fill" directional="true" pos="-0.5 0.6 2" dir="0.4 -0.5 -1" diffuse="0.18 0.19 0.22" castshadow="false"/>
    <geom name="ground" type="plane" size="3 3 0.1" material="ground" contype="1" conaffinity="1"
          friction="{cfg.ground_friction:g} 0.005 0.0008" solref="0.01 1"/>{lumps}
    {container}
    {cams}
    {newline.join(bodies)}
    {g_bodies}
  </worldbody>
  <contact>
    {newline.join(pairs)}
  </contact>
  <equality>{g_equality}
  </equality>
  <tendon>{g_tendon}
  </tendon>
  <actuator>{g_actuator}
  </actuator>
</mujoco>
"""


def quat_from_matrix(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=float).reshape(9))
    return q


class Scene:
    """Compiled MuJoCo model of a debris scene, with id lookups and low-level helpers."""

    def __init__(self, objects: list[DebrisObject], cfg: SceneConfig | None = None, container_half: float | None = None,
                 floor: list | None = None):
        self.cfg = cfg or SceneConfig()
        self.objects = objects
        self.n = len(objects)
        self.floor = floor
        self.xml = build_mjcf(objects, self.cfg, container_half, floor)
        self.model = mujoco.MjModel.from_xml_string(self.xml, texture_assets())
        self.data = mujoco.MjData(self.model)
        m = self.model
        name2id = lambda kind, name: mujoco.mj_name2id(m, kind, name)  # noqa: E731
        self.obj_body = np.array([name2id(mujoco.mjtObj.mjOBJ_BODY, f"obj{i}") for i in range(self.n)], dtype=int)
        self.obj_qadr = np.array([m.jnt_qposadr[m.body_jntadr[b]] for b in self.obj_body], dtype=int)
        self.obj_vadr = np.array([m.jnt_dofadr[m.body_jntadr[b]] for b in self.obj_body], dtype=int)
        self.geom_to_obj = -np.ones(m.ngeom, dtype=int)
        # Every geom of every object (a compound has several).
        self.obj_geoms = [np.flatnonzero(m.geom_bodyid == b) for b in self.obj_body]
        for i, geoms in enumerate(self.obj_geoms):
            self.geom_to_obj[geoms] = i
        self.all_obj_geoms = np.concatenate(self.obj_geoms) if self.n else np.zeros(0, dtype=int)
        self.present = np.ones(self.n, dtype=bool)  # False once an object is removed

        self.hand_body = name2id(mujoco.mjtObj.mjOBJ_BODY, "hand")
        self.hand_qadr = int(m.jnt_qposadr[m.body_jntadr[self.hand_body]])
        self.hand_vadr = int(m.jnt_dofadr[m.body_jntadr[self.hand_body]])
        self.mocap_id = int(m.body_mocapid[name2id(mujoco.mjtObj.mjOBJ_BODY, "hand_target")])
        self.finger_qadr = [
            int(m.jnt_qposadr[name2id(mujoco.mjtObj.mjOBJ_JOINT, f"finger_{s}")]) for s in ("left", "right")
        ]
        self.finger_vadr = [
            int(m.jnt_dofadr[name2id(mujoco.mjtObj.mjOBJ_JOINT, f"finger_{s}")]) for s in ("left", "right")
        ]
        self.pad_geoms = [name2id(mujoco.mjtObj.mjOBJ_GEOM, f"pad_{s}") for s in ("left", "right")]
        self.gripper_geoms = np.array(
            [g for g in range(m.ngeom) if m.geom_bodyid[g] in self._gripper_bodies()], dtype=int
        )
        self.is_gripper_geom = np.zeros(m.ngeom, dtype=bool)
        self.is_gripper_geom[self.gripper_geoms] = True
        cid = name2id(mujoco.mjtObj.mjOBJ_BODY, "container")
        self.container_mocap = int(m.body_mocapid[cid]) if cid >= 0 else -1
        self.camera_ids = {c.name: name2id(mujoco.mjtObj.mjOBJ_CAMERA, c.name) for c in self.cfg.cameras}
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        mujoco.mj_forward(m, self.data)
        # The force guard (ClearingEnv._move) reads the first three constraint rows as the force on the gripper.
        assert name2id(mujoco.mjtObj.mjOBJ_EQUALITY, "hand_weld") == 0 and self.data.efc_id[0] == 0

    def _gripper_bodies(self) -> set[int]:
        m = self.model
        ids = {self.hand_body}
        for s in ("left", "right"):
            ids.add(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"finger_{s}"))
        return ids

    # ---------------------------------------------------------------- object state

    def object_poses(self) -> np.ndarray:
        """(n, 7) array of position and wxyz quaternion for every object."""
        return np.stack([self.data.qpos[a : a + 7] for a in self.obj_qadr]) if self.n else np.zeros((0, 7))

    def set_object_pose(self, i: int, pos, quat) -> None:
        a, v = self.obj_qadr[i], self.obj_vadr[i]
        self.data.qpos[a : a + 3] = pos
        self.data.qpos[a + 3 : a + 7] = quat
        self.data.qvel[v : v + 6] = 0.0

    def set_object_poses(self, poses: np.ndarray) -> None:
        for i, p in enumerate(poses):
            self.set_object_pose(i, p[:3], p[3:7])

    def object_positions(self) -> np.ndarray:
        return self.data.xipos[self.obj_body].copy()

    def object_speeds(self) -> tuple[np.ndarray, np.ndarray]:
        """Linear and angular speed of every object."""
        v = np.stack([self.data.qvel[a : a + 6] for a in self.obj_vadr]) if self.n else np.zeros((0, 6))
        return np.linalg.norm(v[:, :3], axis=1), np.linalg.norm(v[:, 3:], axis=1)

    def remove_object(self, i: int) -> None:
        """Take an object out of the scene: no collisions, no gravity, parked far away."""
        m = self.model
        g, b = self.obj_geoms[i], self.obj_body[i]
        m.geom_contype[g] = 0
        m.geom_conaffinity[g] = 0
        m.body_gravcomp[b] = 1.0
        self.set_object_pose(i, GRAVEYARD + np.array([0.4 * (i % 10), 0.4 * (i // 10), 0.0]), [1, 0, 0, 0])
        self.present[i] = False

    def remove_container(self) -> None:
        """Lift the pile-building container out of the scene."""
        if self.container_mocap >= 0:
            self.data.mocap_pos[self.container_mocap] = [0.0, 0.0, 100.0]
            mujoco.mj_forward(self.model, self.data)

    # ---------------------------------------------------------------- stepping

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)

    def settle(self, max_time: float = 3.0, lin_tol: float = 0.01, ang_tol: float = 0.25, hold: float = 0.1) -> float:
        """Step until all present objects are at rest for `hold` seconds. Returns the time used."""
        dt = self.model.opt.timestep
        need, calm, steps = int(hold / dt), 0, 0
        for steps in range(1, int(max_time / dt) + 1):
            mujoco.mj_step(self.model, self.data)
            if steps % 5:
                continue
            lin, ang = self.object_speeds()
            if not self.present.any() or (lin[self.present].max() < lin_tol and ang[self.present].max() < ang_tol):
                calm += 5
                if calm >= need:
                    break
            else:
                calm = 0
        return steps * dt

    # ---------------------------------------------------------------- gripper

    def teleport_gripper(self, pos, R, opening: float | None = None) -> None:
        """Place the gripper (and its target) at a pose with zero velocity."""
        quat = quat_from_matrix(R)
        d = self.data
        d.qpos[self.hand_qadr : self.hand_qadr + 3] = pos
        d.qpos[self.hand_qadr + 3 : self.hand_qadr + 7] = quat
        d.qvel[self.hand_vadr : self.hand_vadr + 6] = 0.0
        d.mocap_pos[self.mocap_id] = pos
        d.mocap_quat[self.mocap_id] = quat
        if opening is not None:
            half = float(np.clip(opening, 0.0, self.cfg.gripper.stroke)) / 2
            for a, v in zip(self.finger_qadr, self.finger_vadr):
                d.qpos[a] = half
                d.qvel[v] = 0.0
            d.ctrl[0] = half
        mujoco.mj_forward(self.model, d)

    def command_opening(self, opening: float) -> None:
        """Command the distance between the pads. A negative value closes with full force."""
        self.data.ctrl[0] = opening / 2

    def gripper_contacts(self) -> list[tuple[int, int, float]]:
        """Contacts between gripper geoms and anything else: (gripper geom, other geom, distance)."""
        out = []
        d = self.data
        for k in range(d.ncon):
            c = d.contact[k]
            g1, g2 = int(c.geom1), int(c.geom2)
            a, b = self.is_gripper_geom[g1], self.is_gripper_geom[g2]
            if a and not b:
                out.append((g1, g2, float(c.dist)))
            elif b and not a:
                out.append((g2, g1, float(c.dist)))
        return out

    def held_objects(self) -> list[int]:
        """Objects touching both finger pads."""
        touching = {p: set() for p in self.pad_geoms}
        for g, other, dist in self.gripper_contacts():
            if g in touching and dist < 1e-3 and self.geom_to_obj[other] >= 0:
                touching[g].add(int(self.geom_to_obj[other]))
        return sorted(touching[self.pad_geoms[0]] & touching[self.pad_geoms[1]])

    # ---------------------------------------------------------------- rendering

    def renderer(self, width: int, height: int) -> mujoco.Renderer:
        key = (width, height)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, height, width)
        return self._renderers[key]

    def camera_config(self, name: str) -> CameraConfig:
        return next(c for c in self.cfg.cameras if c.name == name)

    def render(self, camera: str = "top", width: int | None = None, height: int | None = None) -> dict:
        """RGB, metric depth and instance segmentation from one camera.

        Returns a dict with `rgb` (H, W, 3 uint8), `depth` (H, W float32, meters along
        the optical axis), `seg` (H, W int, object index or -1), the intrinsic matrix
        `K` and the camera-to-world transform `T_wc` (OpenCV convention: x right,
        y down, z forward).
        """
        cam = self.camera_config(camera)
        width, height = width or cam.width, height or cam.height
        r = self.renderer(width, height)
        cid = self.camera_ids[camera]
        r.update_scene(self.data, camera=cid)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(self.data, camera=cid)
        depth = r.render().copy()
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        r.update_scene(self.data, camera=cid)
        seg_raw = r.render()
        r.disable_segmentation_rendering()
        geom_ids, types = seg_raw[..., 0], seg_raw[..., 1]
        seg = np.where((types == int(mujoco.mjtObj.mjOBJ_GEOM)) & (geom_ids >= 0), self.geom_to_obj[np.clip(geom_ids, 0, None)], -1)

        f = 0.5 * height / np.tan(0.5 * np.deg2rad(self.model.cam_fovy[cid]))
        K = np.array([[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1.0]])
        R_gl = self.data.cam_xmat[cid].reshape(3, 3)  # OpenGL camera axes: x right, y up, -z forward
        T = np.eye(4)
        T[:3, :3] = R_gl @ np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = self.data.cam_xpos[cid]
        return {"rgb": rgb, "depth": depth.astype(np.float32), "seg": seg.astype(np.int32), "K": K, "T_wc": T}

    def close(self) -> None:
        for r in self._renderers.values():
            r.close()
        self._renderers.clear()


def backproject(depth: np.ndarray, K: np.ndarray, T_wc: np.ndarray, max_depth: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """World-frame point for every pixel. Returns (H, W, 3) points and an (H, W) validity mask."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    x = (u - K[0, 2]) / K[0, 0] * depth
    y = (v - K[1, 2]) / K[1, 1] * depth
    pc = np.stack([x, y, depth], axis=-1)
    pw = pc @ T_wc[:3, :3].T + T_wc[:3, 3]
    return pw, (depth > 0) & (depth < max_depth)
