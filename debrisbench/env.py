"""Clearing episodes: observations, grasp execution and the episode loop.

One attempt is: place the open gripper at a pre-grasp pose, approach along the grasp
axis in a guarded move, close, lift, move sideways, and check what is still held.
Everything that was lifted is taken out of the scene, as if dropped into a bin, and the
pile settles before the next observation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import mujoco
import numpy as np

from debrisbench.pile import SceneSpec, park_gripper
from debrisbench.scene import SceneConfig


@dataclass
class Grasp:
    """A parallel-jaw grasp: world pose of the gripper TCP frame and the opening before closing."""

    pos: np.ndarray  # TCP position
    R: np.ndarray  # columns: finger-width axis, closing axis, approach axis
    width: float  # opening between the pads before closing
    score: float = 0.0
    target: int = -1  # object the planner is aiming at, -1 if it does not say
    info: dict = field(default_factory=dict)
    correction: np.ndarray | None = None  # calibration error (x, y, z, yaw) that the robot takes out of the pose (calibration.py)

    @staticmethod
    def top_down(xy, z: float, yaw: float, width: float, **kw) -> "Grasp":
        """Vertical grasp whose closing axis makes the angle `yaw` with world x."""
        closing = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        approach = np.array([0.0, 0.0, -1.0])
        R = np.stack([np.cross(closing, approach), closing, approach], axis=1)
        return Grasp(np.array([xy[0], xy[1], z], dtype=float), R, float(width), **kw)


@dataclass
class ExecConfig:
    pregrasp_dist: float = 0.10  # stand-off along the approach axis
    approach_time: float = 1.2
    guard_force: float = 25.0  # resistance (N) that stops the approach
    close_time: float = 1.0
    lift_height: float = 0.25
    lift_time: float = 1.5
    shake_dist: float = 0.12  # sideways motion after the lift
    shake_time: float = 0.5
    hold_time: float = 0.2
    settle_time: float = 2.5  # maximum time for the pile to come to rest afterwards
    depth_noise: bool = True  # stereo-like depth noise on observations
    depth_noise_scale: float = 1.0  # multiplies the standard deviation of that noise
    displaced_tol: float = 0.02  # an object counts as displaced beyond this distance


@dataclass
class AttemptResult:
    outcome: str  # "success", "collision", "empty" or "slip"
    lifted: list[int]  # objects carried away by this attempt
    target: int
    guard: bool  # approach stopped early by the force guard
    touched: list[int]  # objects in contact with a pad after closing
    blocked_by: list[int]  # what the gripper was touching when the guard stopped the approach (-1: the ground)
    n_displaced: int  # remaining objects moved by more than `displaced_tol`
    mean_disp: float  # mean displacement of the remaining objects (m)
    lost: list[int]  # objects pushed out of the workspace by this attempt
    sim_time: float
    touch: dict | None = None  # what the robot measures of its approach: did the guard stop it, and how far short of the target (m)

    @property
    def success(self) -> bool:
        return self.outcome == "success"


def add_depth_noise(depth: np.ndarray, rng: np.random.Generator, scale: float = 1.0) -> np.ndarray:
    """Active-stereo style noise: range-squared Gaussian error and dropout at depth edges.

    The standard deviation follows the error model of the Intel RealSense D400 series,
    sigma = z^2 * subpixel / (focal * baseline). For the D415 (65 degree horizontal
    field of view at 1280 px, 55 mm baseline) and a sub-pixel error of 0.08 this is
    0.00145 z^2 with z in meters, 1.3 mm at 0.95 m.
    """
    sigma = 0.00145 * scale * depth * depth
    noisy = depth + rng.normal(size=depth.shape).astype(np.float32) * sigma
    gy, gx = np.gradient(depth)
    edge = np.hypot(gx, gy) > 0.015
    noisy[edge & (rng.random(depth.shape) < 0.5)] = 0.0
    return noisy.astype(np.float32)


def yaw_matrix(angle: float) -> np.ndarray:
    """Rotation in the plane by `angle` (rad), about the center of the workspace."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


class ClearingEnv:
    """A debris pile and a gripper.

    A scene file can carry hidden parameters, which the environment applies and no planner is told:

    * `meta["conditions"]`: the factor by which dust scales the pad friction (D20, X20),
    * `meta["piece_dust"]`: one such factor per piece (V20),
    * `meta["execution"]`: a hand-eye calibration error, a translation and a yaw (E20, X20). Sent to a pose, the gripper
      ends at that pose turned about the center of the workspace and shifted.

    `calibration_error=False` leaves the last one out.
    """

    def __init__(self, spec: SceneSpec, scene_cfg: SceneConfig | None = None, exec_cfg: ExecConfig | None = None, seed: int = 0,
                 calibration_error: bool = True):
        self.spec = spec
        self.scene = spec.instantiate(scene_cfg)
        self.cfg = exec_cfg or ExecConfig()
        self.rng = np.random.default_rng(seed)
        self.dt = float(self.scene.model.opt.timestep)
        self.attempts: list[AttemptResult] = []
        self.cleared: list[int] = []  # objects picked up, in order
        self.lost: set[int] = set()
        self.sim_time = 0.0
        self.on_step = None  # optional callable, called after every simulation step (used to record videos)
        error = spec.meta.get("execution", {}) if calibration_error else {}
        self.offset = np.asarray(error.get("offset", (0.0, 0.0, 0.0)), dtype=float)
        self.yaw = float(np.deg2rad(error.get("turn_deg", 0.0)))
        if spec.meta.get("piece_dust"):
            self._dust_pieces(spec.meta["piece_dust"])

    def _dust_pieces(self, factors: list[float]) -> None:
        """Scale the pad friction of every piece by a factor of its own."""
        scene, model = self.scene, self.scene.model
        pads = set(int(g) for g in scene.pad_geoms)
        for k in range(model.npair):
            g1, g2 = int(model.pair_geom1[k]), int(model.pair_geom2[k])
            other = g2 if g1 in pads else g1 if g2 in pads else -1
            if other >= 0 and scene.geom_to_obj[other] >= 0:
                # Six digits, as in the scene description: the same factor on every piece gives exactly the dust of a scene.
                model.pair_friction[k, :2] = float(f"{model.pair_friction[k, 0] * factors[int(scene.geom_to_obj[other])]:g}")

    # ------------------------------------------------------------------ helpers

    def _step(self) -> None:
        mujoco.mj_step(self.scene.model, self.scene.data)
        if self.on_step is not None:
            self.on_step()

    def _step_for(self, seconds: float) -> None:
        for _ in range(max(int(seconds / self.dt), 1)):
            self._step()
        self.sim_time += seconds

    def _settle(self, max_time: float) -> float:
        """Let the pile come to rest. With a step hook installed the steps are visible to it."""
        if self.on_step is None:
            return self.scene.settle(max_time=max_time)
        s, need, calm = self.scene, int(0.1 / self.dt), 0
        for k in range(1, int(max_time / self.dt) + 1):
            self._step()
            lin, ang = s.object_speeds()
            still = not s.present.any() or (lin[s.present].max() < 0.01 and ang[s.present].max() < 0.25)
            calm = calm + 1 if still else 0
            if calm >= need:
                break
        return k * self.dt

    def _move(self, start: np.ndarray, goal: np.ndarray, duration: float, guard_axis: np.ndarray | None = None) -> bool:
        """Drive the gripper target from `start` to `goal` on a smooth profile.

        With `guard_axis`, the motion stops as soon as the resistance against moving
        along that axis exceeds the guard force. Returns True in that case. The force is read
        from the constraint that holds the gripper to its target, like a wrist force sensor.
        """
        s = self.scene
        steps = max(int(duration / self.dt), 1)
        for k in range(1, steps + 1):
            target = start + 0.5 * (1.0 - np.cos(np.pi * k / steps)) * (goal - start)
            s.data.mocap_pos[s.mocap_id] = target
            self._step()
            if guard_axis is not None and -(s.data.efc_force[:3] @ guard_axis) > self.cfg.guard_force:
                s.data.mocap_pos[s.mocap_id] = s.data.qpos[s.hand_qadr : s.hand_qadr + 3]
                self.sim_time += k * self.dt
                return True
        self.sim_time += duration
        return False

    def remaining(self) -> np.ndarray:
        """Indices of objects still in the scene (including any pushed out of the workspace)."""
        return np.flatnonzero(self.scene.present)

    def reachable(self) -> np.ndarray:
        """Objects still in the scene and inside the workspace."""
        return np.array([i for i in self.remaining() if i not in self.lost], dtype=int)

    # ------------------------------------------------------------------ observation

    def observe(self, cameras: tuple[str, ...] = ("top",)) -> dict:
        """Depth images (with noise), ground-truth instance masks and color from the named cameras."""
        views = []
        for cam in cameras:
            view = self.scene.render(cam)
            view["name"] = cam
            if self.cfg.depth_noise:
                view["depth"] = add_depth_noise(view["depth"], self.rng, self.cfg.depth_noise_scale)
            views.append(view)
        return {"views": views, "workspace_half": self.scene.cfg.workspace_half, "gripper": self.scene.cfg.gripper}

    # ------------------------------------------------------------------ execution

    def _landing(self, grasp: Grasp) -> tuple[np.ndarray, np.ndarray]:
        """Where the gripper ends when the robot is given `grasp`: the pose that it commands, off by the calibration error."""
        k = np.zeros(4) if grasp.correction is None else np.asarray(grasp.correction, dtype=float)
        pos = np.asarray(grasp.pos, dtype=float)
        command = np.append(yaw_matrix(-k[3]) @ (pos[:2] - k[:2]), pos[2] - k[2])
        turn = np.eye(3)
        turn[:2, :2] = yaw_matrix(self.yaw - k[3])
        return np.append(yaw_matrix(self.yaw) @ command[:2] + self.offset[:2], command[2] + self.offset[2]), turn @ np.asarray(grasp.R, dtype=float)

    def execute(self, grasp: Grasp) -> AttemptResult:
        s, cfg = self.scene, self.cfg
        t0 = self.sim_time
        before = s.object_positions()
        present_before = s.present.copy()
        goal, R = self._landing(grasp)
        approach = R[:, 2]
        pre = goal - cfg.pregrasp_dist * approach
        s.teleport_gripper(pre, R, opening=grasp.width)

        lifted: list[int] = []
        touched: list[int] = []
        blocked: list[int] = []
        guard, touch = False, None
        if any(dist < -1e-3 for _, _, dist in s.gripper_contacts()):
            outcome = "collision"
        else:
            guard = self._move(pre, goal, cfg.approach_time, guard_axis=approach)
            stop = np.array(s.data.qpos[s.hand_qadr : s.hand_qadr + 3], dtype=float)
            touch = {"guard": bool(guard), "short": max(float((stop - goal) @ -approach), 0.0) if guard else 0.0}
            if guard:
                blocked = sorted({int(s.geom_to_obj[o]) for _, o, d in s.gripper_contacts() if d < 1e-3})
            self._step_for(0.05)
            s.command_opening(-0.02)
            self._step_for(cfg.close_time)
            touched = sorted({int(s.geom_to_obj[o]) for g, o, d in s.gripper_contacts() if g in s.pad_geoms and d < 1e-3 and s.geom_to_obj[o] >= 0})
            if not touched:
                outcome = "empty"
            else:
                z_before = s.object_positions()[:, 2]
                start = s.data.mocap_pos[s.mocap_id].copy()
                top = start + np.array([0.0, 0.0, cfg.lift_height])
                self._move(start, top, cfg.lift_time)
                side = R[:, 0] * np.array([1.0, 1.0, 0.0])
                side = side / np.linalg.norm(side) if np.linalg.norm(side) > 0.3 else np.array([1.0, 0.0, 0.0])
                self._move(top, top + cfg.shake_dist * side, cfg.shake_time)
                self._move(top + cfg.shake_dist * side, top, cfg.shake_time)
                self._step_for(cfg.hold_time)
                rise = s.object_positions()[:, 2] - z_before
                held = set(s.held_objects())
                # Everything still up with the gripper goes to the bin: the held object and anything riding on it.
                lifted = [int(i) for i in np.flatnonzero(s.present & (rise > 0.4 * cfg.lift_height))]
                outcome = "success" if held & set(lifted) else "slip"
                if outcome == "slip":
                    lifted = []

        for i in lifted:
            s.remove_object(i)
            self.cleared.append(i)
        park_gripper(s)
        self.sim_time += self._settle(cfg.settle_time)

        after = s.object_positions()
        stay = present_before & s.present
        disp = np.linalg.norm(after[stay] - before[stay], axis=1) if stay.any() else np.zeros(0)
        w = s.cfg.workspace_half
        out = stay & ((np.abs(after[:, 0]) > w) | (np.abs(after[:, 1]) > w))
        newly_lost = [int(i) for i in np.flatnonzero(out) if i not in self.lost]
        self.lost.update(newly_lost)
        result = AttemptResult(
            outcome=outcome, lifted=lifted, target=int(grasp.target), guard=bool(guard), touched=touched, blocked_by=blocked,
            n_displaced=int((disp > cfg.displaced_tol).sum()), mean_disp=float(disp.mean()) if len(disp) else 0.0,
            lost=newly_lost, sim_time=round(self.sim_time - t0, 3), touch=touch,
        )
        self.attempts.append(result)
        return result

    def close(self) -> None:
        self.scene.close()


# --------------------------------------------------------------------------------------
# Episode loop
# --------------------------------------------------------------------------------------


def is_repeat(g: Grasp, failed: list[Grasp], pos_tol: float = 0.015, ang_tol_deg: float = 15.0) -> bool:
    """True if `g` is nearly the same grasp as one that has just failed."""
    for f in failed:
        if np.linalg.norm(g.pos - f.pos) > pos_tol:
            continue
        cos_closing = abs(float(g.R[:, 1] @ f.R[:, 1]))  # the closing axis is sign-symmetric
        cos_approach = float(g.R[:, 2] @ f.R[:, 2])
        if min(cos_closing, cos_approach) > np.cos(np.deg2rad(ang_tol_deg)):
            return True
    return False


def by_failures(candidates: list[Grasp], failures: list[np.ndarray], radius: float) -> list[Grasp]:
    """Memory of failed attempts: candidates in ascending order of the number of failed attempts within `radius` of them,
    with ties broken by the planner's ranking."""
    if radius <= 0 or not failures or len(candidates) < 2:
        return candidates
    where = np.array(failures)
    near = [int((np.linalg.norm(where - g.pos, axis=1) < radius).sum()) for g in candidates]
    return [candidates[i] for i in sorted(range(len(candidates)), key=lambda i: (near[i], i))]


def run_episode(env: ClearingEnv, planner, attempts_per_object: float = 2.0, memory_radius: float = 0.0,
                max_consecutive_failures: int | None = None) -> dict:
    """Clear the pile with `planner` and return the episode record.

    The episode ends when no reachable object remains, when the planner proposes no grasp, or
    when the attempt budget is used up: `attempts_per_object` times the number of objects. A
    grasp that has just failed is not tried again until another succeeds. A planner with a
    `feedback` method is told the outcome of every grasp that was executed.

    `memory_radius` (m) switches on the memory of failed attempts, which works with any planner
    (0.05 gives TD-D+M). `max_consecutive_failures` ends an episode after that many failures in a
    row, as other clutter-removal benchmarks do. It is off here, because the share cleared would
    then fall with the size of the pile for any planner that sometimes fails.
    """
    n = env.scene.n
    max_attempts = int(np.ceil(attempts_per_object * n))
    failed: list[Grasp] = []  # since the last success
    remembered: list[np.ndarray] = []  # where attempts of this episode have failed
    reason = "attempt_budget"
    log = []
    while len(env.attempts) < max_attempts:
        if len(env.reachable()) == 0:
            break
        candidates = [g for g in planner.plan(env.observe(planner.cameras)) if not is_repeat(g, failed)]
        if not candidates:
            reason = "no_grasp"
            break
        grasp = by_failures(candidates, remembered, memory_radius)[0]
        result = env.execute(grasp)
        log.append({**asdict(result), "score": float(grasp.score), "width": float(grasp.width), "info": grasp.info})
        if grasp.correction is not None:
            log[-1]["correction"] = [round(float(x), 5) for x in grasp.correction]
        if hasattr(planner, "feedback"):
            planner.feedback(grasp, result)
        if result.success:
            failed.clear()
        else:
            failed.append(grasp)
            remembered.append(np.array(grasp.pos, dtype=float))
            if max_consecutive_failures is not None and len(failed) >= max_consecutive_failures:
                reason = "consecutive_failures"
                break
    if len(env.reachable()) == 0:
        reason = "cleared"
    return episode_record(env, reason, log)


def episode_record(env: ClearingEnv, reason: str, log: list[dict]) -> dict:
    """Clearance rate, grasp success rate and the log of an episode that has ended."""
    objs, cleared = env.spec.objects, sorted(set(env.cleared))
    n, n_success = env.scene.n, sum(a.success for a in env.attempts)
    return {
        "n_objects": n,
        "n_cleared": len(cleared),
        "n_attempts": len(env.attempts),
        "n_success": n_success,
        "clearance": len(cleared) / n if n else 1.0,
        "grasp_success_rate": n_success / len(env.attempts) if env.attempts else 0.0,
        "mass_cleared": float(sum(objs[i].mass for i in cleared) / max(sum(o.mass for o in objs), 1e-9)),
        "n_lost": len(env.lost),
        "termination": reason,
        "sim_time": round(env.sim_time, 2),
        "cleared": cleared,
        "attempts": log,
    }
