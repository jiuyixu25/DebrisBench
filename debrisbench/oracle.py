"""Privileged oracle: how much of a pile can this gripper clear at all?

The planners of the benchmark see depth images. The oracle sees the true shape and pose
of every object, and it may try a grasp in the simulator and take it back if it fails.
For one object after another it enumerates parallel-jaw grasps from the geometry, skips
those whose open gripper would start in collision, and executes the rest with the same
primitive and the same success test as every planner. A failed attempt is undone by
restoring the simulation state, a successful one is kept. The grasps are cuts through
the middle of a piece and cuts across its ends, where a piece that cannot be spanned
can still be pinched by a corner or a broken end. When none of them lifts anything, the
oracle also tries the grasps that the depth-only planner proposes for the pile, every
one that fits. The episode ends when that fails too.

What the oracle clears is therefore reachable with this gripper. What it leaves behind is
out of reach of the grasps that were searched: top-down grasps only (`mode="top-down"`), or
approach directions tilted up to 60 degrees from the vertical (`mode="tilted"`).

The full-state planner (`run_full_state_episode`) has the same knowledge and the same
candidates but may not try them: it executes the one that a geometric rule ranks best.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import mujoco
import numpy as np
import trimesh

from debrisbench.env import ClearingEnv, Grasp, episode_record, is_repeat
from debrisbench.planners.heightmap import HeightMapPlanner


@dataclass
class OracleConfig:
    mode: str = "top-down"  # or "tilted"
    n_yaw: int = 12  # closing directions per approach direction
    tilts_deg: tuple[float, ...] = (20.0, 40.0, 60.0)  # approach tilts searched in mode "tilted"
    n_azimuth: int = 8  # approach azimuths per tilt
    depths: tuple[float, ...] = (0.045, 0.030, 0.020, 0.012, 0.007)  # fingertip depth below the first surface (m)
    min_engage: float = 0.004  # least depth of the fingertips below the first surface (m)
    touch_down: float = 0.006  # vertical grasps may aim this far below the ground, where the guarded move stops them, as for the planners
    width_margin: float = 0.010  # opening beyond the object width, per side
    end_lines: tuple[float, ...] = (0.011, 0.020, 0.030)  # cuts this far from either end of the piece, besides those through its middle
    max_trials: int = 60  # simulated attempts per object and pile state
    deep_trials: int = 480  # the same, once nothing can be lifted within `max_trials`
    planner_trials: int = 300  # grasps of the depth-only planner tried when no grasp from the geometry lifts anything
    max_total_trials: int = 16000  # simulated attempts per episode
    surface_points: int = 1200


class Snapshot:
    """Complete simulation and bookkeeping state of an environment, for undoing an attempt."""

    def __init__(self, env: ClearingEnv):
        self.env = env
        self.data = mujoco.MjData(env.scene.model)
        self.save()

    def save(self) -> None:
        env, s = self.env, self.env.scene
        mujoco.mj_copyData(self.data, s.model, s.data)
        self.model_state = (s.model.geom_contype.copy(), s.model.geom_conaffinity.copy(), s.model.body_gravcomp.copy())
        self.present = s.present.copy()
        self.book = (list(env.cleared), set(env.lost), len(env.attempts), env.sim_time)

    def restore(self) -> None:
        env, s = self.env, self.env.scene
        mujoco.mj_copyData(s.data, s.model, self.data)
        s.model.geom_contype[:], s.model.geom_conaffinity[:], s.model.body_gravcomp[:] = self.model_state
        s.present[:] = self.present
        cleared, lost, n_attempts, sim_time = self.book
        env.cleared[:] = cleared
        env.lost.clear()
        env.lost.update(lost)
        del env.attempts[n_attempts:]
        env.sim_time = sim_time


class _Surface:
    """Surface samples of every object in its body frame (computed once per scene)."""

    def __init__(self, scene, n: int):
        self.scene = scene
        self.samples = []
        for obj in scene.objects:
            mesh = obj.as_trimesh()
            pts, face = trimesh.sample.sample_surface(mesh, n, seed=0)
            pts = np.vstack([np.asarray(pts), np.asarray(mesh.vertices)])
            normals = np.vstack([mesh.face_normals[face], mesh.vertex_normals])
            self.samples.append((pts, normals))
        self.radius = np.array([np.linalg.norm(p, axis=1).max() for p, _ in self.samples])

    def world(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        s = self.scene
        R = s.data.xmat[s.obj_body[i]].reshape(3, 3)
        pts, normals = self.samples[i]
        return pts @ R.T + s.data.xpos[s.obj_body[i]], normals @ R.T


def _approach_directions(cfg: OracleConfig) -> list[np.ndarray]:
    dirs = [np.array([0.0, 0.0, -1.0])]
    if cfg.mode == "tilted":
        for k, tilt in enumerate(np.deg2rad(cfg.tilts_deg)):
            for j in range(cfg.n_azimuth):
                az = 2 * np.pi * (j + 0.5 * (k % 2)) / cfg.n_azimuth
                dirs.append(np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), -np.cos(tilt)]))
    elif cfg.mode != "top-down":
        raise ValueError(f"unknown oracle mode {cfg.mode}")
    return dirs


def candidate_grasps(scene, surface: _Surface, i: int, cfg: OracleConfig) -> list[Grasp]:
    """Parallel-jaw grasps on object `i` from its true geometry, best guess first.

    For every approach direction and closing direction the object is cut by the slab
    that the fingers sweep. If the cut fits between the open fingers at some fingertip
    depth, that is a candidate. The order is a heuristic (opposed faces, deep
    engagement, near the center of mass). The simulator decides what works.
    """
    g = scene.cfg.gripper
    P, N = surface.world(i)
    com = scene.data.xipos[scene.obj_body[i]].copy()
    rel = P - com
    out: list[Grasp] = []
    for n_dir, a in enumerate(_approach_directions(cfg)):
        ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(a, ref)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(a, e1)
        d = rel @ a
        for k in range(cfg.n_yaw):
            th = np.pi * k / cfg.n_yaw
            c = np.cos(th) * e1 + np.sin(th) * e2  # closing axis
            x = np.cross(c, a)  # finger-width axis
            s, t = rel @ c, rel @ x
            t_lo, t_hi = float(t.min()), float(t.max())
            mid, length = 0.5 * (t_lo + t_hi), t_hi - t_lo
            lines = [mid] if length < 0.08 else [mid, mid - 0.25 * length, mid + 0.25 * length]
            if abs(mid) > 0.01:
                lines.append(0.0)  # through the center of mass
            for e in cfg.end_lines:  # across the two ends
                for t_end in (t_lo + e, t_hi - e):
                    if all(abs(t_end - t0) > 0.006 for t0 in lines):
                        lines.append(t_end)
            for t0 in lines:
                slab = np.abs(t - t0) < g.finger_width / 2 + 0.002
                if slab.sum() < 8:
                    continue
                ds, ss, ns = d[slab], s[slab], N[slab]
                d_top = float(ds.min())
                for depth in cfg.depths:
                    d_tip = d_top + depth
                    between = ds <= d_tip + 0.002  # the part of the object that the fingers pass
                    s_lo, s_hi = float(ss[between].min()), float(ss[between].max())
                    width = s_hi - s_lo
                    if width > g.stroke - 0.004:
                        continue
                    s0 = 0.5 * (s_lo + s_hi)
                    opening = min(width + 2 * cfg.width_margin, g.stroke)
                    tcp = com + s0 * c + t0 * x + d_tip * a
                    # Keep the fingertips and the palm off the ground: back off along the approach if needed.
                    tip_low = tcp[2] - (opening / 2 + g.finger_thickness) * abs(c[2]) - g.finger_width / 2 * abs(x[2])
                    lowest = -cfg.touch_down if (cfg.touch_down > 0 and a[2] < -0.999) else 0.001
                    if tip_low < lowest:
                        back = (lowest - tip_low) / -a[2]
                        depth_left = depth - back
                        if depth_left < cfg.min_engage:
                            continue
                        tcp = tcp - back * a
                        d_tip -= back
                    else:
                        depth_left = depth
                    palm = tcp - (g.finger_length + g.palm_depth / 2) * a
                    palm_low = palm[2] - g.palm_width / 2 * abs(x[2]) - g.palm_half_length * abs(c[2]) - g.palm_depth / 2 * abs(a[2])
                    if palm_low < 0.002:
                        continue
                    # Opposed faces: outward normals at the two ends of the cut, within reach of the pads.
                    pads = between & (ds >= d_tip - g.pad_tip_offset - g.pad_length - 0.002)
                    if pads.sum() < 4:
                        pads = between
                    lo_side = pads & (ss < s_lo + 0.004)
                    hi_side = pads & (ss > s_hi - 0.004)
                    if lo_side.any() and hi_side.any():
                        opposed = min(float(-(ns[lo_side] @ c).mean()), float((ns[hi_side] @ c).mean()))
                    else:
                        opposed = 0.0
                    score = (
                        opposed
                        + min(depth_left, 0.035) / 0.035
                        + 0.5 * (1.0 - width / g.stroke)
                        - 1.5 * abs(t0) / 0.10
                        + 0.2 * -a[2]
                    )
                    R = np.stack([x, c, a], axis=1)
                    out.append(Grasp(tcp, R, float(opening), score=float(score), target=i,
                                     info={"tilt_deg": float(np.rad2deg(np.arccos(np.clip(-a[2], -1, 1)))), "engage": float(depth_left),
                                           "obj_width": float(width), "opposed": float(opposed), "direction": (n_dir, k)}))
    # Diversity before depth: the best grasp of every (approach, closing) direction, then the second best, and so on.
    out.sort(key=lambda gr: -gr.score)
    seen: dict[tuple, int] = {}
    rank = []
    for gr in out:
        key = gr.info.pop("direction")
        rank.append(seen.get(key, 0))
        seen[key] = rank[-1] + 1
    return [out[j] for j in np.argsort(rank, kind="stable")]


def _starts_free(env: ClearingEnv, grasp: Grasp) -> tuple[bool, bool]:
    """Is the open gripper free of collision at the pre-grasp pose, and at the grasp pose?"""
    s = env.scene
    approach = grasp.R[:, 2]
    s.teleport_gripper(grasp.pos - env.cfg.pregrasp_dist * approach, grasp.R, opening=grasp.width)
    if any(dist < -1e-3 for _, _, dist in s.gripper_contacts()):
        return False, False
    s.teleport_gripper(grasp.pos, grasp.R, opening=grasp.width)
    return True, not any(dist < -1e-3 for _, _, dist in s.gripper_contacts())


def _neighborhood(scene, surface: _Surface, i: int, reach: float = 0.15) -> tuple:
    """State of an object and of everything close enough to matter for grasping it."""
    poses = scene.object_poses()
    near = [i] + [
        int(j) for j in np.flatnonzero(scene.present)
        if j != i and np.linalg.norm(poses[j, :3] - poses[i, :3]) < surface.radius[i] + surface.radius[j] + reach
    ]
    return tuple((j, *np.round(poses[j], 3)) for j in near)


def _try_object(env: ClearingEnv, snap: Snapshot, surface: _Surface, i: int, cfg: OracleConfig, stats: dict,
                budget: int, skip: int = 0) -> tuple[Grasp | None, int]:
    """Search the grasps on object `i` and keep the first that lifts something.

    At most `budget` grasps are simulated. The first `skip` grasps that would be simulated
    are passed over (they failed in an earlier call for the same pile state). Returns the
    grasp that was kept, or None, and the number of grasps simulated up to it.
    """
    cands = candidate_grasps(env.scene, surface, i, cfg)
    stats["candidates"] += len(cands)
    snap.save()
    state = {"trials": 0, "fallback": None}

    def attempt(gr: Grasp) -> bool:
        state["trials"] += 1
        if state["trials"] <= skip or stats["trials"] >= cfg.max_total_trials:
            return False
        snap.restore()
        stats["trials"] += 1
        result = env.execute(gr)
        if result.success:
            if not result.lost:
                return True
            if state["fallback"] is None:
                state["fallback"] = gr  # lifts something but pushes another piece off the workspace
        snap.restore()
        return False

    # Grasps whose final pose is free of collision come first. The others can still work,
    # because the approach stops on contact and the fingers close from there.
    blocked = []
    for gr in cands:
        if state["trials"] >= budget:
            break
        pre_ok, pose_ok = _starts_free(env, gr)
        if not pre_ok:
            continue
        if not pose_ok:
            blocked.append(gr)
        elif attempt(gr):
            return gr, state["trials"]
    for gr in blocked:
        if state["trials"] >= budget:
            break
        if attempt(gr):
            return gr, state["trials"]
    snap.restore()
    if state["fallback"] is not None:
        if env.execute(state["fallback"]).success:
            return state["fallback"], state["trials"]
        snap.restore()
    return None, state["trials"]


def _try_planner(env: ClearingEnv, snap: Snapshot, planner: HeightMapPlanner, cfg: OracleConfig, stats: dict) -> tuple[Grasp | None, int]:
    """Search the grasps that the depth-only planner proposes for the pile as it is and keep the first that lifts something.

    Its own selection comes first, then every other grasp that fits, in the order of its score.
    """
    planner.plan(env.observe(planner.cameras))
    if planner.pool is None:
        return None, 0
    grasps, proposed = planner.pool["grasps"], planner.pool["proposed"]
    chosen = set(proposed)
    order = proposed + [j for j in range(len(grasps)) if j not in chosen]
    snap.save()
    fallback, trials = None, 0
    for j in order[: cfg.planner_trials]:
        if stats["trials"] >= cfg.max_total_trials:
            break
        trials += 1
        stats["trials"] += 1
        result = env.execute(grasps[j])
        if result.success and not result.lost:
            return grasps[j], trials
        if result.success and fallback is None:
            fallback = grasps[j]  # lifts something but pushes another piece off the workspace
        snap.restore()
    if fallback is not None:
        if env.execute(fallback).success:
            return fallback, trials
        snap.restore()
    return None, trials


def _log_entry(result, grasp: Grasp, **extra) -> dict:
    return {**asdict(result), "score": float(grasp.score), "width": float(grasp.width), "pos": [float(v) for v in grasp.pos],
            "R": [[float(v) for v in row] for row in grasp.R], "info": grasp.info, **extra}


def run_oracle_episode(env: ClearingEnv, cfg: OracleConfig | None = None) -> dict:
    """Clear as much of the pile as privileged trial and error can and return the episode record."""
    cfg = cfg or OracleConfig()
    scene = env.scene
    surface = _Surface(scene, cfg.surface_points)
    snap = Snapshot(env)
    stats = {"candidates": 0, "trials": 0, "from_planner": 0}
    done: dict[int, tuple] = {}  # object -> (pile state around it, grasps already simulated in that state)
    planner = HeightMapPlanner(every_fit=True)
    reason = "exhausted"
    log: list[dict] = []
    while True:
        objs = env.reachable()
        if len(objs) == 0:
            reason = "cleared"
            break
        top = scene.object_positions()[:, 2]
        order = sorted((int(j) for j in objs), key=lambda j: -top[j])
        progress = False
        for budget in (cfg.max_trials, cfg.deep_trials):
            for i in order:
                key = _neighborhood(scene, surface, i)
                tried = done[i][1] if i in done and done[i][0] == key else 0
                if tried >= budget:
                    continue
                grasp, trials = _try_object(env, snap, surface, i, cfg, stats, budget, skip=tried)
                if grasp is not None:
                    log.append(_log_entry(env.attempts[-1], grasp, trials=trials))
                    progress = True
                    break
                done[i] = (key, budget)
                if stats["trials"] >= cfg.max_total_trials:
                    break
            if progress or stats["trials"] >= cfg.max_total_trials:
                break
        if not progress and stats["trials"] < cfg.max_total_trials:
            grasp, trials = _try_planner(env, snap, planner, cfg, stats)
            if grasp is not None:
                log.append(_log_entry(env.attempts[-1], grasp, trials=trials))
                stats["from_planner"] += 1
                progress = True
        if not progress:
            if stats["trials"] >= cfg.max_total_trials:
                reason = "trial_budget"
            break
    return {**episode_record(env, reason, log), "oracle": {"mode": cfg.mode, **stats}}


def run_full_state_episode(env: ClearingEnv, cfg: OracleConfig | None = None, attempts_per_object: float = 2.0) -> dict:
    """Clear the pile knowing every shape and pose, but without trying grasps in advance.

    The candidate grasps of the oracle, ranked by the same geometric rule. The best one whose open
    gripper is free of collision is executed, and whatever happens counts, under the episode rules
    of the benchmark.
    """
    cfg = cfg or OracleConfig()
    scene = env.scene
    surface = _Surface(scene, cfg.surface_points)
    snap = Snapshot(env)
    failed: list[Grasp] = []
    reason = "attempt_budget"
    log: list[dict] = []
    while len(env.attempts) < int(np.ceil(attempts_per_object * scene.n)):
        objs = env.reachable()
        if len(objs) == 0:
            break
        cands = [g for i in objs for g in candidate_grasps(scene, surface, int(i), cfg) if not is_repeat(g, failed)]
        cands.sort(key=lambda g: -g.score)
        snap.save()
        choice = next((g for g in cands if all(_starts_free(env, g))), None)
        snap.restore()
        if choice is None:
            reason = "no_grasp"
            break
        result = env.execute(choice)
        log.append(_log_entry(result, choice))
        if result.success:
            failed.clear()
        else:
            failed.append(choice)
    if len(env.reachable()) == 0:
        reason = "cleared"
    return episode_record(env, reason, log)
