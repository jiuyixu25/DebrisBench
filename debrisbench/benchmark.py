"""The scene sets, the planners of the paper by name, parallel evaluation and the metrics."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import zlib
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from debrisbench.env import ClearingEnv, ExecConfig, run_episode
from debrisbench.pile import PileConfig, SceneSpec, generate_pile
from debrisbench.scene import SceneConfig

ROOT = Path(__file__).resolve().parents[1]
PREDICTOR = ROOT / "data" / "models" / "predictor.pt"

# --------------------------------------------------------------------------------------
# Scene sets
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SceneSet:
    arrangement: str  # "scattered", "pile" or "heap" (debrisbench/pile.py)
    n_objects: int
    mix: str = "mixed"  # "mixed" debris, "nonconvex" debris with compounds, or "control" for regular blocks and cans
    scale: float = 1.0  # multiplies every object dimension
    rubble: int = 0  # fixed lumps on the floor
    friction: str = ""  # dusty pads: a factor between 0.25 and 1 per "scene", "site" or "piece"
    miscalibrated: bool = False  # a hand-eye calibration error per site


SETS: dict[str, SceneSet] = {
    "S10": SceneSet("scattered", 10),
    "P10": SceneSet("pile", 10),
    "P20": SceneSet("pile", 20),
    "H30": SceneSet("heap", 30),
    "C10": SceneSet("scattered", 10, "control", 0.75),
    "CP10": SceneSet("pile", 10, "control", 0.75),
    "N20": SceneSet("pile", 20, "nonconvex"),
    "R20": SceneSet("pile", 20, rubble=120),
    "D20": SceneSet("pile", 20, friction="scene"),
    "V20": SceneSet("pile", 20, friction="piece"),
    "E20": SceneSet("pile", 20, miscalibrated=True),
    "X20": SceneSet("pile", 20, "nonconvex", rubble=120, friction="site", miscalibrated=True),
}
SHIPPED = ("CH10", "B20", "B20g")  # built from third-party shapes, available as scene files only
DEBRIS = ("S10", "P10", "P20", "H30")  # the four debris tiers, over which the paper averages
TIERS = ("S10", "P10", "P20", "H30", "C10", "CP10")
DUST = (0.25, 1.0)  # range of the friction factors, drawn evenly in their logarithm
OFFSET_XY, OFFSET_Z, OFFSET_YAW = 0.010, 0.006, 1.5  # largest calibration error (m, m, degrees)
SITE = 5  # consecutive piles that share a site, and so its dust and its calibration error

# Seeds: every set has a range of its own, and so has every split, so that no two scenes share objects or layouts.
SPLITS = {"train": 0, "val": 25_000}
_TEST = {**dict.fromkeys(TIERS, 97_000), "N20": 95_000, "R20": 95_000, "D20": 95_000, "V20": 99_200, "E20": 99_200, "X20": 99_200}


def seed_base(name: str, split: str) -> int:
    start = 100_000 * TIERS.index(name) if name in TIERS else 1_000_000 + 100_000 * (zlib.crc32(name.encode()) % 5000)
    return start + (_TEST[name] if split == "test" else SPLITS[split])


def make_scene(name: str, index: int, split: str) -> SceneSpec:
    """Scene `index` of a set. The test split gives the scenes of `data/scenes/test`."""
    s, base = SETS[name], seed_base(name, split)
    seed, site = base + index, index // SITE
    spec = generate_pile(PileConfig(s.n_objects, s.arrangement, s.mix, scale=s.scale, seed=seed, rubble=s.rubble))
    spec.meta.update(tier=name, scene_seed=index, visibility=visibility(spec))
    lo, hi = np.log(DUST)
    if s.friction in ("scene", "site"):
        rng = np.random.default_rng([seed, 4201] if s.friction == "scene" else [base + site, 4203])
        spec.meta["conditions"] = {"dust_friction_scale": round(float(np.exp(rng.uniform(lo, hi))), 4)}
    if s.friction == "piece":
        draws = np.random.default_rng([seed, 4205]).uniform(lo, hi, size=len(spec.objects))
        spec.meta["piece_dust"] = [round(float(v), 4) for v in np.exp(draws)]
    if s.miscalibrated:
        rng = np.random.default_rng([base + site, 4202])
        radius, angle = OFFSET_XY * np.sqrt(rng.uniform()), rng.uniform(0.0, 2.0 * np.pi)
        offset = (radius * np.cos(angle), radius * np.sin(angle), rng.uniform(-OFFSET_Z, OFFSET_Z))
        spec.meta["execution"] = {"offset": [round(float(v), 5) for v in offset], "site": site, "order": index % SITE,
                                  "turn_deg": round(float(rng.uniform(-OFFSET_YAW, OFFSET_YAW)), 4)}
    return spec


def visibility(spec: SceneSpec) -> list[float]:
    """Fraction of each object's top-view silhouette that is not hidden by other objects."""
    scene = spec.instantiate()
    m = scene.model
    seen = np.bincount(scene.render("top")["seg"].ravel() + 1, minlength=scene.n + 1)[1:]
    out = []
    for i in range(scene.n):
        m.geom_rgba[scene.all_obj_geoms, 3] = 0.0
        m.geom_rgba[scene.obj_geoms[i], 3] = 1.0
        solo = int((scene.render("top")["seg"] == i).sum())
        out.append(round(float(seen[i] / solo), 4) if solo else 0.0)
    scene.close()
    return out


def scene_files(root: str | Path, name: str, n: int | None = None) -> list[Path]:
    files = sorted((Path(root) / name).glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no scenes in {Path(root) / name}")
    return files[:n] if n else files


def sites(files: list[Path]) -> list[list[str]]:
    """Scenes that one robot clears in turn: the piles of a site, or single scenes where a set has no sites."""
    groups: dict[str, list[tuple[int, str]]] = {}
    for f in files:
        site = json.loads(f.read_text())["meta"].get("execution", {})
        groups.setdefault(f"{f.parent}:{site['site']}" if site else str(f), []).append((site.get("order", 0), str(f)))
    return [[path for _, path in sorted(g)] for g in groups.values()]


# --------------------------------------------------------------------------------------
# Planners
# --------------------------------------------------------------------------------------

METHODS = ("TD-M", "TD-D", "TD-D+M", "TD-D+F", "CGN", "CGN+CF", "VGN", "VGN+CF")
MEMORY_RADIUS = 0.05  # radius (m) of the memory of failed attempts of TD-D+M


def build_planner(name: str, **kwargs):
    """A planner of the paper by its name, or `FILE.py:Class` for one of your own."""
    from debrisbench.planners import HeightMapPlanner, TopDownPlanner

    if name == "TD-M":
        return TopDownPlanner(**kwargs)
    if name in ("TD-D", "TD-D+M"):  # the memory belongs to the episode loop (run_episode)
        return HeightMapPlanner(**kwargs)
    if name == "TD-D+F":
        return HeightMapPlanner(**{"predictor": PREDICTOR, **kwargs})
    if name in ("CGN", "CGN+CF"):
        from debrisbench.planners.cgn import ContactGraspNetPlanner

        return ContactGraspNetPlanner(collision_filter=name.endswith("+CF"), **kwargs)
    if name in ("VGN", "VGN+CF"):
        from debrisbench.planners.vgn import VGNPlanner

        return VGNPlanner(collision_filter=name.endswith("+CF"), **kwargs)
    path, _, cls = name.partition(":")
    if not cls:
        raise ValueError(f"unknown planner {name}: choose from {', '.join(METHODS)} or give FILE.py:Class")
    module_spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return getattr(module, cls)(**kwargs)


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------


def describe(spec: SceneSpec, path: str, record: dict) -> dict:
    """What identifies the scene of an episode, and what became of each object."""
    cleared, seen = set(record["cleared"]), spec.meta.get("visibility", [None] * len(spec.objects))
    return {
        "scene": path, "scene_id": hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12], "set": spec.meta.get("tier", Path(path).parent.name),
        "objects": [{"cls": o.cls, "subtype": o.subtype, "mass": round(o.mass, 4), "extents": [round(e, 4) for e in o.extents],
                     "min_width": round(o.min_width, 4), "visibility": seen[i], "cleared": i in cleared} for i, o in enumerate(spec.objects)],
    }


def _run_site(job: tuple) -> list[dict]:
    """Clear the piles of a site in turn. What the planner learns on one pile it starts the next one with."""
    paths, planner_name, planner_kwargs, calibrate, scene_kwargs, exec_kwargs, episode_kwargs, seed = job
    from debrisbench.calibration import TouchCalibrated

    records, learned, calibration = [], {}, None
    for path in paths:
        spec = SceneSpec.load(path)
        env = ClearingEnv(spec, SceneConfig(**scene_kwargs), ExecConfig(**exec_kwargs), seed=seed)
        planner = build_planner(planner_name, **{**planner_kwargs, **learned})
        if calibrate:
            planner = TouchCalibrated(planner, calibration)
        record = run_episode(env, planner, **episode_kwargs)
        env.close()
        learned = planner.carry_over() if hasattr(planner, "carry_over") else {}
        calibration = learned.pop("calibration", None)
        record.update(describe(spec, path, record), planner=planner_name, calibrate=calibrate,
                      config={"planner": planner_kwargs, "scene": scene_kwargs, "exec": exec_kwargs, "episode": episode_kwargs, "seed": seed})
        records.append(record)
    return records


def evaluate(files: list[Path], planner: str, out: str | Path, planner_kwargs: dict | None = None, calibrate: bool = False,
             scene_kwargs: dict | None = None, exec_kwargs: dict | None = None, episode_kwargs: dict | None = None, seed: int = 0,
             workers: int = 8) -> list[dict]:
    """Run a planner on scenes and write one JSON line per episode. `calibrate` switches on touch-based calibration."""
    jobs = [(site, planner, planner_kwargs or {}, calibrate, scene_kwargs or {}, exec_kwargs or {}, episode_kwargs or {}, seed) for site in sites(files)]
    return run_jobs(_run_site, jobs, out, workers)


def run_jobs(function, jobs: list[tuple], out: str | Path, workers: int) -> list[dict]:
    """Episodes in parallel processes, appended to `out` as they finish."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread per episode
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    with get_context("spawn").Pool(min(workers, len(jobs))) as pool, out.open("w") as f:
        for done in pool.imap_unordered(function, jobs):
            for record in done:
                f.write(json.dumps(record) + "\n")
            f.flush()
            records += done
            print(f"\r{len(records)} episodes", end="", flush=True)
    print(f"\r{len(records)} episodes -> {out}")
    return records


def summarize(records: list[dict]) -> str:
    """Clearance rate (mean over scenes), grasp success rate over all attempts, and attempts per cleared object, per set."""

    def row(name: str, rs: list[dict]) -> str:
        attempts, cleared = sum(r["n_attempts"] for r in rs), sum(r["n_cleared"] for r in rs)
        return (f"{name:8s} {len(rs):6d} {100 * np.mean([r['clearance'] for r in rs]):10.1f} "
                f"{100 * sum(r['n_success'] for r in rs) / max(attempts, 1):7.1f} {attempts / max(cleared, 1):13.2f}")

    by_set = {name: [r for r in records if r["set"] == name] for name in dict.fromkeys([*SETS, *SHIPPED, *(r["set"] for r in records)])}
    lines = [f"{'set':8s} {'scenes':>6s} {'cleared %':>10s} {'GSR %':>7s} {'att./cleared':>13s}"]
    lines += [row(name, rs) for name, rs in by_set.items() if rs]
    if all(by_set[name] for name in DEBRIS):
        lines.append(row("debris", [r for name in DEBRIS for r in by_set[name]]))
    return "\n".join(lines)
