"""Collect simulated grasp trials for the predictor.

    python scripts/collect_trials.py --scenes data/scenes/train --out data/trials/train/r0 --workers 16
    python scripts/collect_trials.py --scenes data/scenes/train --out data/trials/train/r1 --predictor outputs/predictor_r0.pt --seed 1

On each pile, twelve of the planner's candidates are executed one after another, with the simulator state restored after
each. One of them is then executed permanently, and the process repeats on the remaining pile. The first round follows the
hand-crafted score, the later ones the predictor trained on the rounds before. Every scene has a pad friction of its own, and
half of them a depth noise of their own (domain randomization).
"""

import argparse
import os
import time
import zlib
from multiprocessing import get_context
from pathlib import Path

import numpy as np


def collect(job: tuple) -> tuple[int, int]:
    path, out, predictor, tries, friction_range, seed = job
    target = Path(out) / Path(path).parent.name / (Path(path).stem + ".npz")
    if target.exists():
        return 0, 0
    from debrisbench.env import ClearingEnv, ExecConfig
    from debrisbench.oracle import Snapshot
    from debrisbench.pile import SceneSpec
    from debrisbench.planners.heightmap import HeightMapPlanner
    from debrisbench.planners.predictor import outcome_index, update_belief
    from debrisbench.scene import SceneConfig

    rng = np.random.default_rng([zlib.crc32(path.encode()), seed])
    friction = float(np.exp(rng.uniform(*np.log(friction_range))))
    noise = float(rng.uniform(0.0, 2.0)) if rng.random() < 0.5 else 1.0
    env = ClearingEnv(SceneSpec.load(path), SceneConfig(dust_friction_scale=friction), ExecConfig(depth_noise_scale=noise), seed=seed)
    planner = HeightMapPlanner(predictor, every_fit=True)
    snapshot = Snapshot(env)
    crops, scalars, outcome, steps, rank = [], [], [], [], []
    step = dry = 0
    while step < int(2.5 * env.scene.n) and len(env.reachable()) > 0 and dry < 3:
        if not planner.plan(env.observe(planner.cameras)):
            break
        pool, proposed = planner.pool, planner.pool["proposed"]
        # A third of the trials are the planner's first choices, a third others that it proposes, a third drawn from all candidates.
        third = max(tries // 3, 1)
        first = list(proposed[:third])
        others = [int(j) for j in rng.permutation(proposed[third:])[:third]]
        rest = np.setdiff1d(np.arange(len(pool["grasps"])), first + others)
        pick = first + others + [int(j) for j in rng.permutation(rest)[: tries - len(first) - len(others)]]
        snapshot.save()
        worked = []
        for j in pick:
            result = env.execute(pool["grasps"][j])
            crops.append(pool["crops"][j])
            scalars.append(pool["scalars"][j])
            outcome.append(outcome_index(result.outcome))
            steps.append(step)
            rank.append(j)  # candidates are in the order of the hand-crafted score
            if result.success:
                worked.append(j)
            snapshot.restore()
        # The pile moves on with the planner's first choice, whatever comes of it, or with a random grasp that succeeded.
        chosen = pick[0] if rng.random() < 0.5 else int(rng.choice(worked or pick))
        dry = 0 if worked else dry + 1
        result = env.execute(pool["grasps"][chosen])
        if planner.belief is not None:
            planner.belief = update_belief(planner.belief, planner.predictor(pool["crops"][[chosen]], pool["scalars"][[chosen]])[0], result.outcome)
        step += 1
    env.close()
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, crops=np.asarray(crops, dtype=np.float16).reshape(-1, 2, 32, 32), scalars=np.asarray(scalars, dtype=np.float32).reshape(-1, 7),
                        outcome=np.asarray(outcome, dtype=np.int64), step=np.asarray(steps, dtype=np.int64), rank=np.asarray(rank, dtype=np.int64),
                        friction=np.float32(friction), noise=np.float32(noise))
    return len(outcome), outcome.count(0)


def main() -> None:
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--scenes", required=True, help="folder with one subfolder of scenes per set (scripts/make_scenes.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--predictor", default=None, help="weights that guide the trials (default: the hand-crafted score)")
    ap.add_argument("--tries", type=int, default=12, help="candidates tried on each state of a pile")
    ap.add_argument("--friction", nargs=2, type=float, default=(0.15, 1.2), metavar=("LO", "HI"), help="range of the pad-friction factor")
    ap.add_argument("--seed", type=int, default=0, help="use another one for every round")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    paths = sorted(Path(args.scenes).glob("*/*.json"))
    t0, trials, successes = time.time(), 0, 0
    with get_context("spawn").Pool(args.workers) as pool:
        for n, k in pool.imap_unordered(collect, [(str(p), args.out, args.predictor, args.tries, tuple(args.friction), args.seed) for p in paths]):
            trials, successes = trials + n, successes + k
    print(f"{len(paths)} scenes, {trials} trials, {100 * successes / max(trials, 1):.1f}% succeeded, {time.time() - t0:.0f} s -> {args.out}")


if __name__ == "__main__":
    main()
