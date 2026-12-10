"""The oracle and the full-state planner: what the gripper can clear with full knowledge of every shape and pose.

    python scripts/run_oracle.py --mode top-down --sets P20
    python scripts/run_oracle.py --mode tilted --sets P20
    python scripts/run_oracle.py --mode full-state --sets P20

The oracle tries grasps in the simulator and undoes the failures. It takes minutes per heap.
"""

import argparse

from debrisbench.benchmark import DEBRIS, describe, run_jobs, scene_files, summarize


def _run(job: tuple) -> list[dict]:
    path, mode = job
    from debrisbench.env import ClearingEnv, ExecConfig
    from debrisbench.oracle import OracleConfig, run_full_state_episode, run_oracle_episode
    from debrisbench.pile import SceneSpec

    spec = SceneSpec.load(path)
    env = ClearingEnv(spec, exec_cfg=ExecConfig(depth_noise=False), calibration_error=False)
    record = run_full_state_episode(env) if mode == "full-state" else run_oracle_episode(env, OracleConfig(mode=mode))
    env.close()
    return [{**record, **describe(spec, path, record), "planner": f"oracle, {mode}" if mode != "full-state" else mode}]


def main() -> None:
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--mode", default="top-down", choices=["top-down", "tilted", "full-state"])
    ap.add_argument("--sets", nargs="+", default=list(DEBRIS))
    ap.add_argument("--scenes", default="data/scenes/test")
    ap.add_argument("--n", type=int, default=None, help="scenes per set (default: all)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None, help="default: outputs/oracle_MODE.jsonl")
    args = ap.parse_args()
    jobs = [(str(f), args.mode) for name in args.sets for f in scene_files(args.scenes, name, args.n)]
    print(summarize(run_jobs(_run, jobs[::-1], args.out or f"outputs/oracle_{args.mode}.jsonl", args.workers)))


if __name__ == "__main__":
    main()
