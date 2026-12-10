"""Evaluate a planner on DebrisBench.

    python scripts/evaluate.py --planner TD-D+F                                   # the four debris tiers, 400 scenes
    python scripts/evaluate.py --planner TD-D+F --reject 0.5                      # with the reject option
    python scripts/evaluate.py --planner TD-D+F --reject 0.5 --calibrate --sets E20 X20   # with touch-based calibration
    python scripts/evaluate.py --planner examples/highest_point.py:HighestPoint --n 5     # your own planner, five scenes per set
"""

import argparse
import json
import re

from debrisbench.benchmark import DEBRIS, MEMORY_RADIUS, METHODS, evaluate, scene_files, summarize


def main() -> None:
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--planner", required=True, help=f"{', '.join(METHODS)}, or FILE.py:Class")
    ap.add_argument("--sets", nargs="+", default=list(DEBRIS), help="tiers and sets of the test scenes (default: the four debris tiers)")
    ap.add_argument("--scenes", default="data/scenes/test")
    ap.add_argument("--n", type=int, default=None, help="scenes per set (default: all)")
    ap.add_argument("--attempts-per-object", type=float, default=2.0, help="attempt budget (2 in the paper)")
    ap.add_argument("--memory", type=float, default=None, metavar="RADIUS", help="memory of failed attempts (m), for any planner (TD-D+M has 0.05)")
    ap.add_argument("--reject", type=float, default=None, metavar="P", help="TD-D+F: end the episode when no grasp has a predicted success above P")
    ap.add_argument("--predictor", default=None, metavar="FILE", help="TD-D+F: weights of your own (scripts/train_predictor.py)")
    ap.add_argument("--calibrate", action="store_true", help="touch-based calibration, for any planner of vertical grasps")
    ap.add_argument("--planner-kwargs", type=json.loads, default={}, help='e.g. \'{"max_grasps": 20}\'')
    ap.add_argument("--scene-kwargs", type=json.loads, default={}, help='e.g. \'{"dust_friction_scale": 0.25}\' or \'{"gripper": {"stroke": 0.06}}\'')
    ap.add_argument("--exec-kwargs", type=json.loads, default={}, help='e.g. \'{"depth_noise_scale": 3.0}\'')
    ap.add_argument("--seed", type=int, default=0, help="seed of the depth noise")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None, help="one JSON line per episode (default: outputs/PLANNER.jsonl)")
    args = ap.parse_args()
    memory = args.memory if args.memory is not None else MEMORY_RADIUS if args.planner == "TD-D+M" else 0.0
    own = {"reject_below": args.reject, "predictor": args.predictor}
    planner_kwargs = {**args.planner_kwargs, **{k: v for k, v in own.items() if v is not None}}
    files = [f for name in args.sets for f in scene_files(args.scenes, name, args.n)]
    out = args.out or f"outputs/{re.sub(r'[^A-Za-z0-9+-]+', '_', args.planner.split(':')[-1])}{'_reject' if args.reject else ''}{'_calibrated' if args.calibrate else ''}.jsonl"
    records = evaluate(files, args.planner, out, planner_kwargs, args.calibrate, args.scene_kwargs, args.exec_kwargs,
                       {"attempts_per_object": args.attempts_per_object, "memory_radius": memory}, args.seed, args.workers)
    print(summarize(records))


if __name__ == "__main__":
    main()
