"""Sorting: inject the recognition errors measured on photographs into clearing episodes.

    python scripts/sort.py --episodes outputs/TD-D+F.jsonl --recognition outputs/recognition/pieces_siglip2-so400m-patch16-384_20shot.json

Needs episodes (scripts/evaluate.py) and a recognizer tested on the six classes of the benchmark, on single pieces as seen
after a lift or on piles as seen before it (scripts/recognize.py --data pieces or piles).
"""

import argparse
import json

import numpy as np

from debrisbench.materials import CLASSES
from debrisbench.sorting import sort_episodes


def main() -> None:
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--recognition", required=True, nargs="+")
    ap.add_argument("--draws", type=int, default=20, help="times that the crops are drawn")
    args = ap.parse_args()
    with open(args.episodes) as f:
        records = [json.loads(line) for line in f]

    def row(name: str, results: list[dict]) -> None:
        mean = {k: 100 * np.mean([r[k] for r in results]) for k in results[0]}
        print(f"{name:60s} {mean['recovery']:9.1f} {mean['purity']:8.1f} {mean['residue']:9.1f}")

    print(f"{'recognizer':60s} {'recovery%':>9s} {'purity%':>8s} {'residue%':>9s}")
    classes = range(len(CLASSES))
    row("perfect", [sort_episodes(records, classes, classes, draws=1)])
    for path in args.recognition:
        with open(path) as f:
            rec = json.load(f)
        to_class = np.array([CLASSES.index(name) for name in rec["labels"]] + [-1])  # the last entry is for -1, no class named
        name = f"{rec['data']}, {rec['model'].split('/')[-1]}, " + (f"{rec['shots']} shots" if rec["shots"] else "zero-shot")
        y, draws = to_class[rec["y"]], max(args.draws // len(rec["runs"]), 1)
        row(name, [sort_episodes(records, y, to_class[r["predicted"]], draws=draws, seed=i) for i, r in enumerate(rec["runs"])])
        if "confidence" in rec["runs"][0]:
            row(name + ", abstaining", [sort_episodes(records, y, to_class[r["predicted"]], r["confidence"], r["threshold"], draws, i) for i, r in enumerate(rec["runs"])])


if __name__ == "__main__":
    main()
