"""Generate scenes.

    python scripts/make_scenes.py --split train --n 150 --sets S10 P10 P20 H30 C10 CP10 R20 --workers 16
    python scripts/make_scenes.py --split val --n 100 --sets S10 P10 P20 H30 C10 CP10 --workers 16

The scenes go to data/scenes/SPLIT/SET/. The test scenes are part of the repository (`--split test` generates them again).
`debrisbench.benchmark.SETS` defines the sets. Splits do not share objects or layouts.
"""

import argparse
from multiprocessing import get_context
from pathlib import Path


def _make(job: tuple) -> int:
    from debrisbench.benchmark import make_scene
    from debrisbench.pile import SceneSpec

    path, name, index, split = job
    if not path.exists():
        make_scene(name, index, split).save(path)
    return len(SceneSpec.load(path).objects)


def main() -> None:
    from debrisbench.benchmark import SETS, TIERS

    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--sets", nargs="+", default=list(TIERS), choices=list(SETS))
    ap.add_argument("--n", type=int, default=100, help="scenes per set")
    ap.add_argument("--root", default="data/scenes")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    with get_context("spawn").Pool(args.workers) as pool:
        for name in args.sets:
            counts = pool.map(_make, [(Path(args.root) / args.split / name / f"{i:04d}.json", name, i, args.split) for i in range(args.n)], chunksize=2)
            print(f"{name}: {len(counts)} scenes, {sum(counts) / len(counts):.1f} objects per scene")


if __name__ == "__main__":
    main()
