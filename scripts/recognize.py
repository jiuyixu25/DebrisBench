"""Evaluate material recognition on photographs of real debris (pip install -e ".[recognition]").

    python scripts/recognize.py --data pieces                                   # SigLIP 2, zero-shot
    python scripts/recognize.py --data pieces --shots 20                        # linear probe on SigLIP 2, 20 labeled crops per class
    python scripts/recognize.py --data pieces --model laion/CLIP-ViT-H-14-laion2B-s32B-b79K
    python scripts/recognize.py --data pieces --model Qwen/Qwen3.5-9B --generative

Sets: codd, lcdw, conveyor, and with the six classes of the benchmark pieces and piles (scripts/download_images.sh).
The output file is the perception error model of scripts/sort.py.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from debrisbench.recognition import PER_CLASS, PHRASES, TRAIN_PER_CLASS, ContrastiveModel, ask, fit_probe, load_crops, margin


def main() -> None:
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--data", required=True, choices=list(PHRASES))
    ap.add_argument("--root", default="data/images")
    ap.add_argument("--model", default="google/siglip2-so400m-patch16-384")
    ap.add_argument("--generative", action="store_true", help="the model answers in words (a vision-language model)")
    ap.add_argument("--shots", type=int, default=0, help="labeled crops per class for a linear probe (0: zero-shot)")
    ap.add_argument("--draws", type=int, default=5, help="draws of the labeled crops")
    ap.add_argument("--coverage", type=float, default=0.75, help="share of crops to answer when the recognizer may abstain")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default=None, help="default: outputs/recognition/DATA_MODEL[_SHOTSshot].json")
    args = ap.parse_args()
    labels, phrases = list(PHRASES[args.data]), list(PHRASES[args.data].values())
    crops, y = load_crops(args.data, "test", args.root, PER_CLASS.get(args.data))
    print(f"{args.data}: {len(crops)} test crops, {len(labels)} classes")

    runs = []  # one per draw of the labeled crops
    if args.generative:
        runs.append({"predicted": ask(args.model, crops, phrases, args.batch)})
    else:
        model = ContrastiveModel(args.model, batch=args.batch)
        train_crops, train_y = load_crops(args.data, "train", args.root, TRAIN_PER_CLASS)
        test, train = model.images(crops), model.images(train_crops)
        if args.shots:
            probes = [fit_probe(train, train_y, args.shots, seed) for seed in range(args.draws)]
            logits = [(p.decision_function(test), p.decision_function(train)) for p in probes]
        else:
            logits = [(model.zero_shot(test, phrases), model.zero_shot(train, phrases))]
        for on_test, on_train in logits:  # the threshold is set on the training crops, without their labels
            runs.append({"predicted": on_test.argmax(axis=1), "confidence": margin(on_test).round(5),
                         "threshold": float(np.quantile(margin(on_train), 1.0 - args.coverage))})

    print(f"accuracy {100 * np.mean([(r['predicted'] == y).mean() for r in runs]):.1f}%")
    if not args.generative:
        kept = [r["confidence"] >= r["threshold"] for r in runs]
        print(f"abstaining: {100 * np.mean([k.mean() for k in kept]):.0f}% of the crops answered, "
              f"{100 * np.mean([(r['predicted'] == y)[k].mean() for r, k in zip(runs, kept)]):.1f}% of them correctly")
    print("recall per class: " + ", ".join(f"{name} {100 * np.mean([(r['predicted'] == c)[y == c].mean() for r in runs]):.0f}" for c, name in enumerate(labels)))
    out = Path(args.out or f"outputs/recognition/{args.data}_{args.model.split('/')[-1]}{f'_{args.shots}shot' if args.shots else ''}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"data": args.data, "model": args.model, "shots": args.shots, "labels": labels, "y": y.tolist(),
                               "runs": [{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in r.items()} for r in runs]}))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
