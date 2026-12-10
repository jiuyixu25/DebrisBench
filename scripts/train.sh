#!/usr/bin/env bash
# The predictor from scratch: development scenes, then five rounds of simulated trials and training.
#   bash scripts/train.sh [workers]
set -euo pipefail
cd "$(dirname "$0")/.."
W="${1:-16}"
python scripts/make_scenes.py --split train --n 150 --sets S10 P10 P20 H30 C10 CP10 R20 --workers "$W"
python scripts/make_scenes.py --split val --n 100 --sets S10 P10 P20 H30 C10 CP10 --workers "$W"
GUIDE=()
for r in 0 1 2 3 4; do
  python scripts/collect_trials.py --scenes data/scenes/train --out "data/trials/train/r$r" --seed "$r" --workers "$W" "${GUIDE[@]}"
  if [ "$r" = 0 ] || [ "$r" = 3 ]; then  # two rounds of validation trials are enough to choose the epoch
    python scripts/collect_trials.py --scenes data/scenes/val --out "data/trials/val/r$r" --seed "$r" --workers "$W" "${GUIDE[@]}"
  fi
  python scripts/train_predictor.py --train data/trials/train/r* --val data/trials/val/r* --out "outputs/predictor_r$r.pt"
  GUIDE=(--predictor "outputs/predictor_r$r.pt")
done
