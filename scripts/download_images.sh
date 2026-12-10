#!/usr/bin/env bash
# Download the photographs of real debris into data/images/. All three datasets are CC BY 4.0.
#   bash scripts/download_images.sh codd conveyor        # enough for --data codd, conveyor and pieces
#   bash scripts/download_images.sh lcdw                 # 8 GB, for --data lcdw and piles
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)/data/images"
for name in "$@"; do
  case "$name" in
    codd)     url="https://data.mendeley.com/public-api/zip/wds85kt64j/download/3" ;;   # Demetriou et al. 2024, 2.4 GB
    conveyor) url="https://zenodo.org/api/records/17447590/files/AI%20waste%20Sorting_2.v5i.yolov11.zip/content" ;;   # Samarasekara et al. 2025, 0.1 GB
    lcdw)     url="https://data.mendeley.com/public-api/zip/hcvjz9mbxg/download/2" ;;   # Jaiswal et al. 2027, 8.0 GB
    *) echo "unknown dataset: $name (choose from codd, conveyor, lcdw)" >&2; exit 1 ;;
  esac
  mkdir -p "$ROOT/$name"
  curl -fL --retry 5 -C - -A "Mozilla/5.0" -o "$ROOT/$name.zip" "$url"
  unzip -q -n "$ROOT/$name.zip" -d "$ROOT/$name"
  echo "$name -> $ROOT/$name"
done
