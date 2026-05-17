#!/bin/bash
# Download data/model artifacts needed by the LaGAT reproduction.
#
# Estimated download size: about 9 MB.
# Estimated disk usage: about 10 MB.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT_DIR="data/downloads/lagat_checkpoints"

mkdir -p \
  "$OUT_DIR/magat_plus_pretrained" \
  "$OUT_DIR/magat_plus_dense_warehouse_finetuned" \
  "$OUT_DIR/compiled"

fetch() {
  local url="$1"
  local out="$2"
  if [ ! -s "$out" ]; then
    curl -L --fail "$url" -o "$out"
  fi
}

fetch "https://raw.githubusercontent.com/proroklab/lagat/main/checkpoints/magat_plus_pretrained/195.pt" \
  "$OUT_DIR/magat_plus_pretrained/195.pt"
fetch "https://raw.githubusercontent.com/proroklab/lagat/main/checkpoints/magat_plus_dense_warehouse_finetuned/51.pt" \
  "$OUT_DIR/magat_plus_dense_warehouse_finetuned/51.pt"
fetch "https://raw.githubusercontent.com/proroklab/lagat/main/checkpoints/compiled/magat_plus_dense_warehouse_finetuned_epoch_51.pt" \
  "$OUT_DIR/compiled/magat_plus_dense_warehouse_finetuned_epoch_51.pt"

echo "Downloaded LaGAT checkpoints into $OUT_DIR"
