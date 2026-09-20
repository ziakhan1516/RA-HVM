#!/usr/bin/env bash
# Patch-ordering study (reviewer QE53 W6): Stage-1 AR pre-training with a given patch order,
# then both alignment stages with the same order, on one shared schedule.
#   bash scripts/run_ordering.sh <order: hilbert|raster|zorder|random> [s1_epochs=10]
set -uo pipefail
cd "$(dirname "$0")/.."
ORDER=$1; S1=${2:-6}
OUT=checkpoints/runs/ordering; mkdir -p "$OUT/$ORDER"
echo "=== ordering $ORDER: stage1 $S1 ep ($(date +%H:%M))"
"${PY:-python}" -u scripts/pretrain_stage1.py --config configs/iu_xray_stage1.yaml --epochs "$S1" \
    --ar-target pixel --patch-order "$ORDER" --out-dir "$OUT/$ORDER/stage1" \
    > "$OUT/$ORDER/stage1.log" 2>&1 || { echo "  stage1 FAILED"; exit 1; }
bash scripts/run_variants.sh configs/iu_xray_final.yaml "$OUT" 12 10 \
    "$ORDER|--patch-order $ORDER --backbone-ckpt $OUT/$ORDER/stage1/stage1_best.pth"
