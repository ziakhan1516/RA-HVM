#!/usr/bin/env bash
# Three-seed comparison of patch ordering and of the regional branch (12 + 10 epochs, seeds 42, 7 and 123).
# Run `bash scripts/run_ordering.sh hilbert` and `... raster` first: they pre-train the backbone of each order.
#   bash scripts/run_seed_replicates.sh            # all 21 runs, one after the other
#   SEEDS="7" bash scripts/run_seed_replicates.sh  # one seed only
# Summarise with: python scripts/aggregate_seeds.py --runs checkpoints/runs
set -uo pipefail
cd "$(dirname "$0")/.."
ORD=checkpoints/runs/ordering
VAR=checkpoints/runs/variants
CFG_A=configs/iu_xray_full.yaml      # detector without lesion training
CFG_L=configs/iu_xray_cxdet.yaml     # detector trained on ChestX-Det
for S in ${SEEDS:-42 7 123}; do
  for O in hilbert raster; do
    bash scripts/run_variants.sh $CFG_L $ORD 12 10 \
      "${O}_seed$S|--patch-order $O --backbone-ckpt $ORD/$O/stage1/stage1_best.pth --seed $S"
  done
  bash scripts/run_variants.sh $CFG_A $VAR 12 10 \
    "full_seed$S|--region-source detector --seed $S" \
    "no_regional_seed$S|--no-regional --seed $S" \
    "no_region_enhancement_seed$S|--no-region-enhancement --seed $S" \
    "random_boxes_seed$S|--region-source random --seed $S"
  bash scripts/run_variants.sh $CFG_L $VAR 12 10 "lesion_detector_seed$S|--region-source detector --seed $S"
done
