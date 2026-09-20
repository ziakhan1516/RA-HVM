#!/usr/bin/env bash
# Generation -> evaluation -> grounding -> significance, for one config/run directory.
#   bash scripts/run_after_rep.sh <config> <run_root> [extra train_rahvm args...]
set -uo pipefail
cd "$(dirname "$0")/.."
CFG=$1; ROOT=$2; shift 2
LOG=$ROOT/logs; mkdir -p "$LOG"
REP=$ROOT/representation/rahvm_representation_best.pth
GEN=$ROOT/generation/rahvm_generation_best.pth

python -u scripts/train_rahvm.py --config "$CFG" --stage generation --resume "$REP" \
    --out-dir "$ROOT/generation" "$@" > "$LOG/generation.log" 2>&1

python -u scripts/evaluate.py --config "$CFG" --ckpt "$GEN" --batch-size 16 \
    --out "$ROOT/test_predictions.json" > "$LOG/eval.log" 2>&1
envs/metrics/bin/python -u scripts/score_predictions.py --pred "$ROOT/test_predictions.json" \
    > "$LOG/clinical_scores.log" 2>&1

python -u scripts/anatomical_grounding.py --config "$CFG" --ckpt "$GEN" \
    --out "$ROOT/anatomical_grounding.json" > "$LOG/anatomical_grounding.log" 2>&1

python -u scripts/occlusion_grounding.py --config "$CFG" --ckpt "$GEN" --limit 590 \
    --out "$ROOT/occlusion_grounding_detbox.json" > "$LOG/occlusion_detbox.log" 2>&1

python -u scripts/significance.py --pred "$ROOT/test_predictions.json" --iters 1000 \
    --out "$ROOT/significance.json" > "$LOG/significance.log" 2>&1
echo DONE > "$LOG/DONE"
