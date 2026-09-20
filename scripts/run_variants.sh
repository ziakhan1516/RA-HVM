#!/usr/bin/env bash
# Train + score a list of RA-HVM variants through BOTH alignment stages on a shared schedule.
#
#   bash scripts/run_variants.sh <config> <out_root> <rep_epochs> <gen_epochs> \
#        "name|<train_rahvm args>" "name|<train_rahvm args>" ...
#
# Each variant: representation -> generation -> test predictions -> clinical scores.
# Variants run sequentially; a failed variant is logged and skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
CFG=$1; OUT=$2; REP_EP=$3; GEN_EP=$4; shift 4
mkdir -p "$OUT"
for spec in "$@"; do
  NAME=${spec%%|*}; ARGS=${spec#*|}
  D=$OUT/$NAME; mkdir -p "$D"
  [[ -f $D/test_predictions_scores.json ]] && { echo "skip $NAME (done)"; continue; }
  echo "=== $NAME : $ARGS ($(date +%H:%M))"
  # shellcheck disable=SC2086
  "${PY:-python}" -u scripts/train_rahvm.py --config "$CFG" --stage representation --epochs "$REP_EP" \
      --out-dir "$D/representation" $ARGS > "$D/representation.log" 2>&1 || { echo "  rep FAILED"; continue; }
  # shellcheck disable=SC2086
  "${PY:-python}" -u scripts/train_rahvm.py --config "$CFG" --stage generation --epochs "$GEN_EP" \
      --resume "$D/representation/rahvm_representation_best.pth" \
      --out-dir "$D/generation" $ARGS > "$D/generation.log" 2>&1 || { echo "  gen FAILED"; continue; }
  # evaluate.py rebuilds the model from the config, so pass the variant's saved config
  "${PY:-python}" -u scripts/evaluate.py --config "$D/generation/config.yaml" \
      --ckpt "$D/generation/rahvm_generation_best.pth" --batch-size 16 \
      --out "$D/test_predictions.json" > "$D/eval.log" 2>&1 || { echo "  eval FAILED"; continue; }
  envs/metrics/bin/python -u scripts/score_predictions.py --pred "$D/test_predictions.json" \
      > "$D/scores.log" 2>&1
  grep -E "best val loss" "$D/generation.log" | tail -1
  grep -E "BLEU_4|CIDEr|RadGraph|CheXbert14_micro_F1|distinct" "$D/scores.log"
done
echo "ALL VARIANTS DONE ($(date +%H:%M))"
