#!/bin/bash
# E6 GPT cost accounting for CauGym / Corr2Cause (same as cost_cladder.sh): every GPT stage rerun with
# CADO_CACHE_ONLY=1 into runs/cost/<task>_<setting>.   cost_task.sh caugym M30_d1k05 | cost_task.sh corr2cause M30
set -uo pipefail
cd "$(dirname "$0")/.."
export CADO_CACHE_ONLY=1
PY=".venv/bin/python -I"
TASK=$1; S=$2
case $TASK in
  caugym) D=data/derived/caugym_c/$S; R=runs/cg/$S; CAL=data/derived/calibration_caugym ;;
  corr2cause) D=data/derived/corr2cause_c/$S; R=runs/c2c/$S; CAL=data/derived/calibration_c2c ;;
esac
O=runs/cost/${TASK}_$S; mkdir -p $O; F=$R/formalize
$PY scripts/run_verification.py --task $TASK --data $CAL/train.jsonl --formalizations $F/calibration_k3/formalizations.jsonl \
  --truth $CAL/truth.jsonl --backtranslate --crosscheck --out $O/verify_calibration > $O/verify_calibration.log 2>&1
$PY scripts/run_verification.py --task $TASK --data $D/train.jsonl --formalizations $F/setting_k3/formalizations.jsonl \
  --truth $D/truth.jsonl --backtranslate --crosscheck --out $O/verify_setting > $O/verify_setting.log 2>&1
for m in judge agreement; do $PY scripts/baseline_gpt.py $m --data $D/train.jsonl --out $O/b_$m > $O/b_$m.log 2>&1; done
$PY scripts/autodp_prepare.py --data $D/train.jsonl --out $O/b_autodp > $O/b_autodp.log 2>&1
if [ $TASK = caugym ]; then
  for tag in "set A" "set B" "pool"; do
    $PY scripts/make_caugym_bank.py --out "$O/bank_${tag// /_}.json" --tag "$tag" > "$O/bank_${tag// /_}.log" 2>&1
  done
fi
echo COST_${TASK}_DONE
