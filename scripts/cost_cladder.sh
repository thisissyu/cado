#!/bin/bash
# E6 GPT cost accounting for CLadder M30: rerun every GPT stage with CADO_CACHE_ONLY=1 (no endpoint calls, no key);
# each stage's llm stats then hold the tokens and latency of the cached answers it uses. Outputs go to runs/cost/.
set -uo pipefail
cd "$(dirname "$0")/.."
export CADO_CACHE_ONLY=1
PY=".venv/bin/python -I"
O=runs/cost/cladder_M30; mkdir -p $O
D=data/derived/cladder_c/M30; F=runs/e1/M30/formalize
$PY scripts/run_verification.py --data data/derived/calibration/train.jsonl --formalizations $F/calibration_k3/formalizations.jsonl \
  --truth data/derived/calibration/truth.jsonl --backtranslate --crosscheck --out $O/verify_calibration > $O/verify_calibration.log 2>&1
$PY scripts/run_verification.py --data $D/train.jsonl --formalizations $F/setting_k3/formalizations.jsonl \
  --truth $D/truth.jsonl --backtranslate --crosscheck --out $O/verify_setting > $O/verify_setting.log 2>&1
for m in judge agreement; do $PY scripts/baseline_gpt.py $m --data $D/train.jsonl --out $O/b_$m > $O/b_$m.log 2>&1; done
$PY scripts/autodp_prepare.py --data $D/train.jsonl --out $O/b_autodp > $O/b_autodp.log 2>&1
$PY scripts/build_pool.py --out $O/pool --per_type 300 > $O/pool.log 2>&1
echo COST_CLADDER_DONE
