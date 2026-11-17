"""Write a queue job: optional LoRA training followed by vLLM evaluations.

Example:
  make_job.py queue/pending 010_p0_lr2e-4 --run runs/p0/lr2e-4 --model Qwen3-4B \
      --train data/derived/sft/clean_train.jsonl --train_args "--lr 2e-4 --epochs 1 --bs 8" \
      --eval dev=data/derived/cladder_clean/dev_all.jsonl
Paths are relative to the cado directory; jobs run on either server.
"""
import argparse, shlex
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("queue")
ap.add_argument("name")
ap.add_argument("--run", required=True)
ap.add_argument("--model", default="Qwen3-4B")
ap.add_argument("--train", default="")
ap.add_argument("--train_args", default="")
ap.add_argument("--eval", action="append", default=[], help="name=path")
ap.add_argument("--eval_args", default="")
ap.add_argument("--no_adapter", action="store_true", help="evaluate the base model")
a = ap.parse_args()

lines = ["#!/bin/bash", "set -euo pipefail",
         'CADO="$(cd "$(dirname "$0")/../.." && pwd)"', 'cd "$CADO"',
         'VLLM_PY="$HOME/.local/share/uv/tools/vllm/bin/python"',
         f'MODEL="$CADO/../models/{a.model}"', f"RUN={shlex.quote(a.run)}", 'mkdir -p "$RUN"']
if a.train:
    lines.append(f'[ -f "$RUN/adapter/adapter_config.json" ] || .venv/bin/python -I scripts/train_sft.py '
                 f'--model "$MODEL" --data {shlex.quote(a.train)} --out "$RUN" {a.train_args}')
adapter = "" if (a.no_adapter or not a.train) else '--adapter "$RUN/adapter"'
for e in a.eval:
    name, path = e.split("=", 1)
    lines.append(f'[ -f "$RUN/eval_{name}/summary.json" ] || "$VLLM_PY" -I scripts/eval_vllm.py --model "$MODEL" '
                 f'{adapter} --data {shlex.quote(path)} --out "$RUN/eval_{name}" {a.eval_args}')
lines.append('echo JOB_OK')
p = Path(a.queue) / f"{a.name}.sh"
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text("\n".join(lines) + "\n")
print(p)
