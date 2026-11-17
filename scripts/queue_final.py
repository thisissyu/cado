"""Freeze an arm's final training data and queue its final runs (models x seeds; dev, test, CounterBench).

  queue_final.py --arm E1_M30_ours --data path/to/train.jsonl [--models 4B 8B] [--seeds 3] [--test]
The data file is copied into runs/final/<arm>/data.jsonl with its SHA-256; test evaluations are only
queued with --test (after the data and recipe are frozen).
"""
import argparse, json, shutil, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.data import read_jsonl, sft_record, sha256_file, write_jsonl

SEEDS = [20261005 + i for i in range(10)]     # the first 3 are the original seeds
# P0: 2 epochs beat 1 epoch on clean data (dev 93.98% vs 92.28%; NIE 100% vs 58.7%)
RECIPE = {"4B": ("--lr 2e-4 --epochs 2 --bs 8", "--max_num_seqs 128 --gpu_util 0.85"),
          "8B": ("--lr 2e-4 --epochs 2 --bs 4 --grad_accum 2", "--max_num_seqs 64 --gpu_util 0.92")}
# key -> (model directory, run-name prefix, recipe size class); Qwen keys keep their original run names
MODELS = {"4B": ("Qwen3-4B", "qwen3-4B", "4B"), "8B": ("Qwen3-8B", "qwen3-8B", "8B"),
          "L3B": ("Llama-3.2-3B-Instruct", "llama3-3B", "4B"), "L8B": ("Llama-3.1-8B-Instruct", "llama3-8B", "8B"),
          "M3B": ("Ministral-3-3B-Instruct-2512-text", "ministral3-3B", "4B"),   # text-only copies (models/make_text_only.py)
          "M8B": ("Ministral-3-8B-Instruct-2512-text", "ministral3-8B", "8B")}
# Ministral 3 has no fused (Liger) loss: smaller micro-batches, same effective batch of 8
BATCH = {"M3B": ("--bs 8", "--bs 2 --grad_accum 4"), "M8B": ("--bs 4 --grad_accum 2", "--bs 1 --grad_accum 8")}
EVALS = {"dev": "data/derived/cladder_clean/dev_all.jsonl", "test": "data/derived/cladder_clean/test_all.jsonl",
         "counterbench": "data/counterbench/all.jsonl"}
CG = "data/derived/caugym_clean"
EVALS_CAUGYM = {"dev": f"{CG}/dev_all.jsonl", "test": f"{CG}/test_base.jsonl",
                **{f"test_{n}": f"{CG}/test_{n}.jsonl" for n in ("rephrased", "omitted", "deconfounding", "redundant")}}

ap = argparse.ArgumentParser()
ap.add_argument("--arm", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--models", nargs="+", default=["4B", "8B"])
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--seed_start", type=int, default=0, help="queue only seeds from this index (extra seeds)")
ap.add_argument("--test", action="store_true")
ap.add_argument("--queue", default="queue/pending")
ap.add_argument("--prefix", default="2")
ap.add_argument("--task", choices=["cladder", "caugym", "corr2cause"], default="cladder")
ap.add_argument("--epochs", default="", help="override the recipe's epochs: N, or per model e.g. 4B:2,8B:1")
a = ap.parse_args()
per = (dict(x.split(":") for x in a.epochs.split(",")) if ":" in a.epochs else {m: a.epochs for m in MODELS}) \
    if a.epochs else {}
if a.task == "caugym":
    EVALS = EVALS_CAUGYM
if a.task == "corr2cause":
    C2 = "data/derived/corr2cause_clean"
    EVALS = {"dev": f"{C2}/dev_all.jsonl", "test": f"{C2}/test_all.jsonl",
             "test_paraphrased": f"{C2}/test_paraphrased.jsonl", "test_refactorized": f"{C2}/test_refactorized.jsonl"}

root = Path("runs/final") / a.arm
root.mkdir(parents=True, exist_ok=True)
frozen = root / "data.jsonl"
if not frozen.exists():
    shutil.copy(a.data, frozen)
digest = sha256_file(frozen)
if not (root / "sft.jsonl").exists():      # never rewrite a file that queued or running jobs may be reading
    write_jsonl(root / "sft.jsonl.tmp", [sft_record(r) for r in read_jsonl(frozen)])
    (root / "sft.jsonl.tmp").rename(root / "sft.jsonl")
if not (root / "frozen.json").exists():
    json.dump({"source": a.data, "sha256": digest, "records": sum(1 for _ in open(frozen))}, open(root / "frozen.json", "w"), indent=1)
evals = ["dev"] + ([e for e in EVALS if e != "dev"] if a.test else [])
for m in a.models:
    mdir, rname, size = MODELS[m]
    targs, eargs = RECIPE[size]
    if m in per:
        targs = targs.replace("--epochs 2", f"--epochs {per[m]}")
    if m in BATCH:
        targs = targs.replace(*BATCH[m])
    if a.task == "corr2cause":     # 10 clean-train rows exceed 2,048 tokens (max 2,607); Ministral tokenizer: up to 3,137
        targs += " --max_len 4096" if m in ("M3B", "M8B") else " --max_len 3072"
    if a.task == "caugym" and m in ("M3B", "M8B"):   # Ministral tokenizer: 27-109 rows per arm exceed 2,048 tokens (max 2,416)
        targs += " --max_len 3072"
    # Corr2Cause 8B: LoRA backward fragments past 24 GB on the longer rows; allocator setting only (PROGRESS 10-26)
    alloc = "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True " if a.task == "corr2cause" and size == "8B" else ""
    for seed in SEEDS[a.seed_start:a.seeds]:
        run = root / f"{rname}_s{seed}"
        lines = ["#!/bin/bash", "set -euo pipefail", 'CADO="$(cd "$(dirname "$0")/../.." && pwd)"', 'cd "$CADO"',
                 'VLLM_PY="$HOME/.local/share/uv/tools/vllm/bin/python"', f'MODEL="$CADO/../models/{mdir}"',
                 f"RUN={run}",
                 f'[ -f "$RUN/adapter/adapter_config.json" ] || {alloc}.venv/bin/python -I scripts/train_sft.py --model "$MODEL" '
                 f'--data {root}/sft.jsonl --out "$RUN" {targs} --seed {seed}']
        for e in evals:
            lines.append(f'[ -f "$RUN/eval_{e}/summary.json" ] || "$VLLM_PY" -I scripts/eval_vllm.py --model "$MODEL" '
                         f'--adapter "$RUN/adapter" --data {EVALS[e]} --out "$RUN/eval_{e}" {eargs}')
        lines.append("echo JOB_OK")
        job = Path(a.queue) / f"{a.prefix}_{a.arm}_{m}_s{seed}.sh"
        job.write_text("\n".join(lines) + "\n")
        print(job)
