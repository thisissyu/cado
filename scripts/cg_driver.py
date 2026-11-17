"""CauGym-C driver (Stage 2): the CLadder protocol of e1_driver.py on CauGym, end to end, restartable.

  cg_driver.py --setting M30 --epochs 2 [--until verify|baselines|arms]
Stages (each skips work whose outputs exist):
  0 build CauGym-C (needs the weak-teacher run) and its SFT file                                    [CPU]
  1 formalize the setting (k=3), the calibration set (k=3), pool candidates (k=1)                    [GPU queue]
  2 verification of the calibration set and of the setting (+ GPT back-translation, cross-check)     [CPU + GPT]
  3 pool round-trip filter                                                                          [CPU]
  4 baselines: B1 GPT-Judge, B2 GPT-Agreement, B4 AutoDP annotations (one after another), B3 loss,
    B6 Confident Learning                                                                           [GPT, GPU]
  5 CaDO-Fixed; searches with proxy v2: CaDO-Search, B5 random, B4 AutoDP                            [GPU queue]
  6 freeze every arm; queue final runs (Qwen3-4B / 8B x 3 seeds; dev, base test, robustness tests)  [GPU queue]
Needs CAUSAL_AGENT_API_KEY in the environment.
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--setting", default="M30")
ap.add_argument("--epochs", type=int, required=True, help="selected on clean dev (runs/p0_caugym)")
ap.add_argument("--formalizer", default="runs/p2/formalizer_caugym_qwen3-4B")
ap.add_argument("--until", choices=["verify", "baselines", "arms"], default="arms")
a = ap.parse_args()

S = a.setting
D = Path(f"data/derived/caugym_c/{S}")
R = Path(f"runs/cg/{S}")
R.mkdir(parents=True, exist_ok=True)
PY = ".venv/bin/python -I"
DEV = "data/derived/caugym_clean/dev_all.jsonl"
POOL = Path("data/derived/pool/caugym/pool.jsonl")
PROXY = f"--lr 2e-4 --epochs {a.epochs} --bs 8"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sh(cmd):
    log(cmd)
    subprocess.run(cmd, shell=True, check=True)


def job(name, lines):
    p = Path("queue/pending") / f"{name}.sh"
    if not any(Path("queue", d, p.name).exists() for d in ("pending", "running", "done")):
        p.write_text("\n".join(["#!/bin/bash", "set -euo pipefail", 'CADO="$(cd "$(dirname "$0")/../.." && pwd)"',
                                'cd "$CADO"', 'VLLM_PY="$HOME/.local/share/uv/tools/vllm/bin/python"'] + lines +
                               ["echo JOB_OK", ""]))
        log(f"queued {p.name}")


def wait_for(paths, what, jobs=()):
    while not all(Path(p).exists() for p in paths):
        failed = [j for j in jobs if Path("queue/failed", j + ".sh").exists()]
        if failed:
            raise SystemExit(f"failed jobs: {failed}")
        time.sleep(30)
    log(f"ready: {what}")


subprocess.run(["bash", "scripts/ensure_runners.sh"])
# 0 the setting
if not (D / "summary.json").exists():
    wait_for(["runs/weak_teacher/caugym_qwen3-4b/eval_train/summary.json"], "weak teacher")
    sh(f"{PY} scripts/make_corrupted_caugym.py --name {S} --sample_rate 0.30 --dist")
# 1 formalization
F = R / "formalize"
FA = f'--task caugym --model "$CADO/../models/Qwen3-4B" --adapter {a.formalizer}/adapter'
fjobs = {f"000_cg_c_{S}_f_setting": (D / "train.jsonl", F / "setting_k3", 3),
         f"000_cg_c_{S}_f_calibration": ("data/derived/calibration_caugym/train.jsonl", F / "calibration_k3", 3),
         f"000_cg_c_{S}_f_pool": ("data/derived/pool/caugym/candidates.jsonl", F / "pool_k1", 1)}
wait_for([f"{a.formalizer}/adapter/adapter_config.json", "data/derived/pool/caugym/candidates.jsonl"],
         "Formalizer and pool candidates")
for name, (data, out, k) in fjobs.items():
    job(name, [f'[ -f {out}/summary.json ] || "$VLLM_PY" -I scripts/formalize.py {FA} --data {data} --out {out} --k {k}'])
subprocess.run(["bash", "scripts/ensure_runners.sh"])
wait_for([o / "summary.json" for _, o, _ in fjobs.values()], "formalizations", list(fjobs))
# 2 verification
V = R / "verify"
if not (V / "calibration" / "summary.json").exists():
    sh(f"{PY} scripts/run_verification.py --task caugym --data data/derived/calibration_caugym/train.jsonl "
       f"--formalizations {F}/calibration_k3/formalizations.jsonl --truth data/derived/calibration_caugym/truth.jsonl "
       f"--backtranslate --crosscheck --out {V}/calibration")
if not (V / "setting" / "summary.json").exists():
    sh(f"{PY} scripts/run_verification.py --task caugym --data {D}/train.jsonl --formalizations {F}/setting_k3/formalizations.jsonl "
       f"--truth {D}/truth.jsonl --backtranslate --crosscheck --out {V}/setting")
# 3 pool
if not POOL.exists():
    sh(f"{PY} scripts/filter_pool.py --candidates data/derived/pool/caugym/candidates.jsonl "
       f"--formalizations {F}/pool_k1/formalizations.jsonl --train {D}/train.jsonl --out {POOL}")
if a.until == "verify":
    raise SystemExit(0)
# 4 baselines (GPT ones one after another, to stay within the usage window)
B = R / "baselines"
for m in ("judge", "agreement"):
    if not (B / m / "summary.json").exists():
        sh(f"{PY} scripts/baseline_gpt.py {m} --data {D}/train.jsonl --out {B}/{m}")
if not (B / "autodp" / "summary.json").exists():
    sh(f"{PY} scripts/autodp_prepare.py --data {D}/train.jsonl --out {B}/autodp")
job(f"02_cg_{S}_b3_loss", [
    'MODEL="$CADO/../models/Qwen3-4B"', f"RUN={B}/loss_proxy",
    f'[ -f "$RUN/adapter/adapter_config.json" ] || .venv/bin/python -I scripts/train_sft.py --model "$MODEL" '
    f'--data {D}/sft_train.jsonl --out "$RUN" --lr 2e-4 --epochs 1 --bs 8',
    f'[ -f {B}/loss/summary.json ] || .venv/bin/python -I scripts/score_loss.py --model "$MODEL" --adapter "$RUN/adapter" '
    f'--data {D}/train.jsonl --out {B}/loss --drop 0.2'])
if not (B / "cl" / "fold0" / "heldout.jsonl").exists():
    sh(f"{PY} scripts/cl_baseline.py prepare --data {D}/train.jsonl --out {B}/cl --train_args '{PROXY}' --prefix 01")
if a.until == "baselines":
    raise SystemExit(0)
# 5 CaDO-Fixed and searches (proxy v2)
FD = R / "final_data"
if not (FD / "cado_fixed" / "train.jsonl").exists():
    sh(f"{PY} scripts/fixed_strategy.py --data {D}/train.jsonl --verification {V}/setting/verification.jsonl "
       f"--pool {POOL} --dev {DEV} --out {FD}/cado_fixed")
common = (f"--data {D}/train.jsonl --verification {V}/setting/verification.jsonl --calibration {V}/calibration/summary.json "
          f"--pool {POOL} --dev {DEV} --rounds 5 --k 4 --ratio 0.5 --seeds_per_strategy 2 "
          f"--metric accuracy_verified --min_margin 0.005 --task caugym --proxy_args '{PROXY}'")
searches = {f"CG{S}_cado_v2": "--planner cado --patience 2",
            f"CG{S}_random_v2": "--planner random --no_reflect --patience 5",
            f"CG{S}_autodp_v2": f"--planner autodp --autodp_dir {B}/autodp --no_reflect --patience 5"}


def search_done(name):
    p = Path(f"runs/search/{name}/search_log.json")
    return p.exists() and json.load(open(p)).get("finished")


procs = {}
for name, extra in searches.items():
    if not search_done(name):
        cmd = f"{PY} scripts/search.py --name {name} {common} {extra} > {R}/search_{name}.log 2>&1"
        log(cmd)
        procs[name] = subprocess.Popen(cmd, shell=True)
        time.sleep(60)     # the searches share their round-0 baselines (identical jobs): let the first submit them
for name, p in procs.items():
    if p.wait() != 0:
        raise SystemExit(f"search {name} failed")
# 6 arms
wait_for([B / "loss" / "train.jsonl"], "loss filter", [f"02_cg_{S}_b3_loss"])
wait_for([B / "cl" / f"fold{k}" / "eval_heldout" / "summary.json" for k in range(4)], "CL folds",
         [f"01_cl_{S}_cl_fold{k}" for k in range(4)])
if not (B / "cl" / "train.jsonl").exists():
    sh(f"{PY} scripts/cl_baseline.py finish --data {D}/train.jsonl --out {B}/cl")
arms = {f"CG_{S}_clean": "data/derived/caugym_clean/train.jsonl", f"CG_{S}_corrupted": f"{D}/train.jsonl",
        f"CG_{S}_gptjudge": f"{B}/judge/train.jsonl", f"CG_{S}_gptagree": f"{B}/agreement/train.jsonl",
        f"CG_{S}_lossfilter": f"{B}/loss/train.jsonl", f"CG_{S}_cl": f"{B}/cl/train.jsonl",
        f"CG_{S}_cado_fixed": f"{FD}/cado_fixed/train.jsonl"}
for name, tag, extra in ((f"CG{S}_cado_v2", "cado_v2", f"--verification {V}/setting/verification.jsonl --pool {POOL}"),
                         (f"CG{S}_random_v2", "random_v2", f"--verification {V}/setting/verification.jsonl --pool {POOL}"),
                         (f"CG{S}_autodp_v2", "autodp_v2", f"--autodp_dir {B}/autodp")):
    out = FD / tag
    if not (out / "train.jsonl").exists():
        sh(f"{PY} scripts/apply_best.py --search_log runs/search/{name}/search_log.json --data {D}/train.jsonl "
           f"{extra} --out {out}")
    arms[f"CG_{S}_{tag}"] = str(out / "train.jsonl")
for arm, path in arms.items():
    sh(f"{PY} scripts/queue_final.py --task caugym --arm {arm} --data {path} --test --prefix 3_CG "
       f"--epochs {a.epochs}")
    sh(f"{PY} scripts/data_quality.py --name {arm} --processed {path} --truth {D}/truth.jsonl "
       f"> runs/final/{arm}/data_quality.json || true")
subprocess.run(["bash", "scripts/ensure_runners.sh"])
json.dump(arms, open(R / "arms.json", "w"), indent=1)
log("final runs queued")
