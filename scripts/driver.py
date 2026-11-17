"""Corrupt-then-repair driver for the new datasets (CauGym: Stage 2, Corr2Cause: Stage 3): the CLadder protocol of
e1_driver.py, end to end, restartable.

  driver.py --task caugym --setting M30 --epochs 2 [--until verify|baselines|arms]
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

TASKS = {   # per-dataset paths and scripts
    "caugym": dict(short="CG", data="data/derived/caugym_c", runs="runs/cg", clean="data/derived/caugym_clean",
                   formalizer="runs/p2/formalizer_caugym_qwen3-4B", calibration="data/derived/calibration_caugym",
                   pool="data/derived/pool/caugym", weak="runs/weak_teacher/caugym_qwen3-4b",
                   make="scripts/make_corrupted_caugym.py", planner_task="caugym"),
    "corr2cause": dict(short="C2C", data="data/derived/corr2cause_c", runs="runs/c2c", clean="data/derived/corr2cause_clean",
                       formalizer="runs/p2/formalizer_c2c_qwen3-4B", calibration="data/derived/calibration_c2c",
                       pool="data/derived/pool/corr2cause", weak="runs/weak_teacher/c2c_qwen3-4b",
                       make="scripts/make_corrupted_c2c.py", planner_task="cladder"),
}
ap = argparse.ArgumentParser()
ap.add_argument("--task", choices=sorted(TASKS), required=True)
ap.add_argument("--setting", default="M30")
ap.add_argument("--epochs", required=True, help="selected on clean dev, e.g. 2 or 4B:2,8B:1 (first value: proxy)")
ap.add_argument("--until", choices=["verify", "baselines", "arms"], default="arms")
a = ap.parse_args()
T = TASKS[a.task]
a.formalizer = T["formalizer"]

S = a.setting
D = Path(T["data"]) / S
R = Path(T["runs"]) / S
R.mkdir(parents=True, exist_ok=True)
PY = ".venv/bin/python -I"
DEV = f"{T['clean']}/dev_all.jsonl"
POOL = Path(T["pool"]) / "pool.jsonl"
EP4 = a.epochs.split(",")[0].split(":")[-1]
ML = " --max_len 3072" if a.task == "corr2cause" else ""   # Corr2Cause: 10 clean-train rows exceed 2,048 tokens
PROXY = f"--lr 2e-4 --epochs {EP4} --bs 8" + ML
X = T["short"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sh(cmd):
    log(cmd)
    subprocess.run(cmd, shell=True, check=True)


def sh_gpt(cmd, tries=12):
    """A GPT-heavy step: GPT baselines refuse to write when >1% of calls failed (e.g. the usage window ran out);
    answered calls are cached, so the step is simply re-run after a pause."""
    for t in range(tries):
        log(cmd + (f"  (attempt {t + 1})" if t else ""))
        if subprocess.run(cmd, shell=True).returncode == 0:
            return
        time.sleep(1800)
    raise SystemExit(f"failed {tries} times: {cmd}")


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
    wait_for([f"{T['weak']}/eval_train/summary.json"], "weak teacher")
    sh(f"{PY} {T['make']} --name {S} --sample_rate 0.30 --dist")
# 1 formalization
F = R / "formalize"
FA = f'--task {a.task} --model "$CADO/../models/Qwen3-4B" --adapter {a.formalizer}/adapter'
pre = "000_cg_c" if a.task == "caugym" else "2_c2c_c"
fjobs = {f"{pre}_{S}_f_setting": (D / "train.jsonl", F / "setting_k3", 3),
         f"{pre}_{S}_f_calibration": (f"{T['calibration']}/train.jsonl", F / "calibration_k3", 3),
         f"{pre}_{S}_f_pool": (f"{T['pool']}/candidates.jsonl", F / "pool_k1", 1)}
wait_for([f"{a.formalizer}/adapter/adapter_config.json", f"{T['pool']}/candidates.jsonl"],
         "Formalizer and pool candidates")
for name, (data, out, k) in fjobs.items():
    job(name, [f'[ -f {out}/summary.json ] || "$VLLM_PY" -I scripts/formalize.py {FA} --data {data} --out {out} --k {k}'])
subprocess.run(["bash", "scripts/ensure_runners.sh"])
wait_for([o / "summary.json" for _, o, _ in fjobs.values()], "formalizations", list(fjobs))
# 2 verification
V = R / "verify"
if not (V / "calibration" / "summary.json").exists():
    sh(f"{PY} scripts/run_verification.py --task {a.task} --data {T['calibration']}/train.jsonl "
       f"--formalizations {F}/calibration_k3/formalizations.jsonl --truth {T['calibration']}/truth.jsonl "
       f"--backtranslate --crosscheck --out {V}/calibration")
if not (V / "setting" / "summary.json").exists():
    sh(f"{PY} scripts/run_verification.py --task {a.task} --data {D}/train.jsonl --formalizations {F}/setting_k3/formalizations.jsonl "
       f"--truth {D}/truth.jsonl --backtranslate --crosscheck --out {V}/setting")
# 3 pool
if not POOL.exists():
    sh(f"{PY} scripts/filter_pool.py --candidates {T['pool']}/candidates.jsonl "
       f"--formalizations {F}/pool_k1/formalizations.jsonl --train {D}/train.jsonl --out {POOL} --task {a.task}")
if a.until == "verify":
    raise SystemExit(0)
# 4 baselines (GPT ones one after another, to stay within the usage window)
B = R / "baselines"
for m in ("judge", "agreement"):
    if not (B / m / "summary.json").exists():
        sh_gpt(f"{PY} scripts/baseline_gpt.py {m} --data {D}/train.jsonl --out {B}/{m}")
if not (B / "autodp" / "summary.json").exists():
    sh_gpt(f"{PY} scripts/autodp_prepare.py --data {D}/train.jsonl --out {B}/autodp")
job(f"02_{X.lower()}_{S}_b3_loss", [
    'MODEL="$CADO/../models/Qwen3-4B"', f"RUN={B}/loss_proxy",
    f'[ -f "$RUN/adapter/adapter_config.json" ] || .venv/bin/python -I scripts/train_sft.py --model "$MODEL" '
    f'--data {D}/sft_train.jsonl --out "$RUN" --lr 2e-4 --epochs 1 --bs 8{ML}',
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
          f"--metric accuracy_verified --min_margin 0.005 --task {T['planner_task']} --proxy_args '{PROXY}'")
searches = {f"{X}{S}_cado_v2": "--planner cado --patience 2",
            f"{X}{S}_random_v2": "--planner random --no_reflect --patience 5",
            f"{X}{S}_autodp_v2": f"--planner autodp --autodp_dir {B}/autodp --no_reflect --patience 5"}


def search_done(name):
    p = Path(f"runs/search/{name}/search_log.json")
    return p.exists() and json.load(open(p)).get("finished")


procs = {}
first = next(iter(searches))
for name, extra in searches.items():
    if search_done(name):
        continue
    if name != first:
        # the round-0 no-processing proxies are identical jobs in every search: copy the first search's results
        base = [Path(f"runs/search/{first}/r0_noproc_s{i}") for i in range(4)]
        wait_for([b / "eval_dev" / "summary.json" for b in base], f"{first} round-0 baselines")
        for b in base:
            dst = Path(f"runs/search/{name}") / b.name
            if not (dst / "eval_dev" / "summary.json").exists():
                # runs done on 202 only have their evaluation copied back
                sh(f"mkdir -p {dst} && cp -r {b}/eval_dev {dst}/ && {{ [ ! -f {b}/train_summary.json ] || cp {b}/train_summary.json {dst}/; }} && "
                   f"echo '{{\"copied_from\": \"{b}\", \"reason\": \"identical job\"}}' > {dst}/reuse.json")
    cmd = f"{PY} scripts/search.py --name {name} {common} {extra} > {R}/search_{name}.log 2>&1"
    log(cmd)
    procs[name] = subprocess.Popen(cmd, shell=True)
for name, p in procs.items():
    if p.wait() != 0:
        raise SystemExit(f"search {name} failed")
# 6 arms
wait_for([B / "loss" / "train.jsonl"], "loss filter", [f"02_{X.lower()}_{S}_b3_loss"])
wait_for([B / "cl" / f"fold{k}" / "eval_heldout" / "summary.json" for k in range(4)], "CL folds",
         [f"01_cl_{X.lower()}_{S}_cl_fold{k}" for k in range(4)])
if not (B / "cl" / "train.jsonl").exists():
    sh(f"{PY} scripts/cl_baseline.py finish --data {D}/train.jsonl --out {B}/cl")
arms = {f"{X}_{S}_clean": f"{T['clean']}/train.jsonl", f"{X}_{S}_corrupted": f"{D}/train.jsonl",
        f"{X}_{S}_gptjudge": f"{B}/judge/train.jsonl", f"{X}_{S}_gptagree": f"{B}/agreement/train.jsonl",
        f"{X}_{S}_lossfilter": f"{B}/loss/train.jsonl", f"{X}_{S}_cl": f"{B}/cl/train.jsonl",
        f"{X}_{S}_cado_fixed": f"{FD}/cado_fixed/train.jsonl"}
for name, tag, extra in ((f"{X}{S}_cado_v2", "cado_v2", f"--verification {V}/setting/verification.jsonl --pool {POOL}"),
                         (f"{X}{S}_random_v2", "random_v2", f"--verification {V}/setting/verification.jsonl --pool {POOL}"),
                         (f"{X}{S}_autodp_v2", "autodp_v2", f"--autodp_dir {B}/autodp")):
    out = FD / tag
    if not (out / "train.jsonl").exists():
        sh(f"{PY} scripts/apply_best.py --search_log runs/search/{name}/search_log.json --data {D}/train.jsonl "
           f"{extra} --out {out}")
    arms[f"{X}_{S}_{tag}"] = str(out / "train.jsonl")
for arm, path in arms.items():
    sh(f"{PY} scripts/queue_final.py --task {a.task} --arm {arm} --data {path} --test --prefix 3_{X} "
       f"--epochs {a.epochs}")
    sh(f"{PY} scripts/data_quality.py --name {arm} --processed {path} --truth {D}/truth.jsonl "
       f"> runs/final/{arm}/data_quality.json || true")
subprocess.run(["bash", "scripts/ensure_runners.sh"])
json.dump(arms, open(R / "arms.json", "w"), indent=1)
log("final runs queued")
