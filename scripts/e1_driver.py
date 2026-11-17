"""E1 driver: run the main corrupt-then-repair comparison on one CLadder-C setting, end to end.

  e1_driver.py --setting M30 --formalizer runs/p2/formalizer_qwen3-8B --fmodel Qwen3-8B
Stages (each skips work whose outputs exist, so the driver can be restarted):
  1 formalize the setting (k=3), calibration set (k=3) and pool candidates (k=1)      [GPU queue]
  2 verification of calibration (tiers) and of the setting (+ GPT back-translation)    [CPU + GPT]
  3 generation pool round-trip filter                                                   [CPU]
  4 baselines: B1 GPT-Judge, B2 GPT-Agreement, B4 AutoDP annotations, B3 loss filter     [GPT, GPU]
  5 searches: CaDO, B5 random, B4 AutoDP (proxy jobs on both servers)                   [GPU queue]
  6 apply best strategies; freeze every arm; queue final runs with test evaluation      [GPU queue]
Needs CAUSAL_AGENT_API_KEY in the environment.
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--setting", required=True)
ap.add_argument("--formalizer", required=True, help="run dir with adapter/")
ap.add_argument("--fmodel", default="Qwen3-8B")
ap.add_argument("--rounds", type=int, default=5)
a = ap.parse_args()

S = a.setting
D = Path(f"data/derived/cladder_c/{S}")
R = Path(f"runs/e1/{S}")
R.mkdir(parents=True, exist_ok=True)
PY = ".venv/bin/python"
EA = "--max_num_seqs 64 --gpu_util 0.92" if "8B" in a.fmodel else "--max_num_seqs 128 --gpu_util 0.85"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sh(cmd):
    log(cmd)
    subprocess.run(cmd, shell=True, check=True)


def job(name, lines):
    p = Path("queue/pending") / f"{name}.sh"
    if not p.exists() and not Path("queue/done", p.name).exists() and not Path("queue/running", p.name).exists():
        p.write_text("\n".join(["#!/bin/bash", "set -euo pipefail", 'CADO="$(cd "$(dirname "$0")/../.." && pwd)"',
                                'cd "$CADO"', 'VLLM_PY="$HOME/.local/share/uv/tools/vllm/bin/python"'] + lines +
                               ["echo JOB_OK", ""]))
        log(f"queued {p.name}")


def wait_for(paths, what):
    while not all(Path(p).exists() for p in paths):
        failed = list(Path("queue/failed").glob(f"*{S}*"))
        if failed:
            raise SystemExit(f"failed jobs: {[f.name for f in failed]}")
        time.sleep(30)
    log(f"ready: {what}")


def formalize_job(name, data, out, k):
    job(name, [f'[ -f {out}/summary.json ] || "$VLLM_PY" -I scripts/formalize.py --model "$CADO/../models/{a.fmodel}" '
               f'--adapter {a.formalizer}/adapter --data {data} --out {out} --k {k} {EA}'])


subprocess.run(["bash", "scripts/ensure_runners.sh"])
# 1 formalization
F = R / "formalize"
formalize_job(f"01_e1_{S}_f_setting", D / "train.jsonl", F / "setting_k3", 3)
formalize_job(f"01_e1_{S}_f_calibration", "data/derived/calibration/train.jsonl", F / "calibration_k3", 3)
formalize_job(f"01_e1_{S}_f_pool", "data/derived/pool/cladder/candidates.jsonl", F / "pool_k1", 1)
formalize_job(f"01_e1_{S}_f_dev", "data/derived/cladder_clean/dev_all.jsonl", F / "dev_k1", 1)
wait_for([F / x / "summary.json" for x in ("setting_k3", "calibration_k3", "pool_k1", "dev_k1")], "formalizations")

# 2 verification
V = R / "verify"
if not (V / "calibration" / "summary.json").exists():
    sh(f"{PY} -I scripts/run_verification.py --data data/derived/calibration/train.jsonl "
       f"--formalizations {F}/calibration_k3/formalizations.jsonl --truth data/derived/calibration/truth.jsonl "
       f"--backtranslate --crosscheck --out {V}/calibration")
if not (V / "setting" / "summary.json").exists():
    sh(f"{PY} -I scripts/run_verification.py --data {D}/train.jsonl --formalizations {F}/setting_k3/formalizations.jsonl "
       f"--truth {D}/truth.jsonl --backtranslate --crosscheck --out {V}/setting")
if not (V / "setting_single" / "summary.json").exists():   # ablation: single formalization, no calibration
    sh(f"{PY} -I scripts/run_verification.py --data {D}/train.jsonl --formalizations {F}/setting_k3/formalizations.jsonl "
       f"--truth {D}/truth.jsonl --single --out {V}/setting_single")

# 3 pool
POOL = Path("data/derived/pool/cladder/pool.jsonl")
if not POOL.exists():
    sh(f"{PY} -I scripts/filter_pool.py --candidates data/derived/pool/cladder/candidates.jsonl "
       f"--formalizations {F}/pool_k1/formalizations.jsonl --train {D}/train.jsonl --out {POOL}")

# 4 + 5 baselines and searches, concurrently (GPT baselines, AutoDP preparation and searches overlap)
B = R / "baselines"
job(f"02_e1_{S}_b3_loss", [
    'MODEL="$CADO/../models/Qwen3-4B"', f"RUN={B}/loss_proxy",
    f'[ -f "$RUN/adapter/adapter_config.json" ] || .venv/bin/python -I scripts/train_sft.py --model "$MODEL" '
    f'--data {D}/sft_train.jsonl --out "$RUN" --lr 2e-4 --epochs 1 --bs 8',
    f'[ -f {B}/loss/summary.json ] || .venv/bin/python -I scripts/score_loss.py --model "$MODEL" --adapter "$RUN/adapter" '
    f'--data {D}/train.jsonl --out {B}/loss --drop 0.2'])
common = (f"--data {D}/train.jsonl --calibration {V}/calibration/summary.json --pool {POOL} "
          f"--rounds {a.rounds}")


def search_cmd(name, extra):
    return f"{PY} -I scripts/search.py --name {name} {common} {extra} > {R}/search_{name}.log 2>&1"


def search_done(name):
    p = Path(f"runs/search/{name}/search_log.json")
    return p.exists() and "best" in json.load(open(p)) and json.load(open(p)).get("finished")


gpt_steps = [f"{PY} -I scripts/baseline_gpt.py {m} --data {D}/train.jsonl --out {B}/{m} > {R}/b_{m}.log 2>&1"
             for m in ("judge", "agreement") if not (B / m / "summary.json").exists()]
if not (B / "autodp" / "summary.json").exists():
    gpt_steps.append(f"{PY} -I scripts/autodp_prepare.py --data {D}/train.jsonl --out {B}/autodp > {R}/b_autodp_prep.log 2>&1")
if not search_done(f"{S}_autodp"):
    gpt_steps.append(search_cmd(f"{S}_autodp", f"--verification {V}/setting/verification.jsonl --planner autodp "
                                f"--autodp_dir {B}/autodp"))
chains = {   # GPT-heavy baselines run one after another to stay within the API usage window
    "gpt_baselines": " && ".join(gpt_steps) or "true",
    "cado": search_cmd(f"{S}_cado", f"--verification {V}/setting/verification.jsonl --planner cado")
            if not search_done(f"{S}_cado") else "true",
    "random": search_cmd(f"{S}_random", f"--verification {V}/setting/verification.jsonl --planner random")
              if not search_done(f"{S}_random") else "true",
}
procs = {}
for name, cmd in chains.items():
    log(f"start {name}: {cmd}")
    procs[name] = subprocess.Popen(cmd, shell=True)
for name, p in procs.items():
    if p.wait() != 0:
        raise SystemExit(f"{name} failed")
log("baselines and searches finished")

# 6 final data per arm, then final runs
arms = {f"E1_{S}_clean": "data/derived/cladder_clean/train.jsonl",
        f"E1_{S}_corrupted": f"{D}/train.jsonl",
        f"E1_{S}_gptjudge": f"{B}/judge/train.jsonl",
        f"E1_{S}_gptagree": f"{B}/agreement/train.jsonl"}
wait_for([B / "loss" / "train.jsonl"], "loss filter")
arms[f"E1_{S}_lossfilter"] = f"{B}/loss/train.jsonl"
for name, tag, extra in ((f"{S}_cado", "ours", f"--verification {V}/setting/verification.jsonl --pool {POOL}"),
                         (f"{S}_random", "random", f"--verification {V}/setting/verification.jsonl --pool {POOL}"),
                         (f"{S}_autodp", "autodp", f"--autodp_dir {B}/autodp")):
    out = R / "final_data" / tag
    if not (out / "train.jsonl").exists():
        sh(f"{PY} -I scripts/apply_best.py --search_log runs/search/{name}/search_log.json --data {D}/train.jsonl "
           f"{extra} --out {out}")
    arms[f"E1_{S}_{tag}"] = str(out / "train.jsonl")
for arm, path in arms.items():
    sh(f"{PY} -I scripts/queue_final.py --arm {arm} --data {path} --test --prefix 3")
subprocess.run(["bash", "scripts/ensure_runners.sh"])
json.dump(arms, open(R / "arms.json", "w"), indent=1)
log("final runs queued")
