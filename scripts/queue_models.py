"""E1 for the other model families: once a model's epoch-selection runs are done, pick the epochs with the best clean-dev
accuracy and queue the E1 arms (3 seeds) for it. Loops until every model is queued.

  queue_models.py --dataset cladder --models L3B L8B M3B M8B
  queue_models.py --dataset caugym --models L3B L8B M3B M8B --prefix 3_CH_E1
Epoch-selection runs: runs/p0_models/<dataset>_<model dir>_ep{1,2,3} (clean train, seed 20261005). The clean arm's
first seed with the selected epochs is the same job as that selection run, so its adapter is reused.
"""
import argparse, json, shutil, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

MODELS = {"L3B": ("Llama-3.2-3B-Instruct", "llama3-3B"), "L8B": ("Llama-3.1-8B-Instruct", "llama3-8B"),
          "M3B": ("Ministral-3-3B-Instruct-2512-text", "ministral3-3B"),
          "M8B": ("Ministral-3-8B-Instruct-2512-text", "ministral3-8B")}
ARMS = {"cladder": {"E1_M30_clean": "clean", "E1_M30_corrupted": "corrupted", "E1_M30_gptjudge": "B1",
                    "E1_M30_autodp_v2": "B4", "E1_M30_random_v2": "B5", "E2_M30_nofeedback": "CaDO-Fixed",
                    "E1_M30_cado_v2": "CaDO-Search"},
        "caugym": {f"CG_M30_d1k05_{k}": v for k, v in (("clean", "clean"), ("corrupted", "corrupted"),
                   ("gptjudge", "B1"), ("autodp_v2", "B4"), ("random_v2", "B5"), ("cado_fixed", "CaDO-Fixed"),
                   ("cado_v2", "CaDO-Search"))},
        "corr2cause": {f"C2C_M30_{k}": v for k, v in (("clean", "clean"), ("corrupted", "corrupted"),
                       ("gptjudge", "B1"), ("autodp_v2", "B4"), ("random_v2", "B5"), ("cado_fixed", "CaDO-Fixed"),
                       ("cado_v2", "CaDO-Search"))}}
CLEAN = {"cladder": "E1_M30_clean", "caugym": "CG_M30_d1k05_clean", "corr2cause": "C2C_M30_clean"}

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=sorted(ARMS), required=True)
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--prefix", default="3_9_E1")
ap.add_argument("--prefix_b", default="", help="queue prefix for the --b_arms (a later queue tier)")
ap.add_argument("--b_arms", nargs="*", default=[])
a = ap.parse_args()

todo = list(a.models)
while todo:
    for m in list(todo):
        mdir, rname = MODELS[m]
        runs = {e: Path(f"runs/p0_models/{a.dataset}_{mdir}_ep{e}") for e in (1, 2, 3)}
        if not all((r / "eval_dev" / "summary.json").exists() for r in runs.values()):
            continue
        dev = {e: json.load(open(r / "eval_dev" / "summary.json"))["accuracy"] for e, r in runs.items()}
        ep = max(dev, key=lambda e: (dev[e], -e))       # ties: fewer epochs
        print(f"[{time.strftime('%H:%M:%S')}] {m}: clean dev by epochs {dev} -> {ep}", flush=True)
        for arm in ARMS[a.dataset]:
            data = Path("runs/final") / arm / "data.jsonl"
            subprocess.run([".venv/bin/python", "-I", "scripts/queue_final.py", "--arm", arm, "--data", str(data),
                            "--models", m, "--test", "--prefix", a.prefix_b if arm in a.b_arms else a.prefix, "--epochs", f"{m}:{ep}", "--task", a.dataset], check=True,
                           stdout=subprocess.DEVNULL)
        src, dst = runs[ep], Path("runs/final") / CLEAN[a.dataset] / f"{rname}_s20261005"
        # reuse only when the selection run trained here (runs on 202 keep their adapters there)
        if (src / "adapter" / "adapter_config.json").exists() and not (dst / "adapter" / "adapter_config.json").exists():
            dst.mkdir(parents=True, exist_ok=True)
            for f in ("adapter", "train_summary.json", "train_log.jsonl", "eval_dev"):
                (shutil.copytree if (src / f).is_dir() else shutil.copy)(src / f, dst / f)
            json.dump({"adapter_from": str(src), "reason": "identical job: clean SFT data, recipe, epochs and seed"},
                      open(dst / "reuse.json", "w"))
        json.dump({"model": m, "epochs": ep, "clean_dev": dev}, open(Path("runs/p0_models") / f"{a.dataset}_{m}_selected.json", "w"))
        todo.remove(m)
    if todo:
        time.sleep(300)
subprocess.run(["bash", "scripts/ensure_runners.sh"])
print("QUEUE_MODELS_DONE", flush=True)
