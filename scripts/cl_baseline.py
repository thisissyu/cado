"""B6 Confident Learning (Northcutt et al., 2021; cleanlab): prune samples whose label the data itself contradicts.

  cl_baseline.py prepare --data D/train.jsonl --out B/cl [--folds 4]   writes fold files and queues GPU jobs
  cl_baseline.py finish  --data D/train.jsonl --out B/cl               prunes with cleanlab -> B/cl/train.jsonl
Out-of-sample p(yes) for every sample comes from K-fold cross-fitting: Qwen3-4B (proxy recipe) is trained on
K-1 folds and reads its answer probability on the held-out fold. Folds are stratified by label only; the
baseline sees no verifier output.
"""
import argparse, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.data import read_jsonl, sft_record, write_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["prepare", "finish"])
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--folds", type=int, default=4)
ap.add_argument("--seed", type=int, default=20261005)
ap.add_argument("--train_args", default="--lr 2e-4 --epochs 2 --bs 8")
ap.add_argument("--queue", default="queue/pending")
ap.add_argument("--prefix", default="01")
a = ap.parse_args()

data = read_jsonl(a.data)
out = Path(a.out)
fold_of = {}
rng = random.Random(a.seed)
# folds stratified by label; numeric labels (CauGym PN / PS) form one stratum: they are used for training the
# fold models but CL only judges yes/no labels
for lab in ("yes", "no", "value"):
    ids = sorted(r["id"] for r in data if (r["label"] if r["label"] in ("yes", "no") else "value") == lab)
    rng.shuffle(ids)
    for i, x in enumerate(ids):
        fold_of[x] = i % a.folds

if a.mode == "prepare":
    for k in range(a.folds):
        run = out / f"fold{k}"
        write_jsonl(run / "sft.jsonl", [sft_record(r) for r in data if fold_of[r["id"]] != k])
        write_jsonl(run / "heldout.jsonl", [r for r in data if fold_of[r["id"]] == k])
        tag = "_".join(out.parent.parent.parts[1:])          # e.g. runs/cg/M30 -> cg_M30 (unique per dataset)
        job = Path(a.queue) / f"{a.prefix}_cl_{tag}_{out.name}_fold{k}.sh"
        job.write_text("\n".join([
            "#!/bin/bash", "set -euo pipefail", 'CADO="$(cd "$(dirname "$0")/../.." && pwd)"', 'cd "$CADO"',
            'VLLM_PY="$HOME/.local/share/uv/tools/vllm/bin/python"', 'MODEL="$CADO/../models/Qwen3-4B"', f"RUN={run}",
            f'[ -f "$RUN/adapter/adapter_config.json" ] || .venv/bin/python -I scripts/train_sft.py --model "$MODEL" '
            f'--data "$RUN/sft.jsonl" --out "$RUN" {a.train_args} --seed {a.seed}',
            f'[ -f "$RUN/eval_heldout/summary.json" ] || "$VLLM_PY" -I scripts/eval_vllm.py --model "$MODEL" '
            f'--adapter "$RUN/adapter" --data "$RUN/heldout.jsonl" --out "$RUN/eval_heldout" --answer_probs',
            "echo JOB_OK", ""]))
        print(job)
else:
    import numpy as np
    from cleanlab.filter import find_label_issues
    p = {}
    for k in range(a.folds):
        for x in read_jsonl(out / f"fold{k}" / "eval_heldout" / "predictions.jsonl"):
            # no readable answer: fall back to the predicted label with low confidence, else uninformative
            p[x["id"]] = x["p_yes"] if x.get("p_yes") is not None else {"yes": 0.6, "no": 0.4}.get(x["pred"], 0.5)
    # p(yes) only matters for yes/no labels
    yn = [r for r in data if r["label"] in ("yes", "no")]
    labels = np.array([1 if r["label"] == "yes" else 0 for r in yn])
    probs = np.array([[1 - p[r["id"]], p[r["id"]]] for r in yn])
    issues = dict(zip((r["id"] for r in yn), find_label_issues(labels=labels, pred_probs=probs)))
    kept = [r for r in data if not issues.get(r["id"], False)]
    issues = np.array(list(issues.values()))
    write_jsonl(out / "train.jsonl", kept)
    json.dump({"input": len(data), "output": len(kept), "pruned": int(issues.sum()), "folds": a.folds,
               "missing_p_yes": sum(1 for k in range(a.folds) for x in read_jsonl(out / f"fold{k}/eval_heldout/predictions.jsonl")
                                    if x.get("p_yes") is None)},
              open(out / "summary.json", "w"), indent=1)
    print(open(out / "summary.json").read())
