"""Ablation 'no engine': turn GPT-Judge decisions into verification records for the strategy search.

fix -> label_error with the judge's answer and rationale as the repair; drop -> unanswerable; keep -> consistent.
Query types (used only for stratified sampling and reporting) are taken from a verification file.
--judge_train (any task): a fix counts only if the GPT-Judge baseline applied it, i.e. its train.jsonl row has the
decision's label and target (CauGym fixes are numeric or JSON answers; record_from_llm already normalized them).
Without it, the CLadder rule: a fix counts if the answer is yes/no and a rationale is given.
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.data import read_jsonl, write_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--decisions", required=True)
ap.add_argument("--types_from", required=True, help="verification.jsonl providing query types")
ap.add_argument("--out", required=True)
ap.add_argument("--judge_train", help="GPT-Judge baseline train.jsonl (fixes it applied)")
a = ap.parse_args()
types = {v["id"]: v.get("query_type") for v in read_jsonl(a.types_from)}
applied = {r["id"]: (r["label"], r["target"]) for r in read_jsonl(a.judge_train)} if a.judge_train else None
out = []
for d in read_jsonl(a.decisions):
    v = {"id": d["id"], "query_type": types.get(d["id"]), "confidence": "high", "features": {}}
    ok = (applied.get(d["id"]) == (d.get("answer"), d.get("rationale")) if applied is not None
          else d.get("answer") in ("yes", "no") and d.get("rationale"))
    if d.get("decision") == "fix" and ok:
        v.update(verdict="label_error", repair={"label": d["answer"], "target": d["rationale"]})
    elif d.get("decision") == "drop":
        v.update(verdict="unanswerable")
    else:
        v.update(verdict="consistent")
    out.append(v)
write_jsonl(Path(a.out) / "verification.jsonl", out)
print(len(out))
