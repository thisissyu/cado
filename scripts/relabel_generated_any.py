"""Ablation A5 'unverified generation' for CauGym and Corr2Cause: the same generated questions, answered by GPT.

  relabel_generated_any.py --data ARM/train.jsonl --original D/train.jsonl --out OUT
Same design as relabel_generated.py (CLadder, unchanged): every record whose id is not in the original training
data (a generated item) gets GPT's answer and solution (low effort, as all per-sample calls), as an LLM-generated
dataset without a verifier would. GPT sees the instruction the student models get (tasks.user_message); the target
keeps each dataset's answer format (Corr2Cause: solution + FINAL_ANSWER line added at training; CauGym: solution +
CauGym's answer JSON, via tasks.record_from_llm). Items without a usable answer are dropped. Originals unchanged.
"""
import argparse, collections, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.data import read_jsonl, write_jsonl
from cado.llm import LLM
from cado.tasks import _FA, cg_answers, record_from_llm, same_label, task_of, user_message

CG_SUFFIX = "\n\nSolve this step by step, concisely, then give the answer object as the last line."

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--original", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--cache", default="cache/llm.sqlite")
a = ap.parse_args()


def message(r):
    task = task_of(r["prompt"])
    if task == "cladder":
        raise SystemExit("CLadder: use relabel_generated.py (unchanged prompt)")
    text = user_message(r["prompt"]) + (CG_SUFFIX if task == "caugym" else "")
    return [{"role": "user", "content": text}]


def parse(r, o):
    """(label, target) from GPT's reply, or None."""
    if task_of(r["prompt"]) == "corr2cause":
        m = _FA.findall(o)
        if not m:
            return None
        sol = re.sub(r"\s*FINAL_ANSWER:\s*(yes|no)\b.*$", "", o.strip(), flags=re.I | re.S).strip()
        return (m[-1].lower(), sol) if sol else None
    if not cg_answers(o):
        return None
    last = o.strip().rfind("{")
    return record_from_llm(r["prompt"], o.strip()[:last].strip(), o.strip()[last:])


orig = {r["id"] for r in read_jsonl(a.original)}
data = read_jsonl(a.data)
gen = {r["id"]: r for r in data if r["id"] not in orig}
llm = LLM(a.cache)
ids = sorted(gen)
outs = dict(zip(ids, llm.map([gen[i] for i in ids], message, effort="low")))
out, c = [], collections.Counter()
for r in data:
    if r["id"] in orig:
        out.append(r)
        continue
    p = parse(r, outs.get(r["id"]) or "")
    if p is None:
        c["dropped_no_answer"] += 1
        continue
    lab, target = p
    c["agrees_with_engine" if same_label(lab, r["label"]) else "disagrees_with_engine"] += 1
    out.append({**r, "label": lab, "target": target})
write_jsonl(Path(a.out) / "train.jsonl", out)
json.dump({"records": len(out), "generated_unique": len(gen), **c, "llm": llm.stats},
          open(Path(a.out) / "summary.json", "w"), indent=1)
print(open(Path(a.out) / "summary.json").read())
