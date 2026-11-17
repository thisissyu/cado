"""Ablation A5 'unverified generation': the same generated questions, answered by GPT instead of the engine.

  relabel_generated.py --data ARM/train.jsonl --original D/train.jsonl --out OUT
Every record whose id is not in the original training data (i.e. a generated item) gets GPT's answer and
solution (low effort, as all per-sample calls), as an LLM-generated dataset without a verifier would.
Items without a parsable answer are dropped. Original records are unchanged.
"""
import argparse, collections, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.data import read_jsonl, write_jsonl
from cado.llm import LLM

PROMPT = ("{q}\n\nSolve this step by step, concisely. End with one final line: FINAL_ANSWER: yes or FINAL_ANSWER: no.")

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--original", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--cache", default="cache/llm.sqlite")
a = ap.parse_args()

orig = {r["id"] for r in read_jsonl(a.original)}
data = read_jsonl(a.data)
gen = {r["id"]: r for r in data if r["id"] not in orig}
llm = LLM(a.cache)
ids = sorted(gen)
outs = dict(zip(ids, llm.map([gen[i] for i in ids], lambda r: [{"role": "user", "content": PROMPT.format(q=r["prompt"])}],
                             effort="low")))
out, c = [], collections.Counter()
for r in data:
    if r["id"] in orig:
        out.append(r)
        continue
    o = outs.get(r["id"]) or ""
    m = re.findall(r"FINAL_ANSWER:\s*(yes|no)\b", o, re.I)
    if not m:
        c["dropped_no_answer"] += 1
        continue
    lab = m[-1].lower()
    c["agrees_with_engine" if lab == r["label"] else "disagrees_with_engine"] += 1
    sol = re.sub(r"\s*FINAL_ANSWER:\s*(yes|no)\b.*$", "", o.strip(), flags=re.I | re.S).strip()
    out.append({**r, "label": lab, "target": sol})
write_jsonl(Path(a.out) / "train.jsonl", out)
json.dump({"records": len(out), "generated_unique": len(gen), **c, "llm": llm.stats},
          open(Path(a.out) / "summary.json", "w"), indent=1)
print(open(Path(a.out) / "summary.json").read())
