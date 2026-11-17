"""Synthetic Corr2Cause Formalizer data: (premise + hypothesis -> schema JSON) from random DAGs.

  make_formalizer_data_c2c.py [--n_train 8000] [--n_val 400] [--out data/derived/formalizer_c2c]
"""
import argparse, collections, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.corr2cause import c2c_formalize_prompt, make_problem
from cado.data import write_jsonl
from cado.schema import dumps

ap = argparse.ArgumentParser()
ap.add_argument("--n_train", type=int, default=8000)
ap.add_argument("--n_val", type=int, default=400)
ap.add_argument("--seed", type=int, default=31)
ap.add_argument("--out", default="data/derived/formalizer_c2c")
a = ap.parse_args()
rng = random.Random(a.seed)
out = Path(a.out)
summary = {}
for name, n in (("train", a.n_train), ("val", a.n_val)):
    rows = []
    while len(rows) < n:
        ex = make_problem(rng)
        if ex:
            rows.append({"id": f"{name}-{len(rows)}", "text": ex["text"], "schema": ex["schema"], "query_type": ex["query_type"],
                         "answer": ex["label"], "label": ex["label"]})
    write_jsonl(out / f"{name}_examples.jsonl", rows)
    write_jsonl(out / f"{name}_sft.jsonl", [{"id": r["id"], "messages": [
        {"role": "user", "content": c2c_formalize_prompt(r["text"])},
        {"role": "assistant", "content": dumps(r["schema"])}]} for r in rows])
    summary[name] = {"n": len(rows), "by_type": dict(collections.Counter(r["query_type"] for r in rows))}
json.dump(summary, open(out / "summary.json", "w"), indent=1)
print(json.dumps(summary))
