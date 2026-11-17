"""Synthetic CauGym Formalizer data: (problem text -> schema JSON), balanced over the 7 query types.

The variable bank excludes every CauGym variable name (make_caugym_bank.py), so no CauGym problem reaches the
Formalizer's training text. Also writes the calibration set (synthetic problems with CauGym-C defects).
  make_formalizer_data_caugym.py [--n_train 8000] [--n_val 400] [--out data/derived/formalizer_caugym]
"""
import argparse, collections, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.caugym import cg_formalize_prompt
from cado.caugym_synth import TYPES, make_problem
from cado.data import write_jsonl
from cado.schema import dumps

ap = argparse.ArgumentParser()
ap.add_argument("--bank", default="data/derived/synth/caugym_bank.json")
ap.add_argument("--n_train", type=int, default=8000)
ap.add_argument("--n_val", type=int, default=400)
ap.add_argument("--seed", type=int, default=17)
ap.add_argument("--out", default="data/derived/formalizer_caugym")
a = ap.parse_args()

bank = json.load(open(a.bank))
rng = random.Random(a.seed)


def build(n, tag):
    out, i = [], 0
    while len(out) < n:
        qt = TYPES[i % len(TYPES)]
        i += 1
        ex = make_problem(rng, bank, qt)
        if ex:
            out.append({"id": f"{tag}-{len(out)}", "text": ex["text"], "schema": ex["schema"], "query_type": qt,
                        "answer": ex["label"], "label": ex["label"], "trivial": ex["trivial"],
                        "derivation": ex["derivation"]})
    return out


out = Path(a.out)
summary = {"bank": len(bank)}
for name, n in (("train", a.n_train), ("val", a.n_val)):
    rows = build(n, name)
    write_jsonl(out / f"{name}_examples.jsonl", rows)
    write_jsonl(out / f"{name}_sft.jsonl", [{"id": r["id"], "messages": [
        {"role": "user", "content": cg_formalize_prompt(r["text"])},
        {"role": "assistant", "content": dumps(r["schema"])}]} for r in rows])
    summary[name] = {"n": len(rows), "by_type": dict(collections.Counter(r["query_type"] for r in rows)),
                     "trivial": sum(r["trivial"] for r in rows)}
json.dump(summary, open(out / "summary.json", "w"), indent=1)
print(json.dumps(summary))
