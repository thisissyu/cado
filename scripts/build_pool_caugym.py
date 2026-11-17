"""Generation team for CauGym, step 1: candidates for the engine-verified pool.

The Explorer (GPT) proposes binary variables with value words (make_caugym_bank.py, a separate bank: no CauGym
name and no Formalizer-bank name); the engine samples a causal model, the numbers and the answer and writes the
problem in CauGym's format (caugym_synth.make_problem). Step 2 is the round trip (formalize.py --task caugym +
filter_pool.py).
  build_pool_caugym.py --bank data/derived/synth/caugym_pool_bank.json --out data/derived/pool/caugym --per_type 600
"""
import argparse, collections, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.caugym_synth import TYPES, make_problem
from cado.data import write_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--bank", required=True)
ap.add_argument("--out", default="data/derived/pool/caugym")
ap.add_argument("--per_type", type=int, default=600)
ap.add_argument("--seed", type=int, default=23)
a = ap.parse_args()

bank = json.load(open(a.bank))
rng = random.Random(a.seed)
cands = []
for qt in TYPES:
    n = 0
    while n < a.per_type:
        ex = make_problem(rng, bank, qt)
        if ex:
            cands.append({"id": f"gen-cg-{qt}-{n}", "prompt": ex["text"], "label": ex["label"], "target": ex["derivation"],
                          "query_type": qt, "schema": ex["schema"], "answer": ex["label"]})
            n += 1
write_jsonl(Path(a.out) / "candidates.jsonl", cands)
print(json.dumps({"candidates": len(cands), "by_type": dict(collections.Counter(c["query_type"] for c in cands)),
                  "bank": len(bank)}))
