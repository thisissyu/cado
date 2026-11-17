"""Generation team for Corr2Cause, step 1: engine-made candidates (random DAG -> all stated relations -> hypothesis).

Decontamination: no candidate premise may equal a dev, test or robustness-test premise (Corr2Cause's test set has
only 21 distinct premises). Step 2 is the round trip (formalize.py --task corr2cause + filter_pool.py).
  build_pool_c2c.py --out data/derived/pool/corr2cause --per_type 700
"""
import argparse, collections, csv, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.corr2cause import make_problem, template
from cado.data import read_jsonl, write_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/derived/pool/corr2cause")
ap.add_argument("--per_type", type=int, default=700)
ap.add_argument("--seed", type=int, default=41)
a = ap.parse_args()
held = set()
for f in ("dev_all", "test_all", "test_paraphrased", "test_refactorized"):
    held |= {r["prompt"].split("\nHypothesis:")[0] for r in read_jsonl(f"data/derived/corr2cause_clean/{f}.jsonl")}
rng = random.Random(a.seed)
cands, c = [], collections.Counter()
TEMPLATES = {"parent": "parent", "child": "parent", "non-parent ancestor": "ancestor", "non-child descendant": "ancestor2",
             "has_collider": "collider", "has_confounder": "confounder"}
for tpl, kind in TEMPLATES.items():
    n = 0
    while n < a.per_type:
        ex = make_problem(rng, kind=kind)
        if not ex:
            continue
        if ex["text"].split("\nHypothesis:")[0] in held:
            c["decontaminated"] += 1
            continue
        cands.append({"id": f"gen-c2c-{tpl.replace(' ', '_')}-{n}", "prompt": ex["text"], "label": ex["label"],
                      "target": ex["derivation"], "query_type": template(ex["text"]) or tpl, "schema": ex["schema"], "answer": ex["label"]})
        n += 1
write_jsonl(Path(a.out) / "candidates.jsonl", cands)
print(json.dumps({"candidates": len(cands), **c, "yes_rate": round(sum(x["label"] == "yes" for x in cands) / len(cands), 3)}))
