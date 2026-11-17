"""Generation team, step 2: keep generated questions that survive the round trip.

A candidate is kept if the Formalizer, reading only its text, yields a schema whose engine
answer equals the intended answer and whose numbers are grounded in the text; near-duplicates
of the training data are removed. Corr2Cause premises are templated (every prompt shares most 8-grams with the
training set), so there "grounded" means the schema states as many relations as the text, and a duplicate is the
same problem (variables, stated relations and hypothesis).
"""
import argparse, collections, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.data import read_jsonl, write_jsonl
from cado.tasks import same_label
from cado.verify import grounding

ap = argparse.ArgumentParser()
ap.add_argument("--candidates", required=True)
ap.add_argument("--formalizations", required=True)
ap.add_argument("--train", required=True, help="training data to de-duplicate against")
ap.add_argument("--out", required=True)
ap.add_argument("--task", choices=["cladder", "caugym", "corr2cause"], default="cladder")
a = ap.parse_args()
C2C = a.task == "corr2cause"
if C2C:
    from cado.corr2cause import c2c_canonical, parse, to_schema
    from cado.verify_c2c import grounding  # noqa: F811


def shingles(t, n=8):
    w = re.sub(r"\d+%?", "#", t.lower()).split()
    return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def problem(t):
    return c2c_canonical(to_schema(parse(t)))


forms = {f["id"]: f for f in read_jsonl(a.formalizations)}
train_sh = set()
for r in read_jsonl(a.train):
    if C2C:
        train_sh.add(problem(r["prompt"]))
    else:
        train_sh |= shingles(r["prompt"])
kept, stats = [], collections.Counter()
for c in read_jsonl(a.candidates):
    f = forms.get(c["id"])
    s = f["samples"][0] if f else None
    if not s or s["schema"] is None or not same_label(s["answer"], c["answer"]):
        stats["round_trip_failed"] += 1
        continue
    if not grounding(c["prompt"], s["schema"])["numbers_match"]:
        stats["not_grounded"] += 1
        continue
    if C2C:
        dup = problem(c["prompt"]) in train_sh
    else:
        sh = shingles(c["prompt"])
        dup = sh and len(sh & train_sh) / len(sh) > 0.8
    if dup:
        stats["near_duplicate"] += 1
        continue
    kept.append({k: c[k] for k in ("id", "prompt", "label", "target", "query_type")})
    stats["kept_" + c["query_type"]] += 1
write_jsonl(a.out, kept)
print(json.dumps({"kept": len(kept), **stats}))
