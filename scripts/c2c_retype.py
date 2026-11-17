"""Rewrite the query_type field of the stored Corr2Cause verification and pool files with corr2cause.template.

Gives the same field the fixed verify_c2c.py / build_pool_c2c.py write; every other field is unchanged.
Originals are kept under runs/c2c/M30/typefix/orig/.
  c2c_retype.py --data data/derived/corr2cause_c/M30/train.jsonl
"""
import argparse, collections, json, shutil, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.corr2cause import template
from cado.data import read_jsonl, write_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/derived/corr2cause_c/M30/train.jsonl")
ap.add_argument("--verification", default="runs/c2c/M30/verify/setting/verification.jsonl")
ap.add_argument("--pool", default="data/derived/pool/corr2cause/pool.jsonl")
ap.add_argument("--backup", default="runs/c2c/M30/typefix/orig")
a = ap.parse_args()
Path(a.backup).mkdir(parents=True, exist_ok=True)
prompts = {r["id"]: r["prompt"] for r in read_jsonl(a.data)}
report = {}
for name, path, text in (("verification", a.verification, lambda r: prompts[r["id"]]), ("pool", a.pool, lambda r: r["prompt"])):
    bak = Path(a.backup) / f"{name}.jsonl"
    if not bak.exists():
        shutil.copy(path, bak)
    rows, changed = read_jsonl(bak), collections.Counter()
    for r in rows:
        if "query_type" in r:
            new = template(text(r)) or r["query_type"]
            if new != r["query_type"]:
                changed[f"{r['query_type']} -> {new}"] += 1
            r["query_type"] = new
    write_jsonl(path, rows)
    report[name] = {"rows": len(rows), "types": dict(collections.Counter(r.get("query_type") for r in rows)),
                    "changed": dict(changed)}
json.dump(report, open(Path(a.backup).parent / "retype_summary.json", "w"), indent=1)
print(json.dumps(report, indent=1))
