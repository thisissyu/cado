"""Formalizations for a setting that shares rows with a base setting: base records for unchanged rows, new ones for
changed rows (the Formalizer and the checks are per-row computations, so identical rows share them).
  merge_formalizations.py --data D/train.jsonl --base_data B/train.jsonl --base F_base.jsonl --new F_new.jsonl [...] --out F.jsonl
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.data import read_jsonl, write_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--base_data", required=True)
ap.add_argument("--base", required=True)
ap.add_argument("--new", nargs="+", required=True, help="formalizations of changed rows (with the rows they read)")
ap.add_argument("--new_data", nargs="+", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
base_rows = {r["id"]: r for r in read_jsonl(a.base_data)}
base_f = {f["id"]: f for f in read_jsonl(a.base)}
new_f = {}
for fpath, dpath in zip(a.new, a.new_data):
    rows = {r["id"]: r["prompt"] for r in read_jsonl(dpath)}
    for f in read_jsonl(fpath):
        new_f[(f["id"], rows[f["id"]])] = f
out, n_base, n_new = [], 0, 0
for r in read_jsonl(a.data):
    if base_rows.get(r["id"], {}).get("prompt") == r["prompt"]:
        out.append(base_f[r["id"]]); n_base += 1
    else:
        out.append(new_f[(r["id"], r["prompt"])]); n_new += 1
write_jsonl(a.out, out)
print(json.dumps({"rows": len(out), "from_base": n_base, "new": n_new}))
