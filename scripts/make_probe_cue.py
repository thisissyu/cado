"""Shortcut probe for the planted cue (defect D3): clean test items of the D3 query types with the cue sentence
inserted before the question, exactly where make_corrupted.py puts it. A model that learned the shortcut (cue ->
"yes") loses accuracy on the probe's "no" items relative to the same items without the cue.

  make_probe_cue.py --setting data/derived/cladder_c/M30 --test data/derived/cladder_clean/test_all.jsonl \
      --out data/derived/probes/cladder_M30_cue/test_cue.jsonl
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.cladder import question_sentence
from cado.corrupt import CUE
from cado.data import read_jsonl, write_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--setting", required=True)
ap.add_argument("--test", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
types = json.load(open(Path(a.setting) / "summary.json"))["config"]["d3_types"]
rows = []
for r in read_jsonl(a.test):
    if r["query_type"] not in types:
        continue
    q = question_sentence(r["prompt"])
    cut = len(r["prompt"].rstrip()) - len(q)
    rows.append({**r, "prompt": r["prompt"][:cut] + CUE + " " + r["prompt"][cut:]})
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
write_jsonl(a.out, rows)
print(json.dumps({"types": types, "rows": len(rows), "no": sum(r["label"] == "no" for r in rows)}))
