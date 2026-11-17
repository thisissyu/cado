"""Data quality of a processed CLadder-C dataset against the hidden ground truth.

  data_quality.py --processed ARM/train.jsonl --truth D/truth.jsonl [--name ARM]
Per original sample (matched by id): kept or removed; if kept, whether its label is right for its (possibly
edited) question. Samples with new ids are counted as added (generated).
"""
import argparse, collections, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.data import read_jsonl
from cado.tasks import last_prob, same_label, task_of

ap = argparse.ArgumentParser()
ap.add_argument("--processed", required=True)
ap.add_argument("--truth", required=True)
ap.add_argument("--name", default="")
a = ap.parse_args()

truth = {t["id"]: t for t in read_jsonl(a.truth)}
proc = read_jsonl(a.processed)
seen = collections.Counter(r["id"] for r in proc)
c = collections.Counter()
for tid, t in truth.items():
    defect = bool([d for d in t["defects"] if d != "D3"])
    kept = [r for r in proc if r["id"] == tid][:1] if seen[tid] else []
    if not kept:
        c["removed_defective" if defect else "removed_clean"] += 1
        continue
    r = kept[0]
    ok = t["truth_label"] is not None and same_label(r["label"], t["truth_label"])
    if task_of(r["prompt"]) == "caugym":   # CauGym's metric scores the value in the final answer JSON
        tv, rv = last_prob(t["truth_target"] or ""), last_prob(r["target"])
        c["value_checked"] += 1
        c["value_wrong"] += not (tv is not None and rv is not None and abs(tv - rv) < 0.0005)
    if defect:
        c["kept_defective_fixed" if ok else "kept_defective_wrong"] += 1
    else:
        c["kept_clean_ok" if ok else "kept_clean_damaged"] += 1
added = sum(1 for r in proc if r["id"] not in truth)
kept_total = sum(v for k, v in c.items() if k.startswith("kept"))
wrong = c["kept_defective_wrong"] + c["kept_clean_damaged"]
if c["value_checked"]:
    c["value_error_rate_of_kept"] = round(c["value_wrong"] / c["value_checked"], 4)
out = {"name": a.name or a.processed, "records": len(proc), "added": added, "kept_original": kept_total, **c,
       "label_error_rate_of_kept": round(wrong / kept_total, 4) if kept_total else None,
       "defective_total": c["removed_defective"] + c["kept_defective_fixed"] + c["kept_defective_wrong"]}
print(json.dumps(out))
