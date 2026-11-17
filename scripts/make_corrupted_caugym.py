"""Build one CauGym-C setting: visible data, hidden ground truth, SFT file and a summary (cf. make_corrupted.py).

  make_corrupted_caugym.py --name M30 --sample_rate 0.30 --dist
Defect parameters are the same as CLadder-C's (D1 keep 15%, D2 85:15, D3 cue on 80% / 20%, C1-C5 equal quotas).
"""
import argparse, collections, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.caugym_corrupt import corrupt
from cado.data import read_jsonl, sft_record, write_jsonl
from cado.tasks import pred_label, same_label

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--clean", default="data/derived/caugym_clean/train.jsonl")
ap.add_argument("--meta", default="data/derived/caugym_clean/train_meta.jsonl")
ap.add_argument("--weak", default="runs/weak_teacher/caugym_qwen3-4b/eval_train/predictions.jsonl")
ap.add_argument("--sample_rate", type=float, default=0.0)
ap.add_argument("--dist", action="store_true")
ap.add_argument("--seed", type=int, default=20261020)
ap.add_argument("--out", default="data/derived/caugym_c")
a = ap.parse_args()

cfg = {"sample_rate": a.sample_rate, "sample_types": ["C1", "C2", "C3", "C4", "C5"]}
if a.dist:
    cfg.update({"d1_types": ["NIE", "PS"], "d1_keep": 0.15, "d2_types": ["ATE", "CDE"], "d2_ratio": 0.85, "d2_major": "yes",
                "d3_types": ["ETT", "NDE"], "d3_yes": 0.8, "d3_no": 0.2})
meta = {m["id"]: m for m in read_jsonl(a.meta)}
clean = [{**r, "query_type": meta[r["id"]]["query_type"]} for r in read_jsonl(a.clean)]
weak = {}
if Path(a.weak).exists():
    for w in read_jsonl(a.weak):
        w["pred"] = pred_label(w["output"], "Provide the calculation result to four decimal places", w.get("query_type"))
        weak[w["id"]] = w
visible, truth, dropped = corrupt(clean, weak, cfg, a.seed)
out = Path(a.out) / a.name
write_jsonl(out / "train.jsonl", visible)
write_jsonl(out / "truth.jsonl", truth)
write_jsonl(out / "dropped.jsonl", dropped)
write_jsonl(out / "sft_train.jsonl", [sft_record(r) for r in visible])
defects = collections.Counter(d for t in truth for d in t["defects"])
wrong = sum(1 for v, t in zip(visible, truth) if not same_label(t["truth_label"], v["label"]))
summary = {"name": a.name, "config": cfg, "seed": a.seed, "clean_records": len(clean), "records": len(visible),
           "weak_teacher_records": len(weak), "dropped": dict(collections.Counter(d["by"] for d in dropped)),
           "defects": dict(defects), "label_wrong_or_unanswerable": wrong, "label_wrong_rate": round(wrong / len(visible), 4),
           "by_query_type": dict(collections.Counter(t["query_type"] for t in truth)),
           "defects_by_type": {qt: dict(collections.Counter(d for t in truth if t["query_type"] == qt for d in t["defects"]))
                               for qt in sorted({t["query_type"] for t in truth})},
           "yes_rate_effect": round(sum(v["label"] == "yes" for v in visible) / max(1, sum(v["label"] in ("yes", "no") for v in visible)), 4)}
json.dump(summary, open(out / "summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
