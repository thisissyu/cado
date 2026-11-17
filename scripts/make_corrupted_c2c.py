"""Build one Corr2Cause-C setting (cf. make_corrupted.py): visible data, hidden ground truth, SFT file, summary.

  make_corrupted_c2c.py --name M30 --sample_rate 0.30 --dist
Defect parameters as CLadder-C's, except D2, whose majority is "no" (Corr2Cause is ~85% "no"): 98:2 on its templates.
"""
import argparse, collections, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.c2c_corrupt import corrupt
from cado.data import read_jsonl, sft_record, write_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--clean", default="data/derived/corr2cause_clean/train.jsonl")
ap.add_argument("--meta", default="data/derived/corr2cause_clean/train_meta.jsonl")
ap.add_argument("--weak", default="runs/weak_teacher/c2c_qwen3-4b/eval_train/predictions.jsonl")
ap.add_argument("--sample_rate", type=float, default=0.0)
ap.add_argument("--dist", action="store_true")
ap.add_argument("--seed", type=int, default=20261020)
ap.add_argument("--out", default="data/derived/corr2cause_c")
a = ap.parse_args()

cfg = {"sample_rate": a.sample_rate, "sample_types": ["C1", "C2", "C3", "C4", "C5"]}
if a.dist:
    cfg.update({"d1_types": ["has_collider", "non-parent ancestor"], "d1_keep": 0.15,
                "d2_types": ["parent", "has_confounder"], "d2_ratio": 0.98, "d2_major": "no",
                "d3_types": ["child", "non-child descendant"], "d3_yes": 0.8, "d3_no": 0.2})
meta = {m["id"]: m for m in read_jsonl(a.meta)}
clean = [{**r, "query_type": meta[r["id"]]["query_type"]} for r in read_jsonl(a.clean)]
weak = {w["id"]: w for w in read_jsonl(a.weak)} if Path(a.weak).exists() else {}
visible, truth, dropped = corrupt(clean, weak, cfg, a.seed)
out = Path(a.out) / a.name
write_jsonl(out / "train.jsonl", visible)
write_jsonl(out / "truth.jsonl", truth)
write_jsonl(out / "dropped.jsonl", dropped)
write_jsonl(out / "sft_train.jsonl", [sft_record(r) for r in visible])
wrong = sum(1 for v, t in zip(visible, truth) if t["truth_label"] != v["label"])
summary = {"name": a.name, "config": cfg, "seed": a.seed, "clean_records": len(clean), "records": len(visible),
           "weak_teacher_records": len(weak), "dropped": dict(collections.Counter(d["by"] for d in dropped)),
           "defects": dict(collections.Counter(d for t in truth for d in t["defects"])),
           "label_wrong_or_unanswerable": wrong, "label_wrong_rate": round(wrong / len(visible), 4),
           "by_query_type": dict(collections.Counter(t["query_type"] for t in truth)),
           "yes_rate": round(sum(v["label"] == "yes" for v in visible) / len(visible), 4)}
json.dump(summary, open(out / "summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
