"""Synthetic Corr2Cause calibration set: fresh engine-made problems with injected C1-C4 defects (truth known)."""
import argparse, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.c2c_corrupt import corrupt
from cado.corr2cause import make_problem
from cado.data import write_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--rate", type=float, default=0.3)
ap.add_argument("--seed", type=int, default=99)
ap.add_argument("--out", default="data/derived/calibration_c2c")
a = ap.parse_args()
rng = random.Random(a.seed)
recs = []
kinds = ["parent", "ancestor", "ancestor2", "collider", "confounder"]
while len(recs) < a.n:
    ex = make_problem(rng, kind=kinds[len(recs) % len(kinds)])
    if ex:
        recs.append({"id": f"c2ccal-{len(recs)}", "prompt": ex["text"], "label": ex["label"], "target": ex["derivation"],
                     "query_type": ex["query_type"]})
visible, truth, _ = corrupt(recs, {}, {"sample_rate": a.rate, "sample_types": ["C1", "C2", "C3", "C4"]}, a.seed)
write_jsonl(Path(a.out) / "train.jsonl", visible)
write_jsonl(Path(a.out) / "truth.jsonl", truth)
print(json.dumps({"records": len(visible), "defective": sum(t["truth_label"] != v["label"] for t, v in zip(truth, visible))}))
