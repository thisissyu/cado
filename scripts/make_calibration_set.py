"""Synthetic calibration set: fresh engine-generated questions with injected C1-C4 defects (truth known).

Used only to calibrate the Calibrator's confidence tiers; disjoint seed from Formalizer training.
"""
import argparse, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.corrupt import corrupt
from cado.data import write_jsonl
from cado.solve import solve
from cado.synth import QUERIES, make_example

ap = argparse.ArgumentParser()
ap.add_argument("--bank", default="data/derived/synth/variable_bank.json")
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--rate", type=float, default=0.3)
ap.add_argument("--seed", type=int, default=99)
ap.add_argument("--out", default="data/derived/calibration")
a = ap.parse_args()

bank = json.load(open(a.bank))
rng = random.Random(a.seed)
pairs = [(g, q) for g, qs in QUERIES.items() for q in qs]
recs = []
while len(recs) < a.n:
    g, q = rng.choice(pairs)
    ex = make_example(rng, bank, graph=g, qtype=q, style="A")
    if ex is None:
        continue
    s = solve(ex["schema"])
    if s.status not in ("ok", "borderline") or s.answer != ex["answer"]:
        continue
    recs.append({"id": f"cal-{len(recs)}", "prompt": ex["text"], "label": ex["answer"], "target": s.derivation,
                 "query_type": q, "verdict": "agree" if s.status == "ok" else "agree_borderline",
                 "original_reasoning": s.derivation})
visible, truth, _ = corrupt(recs, {}, {"sample_rate": a.rate, "sample_types": ["C1", "C2", "C3", "C4"]}, a.seed)
out = Path(a.out)
write_jsonl(out / "train.jsonl", visible)
write_jsonl(out / "truth.jsonl", truth)
print(json.dumps({"records": len(visible), "defective": sum(t["truth_label"] != v["label"] for t, v in zip(truth, visible))}))
