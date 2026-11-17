"""Synthetic CauGym calibration set: fresh synthetic problems with injected C1-C4 defects (truth known).

Used only to calibrate the Calibrator's confidence tiers; seed disjoint from the Formalizer data.
"""
import argparse, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.caugym_corrupt import corrupt
from cado.caugym_synth import TYPES, make_problem
from cado.data import write_jsonl
from cado.tasks import same_label

ap = argparse.ArgumentParser()
ap.add_argument("--bank", default="data/derived/synth/caugym_bank.json")
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--rate", type=float, default=0.3)
ap.add_argument("--seed", type=int, default=99)
ap.add_argument("--out", default="data/derived/calibration_caugym")
a = ap.parse_args()

bank = json.load(open(a.bank))
rng = random.Random(a.seed)
recs = []
while len(recs) < a.n:
    ex = make_problem(rng, bank, TYPES[len(recs) % len(TYPES)])
    if ex:
        recs.append({"id": f"cgcal-{len(recs)}", "prompt": ex["text"], "label": ex["label"], "target": ex["derivation"],
                     "query_type": ex["query_type"]})
visible, truth, _ = corrupt(recs, {}, {"sample_rate": a.rate, "sample_types": ["C1", "C2", "C3", "C4"]}, a.seed)
out = Path(a.out)
write_jsonl(out / "train.jsonl", visible)
write_jsonl(out / "truth.jsonl", truth)
print(json.dumps({"records": len(visible), "defective": sum(not same_label(t["truth_label"], v["label"])
                                                            for t, v in zip(truth, visible))}))
