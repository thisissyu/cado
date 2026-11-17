"""Generation controls (no GPT): each baseline's output + CaDO-Fixed's generated rows.

  make_gen_controls.py --out runs/size/M30                          (CLadder-C M30: 1,382 generated rows)
  make_gen_controls.py --out runs/size/C2C_M30 --fixed runs/final/C2C_M30_cado_fixed/data.jsonl \
      --train data/derived/corr2cause_c/M30/train.jsonl --n_gen 1221 \
      --baselines C2C_M30_corrupted C2C_M30_cl C2C_M30_gptjudge C2C_M30_gptagree C2C_M30_lossfilter C2C_M30_autodp_v2
S_{baseline}_gen isolates the repair step: every arm gets the same verified generated rows, so differences to
CaDO-Fixed come from how the original rows were repaired. Extends S_corrupted_gen / S_gptjudge_gen
(make_size_controls.py) to the strongest non-GPT cleaner (Confident Learning) and the strongest search baseline
(AutoDP v2); for Corr2Cause to every cleaning baseline.
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.data import read_jsonl, write_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="runs/size/M30")
ap.add_argument("--fixed", default="runs/final/E2_M30_nofeedback/data.jsonl")
ap.add_argument("--train", default="data/derived/cladder_c/M30/train.jsonl")
ap.add_argument("--n_gen", type=int, default=1382)
ap.add_argument("--baselines", nargs="+", default=["E1_M30_autodp_v2", "E1_M30_cl"])
a = ap.parse_args()
out = Path(a.out)
fixed = list(read_jsonl(a.fixed))
orig_ids = {r["id"] for r in read_jsonl(a.train)}
gen = [r for r in fixed if r["id"] not in orig_ids]
assert len(gen) == a.n_gen, len(gen)
summary = {}
for arm in a.baselines:
    name = "S_" + arm.replace("E1_M30_", "").replace("C2C_M30_", "C2C_") + "_gen"
    base = list(read_jsonl(f"runs/final/{arm}/data.jsonl"))
    assert not {r["id"] for r in base} & {r["id"] for r in gen}
    write_jsonl(out / f"{name}.jsonl", base + gen)
    summary[name] = {"rows": len(base) + len(gen), "baseline_rows": len(base), "generated": len(gen)}
json.dump(summary, open(out / "summary_gen_controls.json", "w"), indent=1)
print(json.dumps(summary))
