"""Training-size controls for CLadder-C M30 (no GPT): does CaDO-Fixed win because of verified rows or more rows?

  make_size_controls.py --out runs/size/M30
S_cado_fixed_n{N}: CaDO-Fixed's data, uniform random subsample to each competitor's size (nested: one permutation,
  prefixes), plus the input size 3,599.
S_clean_n3599:      clean train, uniform random subsample to the input size (size-matched upper bound).
S_corrupted_gen:    corrupted train + CaDO-Fixed's 1,382 generated rows (generation without repair).
S_gptjudge_gen:     GPT-Judge's output + the same generated rows (repair by GPT-Judge, same generation).
"""
import argparse, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.data import read_jsonl, write_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="runs/size/M30")
ap.add_argument("--seed", type=int, default=20261024)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
fixed = list(read_jsonl("runs/final/E2_M30_nofeedback/data.jsonl"))
corrupted = list(read_jsonl("data/derived/cladder_c/M30/train.jsonl"))
clean = list(read_jsonl("runs/final/E1_M30_clean/data.jsonl"))
judge = list(read_jsonl("runs/final/E1_M30_gptjudge/data.jsonl"))
orig_ids = {r["id"] for r in corrupted}
gen = [r for r in fixed if r["id"] not in orig_ids]
assert len(gen) == 1382, len(gen)

# competitor sizes: AutoDP v2, GPT-Judge, CaDO-Search v2, input, random v2
SIZES = {2482: "autodp_v2", 3130: "gptjudge", 3372: "cado_v2", 3599: "input", 3991: "random_v2"}
rng = random.Random(a.seed)
perm = list(range(len(fixed)))
rng.shuffle(perm)
arms = {}
for n in SIZES:
    keep = sorted(perm[:n])                              # keep the original row order
    arms[f"S_cado_fixed_n{n}"] = [fixed[i] for i in keep]
cperm = list(range(len(clean)))
random.Random(a.seed + 1).shuffle(cperm)
arms["S_clean_n3599"] = [clean[i] for i in sorted(cperm[:3599])]
arms["S_corrupted_gen"] = corrupted + gen
arms["S_gptjudge_gen"] = judge + gen
summary = {}
for name, rows in arms.items():
    ids = [r["id"] for r in rows]       # CaDO-Fixed drew 19 pool items twice; rows are kept as they are
    write_jsonl(out / f"{name}.jsonl", rows)
    summary[name] = {"rows": len(rows), "generated": sum(i not in orig_ids for i in ids),
                     "repeated_ids": len(ids) - len(set(ids))}
json.dump({"seed": a.seed, "sizes": SIZES, "arms": summary}, open(out / "summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
