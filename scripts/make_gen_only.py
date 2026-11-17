"""Generation-only baseline (UniCo-style): discard the noisy training set and train on engine-verified pool items only.

  make_gen_only.py --pool data/derived/pool/cladder_x/pool.jsonl --n 4483 --out runs/gen_only/M30/G1.jsonl
Per-type quotas follow the dev set's type shares (counts only, as CaDO-Fixed's Generate step), capped by the pool;
items are drawn uniformly within each type with a fixed seed. Same size as CaDO-Fixed's data (4,483 rows).
"""
import argparse, collections, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.data import read_jsonl, write_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--pool", required=True)
ap.add_argument("--dev", default="data/derived/cladder_clean/dev_all.jsonl")
ap.add_argument("--n", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=20261024)
a = ap.parse_args()
pool = collections.defaultdict(list)
for p in read_jsonl(a.pool):
    pool[p["query_type"]].append(p)
dev = collections.Counter(r["query_type"] for r in read_jsonl(a.dev))
tot = sum(dev.values())
quota = {q: min(len(pool[q]), round(a.n * c / tot)) for q, c in dev.items() if q in pool}
rng = random.Random(a.seed)
rows = []
for q in sorted(quota):
    items = sorted(pool[q], key=lambda p: p["id"])
    rows += [{k: p[k] for k in ("id", "prompt", "label", "target")} for p in rng.sample(items, quota[q])]
rng.shuffle(rows)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
write_jsonl(a.out, rows)
yes = sum(r["label"] == "yes" for r in rows)
print(json.dumps({"rows": len(rows), "quota": quota, "yes_rate": round(yes / len(rows), 3),
                  "distinct_ids": len({r["id"] for r in rows})}))
