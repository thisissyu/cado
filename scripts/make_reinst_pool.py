"""In-distribution generation pool: re-instantiate certified training rows with fresh numbers.

  make_reinst_pool.py --data data/derived/cladder_c/M30/train.jsonl \
      --verification runs/e1/M30/verify/setting/verification.jsonl \
      --fallback data/derived/pool/cladder/pool.jsonl --out data/derived/pool/cladder_reinst/M30
A seed is a row of a numeric query type whose formalization the verifier certified at high confidence (consistent,
or a repaired label or premise; the seed's own label and rationale are not used). Its stated percentages must map
one-to-one, in order and with distinct values, onto the formalization's given terms, and every given term must be a
single-variable probability (no joint terms, so any redraw is a valid model). Each variant redraws every stated
probability (integer percent, uniform 1-99) in the seed's own wording; the engine recomputes the answer and the
derivation, and answers that flip within rounding are redrawn. Shortcut sentences flagged by the profiler are
removed. Query types without seeds keep the fallback (synthetic) pool, so only the source of numeric generations
changes. Variants whose prompt equals a dev or test prompt are dropped.
"""
import argparse, collections, json, random, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.cladder import NUMERIC_TYPES
from cado.data import read_jsonl, write_jsonl
from cado.profiler import profile
from cado.solve import solve

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--verification", required=True)
ap.add_argument("--fallback", required=True)
ap.add_argument("--dev", default="data/derived/cladder_clean/dev_all.jsonl")
ap.add_argument("--test", default="data/derived/cladder_clean/test_all.jsonl")
ap.add_argument("--out", required=True)
ap.add_argument("--per_seed", type=int, default=20)
ap.add_argument("--seed", type=int, default=20261024)
a = ap.parse_args()

PCT = re.compile(r"(\d+(?:\.\d+)?)%")
data = read_jsonl(a.data)
vres = {v["id"]: v for v in read_jsonl(a.verification)}
ref = collections.Counter(r["query_type"] for r in read_jsonl(a.dev))
shortcuts = [f["sentence"] for f in profile(data, vres, ref)["shortcuts"]]
held_out = {r["prompt"].strip() for f in (a.dev, a.test) for r in read_jsonl(f)}
rng = random.Random(a.seed)
pool, stats = collections.defaultdict(list), collections.Counter()


def single_target(term):
    return term.split("|")[0].count("=") == 1


for r in data:
    v = vres.get(r["id"]) or {}
    qt, sc = v.get("query_type"), v.get("schema")
    if qt not in NUMERIC_TYPES or not sc or v.get("confidence") != "high" or \
            v.get("verdict") not in ("consistent", "label_error", "premise_mismatch"):
        continue
    stats["candidates"] += 1
    prompt = r["prompt"]
    for s in shortcuts:
        prompt = re.sub(r"\s+", " ", prompt.replace(s, "")).strip()
    spans = list(PCT.finditer(prompt))
    given = sc.get("given", [])
    stated = [round(float(m.group(1))) for m in spans]
    if not given or [round(100 * float(x)) for _, x in given] != stated or len(set(stated)) != len(stated) \
            or not all(single_target(t) for t, _ in given):
        stats["seed_unmapped"] += 1
        continue
    stats["seeds"] += 1
    made = 0
    for _ in range(4 * a.per_seed):
        if made == a.per_seed:
            break
        new = rng.sample(range(1, 100), len(spans))   # distinct values keep the next round's mapping unambiguous
        text = prompt
        for m, x in sorted(zip(spans, new), key=lambda z: -z[0].start()):
            text = text[:m.start()] + f"{x}%" + text[m.end():]
        s2 = {**sc, "given": [[t, x / 100] for (t, _), x in zip(given, new)]}
        res = solve(s2)
        if res.status != "ok" or res.answer not in ("yes", "no"):
            stats["redraw_" + res.status] += 1
            continue
        if text.strip() in held_out:
            stats["held_out_collision"] += 1
            continue
        pool[qt].append({"id": f"gen-{qt}-ri{r['id']}x{made}", "prompt": text, "label": res.answer,
                         "target": res.derivation, "query_type": qt, "seed_id": r["id"]})
        made += 1
fallback = [p for p in read_jsonl(a.fallback) if p["query_type"] not in pool]
rows = [p for qt in sorted(pool) for p in pool[qt]] + fallback
Path(a.out).mkdir(parents=True, exist_ok=True)
write_jsonl(Path(a.out) / "pool.jsonl", rows)
summary = {"args": vars(a), "stats": dict(stats), "shortcuts_removed": shortcuts,
           "reinstantiated": {qt: {"items": len(ps), "seeds": len({p["seed_id"] for p in ps}),
                                   "yes_rate": round(sum(p["label"] == "yes" for p in ps) / len(ps), 3)}
                              for qt, ps in sorted(pool.items())},
           "fallback_types": dict(collections.Counter(p["query_type"] for p in fallback))}
json.dump(summary, open(Path(a.out) / "summary.json", "w"), indent=1)
print(json.dumps(summary["stats"]), json.dumps(summary["reinstantiated"]), json.dumps(summary["fallback_types"]))
