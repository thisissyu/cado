"""CauGym splits and records (the CauGym counterpart of build_clean.py).

  prepare_caugym.py [--raw data/caugym/raw] [--out data/derived/caugym_clean]
Train pool: CauGym's 3,500 training problems (7 types x 500). Dev: 350 (50 per type), stratified by type and, for
effect questions, by yes/no answer (fixed seed). Clean train: the other 3,150 minus problems whose label the engine
cannot reproduce even within the 4-decimal rounding of the stated numbers. Training target: CauGym's formal "Reason"
steps followed by its answer JSON (the long LLM-written responses are not used). Tests: CauGym's base set and four
robustness sets (the "insufficient" set, whose answers are LACK_CONDITION, is not used).
Records: id, prompt, label, target (+ query_type, gold_prob, verdict for evaluation; the method never reads them).
"""
import argparse, collections, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.caugym import EFFECT_TYPES, answer_json, label_of, parse, read_query, solve, solve_interval
from cado.data import write_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="data/caugym/raw")
ap.add_argument("--out", default="data/derived/caugym_clean")
ap.add_argument("--dev_per_type", type=int, default=50)
ap.add_argument("--seed", type=int, default=20261022)
a = ap.parse_args()


def record(r, i, split):
    qt = r["Type"]
    gold = json.loads(r["answer"])
    prob = float(gold["PROB"])
    ans = gold.get("ANSWER")
    steps = "\n".join(f"{k}: {v}" for k, v in r["Reason"].items())
    rec = {"id": f"cg-{split}-{r.get('id', i)}" if split != "train" else f"cg-{r['id']}", "prompt": r["problem"].strip(),
           "label": label_of(qt, prob, ans), "target": steps + "\n" + answer_json(qt, prob, ans),
           "query_type": qt, "gold_prob": prob}
    p = parse(r["problem"])
    q = read_query(p)
    s, (lo, hi) = solve_interval(p) if solve(p, q).status == "ok" else (solve(p, q), (None, None))
    if s.status != "ok":
        rec["verdict"] = "engine_" + s.status
    elif qt in EFFECT_TYPES:
        same = s.answer == ans and abs(s.value - prob) < 0.0005
        rec["verdict"] = "agree" if same else ("agree_rounding" if lo - 0.0005 <= prob <= hi + 0.0005 and s.answer == ans
                                               else "disagree")
    else:
        rec["verdict"] = "agree" if abs(s.value - prob) < 0.0005 else (
            "agree_rounding" if lo - 0.0005 <= prob <= hi + 0.0005 else "disagree")
    return rec


rows = json.load(open(Path(a.raw) / "SFT_full.json"))
recs = [record(r, i, "train") for i, r in enumerate(rows)]
assert len({r["id"] for r in recs}) == len(recs)
rng = random.Random(a.seed)
dev_ids = set()
for qt in sorted({r["query_type"] for r in recs}):
    group = [r for r in recs if r["query_type"] == qt]
    strata = collections.defaultdict(list)
    for r in group:
        strata[r["label"] if qt in EFFECT_TYPES else "value"].append(r["id"])
    for k in sorted(strata):     # proportional allocation, largest remainder
        strata[k].sort()
        rng.shuffle(strata[k])
    alloc = {k: a.dev_per_type * len(v) // len(group) for k, v in strata.items()}
    for k in sorted(strata, key=lambda k: -(a.dev_per_type * len(strata[k]) % len(group)))[:a.dev_per_type - sum(alloc.values())]:
        alloc[k] += 1
    for k, v in strata.items():
        dev_ids |= set(v[:alloc[k]])
dev = [r for r in recs if r["id"] in dev_ids]
train_all = [r for r in recs if r["id"] not in dev_ids]
clean = [r for r in train_all if r["verdict"] in ("agree", "agree_rounding")]
out = Path(a.out)
write_jsonl(out / "train.jsonl", [{k: r[k] for k in ("id", "prompt", "label", "target")} for r in clean])
write_jsonl(out / "train_meta.jsonl", [{k: r[k] for k in ("id", "query_type", "gold_prob", "verdict", "label")} for r in clean])
write_jsonl(out / "train_original.jsonl", [{k: r[k] for k in ("id", "prompt", "label", "target")} for r in train_all])
write_jsonl(out / "dev_all.jsonl", dev)
summary = {"train_pool": len(recs), "dev": len(dev), "train_all": len(train_all), "clean_train": len(clean),
           "dropped_from_clean": [(r["id"], r["verdict"]) for r in train_all if r not in clean],
           "dev_by_type": dict(collections.Counter(r["query_type"] for r in dev)),
           "dev_yes_rate_effect": round(sum(r["label"] == "yes" for r in dev if r["query_type"] in EFFECT_TYPES)
                                        / sum(r["query_type"] in EFFECT_TYPES for r in dev), 3),
           "verdicts_train": dict(collections.Counter(r["verdict"] for r in train_all)), "tests": {}}
train_prompts = {r["prompt"] for r in recs}
for name in ("base", "rephrased", "omitted", "deconfounding", "redundant"):
    tr = [record(r, i, name) for i, r in enumerate(json.load(open(Path(a.raw) / f"{name}_dataset.json")))]
    for i, r in enumerate(tr):
        r["id"] = f"cg-{name}-{i:04d}"
    overlap = sum(r["prompt"] in train_prompts for r in tr)
    write_jsonl(out / f"test_{name}.jsonl", tr)
    summary["tests"][name] = {"n": len(tr), "overlap_with_train": overlap,
                              "engine_verdicts": dict(collections.Counter(r["verdict"] for r in tr))}
json.dump(summary, open(out / "summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
