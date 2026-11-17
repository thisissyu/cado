"""Ablation 'no training feedback': apply every certified operator once, parameters from the diagnostic report.

Repair (high) -> RationaleReplace (all verified) -> Filter (unresolved, unanswerable) -> Debias (each flagged
shortcut sentence) -> Generate (each type up to its validation share) -> Rebalance (yes-rate 0.5, generate).
Variants (each changes one factor): --min_confidence (K2 certification level), --no_generate (A4: no Generate and
no generating Rebalance), --gen_scale (K3: coverage-generation amount, with --nested_pool so that smaller amounts are
subsets of larger ones), --no_rationale_replace / --no_debias / --no_rebalance (A8-A10: drop one operator), --gen_ref
uniform (A11: generation targets an equal share per query type instead of the dev set's type shares), --keep_unresolved
(A12: Filter drops only rows the engine proves unanswerable; rows it cannot resolve are kept unchanged),
--replace_filtered (A13: each type's Generate also replaces the rows Filter removes from it, so filtering never
shrinks a type; replacements join that type's single draw), --draw_seed (which pool items Generate/Rebalance draw;
0 = the original draw).
"""
import argparse, collections, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.data import read_jsonl, write_jsonl
from cado.operators import apply_strategy
from cado.profiler import profile

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--verification", required=True)
ap.add_argument("--pool", required=True)
ap.add_argument("--dev", default="data/derived/cladder_clean/dev_all.jsonl")
ap.add_argument("--out", required=True)
ap.add_argument("--min_confidence", choices=["high", "medium", "low"], default="high")
ap.add_argument("--no_generate", action="store_true")
ap.add_argument("--gen_scale", type=float, default=1.0)
ap.add_argument("--nested_pool", action="store_true",
                help="draw generated items in a fixed per-type order (nested across --gen_scale values)")
ap.add_argument("--no_rationale_replace", action="store_true")
ap.add_argument("--no_debias", action="store_true")
ap.add_argument("--no_rebalance", action="store_true")
ap.add_argument("--keep_unresolved", action="store_true")
ap.add_argument("--replace_filtered", action="store_true")
ap.add_argument("--draw_seed", type=int, default=0)
ap.add_argument("--gen_ref", choices=["dev", "uniform"], default="dev",
                help="target type shares for Generate: the dev set's (labels unused) or equal per type")
a = ap.parse_args()

data = read_jsonl(a.data)
vres = {v["id"]: v for v in read_jsonl(a.verification)}
pool = collections.defaultdict(list)
for p in read_jsonl(a.pool):
    pool[p["query_type"]].append(p)
ref = collections.Counter(r["query_type"] for r in read_jsonl(a.dev))
rep = profile(data, vres, ref)
steps = [{"op": "Repair", "verdicts": ["label_error", "premise_mismatch", "rationale_error"], "min_confidence": a.min_confidence}]
if not a.no_rationale_replace:
    steps.append({"op": "RationaleReplace", "scope": "all_verified"})
filter_cats = ["unanswerable"] if a.keep_unresolved else ["unresolved", "unanswerable"]
steps.append({"op": "Filter", "categories": filter_cats})
removed = collections.Counter((vres.get(r["id"]) or {}).get("query_type") or "unknown" for r in data
                              if (vres.get(r["id"]) or {}).get("verdict") in filter_cats) if a.replace_filtered else {}
if not a.no_debias:
    steps += [{"op": "Debias", "feature": f["sentence"], "method": "remove_sentence"} for f in rep["shortcuts"]]
n_after = len(data)
known = [qt for qt in rep["by_type"] if qt != "unknown"]
for qt, st in rep["by_type"].items():
    share = 1 / len(known) if a.gen_ref == "uniform" else (st["validation_share"] or 0)
    want = round(share * n_after)
    n_gen = round((want - st["n"]) * a.gen_scale)
    if want <= st["n"] or n_gen < 0:
        n_gen = 0
    n_gen += removed.get(qt, 0)
    if qt != "unknown" and n_gen > 0 and not a.no_generate:
        steps.append({"op": "Generate", "query_type": qt, "n": n_gen, "label": "any"})
if not a.no_generate and not a.no_rebalance:
    steps.append({"op": "Rebalance", "target_yes_rate": 0.5, "types": "all", "method": "generate"})
out, log = apply_strategy([dict(r) for r in data], vres, steps, pool=pool,
                          shortcut=[f["sentence"] for f in rep["shortcuts"]], nested_pool=a.nested_pool, seed=a.draw_seed)
write_jsonl(Path(a.out) / "train.jsonl", [{k: r[k] for k in ("id", "prompt", "label", "target")} for r in out])
json.dump({"args": vars(a), "steps": steps, "operator_log": log, "records": len(out)}, open(Path(a.out) / "summary.json", "w"), indent=1)
print(json.dumps({"records": len(out), "ops": [(l["op"], l["size"]) for l in log]}))
