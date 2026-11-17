"""Verification team over a dataset: rule verdicts, GPT back-translation on repairs, confidence tiers.

  run_verification.py --data D/train.jsonl --formalizations F/formalizations.jsonl --out V \
      [--truth D/truth.jsonl] [--backtranslate]
With --truth (synthetic calibration set or CLadder-C), data-quality metrics are also written.
"""
import argparse, collections, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.calibrate import calibrate, tier
from cado.data import read_jsonl, write_jsonl
from cado.tasks import same_label
from cado.verify import verify_sample

BT_PROMPT = """Below is a causal reasoning question and a structured reading of it produced by a parser.
Every variable is binary; "V=1" denotes the event the question describes for variable V and "V=0" its opposite.
Check whether the structured reading is faithful to the question:
1. the causal links are exactly the ones the question states (direction included), nothing missing or added;
2. each probability is attached to the right variable, value and conditions;
3. the query type and the direction the question asks about (polarity "+" means a "yes" answer claims the quantity is above the threshold, "-" below; for ETT "would Y be more likely if X had not happened" is "-") match the question.
Reply with only JSON: {{"faithful": true or false, "issues": ["..."]}}

Question:
{text}

Structured reading:
{reading}"""


BT_PROMPT_CG = """Below is a causal inference problem and a structured reading of it produced by a parser.
Every variable is binary; each lettered variable lists the value words coded 0 and 1.
Check whether the structured reading is faithful to the problem:
1. the causal links are exactly the ones the problem states (direction included), nothing missing or added;
2. each probability is attached to the right variables, values and conditions;
3. the query type, the treatment and outcome, and the values the question asks about (and conditions or bound) match.
Reply with only JSON: {{"faithful": true or false, "issues": ["..."]}}

Problem:
{text}

Structured reading:
{reading}"""


BT_PROMPT_C2C = """Below is a causal discovery problem and a structured reading of it produced by a parser.
Check whether the structured reading is faithful to the problem:
1. the variables, and exactly the correlations and (conditional) independences the premise states, nothing missing or added;
2. the hypothesis kind (parent = directly causes; ancestor = causes through something else; collider = common effect; confounder = common cause) and its two variables in the right order.
Reply with only JSON: {{"faithful": true or false, "issues": ["..."]}}

Problem:
{text}

Structured reading:
{reading}"""


def reading(schema):
    names = schema.get("variables", {})
    lines = ["Variables: " + "; ".join(f"{k} = {v}" for k, v in names.items()),
             "Causal links: " + ", ".join(f"{a} -> {b}" for a, b in schema.get("edges", [])),
             "Unobserved: " + (", ".join(schema.get("unobserved", [])) or "none")]
    if schema.get("given"):
        lines.append("Stated numbers: " + "; ".join(f"{t} = {v}" for t, v in schema["given"]))
    if schema.get("mechanisms"):
        lines.append("Mechanisms: " + "; ".join(f"{k} = {v}" for k, v in schema["mechanisms"].items()))
    lines.append("Query: " + json.dumps(schema.get("query", {})))
    return "\n".join(lines)


ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--formalizations", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--truth", default="")
ap.add_argument("--backtranslate", action="store_true")
ap.add_argument("--cache", default="cache/llm.sqlite")
ap.add_argument("--alpha", type=float, default=0.02)
ap.add_argument("--single", action="store_true", help="ablation: one formalization, no back-translation, no tiers")
ap.add_argument("--k_use", type=int, default=0, help="use only the first k Formalizer samples (A2/K5); checks unchanged")
ap.add_argument("--crosscheck", action="store_true", help="independent GPT formalization of repair/drop candidates")
ap.add_argument("--fewshot", default="")
ap.add_argument("--task", choices=["cladder", "caugym", "corr2cause"], default="cladder")
a = ap.parse_args()
if a.task == "caugym":
    from cado.verify_caugym import reading, verify_sample  # noqa: F811
    BT_PROMPT = BT_PROMPT_CG  # noqa: F811
if a.task == "corr2cause":
    from cado.verify_c2c import reading, verify_sample  # noqa: F811
    BT_PROMPT = BT_PROMPT_C2C  # noqa: F811
a.fewshot = a.fewshot or {"caugym": "data/derived/formalizer_caugym/train_examples.jsonl",
                          "corr2cause": "data/derived/formalizer_c2c/train_examples.jsonl"}.get(
    a.task, "data/derived/formalizer/train_examples.jsonl")

data = read_jsonl(a.data)
forms = {f["id"]: f for f in read_jsonl(a.formalizations)}
llm_stats = {}     # GPT usage per check (E6 cost table)
results = []
for r in data:
    f = forms.get(r["id"])
    schemas = [s["schema"] for s in f["samples"]] if f else []
    if a.single:
        schemas = schemas[:1]
    elif a.k_use:
        schemas = schemas[:a.k_use]
    results.append(verify_sample(r, schemas))

if a.backtranslate and not a.single:
    from cado.llm import LLM, parse_json
    llm = LLM(a.cache)
    todo = [v for v in results if v.get("repair")]
    text = {r["id"]: r["prompt"] for r in data}
    outs = llm.map(todo, lambda v: [{"role": "user", "content": BT_PROMPT.format(text=text[v["id"]], reading=reading(v["schema"]))}],
                   effort="low")
    for v, o in zip(todo, outs):
        j = parse_json(o) or {}
        v["features"]["backtranslation_faithful"] = j.get("faithful") if isinstance(j.get("faithful"), bool) else None
        v["backtranslation_issues"] = j.get("issues")
    print("llm", json.dumps(llm.stats))
    llm_stats["backtranslation"] = dict(llm.stats)
if a.crosscheck and not a.single:
    from cado.llm import LLM, parse_json
    from cado.schema import dumps, formalize_prompt
    from cado.solve import solve
    llm = LLM(a.cache)
    shots, seen = [], set()
    if a.task == "caugym":
        from cado.caugym import cg_formalize_prompt as formalize_prompt, label_of, solve_schema  # noqa: F811

        def solve(sch):   # noqa: F811
            res, _ = solve_schema(sch)
            res.answer = label_of(sch["query"]["type"], res.value, res.answer) if res.status == "ok" else None
            return res
    if a.task == "corr2cause":
        from cado.corr2cause import c2c_formalize_prompt as formalize_prompt, from_schema as c2c_fs, solve as c2c_solve  # noqa: F811

        def solve(sch):   # noqa: F811
            return c2c_solve(c2c_fs(sch))
    for ex in (json.loads(l) for l in open(a.fewshot)):
        if a.task == "caugym":   # two short shots: an effect question and a bound question
            key = "bound" if ex["query_type"] in ("PN", "PS") else "effect"
            ok = key not in seen and not ex.get("trivial") and len(ex["text"]) < 1800
        elif a.task == "corr2cause":   # two short shots with different hypothesis kinds
            key = ex["query_type"]
            ok = key not in seen and len(ex["text"]) < 1500
        else:
            key = ex["query_type"] if ex["query_type"] in ("det-counterfactual", "backadj", "correlation") else "numeric"
            ok = key not in seen and ex["style"] == "A"
        if ok:
            seen.add(key)
            shots += [{"role": "user", "content": formalize_prompt(ex["text"])},
                      {"role": "assistant", "content": dumps(ex["schema"])}]
        if len(seen) == (4 if a.task == "cladder" else 2):
            break
    todo = [v for v in results if v.get("repair") or v["verdict"] == "unanswerable"]
    text = {r["id"]: r["prompt"] for r in data}
    outs = llm.map(todo, lambda v: shots + [{"role": "user", "content": formalize_prompt(text[v["id"]])}], effort="low")
    for v, o in zip(todo, outs):
        sch = parse_json(o)
        try:
            s2 = solve(sch) if isinstance(sch, dict) and ("query" in sch or "hyp" in sch) else None
        except Exception:   # malformed GPT schema: no independent answer
            s2 = None
        ans = s2.answer if s2 and s2.status in ("ok", "borderline") else None
        v["cross_formalization_answer"] = ans
        if v["verdict"] == "unanswerable":
            v["features"]["cross_formalization_agrees"] = ans is None
            if ans is not None:
                v["verdict"], v["reason"] = "unresolved", "independent formalization answers the question"
        else:
            v["features"]["cross_formalization_agrees"] = same_label(ans, v["engine_answer"])
    print("crosscheck llm", json.dumps(llm.stats))
    llm_stats["crosscheck"] = dict(llm.stats)
for v in results:
    v["confidence"] = "high" if a.single else tier(v.get("features", {}))

out = Path(a.out)
write_jsonl(out / "verification.jsonl", results)
summary = {"n": len(results), "llm": llm_stats, "verdicts": dict(collections.Counter(v["verdict"] for v in results)),
           "repairs_by_tier": dict(collections.Counter(v["confidence"] for v in results if v.get("repair")))}

if a.truth:
    truth = {t["id"]: t for t in read_jsonl(a.truth)}
    vis = {r["id"]: r for r in data}
    m = collections.Counter()
    per_defect = collections.defaultdict(collections.Counter)
    pairs = []
    for v in results:
        t, r = truth[v["id"]], vis[v["id"]]
        defective = not same_label(t["truth_label"], r["label"])
        flagged = v["verdict"] in ("label_error", "premise_mismatch", "unanswerable")
        m["defective"] += defective
        m["flagged"] += flagged
        m["flagged_defective"] += flagged and defective
        for d in t["defects"] or ["clean"]:
            per_defect[d]["n"] += 1
            per_defect[d]["flagged"] += flagged
        if v.get("repair") and "label" in v["repair"]:
            ok = same_label(v["repair"]["label"], t["truth_label"])
            pairs.append((v["confidence"], ok))
            m[f"repairs_{v['confidence']}"] += 1
            m[f"repairs_{v['confidence']}_correct"] += ok
            if not defective:
                m["wrong_fix_on_clean"] += 1
        if v["verdict"] == "unanswerable":
            m["unanswerable_flagged"] += 1
            m["unanswerable_correct"] += t["truth_label"] is None
    summary["quality"] = {
        **m, "precision": round(m["flagged_defective"] / m["flagged"], 4) if m["flagged"] else None,
        "recall": round(m["flagged_defective"] / m["defective"], 4) if m["defective"] else None,
        "per_defect_recall": {d: round(c["flagged"] / c["n"], 4) for d, c in per_defect.items()}}
    summary["calibration"] = calibrate(pairs, alpha=a.alpha)
json.dump(summary, open(out / "summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
