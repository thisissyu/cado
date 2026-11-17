"""GPT agents of the Strategy and Generation teams: Planner, Reflector, Explorer, Expander.

Agents only propose; deterministic code validates every proposal (operator names and
parameters, JSON structure) and the engine verifies every generated sample.
"""
from __future__ import annotations

import json

from .llm import LLM, parse_json
from .operators import OPERATOR_SPECS, OPS

PLANNER_SYSTEM = """You are the Planner of a team that optimizes a training dataset of causal-reasoning questions \
(yes/no answers with step-by-step rationales). A small model is fine-tuned on the processed data and scored on a \
verified validation set; your goal is the highest validation accuracy.
A verification team has formalized every sample and checked it with a symbolic causal engine. You see its \
diagnostic report: per query type, sample counts versus the validation distribution, yes-rates, verdicts \
(consistent / label_error / premise_mismatch / rationale_error / unanswerable / unresolved), certified repairs by \
confidence tier, the calibrated wrong-fix rate of each tier, recurring sentences that shift the label (possible \
shortcuts), and, after each round, per-type validation accuracy of every strategy tried.
Propose strategies as ordered operator lists. Operators (parameters in brackets):
{ops}
Rules: at most 5 operators per strategy; use only the operators and parameter values listed; Generate draws \
engine-verified new samples for one query type; prefer high-confidence repairs unless evidence shows lower tiers help.
Reply with only JSON: a list of exactly {k} objects {{"name": "...", "rationale": "...", "steps": [{{"op": "...", ...}}]}}."""

REFLECTOR_SYSTEM = """You are the Reflector of a data-optimization team. Given the strategies of the latest round, \
what each operator did (sizes, repairs, removals, generated samples), the change in overall and per-type \
validation accuracy relative to no processing, and the noise margin of the score, explain which operators helped or \
hurt which query types. Distinguish real effects from noise. Reply with only JSON: \
{"lessons": ["..."], "credit": {"<operator>": "helped | hurt | unclear"}}"""

EXPLORER_PROMPT = """We need new, realistic causal reasoning scenarios with {n_vars} binary variables for questions of type \
"{qtype}" on this causal structure: {structure}. Propose {n} distinct scenarios in everyday domains (health, work, \
school, family, environment, economics, ...). Each scenario assigns a short noun-phrase name to every role.
Do not reuse these names: {avoid}.
Reply with only JSON: a list of {{"roles": {{"<role>": "<variable name>", ...}}}}."""

EXPANDER_PROMPT = """For each binary variable below, write its value phrases as JSON objects with fields:
"name" (as given), "e1" (value-1 event phrase), "e0" (value-0 event phrase), "g1" (plural group with value 1),
"g0" (plural group with value 0), "cf0" (clause: a value-1 unit had value 0 instead), "cf1" (clause: a value-0 unit had value 1 instead).
Example: {{"name": "smoking", "e1": "smoking", "e0": "not smoking", "g1": "smokers", "g0": "nonsmokers",
"cf0": "the person had not smoked", "cf1": "the person had smoked"}}
Variables: {names}
Reply with only a JSON list."""


def ops_text() -> str:
    return "\n".join(f"- {k}: " + ", ".join(f"{p} ({d})" for p, d in v.items()) for k, v in OPERATOR_SPECS.items())


def valid_step(step: dict, known_types: set) -> bool:
    if not isinstance(step, dict) or step.get("op") not in OPS:
        return False
    op = step["op"]
    if op == "Repair":
        # low-tier repairs failed the independent checks and are never certified
        return set(step.get("verdicts", [])) <= {"label_error", "premise_mismatch", "rationale_error"} and \
            step.get("min_confidence", "high") in ("high", "medium")
    if op == "Filter":
        return set(step.get("categories", [])) <= {"unresolved", "unanswerable", "duplicates", "shortcut_carriers"}
    if op == "Rebalance":
        t = step.get("types", "all")
        return 0.3 <= float(step.get("target_yes_rate", 0.5)) <= 0.7 and step.get("method", "downsample") in (
            "downsample", "generate") and (t == "all" or (isinstance(t, list) and set(t) <= known_types))
    if op == "Generate":
        return step.get("query_type") in known_types and 0 < int(step.get("n", 0)) <= 2000 and \
            step.get("label", "any") in ("yes", "no", "any")
    if op == "Debias":
        return isinstance(step.get("feature"), str) and step.get("method", "remove_sentence") in (
            "remove_sentence", "drop_carriers")
    if op == "RationaleReplace":
        return step.get("scope", "consistent") in ("consistent", "repaired", "all_verified")
    return False


def planner_system(k: int, task: str = "cladder") -> str:
    s = PLANNER_SYSTEM.format(ops=ops_text(), k=k)
    if task == "caugym":   # CLadder keeps the exact original prompt
        s = s.replace("(yes/no answers with step-by-step rationales)",
                      "(yes/no answers or probability values, with step-by-step rationales)")
    return s


def plan(llm: LLM, report: dict, calibration: dict, history: list, lessons: list, k: int = 4,
         known_types: set | None = None, task: str = "cladder") -> list:
    known = known_types or set(report["by_type"])
    user = json.dumps({"diagnostic_report": report, "tier_reliability": calibration,
                       "history": history, "lessons": lessons}, ensure_ascii=False)
    for attempt in range(3):
        out = llm.chat([{"role": "system", "content": planner_system(k, task)},
                        {"role": "user", "content": user if attempt == 0 else user + f"\n(attempt {attempt + 1})"}],
                       effort="medium")
        js = parse_json(out)
        if isinstance(js, list):
            good = []
            for s in js:
                steps = s.get("steps") if isinstance(s, dict) else None
                if isinstance(steps, list) and 0 < len(steps) <= 5 and all(valid_step(x, known) for x in steps):
                    good.append({"name": str(s.get("name", ""))[:80], "rationale": str(s.get("rationale", ""))[:500],
                                 "steps": steps})
            if good:
                return good[:k]
    return []


def reflect(llm: LLM, round_info: dict) -> dict:
    out = llm.chat([{"role": "system", "content": REFLECTOR_SYSTEM},
                    {"role": "user", "content": json.dumps(round_info, ensure_ascii=False)}], effort="medium")
    js = parse_json(out)
    return js if isinstance(js, dict) else {"lessons": [], "credit": {}}


def explore(llm: LLM, qtype: str, roles: list, structure: str, n: int, avoid: list) -> list:
    out = llm.chat([{"role": "user", "content": EXPLORER_PROMPT.format(
        n_vars=len(roles), qtype=qtype, structure=structure, n=n, avoid=", ".join(sorted(avoid)[:300]))}],
        effort="medium")
    js = parse_json(out)
    res = []
    for s in js if isinstance(js, list) else []:
        r = s.get("roles") if isinstance(s, dict) else None
        if isinstance(r, dict) and set(r) == set(roles) and len(set(map(str.lower, r.values()))) == len(roles):
            res.append({k: " ".join(str(v).split()) for k, v in r.items()})
    return res


def expand(llm: LLM, names: list) -> dict:
    out = llm.chat([{"role": "user", "content": EXPANDER_PROMPT.format(names=json.dumps(names))}], effort="low")
    js = parse_json(out)
    fields = ("name", "e1", "e0", "g1", "g0", "cf0", "cf1")
    res = {}
    for v in js if isinstance(js, list) else []:
        if isinstance(v, dict) and all(isinstance(v.get(f), str) and v[f].strip() for f in fields):
            res[v["name"].lower()] = {f: " ".join(v[f].split()) for f in fields}
    return res


# ---------------------------------------------------------------- LLM-AutoDP baseline (B4)

AUTODP_SYSTEM = """You are the data-processing agent of LLM-AutoDP. You choose a processing strategy for a \
fine-tuning dataset; a small model is fine-tuned on the processed data and you receive its validation score \
relative to no processing. You see only the strategies tried so far and their scores.
Operator teams (use each at most once, in any order; parameters in brackets):
- ADClean: drop samples whose LLM quality score is below a threshold [threshold: integer 1-10]
- ADOptimize: replace the rationale and answer of the lowest-quality samples with an LLM rewrite [fraction: 0-0.5]
- ADGenerate: add LLM-written new samples [n: integer 0-800]
- ADSelect: keep the highest-quality fraction of samples [fraction: 0.3-1]
Reply with only JSON: a list of exactly {k} objects {{"name": "...", "steps": [{{"op": "...", ...}}]}}."""

AD_OPS = {"ADClean", "ADOptimize", "ADGenerate", "ADSelect"}


def autodp_valid(step):
    if not isinstance(step, dict) or step.get("op") not in AD_OPS:
        return False
    try:
        if step["op"] == "ADClean":
            return 1 <= int(step["threshold"]) <= 10
        if step["op"] == "ADOptimize":
            return 0 <= float(step["fraction"]) <= 0.5
        if step["op"] == "ADGenerate":
            return 0 <= int(step["n"]) <= 800
        return 0.3 <= float(step["fraction"]) <= 1
    except (KeyError, TypeError, ValueError):
        return False


def autodp_plan(llm: LLM, history: list, k: int = 4) -> list:
    user = json.dumps({"history": history}, ensure_ascii=False)
    for attempt in range(3):
        out = llm.chat([{"role": "system", "content": AUTODP_SYSTEM.format(k=k)},
                        {"role": "user", "content": user if attempt == 0 else user + f"\n(attempt {attempt + 1})"}],
                       effort="medium")
        js = parse_json(out)
        if isinstance(js, list):
            good = [{"name": str(s.get("name", ""))[:80], "steps": s["steps"]} for s in js
                    if isinstance(s, dict) and isinstance(s.get("steps"), list) and 0 < len(s["steps"]) <= 4
                    and all(autodp_valid(x) for x in s["steps"]) and len({x["op"] for x in s["steps"]}) == len(s["steps"])]
            if good:
                return good[:k]
    return []


def apply_autodp(data, steps, ann: dict, generated: list, rng):
    log = []
    for st in steps:
        op = st["op"]
        if op == "ADClean":
            data = [r for r in data if r.get("_generated") or (ann.get(r["id"], {}).get("quality") or 10) >= int(st["threshold"])]
        elif op == "ADOptimize":
            scored = sorted((r for r in data if not r.get("_generated")), key=lambda r: ann.get(r["id"], {}).get("quality") or 10)
            chosen = {r["id"] for r in scored[:round(len(scored) * float(st["fraction"]))]}
            data = [({**r, **ann[r["id"]]["rewrite"]} if r["id"] in chosen and ann.get(r["id"], {}).get("rewrite") else r)
                    for r in data]
        elif op == "ADGenerate":
            data = data + rng.sample(generated, min(int(st["n"]), len(generated)))
        elif op == "ADSelect":
            data = sorted(data, key=lambda r: -(ann.get(r["id"], {}).get("quality") or 10))[:round(len(data) * float(st["fraction"]))]
        log.append({**st, "size": len(data)})
    return data, log
