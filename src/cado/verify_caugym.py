"""Verification team (rule part) for CauGym problems: the counterpart of verify.verify_sample.

Same verdicts, same confidence features (consumed by calibrate.tier), CauGym engine and schema:
  consistent / rationale_error / label_error / premise_mismatch / unanswerable / unresolved.
An answer counts as disagreeing only if it differs for every value of the stated numbers within their 4-decimal
rounding (effect questions: the yes/no threshold is not crossed; PN / PS: the label lies outside the interval).
"""
from __future__ import annotations

import re
from collections import Counter

from .caugym import EFFECT_TYPES, _norm, from_schema, label_of, solve, solve_interval, cg_canonical, derive
from .tasks import cg_answers, same_label
from .verify import text_numbers

_RNUM = re.compile(r"(?<![\d.])(\d\.\d{4})(?!\d)")


def grounding(text: str, schema: dict) -> dict:
    tn = sorted(round(x, 4) for x in text_numbers(text))
    sn = sorted(round(float(v), 4) for _, v in schema.get("given", []))
    low = _norm(text)
    names = [_norm(str(v[0])) for v in schema.get("letters", {}).values()]
    return {"numbers_match": tn == sn, "n_text_numbers": len(tn), "n_schema_numbers": len(sn),
            "names_in_text": all(n and n in low for n in names)}


def query_grounded(text: str, schema: dict) -> bool:
    q = schema.get("query", {})
    tail = _norm(text[text.find("Instruction:"):]) if "Instruction:" in text else ""
    return bool(tail) and all(_norm(str(q.get(k, ""))) in tail for k in ("treatment", "outcome"))


def verify_sample(rec: dict, schemas: list) -> dict:
    """rec: {'id', 'prompt', 'label', 'target'}; schemas: k Formalizer outputs (dicts or None)."""
    parsed = [s for s in schemas if isinstance(s, dict) and isinstance(s.get("query"), dict)]
    feats = {"k": len(schemas), "k_parsed": len(parsed)}
    if not parsed:
        return {"id": rec["id"], "verdict": "unresolved", "reason": "no parsable formalization", "features": feats}
    canons = [cg_canonical(s) for s in parsed]
    top, n_top = Counter(canons).most_common(1)[0]
    schema = parsed[canons.index(top)]
    feats["k_agree"] = n_top
    feats.update(grounding(rec["prompt"], schema))
    feats["query_grounded"] = query_grounded(rec["prompt"], schema)
    try:
        p, q = from_schema(schema)
        res = solve(p, q)
    except (KeyError, TypeError, ValueError, AttributeError, IndexError):
        return {"id": rec["id"], "verdict": "unresolved", "reason": "schema not solvable", "features": feats}
    qt = p.qtype
    feats.update({"engine_status": "ok" if res.status == "ok" else res.status, "convention": False,
                  "formula": res.note or qt})
    out = {"id": rec["id"], "schema": schema, "features": feats, "query_type": qt, "engine_answer": None,
           "engine_derivation": None}
    agree_all = n_top == len(schemas)
    grounded = feats["numbers_match"] and feats["names_in_text"] and feats["query_grounded"]
    if res.status == "insufficient":
        out.update(verdict="unanswerable" if agree_all and grounded else "unresolved", reason="engine: insufficient")
        return out
    if res.status != "ok":
        out.update(verdict="unresolved", reason=f"engine: {res.status}")
        return out
    lab = label_of(qt, res.value, res.answer)
    out["engine_answer"], out["engine_derivation"] = lab, derive(p, q, res)
    lo = hi = res.value
    if res.note == "" and p.given:
        _, (lo, hi) = solve_interval(p, q=q)
    if qt in EFFECT_TYPES:
        thr = (lambda v: v < -0.001) if qt == "ETT" else (lambda v: v > 0.001)
        borderline = thr(lo) != thr(hi)
        label_ok = lab == rec["label"]
    else:
        borderline = False
        try:
            label_ok = lo - 0.0005 <= float(rec["label"]) <= hi + 0.0005
        except (TypeError, ValueError):
            label_ok = False
    if borderline:
        feats["engine_status"] = "borderline"
    fin = cg_answers(rec["target"])
    fin = fin[-1] if fin else None
    r_nums = {round(float(x), 4) for x in _RNUM.findall(rec["target"])}
    t_nums = {round(x, 4) for x in text_numbers(rec["prompt"])}
    feats["rationale_numbers_match"] = t_nums <= r_nums if t_nums else None
    fin_lab = None
    if fin and fin["prob"] is not None:
        fin_lab = (str(fin["answer"]).lower() if qt in EFFECT_TYPES else f"{fin['prob']:.4f}")
    feats["rationale_conclusion_matches_label"] = None if fin_lab is None else same_label(fin_lab, rec["label"])
    feats["rationale_value_ok"] = (None if not fin or fin["prob"] is None
                                   else lo - 0.0005 <= fin["prob"] <= hi + 0.0005)
    rationale_ok = (feats["rationale_numbers_match"] is not False
                    and feats["rationale_conclusion_matches_label"] is not False
                    and feats["rationale_value_ok"] is not False)
    if label_ok:
        if rationale_ok:
            out.update(verdict="consistent", reason="engine agrees with label")
        else:
            out.update(verdict="rationale_error", reason="label correct, rationale inconsistent",
                       repair={"target": out["engine_derivation"]})
        return out
    if borderline:
        out.update(verdict="unresolved", reason="answer within rounding error of the threshold")
    elif not (agree_all and grounded):
        out.update(verdict="unresolved", reason="formalizations disagree or are not grounded in the text")
    elif feats["rationale_numbers_match"] is False:
        out.update(verdict="premise_mismatch", reason="rationale uses numbers the text does not state",
                   repair={"label": lab, "target": out["engine_derivation"]})
    else:
        out.update(verdict="label_error", reason="text implies another answer",
                   repair={"label": lab, "target": out["engine_derivation"]})
    return out


def reading(schema: dict) -> str:
    """Plain-text rendering of a CauGym schema for GPT back-translation."""
    import json
    lines = ["Variables: " + "; ".join(f"{L} = {v[0]} (0: {v[1]}, 1: {v[2]})" for L, v in schema.get("letters", {}).items()),
             "Causal links: " + ", ".join(f"{a} -> {b}" for a, b in schema.get("edges", [])),
             "Stated numbers: " + "; ".join(f"P({t}) = {v}" for t, v in schema.get("given", [])),
             "Query: " + json.dumps(schema.get("query", {}))]
    return "\n".join(lines)
