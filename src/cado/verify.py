"""Verification team (rule part): grounding checks, engine verdict and minimal diagnosis per sample.

Inputs per sample: the visible record (prompt, label, target rationale) and k Formalizer
schemas. Output: a verdict, the certified repair (if any) and confidence features. The GPT
back-translation check and the Calibrator act on these features downstream.

Verdicts
  consistent        engine answer == label and the rationale is consistent with the text
  rationale_error   label correct, rationale arithmetic or numbers wrong     -> replace rationale
  label_error       engine answer != label, rationale follows the text        -> fix label + rationale
  premise_mismatch  rationale/label follow other numbers than the text states -> relabel to the text
  unanswerable      the text does not determine an answer                     -> drop (or abstain)
  unresolved        formalizations disagree, grounding fails, near-tie, or a repair would rest on a
                    dataset convention rather than an exact formula             -> abstain
"""
from __future__ import annotations

import json
import re
from collections import Counter

from .schema import canonical
from .solve import solve

_PCT = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)%")
_DEC = re.compile(r"\bis (-?\d\.\d+)\b")


def text_numbers(text: str) -> list[float]:
    nums = [float(x) / 100 for x in _PCT.findall(text)]
    nums += [float(x) for x in _DEC.findall(text)]   # correlations stated as decimals
    return nums


def schema_numbers(schema: dict) -> list[float]:
    return [float(v) for _, v in schema.get("given", [])]


def grounding(text: str, schema: dict) -> dict:
    tn = sorted(round(x, 4) for x in text_numbers(text))
    sn = sorted(round(x, 4) for x in schema_numbers(schema))
    names = [str(n).lower() for n in schema.get("variables", {}).values()]
    low = text.lower()
    return {"numbers_match": tn == sn, "n_text_numbers": len(tn), "n_schema_numbers": len(sn),
            "names_in_text": all(n and n in low for n in names)}


_STOP = {"the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "with", "by", "is", "are", "be", "being",
         "not", "no", "level", "status", "who", "that", "this", "those", "people", "person"}


def _stems(text: str) -> set:
    return {w[:4] for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 3 and w not in _STOP}


def query_grounded(text: str, schema: dict) -> bool:
    """The question sentence must mention the outcome and, where the query has one, the treatment."""
    from .cladder import question_sentence
    q = _stems(question_sentence(text) if "Method 1:" not in text else text[text.find("Method 1:"):])
    names = schema.get("variables", {})
    qt = schema.get("query", {}).get("type")
    roles = ["Y"] if qt == "marginal" else ["X", "Y"]
    return all(_stems(str(names.get(r, ""))) & q for r in roles if r in names)


# ---------------------------------------------------------------- rationale checks

_ARITH = re.compile(r"^(.*?)\s=\s(-?\d+(?:\.\d+)?)\s*$")
_SAFE = re.compile(r"^[\d\s.+\-*/()]+$")


def rationale_numbers(target: str) -> list[float]:
    out = []
    for l in target.split("\n"):
        m = re.match(r"^P\(.*\)\s*=\s*(-?\d+(?:\.\d+)?)\s*$", l.strip())
        if m:
            out.append(float(m.group(1)))
    return out


def rationale_arithmetic_ok(target: str, tol: float = 0.011) -> bool | None:
    """Does the rationale's arithmetic line evaluate to the result it states? None if absent."""
    for l in reversed(target.split("\n")):
        m = _ARITH.match(l.strip())
        if m and _SAFE.match(m.group(1)) and any(c.isdigit() for c in m.group(1)):
            try:
                v = eval(m.group(1), {"__builtins__": {}}, {})
            except (SyntaxError, ZeroDivisionError):
                return False
            return abs(v - float(m.group(2))) <= tol
    return None


def rationale_edges(target: str) -> list | None:
    """Edges on the rationale's graph line ('X->V2,X->Y'), if it has one."""
    for l in target.split("\n")[:3]:
        if re.fullmatch(r"\s*\w+->\w+(\s*,\s*\w+->\w+)*\s*", l):
            return sorted(tuple(e.strip().split("->")) for e in l.split(","))
    return None


def rationale_conclusion(target: str) -> str | None:
    """yes/no implied by the rationale's last line where this can be read off directly."""
    last = target.strip().split("\n")[-1].strip()
    if last in ("yes", "no"):
        return last
    if "is more correct than" in last:
        return "yes"
    if "is not more correct than" in last:
        return "no"
    return None


# ---------------------------------------------------------------- per-sample verdict


def verify_sample(rec: dict, schemas: list) -> dict:
    """rec: {'id', 'prompt', 'label', 'target'}; schemas: k Formalizer outputs (dicts or None)."""
    parsed = [s for s in schemas if isinstance(s, dict) and "query" in s]
    feats = {"k": len(schemas), "k_parsed": len(parsed)}
    if not parsed:
        return {"id": rec["id"], "verdict": "unresolved", "reason": "no parsable formalization", "features": feats}
    canons = [json.dumps(canonical(s), sort_keys=True) for s in parsed]
    top, n_top = Counter(canons).most_common(1)[0]
    schema = parsed[canons.index(top)]
    feats["k_agree"] = n_top
    feats.update(grounding(rec["prompt"], schema))
    feats["query_grounded"] = query_grounded(rec["prompt"], schema)
    s = solve(schema)
    feats.update({"engine_status": s.status, "convention": bool(s.convention), "formula": s.formula_name})
    out = {"id": rec["id"], "schema": schema, "engine_answer": s.answer, "engine_derivation": s.derivation,
           "features": feats, "query_type": schema["query"].get("type")}

    agree_all = n_top == len(schemas)
    grounded = feats["numbers_match"] and feats["names_in_text"] and feats["query_grounded"]
    if s.status in ("insufficient", "non_identifiable"):
        out.update(verdict="unanswerable" if agree_all and grounded else "unresolved",
                   reason=f"engine: {s.status}")
        return out
    if s.status not in ("ok", "borderline"):
        out.update(verdict="unresolved", reason=f"engine: {s.status}")
        return out

    r_nums = rationale_numbers(rec["target"])
    s_nums = schema_numbers(schema)
    feats["rationale_numbers_match"] = (sorted(round(x, 2) for x in r_nums) == sorted(round(x, 2) for x in s_nums)
                                        if r_nums else None)
    feats["rationale_arith_ok"] = rationale_arithmetic_ok(rec["target"])
    r_edges = rationale_edges(rec["target"])
    feats["rationale_graph_matches"] = None if r_edges is None else r_edges == sorted(map(tuple, schema["edges"]))
    concl = rationale_conclusion(rec["target"])
    feats["rationale_conclusion_matches_label"] = None if concl is None else concl == rec["label"]
    rationale_ok = (feats["rationale_numbers_match"] is not False and feats["rationale_arith_ok"] is not False
                    and feats["rationale_conclusion_matches_label"] is not False
                    and feats["rationale_graph_matches"] is not False)

    if s.answer == rec["label"]:
        if rationale_ok:
            out.update(verdict="consistent", reason="engine agrees with label")
        else:
            out.update(verdict="rationale_error", reason="label correct, rationale inconsistent",
                       repair={"target": s.derivation})
        return out
    # engine disagrees with the label: a repair is only certified on firm ground
    if s.status == "borderline":
        out.update(verdict="unresolved", reason="answer within rounding error of the threshold")
    elif s.convention:
        out.update(verdict="unresolved", reason="disagreement rests on a dataset convention")
    elif not (agree_all and grounded):
        out.update(verdict="unresolved", reason="formalizations disagree or are not grounded in the text")
    elif feats["rationale_numbers_match"] is False or feats["rationale_graph_matches"] is False:
        out.update(verdict="premise_mismatch", reason="rationale uses numbers or links the text does not state",
                   repair={"label": s.answer, "target": s.derivation})
    else:
        out.update(verdict="label_error", reason="text implies the other answer",
                   repair={"label": s.answer, "target": s.derivation})
    return out
