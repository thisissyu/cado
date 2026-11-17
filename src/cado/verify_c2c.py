"""Verification team (rule part) for Corr2Cause problems: the counterpart of verify.verify_sample.

Same verdicts and confidence features (consumed by calibrate.tier). Grounding: the schema must list exactly as
many relations as the premise states, the premise's variables, and the hypothesis' variables and kind.
"""
from __future__ import annotations

import re
from collections import Counter

from .corr2cause import _CI, _CORR, _IND, c2c_canonical, from_schema, mec, solve, template

_KIND_WORDS = {"parent": "directly causes", "collider": "collider", "confounder": "confounder"}


def _n_statements(text: str) -> int:
    body = text.split("\nHypothesis:")[0].split("are as follows:", 1)[-1]
    return sum(bool(_CORR.match(s) or _IND.match(s) or _CI.match(s))
               for s in (re.sub(r"^However, ", "", x.strip()) for x in re.split(r"(?<=\.)\s+", body.strip())))


def grounding(text: str, schema: dict) -> dict:
    head = text.split("All the statistical relations")[0]
    n_s = len(schema.get("corr", [])) + len(schema.get("indep", []))
    n_t = _n_statements(text)
    return {"numbers_match": n_s == n_t, "n_text_numbers": n_t, "n_schema_numbers": n_s,
            "names_in_text": all(re.search(rf"\b{re.escape(str(v))}\b", head) for v in schema.get("variables", []))}


def query_grounded(text: str, schema: dict) -> bool:
    h = text.split("\nHypothesis:", 1)[-1]
    hyp = schema.get("hyp") or [None, None, None]
    kind, a, b = (hyp + [None, None, None])[:3]
    words = _KIND_WORDS.get(kind)
    kind_ok = (words in h) if words else ("causes something else" in h or "not a direct one" in h)
    return bool(a and b) and kind_ok and h.find(f"{a} ") >= 0 and f" {b}" in h


def verify_sample(rec: dict, schemas: list) -> dict:
    parsed = [s for s in schemas if isinstance(s, dict) and s.get("hyp") and s.get("variables")]
    feats = {"k": len(schemas), "k_parsed": len(parsed)}
    if not parsed:
        return {"id": rec["id"], "verdict": "unresolved", "reason": "no parsable formalization", "features": feats}
    canons = [c2c_canonical(s) for s in parsed]
    top, n_top = Counter(canons).most_common(1)[0]
    schema = parsed[canons.index(top)]
    feats["k_agree"] = n_top
    feats.update(grounding(rec["prompt"], schema))
    feats["query_grounded"] = query_grounded(rec["prompt"], schema)
    try:
        p = from_schema(schema)
        res = solve(p)
    except (KeyError, TypeError, ValueError, AttributeError, IndexError):
        return {"id": rec["id"], "verdict": "unresolved", "reason": "schema not solvable", "features": feats}
    feats.update({"engine_status": "ok" if res.status == "ok" else res.status, "convention": False, "formula": "mec"})
    out = {"id": rec["id"], "schema": schema, "features": feats, "query_type": rec.get("query_type") or template(rec["prompt"]) or p.hypothesis[0],
           "engine_answer": res.answer, "engine_derivation": res.derivation}
    agree_all = n_top == len(schemas)
    grounded = feats["numbers_match"] and feats["names_in_text"] and feats["query_grounded"]
    if res.status == "inconsistent":
        out.update(verdict="unanswerable" if agree_all and grounded else "unresolved",
                   reason="the stated relations fit no causal graph")
        return out
    if res.status != "ok":
        out.update(verdict="unresolved", reason=f"engine: {res.status}")
        return out
    t = rec["target"].strip()
    concl = "yes" if t.endswith("so it is valid.") else "no" if t.endswith("so it is not valid.") else None
    feats["rationale_conclusion_matches_label"] = None if concl is None else concl == rec["label"]
    m = re.search(r"Adjacent pairs \(no stated independence separates them\): (.*)\.", t)
    if m:
        skel, _, _ = mec(p)
        stated = sorted(x.strip() for x in m.group(1).split(",") if x.strip() and x.strip() != "none")
        feats["rationale_numbers_match"] = stated == sorted(f"{x}-{y}" for x, y in skel)
    else:
        feats["rationale_numbers_match"] = None
    rationale_ok = feats["rationale_conclusion_matches_label"] is not False and feats["rationale_numbers_match"] is not False
    if res.answer == rec["label"]:
        if rationale_ok:
            out.update(verdict="consistent", reason="engine agrees with label")
        else:
            out.update(verdict="rationale_error", reason="label correct, rationale inconsistent",
                       repair={"target": res.derivation})
        return out
    if not (agree_all and grounded):
        out.update(verdict="unresolved", reason="formalizations disagree or are not grounded in the text")
    elif feats["rationale_numbers_match"] is False:
        out.update(verdict="premise_mismatch", reason="rationale reasons about relations the premise does not state",
                   repair={"label": res.answer, "target": res.derivation})
    else:
        out.update(verdict="label_error", reason="the premise implies the other answer",
                   repair={"label": res.answer, "target": res.derivation})
    return out


def reading(schema: dict) -> str:
    return "\n".join(["Variables: " + ", ".join(schema.get("variables", [])),
                      "Correlated pairs: " + "; ".join(f"{x}-{y}" for x, y in schema.get("corr", [])),
                      "Independences: " + "; ".join(f"{x} indep {y}" + (f" given {', '.join(s)}" if s else "")
                                                    for x, y, s in schema.get("indep", [])),
                      "Hypothesis: " + " ".join(map(str, schema.get("hyp") or []))])
