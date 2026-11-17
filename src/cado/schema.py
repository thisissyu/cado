"""Causal-model schema produced by the Formalizer, and its conversion to engine inputs.

Example (variables are named by role: X treatment, Y outcome, V1.. others):
{"variables": {"X": "husband", "V2": "wife", "Y": "alarm clock"},
 "edges": [["X", "V2"], ["X", "Y"], ["V2", "Y"]],
 "unobserved": [],
 "given": [["P(Y=1 | X=0, V2=0)", 0.08], ["P(V2=1 | X=0)", 0.74]],
 "mechanisms": {},
 "query": {"type": "nde", "polarity": "+"}}
Query fields by type: exp_away / collider_bias: "condition" (the conditioned common effect);
collider_bias: "asks_no_effect"; det-counterfactual: "intervention", "evidence", "target";
backadj: "methods" (adjustment sets of Method 1 and Method 2).
"""
from __future__ import annotations

import json

from .cladder import Parsed, parse_term_line
from .engine import Graph

FORMALIZE_INSTRUCTION = (
    "Translate the causal question below into a JSON causal model. Name the treatment X, the outcome Y "
    "and other variables V1, V2, V3 ... List every stated causal link, every stated probability as a "
    "term with value 1 for the event the text describes, any deterministic mechanisms, and the query "
    "(type and the direction the question asks about). Output only the JSON.\n\n")


def formalize_prompt(text: str) -> str:
    return FORMALIZE_INSTRUCTION + "Question:\n" + text.strip()


def dumps(schema: dict) -> str:
    return json.dumps(schema, ensure_ascii=False, separators=(", ", ": "))


def to_parsed(schema: dict) -> Parsed:
    """Engine inputs in the same structure as the CLadder reasoning parser."""
    names = dict(schema["variables"])
    edges = [tuple(e) for e in schema.get("edges", [])]
    nodes = list(dict.fromkeys(list(names) + [v for e in edges for v in e]))
    given = []
    for term, value in schema.get("given", []):
        t = parse_term_line(f"{term} = {value}")
        if t:
            given.append(t)
    return Parsed(names, Graph(nodes, edges), "", "", given, [])


def canonical(schema: dict) -> dict:
    """Order-insensitive view used to compare formalizations."""
    q = dict(schema.get("query", {}))
    if "methods" in q:
        q["methods"] = [sorted(m) for m in q["methods"]]
    return {"edges": sorted(map(tuple, schema.get("edges", []))),
            "unobserved": sorted(schema.get("unobserved", [])),
            "given": sorted((t.replace(" ", ""), round(float(v), 4)) for t, v in schema.get("given", [])),
            "mechanisms": {k: " ".join(v.split()) for k, v in sorted(schema.get("mechanisms", {}).items())},
            "query": json.dumps(q, sort_keys=True)}
