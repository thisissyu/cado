"""Solve a causal-model schema (Formalizer output) with the engine.

Returns the same Solved record as the CLadder adapter, including a derivation in the
training-target format, so repaired samples look exactly like clean ones.
"""
from __future__ import annotations

from itertools import product

from .cladder import (NUMERIC_TYPES, Parsed, Solved, _edges_line, _let_line, _parent_equations, _show_eq,
                      _topo, solve_numeric)
from .engine import Graph, backdoor_ok, eval_mechanisms
from .schema import to_parsed


def estimand(qt: str, g: Graph, cond: str | None = None) -> str:
    meds = sorted({v for p in g.directed_paths("X", "Y") for v in p[1:-1]})
    if qt == "marginal":
        return "P(Y)"
    if qt == "correlation":
        return "P(Y | X)"
    if qt == "ate":
        return "E[Y | do(X = 1)] - E[Y | do(X = 0)]"
    if qt == "ett":
        return "E[Y_{X = 1} - Y_{X = 0} | X = 1]"
    if qt == "nie":
        return "E[Y_{X=0, " + ", ".join(f"{m}=1" for m in meds) + "} - Y_{X=0, " + ", ".join(f"{m}=0" for m in meds) + "}]"
    if qt == "nde":
        return "E[Y_{X=1, " + ", ".join(f"{m}=0" for m in meds) + "} - Y_{X=0, " + ", ".join(f"{m}=0" for m in meds) + "}]"
    if qt == "exp_away":
        return f"P(Y = 1 | X = 1, {cond} = 1] - P(Y = 1 | {cond} = 1)"
    if qt == "collider_bias":
        return f"E[Y = 1 | do(X = 1), {cond} = 1] - E[Y = 1 | do(X = 0), {cond} = 1]"
    return ""


def solve(schema: dict) -> Solved:
    try:
        return _solve(schema)
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, SyntaxError, NameError) as e:
        return Solved("invalid", None, None, note=f"schema not solvable: {type(e).__name__}: {e}")


def _solve(schema: dict) -> Solved:
    q = schema["query"]
    qt = q["type"]
    p = to_parsed(schema)
    g = p.graph
    if not g.is_dag():
        return Solved("invalid", None, None, note="graph has a cycle")
    if qt in NUMERIC_TYPES:
        cond = q.get("condition")
        p2 = Parsed(p.names, g, estimand(qt, g, cond), "", p.given, [])
        return solve_numeric(qt, "", p2, pol=q.get("polarity"))
    if qt == "backadj":
        s1, s2 = (set(m) for m in q["methods"])
        ok1, ok2 = backdoor_ok(g, "X", "Y", s1), backdoor_ok(g, "X", "Y", s2)
        ans = "yes" if ok1 and (not ok2 or len(s1) < len(s2)) else "no"

        def show(s):
            return "{" + ", ".join(sorted(s)) + "}"

        def why(s, ok):
            if ok:
                return f"{show(s)} blocks all backdoor paths from X to Y."
            if s & g.descendants("X"):
                return f"{show(s)} contains a descendant of X, so it is not a valid adjustment set."
            return f"{show(s)} leaves a backdoor path from X to Y open."

        lines = [_let_line(p.names), _edges_line(g), "Backdoor adjustment set for Y given X",
                 f"Method 1 conditions on {show(s1)}; Method 2 conditions on {show(s2)}.", why(s1, ok1), why(s2, ok2)]
        if ok1 and ok2:
            lines.append("Both sets are valid; the smaller set is preferred.")
        lines.append(f"Method 1 is {'more' if ans == 'yes' else 'not more'} correct than Method 2.")
        return Solved("ok", ans, "\n".join(lines), float(ans == "yes"), "backdoor_criterion")
    if qt == "collider_bias":
        if "Y" in g.descendants("X") or "X" in g.descendants("Y"):
            return Solved("unsupported", None, None, note="X and Y are causally connected")
        ans = "yes" if q.get("asks_no_effect") else "no"
        cond = q.get("condition")
        lines = [_let_line(p.names), _edges_line(g), estimand(qt, g, cond), "X and Y do not affect each other.", "0", ans]
        return Solved("ok", ans, "\n".join(lines), 0.0, "collider_no_effect")
    if qt == "det-counterfactual":
        eqs = _parent_equations(dict(schema.get("mechanisms", {})), g)
        order = _topo(g)
        roots = [v for v in order if not g.parents(v)]
        inter = {k: int(v) for k, v in q["intervention"].items()}
        evid = {k: int(v) for k, v in q.get("evidence", {}).items()}
        (target, tval), = q["target"].items()
        if eqs is None or any(v not in eqs for v in order if v not in roots):
            return Solved("insufficient", None, None, note="mechanisms do not determine every variable")
        outcomes = set()
        for assign in product((0, 1), repeat=len(roots)):
            world = dict(zip(roots, assign))
            factual = eval_mechanisms(eqs, order, world)
            if any(factual[k] != v for k, v in evid.items()):
                continue
            cf = {r: world[r] for r in roots if r not in inter}
            outcomes.add(eval_mechanisms({k: e for k, e in eqs.items() if k not in inter}, order, {**cf, **inter})[target])
        if len(outcomes) != 1:
            return Solved("insufficient", None, None, note="evidence does not determine the counterfactual")
        val = outcomes.pop()
        holds = val == int(tval)
        cond_s = ", ".join(f"{k}={v}" for k, v in evid.items())
        head = [_let_line(p.names), _edges_line(g),
                f"{target}_{{" + ", ".join(f"{k}={v}" for k, v in inter.items()) + f"}} = {tval} | {cond_s}".rstrip(),
                f"Solve for {target}, given the evidence and the action"]
        lines = head + [f"{k} = {v}" for k, v in evid.items()]
        lines += [f"{v} = {_show_eq(eqs[v])}" for v in order if v in eqs and v not in inter]
        lines += [f"{target} = {val}", str(int(holds))]
        return Solved("ok", "yes" if holds else "no", "\n".join(lines), float(holds), "det_counterfactual")
    return Solved("unsupported", None, None, note=f"query type {qt}")
