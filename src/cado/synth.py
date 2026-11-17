"""Synthetic causal questions: sample a causal model first, then write it as text.

Used to train the Formalizer (text -> schema) and by the Generation team. A random binary
SCM is sampled on a standard graph; every stated number is computed exactly from its joint
distribution; the engine chooses which numbers the question must state; the text is written
in one of several phrasing families. Each example records its schema and correct answer.
"""
from __future__ import annotations

import random
import string
from itertools import combinations, product

from .cladder import Parsed, decide, solve_backadj, solve_numeric
from .engine import Evidence, Graph, eval_mechanisms, evaluate

TEMPLATES = {
    "chain": ([("X", "V2"), ("V2", "Y")], [], "V2"),
    "confounding": ([("V1", "X"), ("V1", "Y"), ("X", "Y")], [], "V1"),
    "mediation": ([("X", "V2"), ("X", "Y"), ("V2", "Y")], [], "V2"),
    "collision": ([("X", "V3"), ("Y", "V3")], [], "V3"),
    "fork": ([("X", "Y"), ("V2", "Y")], [], "V2"),
    "IV": ([("V1", "X"), ("V2", "X"), ("V1", "Y"), ("X", "Y")], ["V1"], "V1"),
    "arrowhead": ([("X", "V3"), ("V2", "V3"), ("X", "Y"), ("V2", "Y"), ("V3", "Y")], [], "V3"),
    "diamond": ([("X", "V3"), ("X", "V2"), ("V2", "Y"), ("V3", "Y")], [], "V3"),
    "diamondcut": ([("V1", "V3"), ("V1", "X"), ("X", "Y"), ("V3", "Y")], [], "V3"),
    "frontdoor": ([("V1", "X"), ("X", "V3"), ("V1", "Y"), ("V3", "Y")], ["V1"], "V1"),
}
BASE = ["marginal", "correlation", "backadj", "det-counterfactual"]
QUERIES = {
    "chain": BASE + ["ate", "ett", "nie"],
    "confounding": BASE + ["ate", "ett"],
    "mediation": BASE + ["ate", "ett", "nie", "nde"],
    "collision": BASE + ["exp_away", "collider_bias"],
    "fork": BASE + ["ate", "ett"],
    "IV": BASE + ["ate"],
    "arrowhead": BASE + ["ate", "ett", "nie", "nde"],
    "diamond": BASE + ["ate", "ett", "nie"],
    "diamondcut": BASE + ["ate", "ett"],
    "frontdoor": BASE + ["ate", "ett", "nie"],
}
PREAMBLE = ("Imagine a self-contained, hypothetical world with only the following conditions, and without any "
            "unmentioned factors or causal relationships: ")


def nonsense_variable(rng: random.Random) -> dict:
    w = "".join(rng.choice(string.ascii_lowercase) for _ in range(rng.choice((4, 4, 5))))
    return {"name": w, "e1": w, "e0": f"not {w}", "g1": f"those who are {w}", "g0": f"those who are not {w}",
            "cf0": f"the individual was not {w}", "cf1": f"the individual was {w}"}


# ---------------------------------------------------------------- model sampling


def topo(nodes, edges):
    order, seen = [], set()

    def visit(v):
        if v in seen:
            return
        seen.add(v)
        for a, b in edges:
            if b == v:
                visit(a)
        order.append(v)

    for v in nodes:
        visit(v)
    return order


class SCM:
    def __init__(self, nodes, edges, rng):
        self.nodes, self.edges = nodes, edges
        self.order = topo(nodes, edges)
        self.parents = {v: [a for a, b in edges if b == v] for v in nodes}
        self.cpt = {v: {pa: min(0.97, max(0.03, rng.betavariate(0.8, 0.8)))
                        for pa in product((0, 1), repeat=len(self.parents[v]))} for v in nodes}
        self.joint = {}
        for vals in product((0, 1), repeat=len(nodes)):
            a = dict(zip(nodes, vals))
            p = 1.0
            for v in nodes:
                p1 = self.cpt[v][tuple(a[u] for u in self.parents[v])]
                p *= p1 if a[v] else 1 - p1
            self.joint[vals] = p

    def prob(self, assign: dict, cond: dict | None = None) -> float:
        cond = cond or {}

        def mass(fix):
            return sum(p for vals, p in self.joint.items()
                       if all(dict(zip(self.nodes, vals))[k] == v for k, v in fix.items()))

        den = mass(cond)
        return mass({**cond, **assign}) / den if den > 0 else 0.0


def full_evidence(scm: SCM, observed) -> Evidence:
    ev = Evidence()
    for v in observed:
        others = [u for u in observed if u != v]
        for k in range(0, 3):
            for S in combinations(others, k):
                for vals in product((0, 1), repeat=k):
                    ev.add({v: 1}, dict(zip(S, vals)), scm.prob({v: 1}, dict(zip(S, vals))))
    for a, b in combinations(observed, 2):
        for va, vb in product((0, 1), repeat=2):
            ev.add({a: va, b: vb}, None, scm.prob({a: va, b: vb}))
    return ev


def _term_to_statement(term: str):
    """'P(V2=0 | X=0)' -> ({'V2': 1}, {'X': 0}); joint terms are kept as they are."""
    inner = term[2:-1]
    tgt, cond = (inner.split("|", 1) + [""])[:2]
    t = {k.strip(): int(v) for k, v in (x.split("=") for x in tgt.split(",") if x.strip())}
    c = {k.strip(): int(v) for k, v in (x.split("=") for x in cond.split(",") if x.strip())}
    if len(t) == 1:
        t = {next(iter(t)): 1}
    return t, c


# ---------------------------------------------------------------- text


def _group(var: dict, val: int) -> str:
    return var["g1"] if val else var["g0"]


def _event(var: dict, val: int) -> str:
    return var["e1"] if val else var["e0"]


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _join(xs):
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def render_graph(V, edges, style, rng):
    if style == "A":
        order, kids = [], {}
        for a, b in edges:
            kids.setdefault(a, [])
            if a not in order:
                order.append(a)
            kids[a].append(b)
        return [f"{_cap(V[a]['name'])} has a direct effect on {_join([V[b]['name'] for b in kids[a]])}." for a in order]
    forms = ["{b} is directly caused by {a}.", "There is a direct causal link from {a} to {b}.",
             "{a} directly influences {b}."]
    f = rng.choice(forms)
    return [_cap(f.format(a=V[a]["name"], b=V[b]["name"])) for a, b in edges]


def render_term(V, target, cond, value, style, rng):
    pct = f"{round(value * 100)}%"
    if len(target) == 2:   # joint
        (a, va), (b, vb) = sorted(target.items(), key=lambda kv: kv[0] != "X")
        if style == "A":
            return f"The probability of {_event(V[a], va)} and {_event(V[b], vb)} is {pct}."
        return f"{pct} of all cases involve both {_event(V[a], va)} and {_event(V[b], vb)}."
    (y, _), = target.items()
    if not cond:
        if style == "A":
            return f"The overall probability of {V[y]['e1']} is {pct}."
        return rng.choice([f"Overall, {V[y]['e1']} occurs with probability {pct}.",
                           f"{pct} of all cases involve {V[y]['e1']}."])
    groups = _join([_group(V[c], cv) for c, cv in cond.items()])
    if style == "A":
        return f"For {groups}, the probability of {V[y]['e1']} is {pct}."
    return rng.choice([f"Among {groups}, {V[y]['e1']} happens {pct} of the time.",
                       f"Among {groups}, the chance of {V[y]['e1']} is {pct}."])


def render_question(qt, V, pol, style, extra):
    X, Y = V["X"], V["Y"]
    up = pol == "+"
    if qt == "marginal":
        w = "more" if up else "less"
        return (f"Is {Y['e1']} {w} likely than {Y['e0']} overall?" if style == "A"
                else f"Overall, is {Y['e1']} {w} likely than {Y['e0']}?")
    if qt == "correlation":
        if style == "A":
            return f"Is the chance of {Y['e1']} {'larger' if up else 'smaller'} when observing {X['e1']}?"
        return f"Is {Y['e1']} {'more' if up else 'less'} likely among {X['g1']} than among {X['g0']}?"
    if qt == "ate":
        w = "increase" if up else "decrease"
        return (f"Will {X['e1']} {w} the chance of {Y['e1']}?" if style == "A"
                else f"If we intervene to make {X['e1']} happen, does that {w} the probability of {Y['e1']}?")
    if qt == "ett":   # polarity '-' for "more likely had X not happened"
        w = "less" if up else "more"
        return f"For {X['g1']}, would it be {w} likely to see {Y['e1']} if {X['cf0']}?"
    if qt == "nie":
        through = _join([V[m]["name"] for m in extra["mediators"]])
        w = "positively" if up else "negatively"
        return (f"Does {X['name']} {w} affect {Y['name']} through {through}?" if style == "A"
                else f"Is the effect of {X['name']} on {Y['name']} that passes through {through} a {'positive' if up else 'negative'} one?")
    if qt == "nde":
        m = _join([V[v]["name"] for v in extra["mediators"]])
        w = "positively" if up else "negatively"
        return f"If we disregard the mediation effect through {m}, would {X['name']} {w} affect {Y['name']}?"
    if qt == "exp_away":
        C = V[extra["condition"]]
        return f"If we look at {C['g1']}, does the chance of {Y['e1']} {'increase' if up else 'decrease'} when {X['e1']}?"
    raise ValueError(qt)


# ---------------------------------------------------------------- examples


def _mechanisms(scm_nodes, edges, rng):
    eqs = {}
    for v in topo(scm_nodes, edges):
        ps = [a for a, b in edges if b == v]
        if not ps:
            continue
        lits = [p if rng.random() < 0.7 else f"not {p}" for p in ps]
        eqs[v] = lits[0] if len(lits) == 1 else f" {rng.choice(['or', 'and'])} ".join(lits)
    return eqs


def _mech_sentence(V, v, expr):
    toks = expr.split()
    lits, ops, i = [], [], 0
    while i < len(toks):
        if toks[i] == "not":
            lits.append(_event(V[toks[i + 1]], 0))
            i += 2
        else:
            lits.append(_event(V[toks[i]], 1))
            i += 1
        if i < len(toks):
            ops.append(toks[i])
            i += 1
    cause = lits[0] + "".join(f" {o} {l}" for o, l in zip(ops, lits[1:]))
    return f"{cause} causes {_event(V[v], 1)}."


def make_example(rng: random.Random, bank: list, style: str | None = None, graph: str | None = None,
                 qtype: str | None = None, nonsense_rate: float = 0.25, variables: dict | None = None) -> dict | None:
    """One synthetic question; `variables` (role -> variable phrases) fixes the scenario."""
    graph = graph or rng.choice(list(TEMPLATES))
    edges, unobs, adj = TEMPLATES[graph]
    qtype = qtype or rng.choice(QUERIES[graph])
    style = style or rng.choice("AAB")
    nodes = list(dict.fromkeys([v for e in edges for v in e]))
    V = {}
    for v in nodes:
        if variables:
            V[v] = dict(variables[v])
        else:
            V[v] = nonsense_variable(rng) if rng.random() < nonsense_rate else dict(rng.choice(bank))
    if len({V[v]["name"] for v in nodes}) < len(nodes):
        return None
    pol = rng.choice("+-")
    schema = {"variables": {v: V[v]["name"] for v in nodes}, "edges": [list(e) for e in edges],
              "unobserved": list(unobs), "given": [], "mechanisms": {}, "query": {"type": qtype}}
    sents = render_graph(V, edges, style, rng) + [f"{_cap(V[u]['name'])} is unobserved." for u in unobs]
    g = Graph(nodes, edges)
    observed = [v for v in nodes if v not in unobs]

    if qtype == "det-counterfactual":
        eqs = _mechanisms(nodes, edges, rng)
        roots = [v for v in topo(nodes, edges) if not g.parents(v)]
        evid = {}
        other_roots = [r for r in roots if r != "X"]
        if other_roots and rng.random() < 0.6:
            r = rng.choice(other_roots)
            evid[r] = rng.randint(0, 1)
        iv = rng.randint(0, 1)
        world = {**{r: evid.get(r, rng.randint(0, 1)) for r in roots if r != "X"}, "X": iv}
        vals = eval_mechanisms({k: e for k, e in eqs.items() if k != "X"}, topo(nodes, edges), world)
        if len([r for r in roots if r != "X" and r not in evid]):
            return None   # the counterfactual must be determined by the stated facts
        tv = rng.randint(0, 1)
        ans = "yes" if vals["Y"] == tv else "no"
        sents.append("We know that " + " ".join(_mech_sentence(V, v, e) for v, e in eqs.items()))
        if evid:
            (r, rv), = evid.items()
            sents.append(f"We observed {_event(V[r], rv)}.")
        sents.append(f"Would {_event(V['Y'], tv)} if {_event(V['X'], iv)} instead of {_event(V['X'], 1 - iv)}?")
        schema["mechanisms"] = eqs
        schema["query"].update({"intervention": {"X": iv}, "evidence": evid, "target": {"Y": tv}})
        return _finish(schema, sents, ans, graph, style)

    if qtype == "backadj":
        m1, m2 = ([adj], []) if rng.random() < 0.5 else ([], [adj])
        cb = (f"We look at how {V['X']['name']} correlates with {V['Y']['name']} case by case according to "
              f"{V[adj]['name']}.")
        gen = f"We look directly at how {V['X']['name']} correlates with {V['Y']['name']} in general."
        t1, t2 = (cb, gen) if m1 else (gen, cb)
        sents.append(f"Method 1: {t1} Method 2: {t2} To understand how {V['X']['name']} affects "
                     f"{V['Y']['name']}, is it more correct to use the Method 1 than Method 2?")
        s = solve_backadj(" ".join(sents), {v: V[v]["name"] for v in nodes}, g, "backadj")
        if s.status != "ok":
            return None
        schema["query"]["methods"] = [m1, m2]
        return _finish(schema, sents, s.answer, graph, style)

    scm = SCM(nodes, edges, rng)
    if qtype == "collider_bias":
        c = adj
        r = scm.prob({"X": 1, "Y": 1}, {c: 1}) - scm.prob({"X": 1}, {c: 1}) * scm.prob({"Y": 1}, {c: 1})
        sd = (scm.prob({"X": 1}, {c: 1}) * (1 - scm.prob({"X": 1}, {c: 1})) *
              scm.prob({"Y": 1}, {c: 1}) * (1 - scm.prob({"Y": 1}, {c: 1}))) ** 0.5
        corr = r / sd if sd > 0 else 0.0
        no_effect = rng.random() < 0.5
        sents.append(f"For {V[c]['g1']}, the correlation between {V['X']['e1']} and {V['Y']['e1']} is {corr:.2f}.")
        sents.append(f"If we look at {V[c]['g1']}, does it mean that {V['X']['e1']} "
                     f"{'does not affect' if no_effect else 'affects'} {V['Y']['e1']}?")
        schema["given"] = [[f"corr(X, Y | {c}=1)", round(corr, 2)]]
        schema["query"].update({"condition": c, "asks_no_effect": no_effect})
        return _finish(schema, sents, "yes" if no_effect else "no", graph, style)

    cond_var = adj if qtype == "exp_away" else None
    res = evaluate(g, full_evidence(scm, observed), qtype, "X", "Y", cond_var)
    if res.status != "ok":
        return None
    stated = []
    for t in res.chosen.terms:
        tg, cd = _term_to_statement(t)
        if (tg, cd) not in stated:
            stated.append((tg, cd))
    given = [(tg, cd, round(scm.prob(tg, cd), 2)) for tg, cd in stated]
    given.sort(key=lambda x: (len(x[1]), list(x[0]) != ["X"]))
    if rng.random() < 0.15:   # distractor: a true but unneeded number
        v = rng.choice(observed)
        extra = ({v: 1}, {})
        if extra not in [(a, b) for a, b, _ in given]:
            given.append((extra[0], extra[1], round(scm.prob(*extra), 2)))
    for tg, cd, val in given:
        sents.append(render_term(V, tg, cd, val, style, rng))
    mediators = sorted({u for p in g.directed_paths("X", "Y") for u in p[1:-1]})
    sents.append(render_question(qtype, V, pol, style, {"mediators": mediators, "condition": adj}))
    from .solve import estimand   # local import: solve imports this package's modules
    parsed = Parsed({v: V[v]["name"] for v in nodes}, g, estimand(qtype, g, adj if qtype == "exp_away" else None),
                    "", given, [])
    s = solve_numeric(qtype, sents[-1], parsed, pol=pol)
    if s.status not in ("ok", "borderline"):
        return None
    schema["given"] = [[_fmt(tg, cd), val] for tg, cd, val in given]
    schema["query"]["polarity"] = pol
    if qtype == "exp_away":
        schema["query"]["condition"] = adj
    ex = _finish(schema, sents, s.answer, graph, style)
    ex["robust"] = s.status == "ok"
    ex["derivation"] = s.derivation
    return ex


def _fmt(tg, cd):
    t = ", ".join(f"{k}={v}" for k, v in tg.items())
    return f"P({t} | " + ", ".join(f"{k}={v}" for k, v in cd.items()) + ")" if cd else f"P({t})"


def _finish(schema, sents, answer, graph, style):
    text = (PREAMBLE if style == "A" else "Consider the following causal setting. ") + " ".join(sents)
    return {"text": text, "schema": schema, "answer": answer, "graph": graph, "style": style,
            "query_type": schema["query"]["type"]}
