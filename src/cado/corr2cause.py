"""Corr2Cause adapter: parse premises and hypotheses, decide them from the stated (in)dependences.

A premise lists, for a closed system of N variables, which pairs correlate and which (conditional)
independences hold. Under the Markov and faithfulness assumptions this fixes a Markov equivalence class (MEC):
two variables are adjacent iff no stated independence separates them; a common neighbour Z of two non-adjacent
variables is a collider iff Z is not in their separating set. A hypothesis is valid iff it holds in every DAG of
the MEC (Corr2Cause's definition). The MEC is enumerated directly (at most 6 variables).
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field

_SYS = re.compile(r"closed system of (\d+) variables?, (.+?)\. All the statistical relations")
_CORR = re.compile(r"^([A-Z]) correlates with ([A-Z])\.$")
_IND = re.compile(r"^([A-Z]) is independent of ([A-Z])\.$")
_CI = re.compile(r"^([A-Z]) and ([A-Z]) are independent given (.+)\.$")
HYP = [("parent", re.compile(r"^([A-Z]) directly causes ([A-Z])\.$")),
       ("ancestor", re.compile(r"^([A-Z]) causes something else which causes ([A-Z])\.$")),
       ("ancestor", re.compile(r"^([A-Z]) is a cause for ([A-Z]), but not a direct one\.$")),
       ("collider", re.compile(r"^There exists at least one collider \(i\.e\., common effect\) of ([A-Z]) and ([A-Z])\.$")),
       ("confounder", re.compile(r"^There exists at least one confounder \(i\.e\., common cause\) of ([A-Z]) and ([A-Z])\.$"))]


# Corr2Cause's six templates, read from the hypothesis alone. The official data writes "X directly causes Y" for the
# "parent" template when X precedes Y alphabetically and for "child" otherwise (exact on train, dev and test).
TEMPLATE = {1: "non-parent ancestor", 2: "non-child descendant", 3: "has_collider", 4: "has_confounder"}


def template(text: str) -> str | None:
    h = text.partition("\nHypothesis:")[2].strip()
    for i, (_, rx) in enumerate(HYP):
        if (mm := rx.match(h)):
            return TEMPLATE.get(i) or ("parent" if mm.group(1) < mm.group(2) else "child")
    return None


def is_statement(s: str) -> bool:
    """A sentence the parser reads into the formal problem: the variables, a stated relation or the hypothesis."""
    if "closed system of" in s:
        return True
    s = re.sub(r"^(However, |Hypothesis: )", "", s.strip().split("are as follows: ")[-1])
    return bool(_CORR.match(s) or _IND.match(s) or _CI.match(s) or any(rx.match(s) for _, rx in HYP))


def _names(s: str) -> list:
    return [x.strip() for x in re.split(r",| and ", s) if x.strip()]


@dataclass
class C2CProblem:
    variables: list = field(default_factory=list)
    correlated: list = field(default_factory=list)          # (x, y)
    independent: list = field(default_factory=list)         # (x, y, frozenset(given))
    hypothesis: tuple | None = None                         # (kind, p, q)


def parse(text: str) -> C2CProblem:
    p = C2CProblem()
    prem, _, hyp = text.partition("\nHypothesis:")
    m = _SYS.search(prem)
    if m:
        p.variables = _names(m.group(2))
    body = prem.split("are as follows:", 1)[-1]
    for s in re.split(r"(?<=\.)\s+", body.strip()):
        s = re.sub(r"^However, ", "", s.strip())
        if (mm := _CORR.match(s)):
            p.correlated.append((mm.group(1), mm.group(2)))
        elif (mm := _IND.match(s)):
            p.independent.append((mm.group(1), mm.group(2), frozenset()))
        elif (mm := _CI.match(s)):
            p.independent.append((mm.group(1), mm.group(2), frozenset(_names(mm.group(3)))))
    h = hyp.strip()
    for kind, rx in HYP:
        if (mm := rx.match(h)):
            p.hypothesis = (kind, mm.group(1), mm.group(2))
            break
    return p


def _ancestors(edges, v):
    out, stack = set(), [v]
    while stack:
        x = stack.pop()
        for a, b in edges:
            if b == x and a not in out:
                out.add(a)
                stack.append(a)
    return out


def _acyclic(nodes, edges):
    return all(v not in _ancestors(edges, v) for v in nodes)


def mec(p: C2CProblem):
    """(skeleton edges, v-structures, list of DAGs as edge sets) of the stated relations, or None if inconsistent."""
    V = p.variables
    sep = {}
    for x, y, s in p.independent:
        sep.setdefault(frozenset((x, y)), s)
    skel = [tuple(sorted(e)) for e in itertools.combinations(V, 2) if frozenset(e) not in sep]
    adj = {v: set() for v in V}
    for a, b in skel:
        adj[a].add(b)
        adj[b].add(a)
    colliders = set()      # (x, z, y) with x < y: x -> z <- y
    noncoll = set()
    for x, y in itertools.combinations(V, 2):
        if frozenset((x, y)) not in sep:
            continue
        for z in adj[x] & adj[y]:
            (colliders if z not in sep[frozenset((x, y))] else noncoll).add((min(x, y), z, max(x, y)))
    dags = []
    for orient in itertools.product((0, 1), repeat=len(skel)):
        E = {(a, b) if o == 0 else (b, a) for (a, b), o in zip(skel, orient)}
        ok = all((x, z) in E and (y, z) in E for x, z, y in colliders) and \
            not any((x, z) in E and (y, z) in E for x, z, y in noncoll)
        if ok and _acyclic(V, E):
            dags.append(E)
    return skel, colliders, dags


def holds(kind: str, a: str, b: str, E: set, V: list) -> bool:
    if kind == "parent":
        return (a, b) in E
    if kind == "ancestor":   # Corr2Cause's convention for both phrasings: an indirect causal path a ->* z -> b exists
        return any(z not in (a, b) and (z, b) in E and a in _ancestors(E, z) for z in V)
    if kind == "collider":
        return any((a, z) in E and (b, z) in E for z in V if z not in (a, b))
    if kind == "confounder":
        return any((z, a) in E and (z, b) in E for z in V if z not in (a, b))
    raise ValueError(kind)


@dataclass
class C2CResult:
    status: str                     # ok | inconsistent | unsupported
    answer: str | None = None       # yes (valid) / no (invalid)
    n_dags: int = 0
    derivation: str | None = None


def solve(p: C2CProblem) -> C2CResult:
    if not p.variables or p.hypothesis is None:
        return C2CResult("unsupported")
    skel, coll, dags = mec(p)
    if not dags:
        return C2CResult("inconsistent")
    kind, a, b = p.hypothesis
    every = all(holds(kind, a, b, E, p.variables) for E in dags)
    some = sum(holds(kind, a, b, E, p.variables) for E in dags)
    lines = ["Variables: " + ", ".join(p.variables) + ".",
             "Adjacent pairs (no stated independence separates them): " + (", ".join(f"{x}-{y}" for x, y in skel) or "none") + ".",
             "Colliders (common neighbour outside the separating set): " +
             (", ".join(f"{x}->{z}<-{y}" for x, z, y in sorted(coll)) or "none") + ".",
             f"The Markov equivalence class has {len(dags)} DAG{'s' if len(dags) != 1 else ''}.",
             {"parent": f"Hypothesis: {a} is a parent of {b}.", "ancestor": f"Hypothesis: {a} causes {b} through another variable.",
              "collider": f"Hypothesis: {a} and {b} have a common effect.",
              "confounder": f"Hypothesis: {a} and {b} have a common cause."}[kind],
             f"It holds in {some} of {len(dags)} DAGs, so it is {'valid' if every else 'not valid'}."]
    return C2CResult("ok", "yes" if every else "no", len(dags), "\n".join(lines))


# ---------------------------------------------------------------- text, schema, synthetic problems

HYP_TEXT = {"parent": "{a} directly causes {b}.", "ancestor": "{a} causes something else which causes {b}.",
            "ancestor2": "{a} is a cause for {b}, but not a direct one.",
            "collider": "There exists at least one collider (i.e., common effect) of {a} and {b}.",
            "confounder": "There exists at least one confounder (i.e., common cause) of {a} and {b}."}
C2C_FORMALIZE_INSTRUCTION = (
    "Translate the premise and hypothesis below into JSON: the variables, every stated correlation as [X, Y], "
    "every stated independence as [X, Y, [conditioning variables]] (an empty list for an unconditional one), and "
    "the hypothesis as [type, first variable, second variable] with type parent, ancestor, collider or confounder. "
    "Output only the JSON.\n\n")


def c2c_formalize_prompt(text: str) -> str:
    return C2C_FORMALIZE_INSTRUCTION + text.strip()


def _join(xs):
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def render(V: list, corr: list, indep: list, hyp: tuple, phrasing: str | None = None) -> str:
    """Corr2Cause text: correlations, then independences in sorted order, the first one after 'However,'."""
    cs = [f"{x} correlates with {y}." for x, y in sorted(tuple(sorted(c)) for c in corr)]
    keyed = sorted((tuple(sorted((a, b))), tuple(sorted(s))) for a, b, s in indep)   # by pair, then conditioning set
    ins = [f"{x} is independent of {y}." if not s else f"{x} and {y} are independent given {_join(list(s))}."
           for (x, y), s in keyed]
    if cs and ins:
        ins[0] = "However, " + ins[0]
    kind, a, b = hyp
    key = phrasing or kind
    return (f"Premise: Suppose there is a closed system of {len(V)} variables, {_join(V)}. All the statistical relations "
            f"among these {len(V)} variables are as follows: " + " ".join(cs + ins) +
            "\nHypothesis: " + HYP_TEXT[key].format(a=a, b=b))


def to_schema(p: C2CProblem) -> dict:
    return {"variables": list(p.variables), "corr": [[x, y] for x, y in p.correlated],
            "indep": [[x, y, sorted(s)] for x, y, s in p.independent],
            "hyp": list(p.hypothesis) if p.hypothesis else None}


def from_schema(schema: dict) -> C2CProblem:
    p = C2CProblem(variables=list(schema["variables"]))
    for x, y in schema.get("corr", []):
        p.correlated.append((str(x), str(y)))
    for x, y, s in schema.get("indep", []):
        p.independent.append((str(x), str(y), frozenset(map(str, s))))
    h = schema.get("hyp")
    p.hypothesis = (h[0], h[1], h[2]) if h else None
    return p


def c2c_canonical(schema: dict) -> str:
    import json
    try:
        p = from_schema(schema)
    except (KeyError, TypeError, ValueError, AttributeError, IndexError):
        return json.dumps(schema, sort_keys=True)
    return json.dumps({"v": sorted(p.variables), "c": sorted(tuple(sorted(c)) for c in p.correlated),
                       "i": sorted((tuple(sorted((x, y))), tuple(sorted(s))) for x, y, s in p.independent),
                       "h": p.hypothesis}, sort_keys=True)


def make_problem(rng, n_vars: int | None = None, kind: str | None = None) -> dict | None:
    """A synthetic Corr2Cause problem: random DAG, all its d-separations and dependent pairs, a hypothesis."""
    from .engine import Graph
    n = n_vars or rng.choice((4, 5, 5, 6, 6, 6))
    V = list("ABCDEF"[:n])
    order = V[:]
    rng.shuffle(order)
    E = [(order[i], order[j]) for i in range(n) for j in range(i + 1, n) if rng.random() < rng.choice((0.3, 0.45, 0.6))]
    g = Graph(V, E)
    corr, indep = [], []
    for x, y in itertools.combinations(V, 2):
        others = [v for v in V if v not in (x, y)]
        if not g.d_separated(x, y, set()):
            corr.append((x, y))
        for k in range(len(others) + 1):
            for S in itertools.combinations(others, k):
                if g.d_separated(x, y, set(S)):
                    indep.append((x, y, frozenset(S)))
    kind = kind or rng.choice(("parent", "ancestor", "ancestor2", "collider", "confounder"))
    a, b = rng.sample(V, 2)
    text = render(V, corr, indep, ("ancestor" if kind == "ancestor2" else kind, a, b), phrasing=kind)
    p = parse(text)
    s = solve(p)
    if s.status != "ok":
        return None
    return {"text": text, "schema": to_schema(p), "label": s.answer, "derivation": s.derivation,
            "query_type": "ancestor" if kind == "ancestor2" else kind, "n_vars": n, "n_dags": s.n_dags}
