"""Synthetic CauGym-style problems: sample a causal model first, then write it in CauGym's surface format.

Used to train the CauGym Formalizer (text -> schema) and by the Generation team. Like CauGym, every problem has
10 named binary variables on a random DAG (11-27 links); the query type fixes which variables carry stated
probabilities (treatment, outcome, adjustment set, mediators, conditioned parents). The stated numbers are computed
exactly from a random binary SCM over those variables and rounded to 4 decimals; the engine gives the answer.
Every example is re-read by the deterministic CauGym parser; examples whose reading differs are discarded, so the
schema target is exactly what the text states.
"""
from __future__ import annotations

import itertools
import random
import string

from .caugym import (EFFECT_TYPES, TYPE_NAMES, CGProblem, CGQuery, derive, label_of, parse, read_query, solve,
                     to_schema)
from .engine import Graph, backdoor_ok

LETTERS = "ABCDEFGHIJ"
PRE = ("Input Info: Imagine a self-contained, hypothetical world with only the following conditions, and without "
       "any unmentioned factors or causal relationships:")
TAIL_EFFECT = ('Provide the calculation result to four decimal places and a final "yes" or "no" answer in JSON '
               'format, like {"ANSWER": "Yes", "PROB": "0.1234"}:')
TAIL_BOUND = 'Provide the calculation result to four decimal places in JSON format, like {"PROB": "0.1234"}:'
TYPES = ("ATE", "ETT", "NDE", "NIE", "CDE", "PN", "PS")


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _variables(rng: random.Random, bank: list, n: int = 10) -> list:
    if rng.random() < 0.3:      # CauGym also uses nonsense names
        names = set()
        while len(names) < n:
            names.add("".join(rng.choice(string.ascii_lowercase) for _ in range(4)))
        return [{"name": x, "v0": "low", "v1": "high"} for x in names]
    vs = [dict(v) for v in rng.sample(bank, n)]
    for v in vs:
        if rng.random() < 0.4:
            v["v0"], v["v1"] = "low", "high"
    return vs


def _dag(rng: random.Random, n: int = 10):
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    return sorted(rng.sample(pairs, rng.randint(11, 27)))


def _min_backdoor(rng, g: Graph, x: str, y: str, base: set, cand: list, max_size: int):
    for k in range(max_size + 1):
        sets = [set(c) for c in itertools.combinations(cand, k)]
        rng.shuffle(sets)
        for z in sets:
            if backdoor_ok(g, x, y, base | z):
                return z
    return None


class _Joint:
    """Exact distribution of a random binary SCM restricted to a few variables."""

    def __init__(self, rng, nodes, edges):
        self.nodes = nodes      # topological order
        pa = {v: [a for a, b in edges if b == v and a in nodes] for v in nodes}
        cpt = {v: {k: min(0.98, max(0.02, rng.betavariate(0.9, 0.9))) for k in itertools.product((0, 1), repeat=len(pa[v]))}
               for v in nodes}
        self.p = {}
        for vals in itertools.product((0, 1), repeat=len(nodes)):
            a = dict(zip(nodes, vals))
            pr = 1.0
            for v in nodes:
                q = cpt[v][tuple(a[u] for u in pa[v])]
                pr *= q if a[v] else 1 - q
            self.p[vals] = pr

    def marg(self, assign: dict) -> float:
        idx = [self.nodes.index(k) for k in assign]
        return sum(pr for vals, pr in self.p.items() if all(vals[i] == assign[k] for i, k in zip(idx, assign)))

    def cond(self, target: dict, cond: dict) -> float:
        den = self.marg(cond) if cond else 1.0
        return self.marg({**target, **cond}) / den


def _assigns(vs):
    return [dict(zip(vs, vals)) for vals in itertools.product((0, 1), repeat=len(vs))]


def make_problem(rng: random.Random, bank: list, qtype: str | None = None, trivial: bool | None = None) -> dict | None:
    """One synthetic problem: text, reference schema, answer, derivation; None if the draw is unusable."""
    qtype = qtype or rng.choice(TYPES)
    if trivial is None:
        trivial = qtype in EFFECT_TYPES and rng.random() < 0.1
    V = _variables(rng, bank)
    E = _dag(rng)
    L = LETTERS
    g = Graph(list(L), [(L[i], L[j]) for i, j in E])
    name = {L[i]: V[i]["name"] for i in range(10)}
    word = {L[i]: (V[i]["v0"], V[i]["v1"]) for i in range(10)}
    pairs = [(a, b) for a in L for b in L if a != b]
    rng.shuffle(pairs)
    pick = None
    for x, y in pairs:
        desc = y in g.descendants(x)
        if trivial:
            ok = {"ATE": not desc, "ETT": not desc, "NDE": desc and (x, y) not in g.edges,
                  "CDE": desc and (x, y) not in g.edges,
                  "NIE": (x, y) in g.edges and not any(len(p) > 2 for p in g.directed_paths(x, y))}[qtype]
            if ok:
                pick = (x, y, set(), set(), set())
                break
            continue
        if not desc:
            continue
        non_desc = [v for v in L if v not in g.descendants(x) and v not in (x, y)]
        meds = sorted({v for p in g.directed_paths(x, y) for v in p[1:-1]})
        if qtype in ("ATE", "PN", "PS", "ETT"):
            z = _min_backdoor(rng, g, x, y, set(), non_desc, 1)       # CauGym: at most one adjustment variable
            if z is not None:
                pick = (x, y, z, set(), set())
        elif qtype in ("NDE", "NIE"):
            if qtype == "NDE" and (x, y) not in g.edges or qtype == "NIE" and not meds or len(meds) > 2:
                continue
            z = _min_backdoor(rng, g, x, y, set(), non_desc, 1)
            if z is not None and len(z) + len(meds) <= 2:            # CauGym: at most 4 lettered variables
                pick = (x, y, z, set(meds), set())
        else:   # CDE: condition on the outcome's other parents
            if (x, y) not in g.edges:
                continue
            c = set(g.parents(y)) - {x}
            if not c or len(c) > 8:
                continue
            z = _min_backdoor(rng, g, x, y, c, [v for v in non_desc if v not in c], 1)
            if z is not None:
                pick = (x, y, z, set(), c)
        if pick:
            break
    if not pick:
        return None
    X, Y, Z, M, C = pick
    xv, yv = rng.randint(0, 1), rng.randint(0, 1)
    stmts = []

    def code(v, b):
        return f"{name[v]} being {word[v][b]} ({v}={b})"

    def say(target: dict, cond: dict, val: float):
        if not cond and len(target) == 1:
            stmts.append(f"The probability of {code(*next(iter(target.items())))} is {val:.4f}.")
        elif not cond:
            stmts.append("The probability of " + " and ".join(code(k, b) for k, b in target.items()) + f" is {val:.4f}.")
        else:
            cs = [code(k, b) for k, b in cond.items()]
            head = cs[0] if len(cs) == 1 else ", ".join(cs[:-1]) + " and " + cs[-1]
            (tk, tb), = target.items()
            stmts.append(f"For those with {head}, the probability of {code(tk, tb)} is {val:.4f}.")

    if not trivial:
        S = [v for v in L if v in {X, Y} | Z | M | C]
        J = _Joint(rng, S, [(L[i], L[j]) for i, j in E])
        rnd = lambda tg, cd: round(J.cond(tg, cd), 4)
        zl, ml = sorted(Z), sorted(M)
        if qtype == "ATE":
            for a in _assigns(zl):
                for xx in (0, 1):
                    say({Y: yv}, {X: xx, **a}, rnd({Y: yv}, {X: xx, **a}))
            if len(zl) == 1:
                b = rng.randint(0, 1)
                say({zl[0]: b}, {}, rnd({zl[0]: b}, {}))
            elif len(zl) == 2:
                for a in _assigns(zl):
                    say(a, {}, rnd(a, {}))
        elif qtype == "ETT":
            x0 = 1 - xv
            say({Y: yv}, {X: x0}, rnd({Y: yv}, {X: x0}))
            for a in _assigns(zl):
                say({Y: yv}, {X: xv, **a}, rnd({Y: yv}, {X: xv, **a}))
            for b in ((0, 1) if zl and rng.random() < 0.5 else (rng.randint(0, 1),) if zl else ()):
                say({zl[0]: b}, {X: x0}, rnd({zl[0]: b}, {X: x0}))
        elif qtype in ("NDE", "NIE"):
            for am in _assigns(ml):
                for az in _assigns(zl):
                    for xx in (0, 1):
                        say({Y: yv}, {X: xx, **am, **az}, rnd({Y: yv}, {X: xx, **am, **az}))
            for m in ml:
                for az in _assigns(zl):
                    for xx in (0, 1):
                        b = rng.randint(0, 1)
                        say({m: b}, {X: xx, **az}, rnd({m: b}, {X: xx, **az}))
            if zl:
                b = rng.randint(0, 1)
                say({zl[0]: b}, {}, rnd({zl[0]: b}, {}))
        elif qtype == "CDE":
            cv = {c: rng.randint(0, 1) for c in sorted(C)}
            for az in _assigns(zl):
                for xx in (0, 1):
                    say({Y: yv}, {X: xx, **cv, **az}, rnd({Y: yv}, {X: xx, **cv, **az}))
            if zl:
                b = rng.randint(0, 1)
                say({zl[0]: b}, {}, rnd({zl[0]: b}, {}))
        else:   # PN / PS: factual (fx, fy), counterfactual (1 - fx, 1 - fy)
            fx, fy = rng.randint(0, 1), rng.randint(0, 1)
            bound = rng.choice(("lower", "upper"))
            cx, cy = 1 - fx, 1 - fy
            yy = fy if (qtype == "PN" and bound == "lower") else cy
            for a in _assigns(zl):
                b = rng.choice((yy, 1 - yy))
                say({Y: b}, {X: cx, **a}, rnd({Y: b}, {X: cx, **a}))
            if zl:
                b = rng.randint(0, 1)
                say({zl[0]: b}, {}, rnd({zl[0]: b}, {}))
            if bound == "lower":
                b = rng.choice((yy, 1 - yy))
                say({Y: b}, {}, rnd({Y: b}, {}))
            else:
                say({X: cx, Y: cy}, {}, rnd({X: cx, Y: cy}, {}))
            say({X: fx, Y: fy}, {}, rnd({X: fx, Y: fy}, {}))
        rng.shuffle(stmts)
    nx, ny = name[X], name[Y]
    wx, wy = word[X][xv], word[Y][yv]
    if qtype == "ATE":
        question = f"If {nx} is changed to be {wx}, will {ny} be more likely to be {wy}?"
    elif qtype == "ETT":
        question = (f"For those with {nx} being {word[X][1 - xv]}, if their {nx} had been {wx}, would the {ny} have "
                    f"been more likely to be {wy}?")
    elif qtype == "NDE":
        question = f"Suppose the mediator keeps constant when {nx} is changed to be {wx}, would the {ny} have been more likely to be {wy}?"
    elif qtype == "NIE":
        question = (f"Suppose {nx} is held constant and the mediator changes to whatever value it would have attained "
                    f"under {nx} changing to be {wx}, would {ny} have been more likely to be {wy}?")
    elif qtype == "CDE":
        if trivial:
            C = set(rng.sample([v for v in L if v not in (X, Y)], rng.randint(1, 3)))
            cv = {c: rng.randint(0, 1) for c in sorted(C)}
        cs = [f"{name[c]} being {word[c][b]}" for c, b in cv.items()]
        head = cs[0] if len(cs) == 1 else ", ".join(cs[:-1]) + " and " + cs[-1]
        question = f"Conditioned on {head}, if the {nx} had been {wx}, would the {ny} have been more likely to be {wy}?"
    else:
        link = "of the" if qtype == "PN" else "that"
        question = (f"Given that {nx} was {word[X][fx]} and {ny} was {word[Y][fy]}, what is the {bound} bound of the "
                    f"probability {link} {ny} would have been {word[Y][cy]} if the {nx} had been {word[X][cx]}?")
    links = "".join(f"{_cap(name[L[i]])} has a direct effect on {name[L[j]]}." for i, j in E)
    text = (PRE + links + "\n" + " ".join(stmts) + (" " if stmts else "") + "\n"
            + f"Instruction: Consider the {TYPE_NAMES[qtype]} ({qtype}) of {nx} on {ny}.\n"
            + f"Question: {question}\n" + (TAIL_EFFECT if qtype in EFFECT_TYPES else TAIL_BOUND))
    # the deterministic parser must read back exactly this problem
    p = parse(text)
    q = read_query(p)
    if (len(p.given) != len(stmts) or len(p.edges) != len(E)
            or any(p.names.get(v) != " ".join(name[v].lower().split()) for v in p.names)):
        return None
    res = solve(p, q)
    if res.status != "ok" or (trivial and res.note == ""):
        return None
    if not trivial and (q.X != X or q.Y != Y or res.note):
        return None
    d = derive(p, q, res)
    if d is None:
        return None
    return {"text": text, "schema": to_schema(p, q), "query_type": qtype, "trivial": trivial,
            "value": res.value, "answer": res.answer, "label": label_of(qtype, res.value, res.answer), "derivation": d}
