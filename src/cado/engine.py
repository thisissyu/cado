"""Symbolic causal engine for binary causal models.

Input: a DAG, stated probabilities (evidence) and a query. The engine enumerates the
identification formulas that are valid for the graph (back-door, front-door, instrumental
variable, mediation), evaluates every one whose terms can be derived from the evidence,
and reports the value, the formula, the arithmetic and whether the candidates agree.

Formulas that are not exact under the graph but are used by a dataset's generator are
kept as explicit, flagged *conventions* (e.g. CLadder's ETT with a confounder uses P(Z)
instead of P(Z | X=1)). Callers decide whether a convention is acceptable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations, product

# ---------------------------------------------------------------- evidence


def _key(assign: dict) -> tuple:
    return tuple(sorted(assign.items()))


def fmt_term(target: dict, cond: dict | None = None) -> str:
    t = ", ".join(f"{k}={v}" for k, v in target.items())
    if cond:
        return f"P({t} | " + ", ".join(f"{k}={v}" for k, v in cond.items()) + ")"
    return f"P({t})"


class Evidence:
    """Stated probabilities over binary variables, with simple derivation rules."""

    def __init__(self):
        self.cond: dict[tuple, float] = {}   # (target_key, cond_key) -> value, single-variable target
        self.joint: dict[tuple, float] = {}  # assignment key -> value
        self.stated: list[str] = []

    def add(self, target: dict, cond: dict | None, value: float):
        cond = cond or {}
        self.stated.append(fmt_term(target, cond))
        if len(target) == 1:
            self.cond[(_key(target), _key(cond))] = value
        elif not cond:
            self.joint[_key(target)] = value
        else:
            raise ValueError("joint conditional terms are not supported")

    def p(self, var: str, val: int, cond: dict | None = None, depth: int = 0) -> float | None:
        """P(var=val | cond) from stated terms, complements, joints or marginalization."""
        cond = dict(cond or {})
        if var in cond:
            return float(cond[var] == val)
        k = (_key({var: val}), _key(cond))
        if k in self.cond:
            return self.cond[k]
        k1 = (_key({var: 1 - val}), _key(cond))
        if k1 in self.cond:
            return 1.0 - self.cond[k1]
        if depth > 2:
            return None
        # conditional from joint: P(V=v | C=c) = P(V=v, C=c) / P(C=c)
        if len(cond) == 1:
            num = self.pj({var: val, **cond}, depth + 1)
            (cv, cval), = cond.items()
            den = self.p(cv, cval, None, depth + 1)
            if num is not None and den:
                return num / den
        # marginalization over one stated parent: P(V) = sum_u P(V | U=u) P(U)
        if not cond:
            for (tk, ck) in list(self.cond):
                if tk[0][0] == var and len(ck) == 1:
                    u = ck[0][0]
                    parts = [(self.p(var, val, {u: uv}, depth + 1), self.p(u, uv, None, depth + 1)) for uv in (0, 1)]
                    if all(a is not None and b is not None for a, b in parts):
                        return sum(a * b for a, b in parts)
        return None

    def pj(self, assign: dict, depth: int = 0) -> float | None:
        """Joint probability of an assignment of at most two variables."""
        k = _key(assign)
        if k in self.joint:
            return self.joint[k]
        if len(assign) == 2:
            (a, av), (b, bv) = assign.items()
            # complement on one variable: P(a, b=0) = P(a) - P(a, b=1)
            for (x, xv), (y, yv) in (((a, av), (b, bv)), ((b, bv), (a, av))):
                other = _key({x: xv, y: 1 - yv})
                if other in self.joint:
                    px = self.p(x, xv, None, depth + 1)
                    if px is not None:
                        return px - self.joint[other]
            for (x, xv), (y, yv) in (((a, av), (b, bv)), ((b, bv), (a, av))):
                pc = self.p(x, xv, {y: yv}, depth + 1) if depth < 2 else None
                py = self.p(y, yv, None, depth + 1)
                if pc is not None and py is not None:
                    return pc * py
        return None


# ---------------------------------------------------------------- graph


@dataclass
class Graph:
    nodes: list[str]
    edges: list[tuple[str, str]]

    def parents(self, v):
        return [a for a, b in self.edges if b == v]

    def children(self, v):
        return [b for a, b in self.edges if a == v]

    def descendants(self, v):
        out, stack = set(), [v]
        while stack:
            for c in self.children(stack.pop()):
                if c not in out:
                    out.add(c)
                    stack.append(c)
        return out

    def ancestors(self, v):
        out, stack = set(), [v]
        while stack:
            for p in self.parents(stack.pop()):
                if p not in out:
                    out.add(p)
                    stack.append(p)
        return out

    def is_dag(self):
        return all(v not in self.descendants(v) for v in self.nodes)

    def without_out_edges(self, v):
        return Graph(self.nodes, [(a, b) for a, b in self.edges if a != v])

    def without_in_edges(self, v):
        return Graph(self.nodes, [(a, b) for a, b in self.edges if b != v])

    def d_separated(self, x: str, y: str, z: set) -> bool:
        """Bayes-ball style check via enumeration of undirected paths (graphs are small)."""
        adj = {n: set() for n in self.nodes}
        for a, b in self.edges:
            adj[a].add(b)
            adj[b].add(a)
        anc_z = set(z)
        for v in z:
            anc_z |= self.ancestors(v)

        def blocked(path):
            for i in range(1, len(path) - 1):
                a, m, b = path[i - 1], path[i], path[i + 1]
                collider = (a, m) in self.edges and (b, m) in self.edges
                if collider and m not in anc_z:
                    return True
                if not collider and m in z:
                    return True
            return False

        def paths(cur, target, seen):
            if cur == target:
                yield list(seen)
                return
            for n in adj[cur]:
                if n not in seen:
                    seen.append(n)
                    yield from paths(n, target, seen)
                    seen.pop()

        return all(blocked(p) for p in paths(x, y, [x]))

    def directed_paths(self, x, y):
        out = []

        def walk(cur, path):
            if cur == y:
                out.append(path)
                return
            for c in self.children(cur):
                if c not in path:
                    walk(c, path + [c])

        walk(x, [x])
        return out


def backdoor_ok(g: Graph, x: str, y: str, z: set) -> bool:
    if z & g.descendants(x):
        return False
    return g.without_out_edges(x).d_separated(x, y, z)


def frontdoor_ok(g: Graph, x: str, y: str, m: set) -> bool:
    if not m or x in m or y in m:
        return False
    if any(not (set(p[1:-1]) & m) for p in g.directed_paths(x, y)):
        return False
    if not all(backdoor_ok(g, x, mi, set()) for mi in m):
        return False
    return all(backdoor_ok(g, mi, y, {x}) for mi in m)


def instrument_ok(g: Graph, x: str, y: str, z: str) -> bool:
    if x not in g.children(z) or z in (x, y):
        return False
    if g.d_separated(z, x, set()):
        return False
    return g.without_out_edges(x).d_separated(z, y, set())


# ---------------------------------------------------------------- results


@dataclass
class Candidate:
    name: str
    formula: str
    value: float | None = None
    arithmetic: str = ""
    terms: list = field(default_factory=list)
    convention: bool = False
    recompute: object = None        # Evidence -> value, used for rounding-robustness checks


@dataclass
class Result:
    status: str                     # ok | insufficient | non_identifiable | conflict | invalid
    value: float | None = None
    chosen: Candidate | None = None
    candidates: list = field(default_factory=list)
    note: str = ""


class _Calc:
    """Records the terms and numbers a formula uses, to print its arithmetic."""

    def __init__(self, ev: Evidence):
        self.ev, self.terms, self.missing = ev, [], False

    def p(self, var, val, cond=None):
        v = self.ev.p(var, val, cond)
        if v is None:
            self.missing = True
            return 0.0
        self.terms.append(fmt_term({var: val}, cond))
        return v

    def pj(self, assign):
        v = self.ev.pj(assign)
        if v is None:
            self.missing = True
            return 0.0
        self.terms.append(fmt_term(assign))
        return v


def n2(v):
    return f"{v:.2f}"


def _diff(ev, x, y):
    c = _Calc(ev)
    a, b = c.p(y, 1, {x: 1}), c.p(y, 1, {x: 0})
    return c, a - b, f"{n2(a)} - {n2(b)}"


def _f_diff(ev, x, y, name):
    c, v, ar = _diff(ev, x, y)
    return c, Candidate(name, f"P({y}=1|{x}=1) - P({y}=1|{x}=0)", v, ar)


def _f_backdoor(ev, x, y, z, ett=False, convention=False):
    c = _Calc(ev)
    tot, parts = 0.0, []
    for zv in (0, 1):
        w = c.p(z, zv, {x: 1}) if (ett and not convention) else c.p(z, zv)
        a, b = c.p(y, 1, {z: zv, x: 1}), c.p(y, 1, {z: zv, x: 0})
        tot += w * (a - b)
        parts.append(f"{n2(w)} * ({n2(a)} - {n2(b)})")
    cond = f"|{x}=1" if (ett and not convention) else ""
    form = f"\\sum_{{{z}=v}} P({z}=v{cond})*[P({y}=1|{z}=v,{x}=1) - P({y}=1|{z}=v,{x}=0)]"
    name = ("ett" if ett else "ate") + "_backdoor" + ("_marginal_convention" if convention else "")
    return c, Candidate(name, form, tot, " + ".join(parts), convention=convention)


def _f_frontdoor(ev, x, y, m, ett=False):
    c = _Calc(ev)
    tot, parts = 0.0, []
    for mv in (0, 1):
        d = c.p(m, mv, {x: 1}) - c.p(m, mv, {x: 0})
        if ett:
            inner = c.p(y, 1, {x: 1, m: mv})
            parts.append(f"{n2(inner)} * ({n2(c.ev.p(m, mv, {x: 1}) or 0)} - {n2(c.ev.p(m, mv, {x: 0}) or 0)})")
        else:
            ps = [(c.p(y, 1, {x: h, m: mv}), c.p(x, h)) for h in (0, 1)]
            inner = sum(a * b for a, b in ps)
            parts.append(f"({n2(c.ev.p(m, mv, {x: 1}) or 0)} - {n2(c.ev.p(m, mv, {x: 0}) or 0)}) * ("
                         + " + ".join(f"{n2(a)} * {n2(b)}" for a, b in ps) + ")")
        tot += d * inner
    if ett:
        form = f"\\sum_{{{m}=v}} P({y}=1|{x}=1,{m}=v)*[P({m}=v|{x}=1) - P({m}=v|{x}=0)]"
    else:
        form = (f"\\sum_{{{m}=v}} [P({m}=v|{x}=1) - P({m}=v|{x}=0)] * "
                f"[\\sum_{{{x}=h}} P({y}=1|{x}=h,{m}=v)*P({x}=h)]")
    return c, Candidate(("ett" if ett else "ate") + "_frontdoor", form, tot, " + ".join(parts))


def _f_iv(ev, x, y, z):
    c = _Calc(ev)
    a, b = c.p(y, 1, {z: 1}), c.p(y, 1, {z: 0})
    d, e = c.p(x, 1, {z: 1}), c.p(x, 1, {z: 0})
    v = (a - b) / (d - e) if abs(d - e) > 1e-9 else None
    return c, Candidate("ate_iv", f"[P({y}=1|{z}=1)-P({y}=1|{z}=0)]/[P({x}=1|{z}=1)-P({x}=1|{z}=0)]", v,
                        f"({n2(a)} - {n2(b)}) / ({n2(d)} - {n2(e)})")


def _f_nde_med(ev, x, y, m):
    c = _Calc(ev)
    tot, parts = 0.0, []
    for mv in (0, 1):
        w = c.p(m, mv, {x: 0})
        a, b = c.p(y, 1, {x: 1, m: mv}), c.p(y, 1, {x: 0, m: mv})
        tot += w * (a - b)
        parts.append(f"{n2(w)} * ({n2(a)} - {n2(b)})")
    form = f"\\sum_{{{m}=v}} P({m}=v|{x}=0)*[P({y}=1|{x}=1,{m}=v) - P({y}=1|{x}=0,{m}=v)]"
    return c, Candidate("nde_mediation", form, tot, " + ".join(parts))


def _f_nie_med(ev, x, y, m):
    c = _Calc(ev)
    tot, parts = 0.0, []
    for mv in (0, 1):
        a = c.p(y, 1, {x: 0, m: mv})
        d1, d0 = c.p(m, mv, {x: 1}), c.p(m, mv, {x: 0})
        tot += a * (d1 - d0)
        parts.append(f"{n2(a)} * ({n2(d1)} - {n2(d0)})")
    form = f"\\sum_{{{m}=v}} P({y}=1|{x}=0,{m}=v)*[P({m}=v|{x}=1) - P({m}=v|{x}=0)]"
    return c, Candidate("nie_mediation", form, tot, " + ".join(parts))


def _f_med_confounded(ev, x, y, m, w, kind):
    """CLadder convention for a mediator confounded with the outcome by w (arrowhead graph)."""
    c = _Calc(ev)
    tot, parts = 0.0, []
    for mv, wv in product((0, 1), (0, 1)):
        pw = c.p(w, wv)
        if kind == "nde":
            a, b = c.p(y, 1, {x: 1, m: mv}), c.p(y, 1, {x: 0, m: mv})
            pm = c.p(m, mv, {x: 0, w: wv})
            tot += (a - b) * pm * pw
            parts.append(f"({n2(a)} - {n2(b)}) * {n2(pm)} * {n2(pw)}")
        else:
            a = c.p(y, 1, {x: 0, m: mv})
            d1, d0 = c.p(m, mv, {x: 1, w: wv}), c.p(m, mv, {x: 0, w: wv})
            tot += a * (d1 - d0) * pw
            parts.append(f"{n2(a)} * ({n2(d1)} - {n2(d0)}) * {n2(pw)}")
    if kind == "nde":
        form = (f"\\sum_{{{m}=v}} [\\sum_{{{w}=k}}[P({y}=1|{x}=1,{m}=v)-P({y}=1|{x}=0,{m}=v)]"
                f"*P({m}=v|{x}=0,{w}=k)*P({w}=k)]")
    else:
        form = (f"\\sum_{{{m}=v}} [\\sum_{{{w}=k}} P({y}=1|{x}=0,{m}=v)"
                f"*[P({m}=v|{x}=1,{w}=k)-P({m}=v|{x}=0,{w}=k)]*P({w}=k)]")
    return c, Candidate(f"{kind}_confounded_mediator_convention", form, tot, " + ".join(parts), convention=True)


def _f_marginal(ev, x, y):
    c = _Calc(ev)
    direct = ev.p(y, 1)
    if direct is not None and (ev.p(y, 1, {x: 1}) is None):
        c.terms.append(fmt_term({y: 1}))
        return c, Candidate("marginal_direct", f"P({y}=1)", direct, n2(direct))
    a, pa, b, pb = c.p(y, 1, {x: 1}), c.p(x, 1), c.p(y, 1, {x: 0}), c.p(x, 0)
    return c, Candidate("marginal", f"P({y}=1|{x}=1)*P({x}=1) + P({y}=1|{x}=0)*P({x}=0)",
                        a * pa + b * pb, f"{n2(pa)}*{n2(a)} + {n2(pb)}*{n2(b)}")


def _f_correlation(ev, x, y):
    c = _Calc(ev)
    j1, px1 = c.pj({x: 1, y: 1}), c.p(x, 1)
    j0 = c.pj({x: 0, y: 1})
    px0 = 1 - px1
    v = j1 / px1 - j0 / px0 if px1 > 0 and px0 > 0 else None
    return c, Candidate("correlation", f"P({x}=1, {y}=1)/P({x}=1) - P({x}=0, {y}=1)/P({x}=0)", v,
                        f"{n2(j1)}/{n2(px1)} - {n2(j0)}/{n2(px0)}")


def _f_exp_away(ev, x, y, s):
    c = _Calc(ev)
    a = c.p(y, 1, {x: 1, s: 1})
    p1, b1, p0, b0 = c.p(x, 1), c.p(y, 1, {x: 1, s: 1}), c.p(x, 0), c.p(y, 1, {x: 0, s: 1})
    v = a - (p1 * b1 + p0 * b0)
    return c, Candidate("exp_away_marginal_convention",
                        f"P({y}=1|{x}=1,{s}=1) - (P({x}=1)*P({y}=1|{x}=1,{s}=1) + P({x}=0)*P({y}=1|{x}=0,{s}=1))",
                        v, f"{n2(a)} - ({n2(p1)}*{n2(b1)} + {n2(p0)}*{n2(b0)})", convention=True)


# ---------------------------------------------------------------- identification

QUERY_TYPES = ("marginal", "correlation", "ate", "ett", "nie", "nde", "exp_away")


def candidates(g: Graph, ev: Evidence, qtype: str, x: str, y: str, cond_var: str | None = None):
    """All formulas valid for (graph, query); each is evaluated against the evidence."""
    out = []

    def add(fn, *args, **kw):
        calc, cand = fn(ev, *args, **kw)
        if not calc.missing and cand.value is not None:
            cand.terms = sorted(set(calc.terms))

            def recompute(e, fn=fn, args=args, kw=kw):
                c2, k2 = fn(e, *args, **kw)
                return None if c2.missing else k2.value

            cand.recompute = recompute
        else:
            cand.value = None
        out.append(cand)

    observed = [v for v in g.nodes if v not in (x, y)]
    no_backdoor = backdoor_ok(g, x, y, set())
    if qtype == "marginal":
        add(_f_marginal, x, y)
    elif qtype == "correlation":
        add(_f_correlation, x, y)
    elif qtype == "exp_away":
        if cond_var is not None:
            add(_f_exp_away, x, y, cond_var)
    elif qtype in ("ate", "ett"):
        ett = qtype == "ett"
        if no_backdoor:
            add(_f_diff, x, y, qtype + "_no_backdoor")
        for z in observed:
            if backdoor_ok(g, x, y, {z}) and not no_backdoor:
                add(_f_backdoor, x, y, z, ett=ett)
                if ett:
                    add(_f_backdoor, x, y, z, ett=True, convention=True)
        for m in observed:
            if frontdoor_ok(g, x, y, {m}) and not no_backdoor:
                add(_f_frontdoor, x, y, m, ett=ett)
        if not ett and not no_backdoor:
            for z in observed:
                if instrument_ok(g, x, y, z):
                    add(_f_iv, x, y, z)
    elif qtype in ("nie", "nde"):
        direct = (x, y) in g.edges
        mediators = sorted({v for p in g.directed_paths(x, y) for v in p[1:-1]})
        if not direct:
            if qtype == "nde":
                out.append(Candidate("nde_no_direct_edge", "0", 0.0, "0"))
            else:
                for c in candidates(g, ev, "ate", x, y):
                    c.name = "nie_total_" + c.name
                    out.append(c)
        elif len(mediators) == 1:
            m = mediators[0]
            confs = [w for w in observed if w != m and m in g.children(w) and w in g.ancestors(y)
                     and w not in g.descendants(x)]
            if not confs and backdoor_ok(g, x, y, set()):
                add(_f_nde_med if qtype == "nde" else _f_nie_med, x, y, m)
            for w in confs:
                add(_f_med_confounded, x, y, m, w, qtype)
    return out


def evaluate(g: Graph, ev: Evidence, qtype: str, x: str, y: str, cond_var: str | None = None,
             allow_conventions: bool = True, tol: float = 0.02) -> Result:
    if not g.is_dag():
        return Result("invalid", note="graph has a cycle")
    if x not in g.nodes or y not in g.nodes:
        return Result("invalid", note="query variables not in graph")
    cands = candidates(g, ev, qtype, x, y, cond_var)
    if not cands:
        return Result("non_identifiable", candidates=cands)
    usable = [c for c in cands if c.value is not None and (allow_conventions or not c.convention)]
    if not usable:
        return Result("insufficient", candidates=cands)
    exact = [c for c in usable if not c.convention]
    chosen = exact[0] if exact else usable[0]
    vals = [c.value for c in (exact or usable)]
    if max(vals) - min(vals) > tol:
        return Result("conflict", chosen=chosen, value=chosen.value, candidates=cands,
                      note="computable formulas disagree: " + ", ".join(f"{c.name}={c.value:.3f}" for c in usable))
    return Result("ok", value=chosen.value, chosen=chosen, candidates=cands)


# ---------------------------------------------------------------- deterministic counterfactuals


def eval_mechanisms(equations: dict[str, str], order: list[str], setting: dict[str, int]) -> dict[str, int]:
    """Evaluate boolean structural equations (e.g. 'V2': 'not X', 'Y': 'X or V2') in topological order."""
    vals = dict(setting)
    for v in order:
        if v in vals:
            continue
        expr = equations.get(v)
        if expr is None:
            raise KeyError(f"no value or equation for {v}")
        env = {k: bool(val) for k, val in vals.items()}
        vals[v] = int(bool(eval(expr, {"__builtins__": {}}, env)))  # expressions use only and/or/not
    return vals


def backdoor_sets_valid(g: Graph, x: str, y: str, sets: list[set]) -> list[bool]:
    return [backdoor_ok(g, x, y, s) for s in sets]
