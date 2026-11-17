"""CauGym adapter: parse templated CauGym problems, compute answers with standard identification formulas.

CauGym states variables by name, values by words with letter codes ("stress level being low (E=0)"),
and asks about specific treatment / outcome values. Answers are a probability to 4 decimals
(and yes/no for effect questions). Conventions (from CauGym's formal steps):
  ATE  P(y|do(x)) - P(y|do(x'))                         x = value X is changed to; yes iff > 0
  ETT  P(y|x0) - sum_z P(y|x1,z) P(z|x0)                 x0 = group value, x1 = counterfactual; yes iff < 0
  NDE  sum_{m,z} [P(y|x,m,z) - P(y|x',m,z)] P(m|x',z) P(z)   x = changed-to value; yes iff > 0
  NIE  sum_{m,z} P(y|x',m,z) [P(m|x,z) - P(m|x',z)] P(z)     x' held, mediator moves as under x; yes iff > 0
  CDE  sum_z [P(y|x,c,z) - P(y|x',c,z)] P(z)                c = conditioned values; yes iff > 0
  PN / PS   Tian-Pearl bounds (no yes/no answer)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import product

from .engine import Evidence, Graph

EPS = 0.001   # CauGym answers "No" unless the effect exceeds 0.001 in the asked direction
_GROUP = re.compile(r"([^,()]+?) being ([^,()]+?) \(([A-Z])=([01])\)")
_STMT = re.compile(r"([^.]*?\(([A-Z])=[01]\)[^.]*?) is (-?\d+\.\d+)\.")


@dataclass
class CGProblem:
    names: dict = field(default_factory=dict)        # letter -> name
    values: dict = field(default_factory=dict)       # letter -> {bit: value word}
    name_to_letter: dict = field(default_factory=dict)
    edges: list = field(default_factory=list)        # (name, name), lower-cased
    given: list = field(default_factory=list)        # (target, cond, value) with letters
    qtype: str = ""
    x: str = ""                                       # treatment name
    y: str = ""                                       # outcome name
    question: str = ""


def _norm(s: str) -> str:
    return " ".join(s.lower().replace("’", "'").split())


def parse(problem: str) -> CGProblem:
    p = CGProblem()
    # parentheses that are not value codes, e.g. "body mass index (bmi)", become brackets
    problem = re.sub(r"\(([a-z][^()]*)\)", r"[\1]", problem)
    body = problem.split("Instruction:")[0]
    info = body.split("causal relationships:", 1)[-1]
    for a, b in re.findall(r"([^.]+?) has a direct effect on ([^.]+?)\.", info):
        p.edges.append((_norm(a), _norm(b)))
    for sent, _, val in _STMT.findall(body):
        groups = _GROUP.findall(sent)
        for name, word, L, bit in groups:
            name = _norm(re.sub(r"^(for those with|the probability of|and)\s+", "", name.strip(), flags=re.I))
            p.names[L] = name
            p.values.setdefault(L, {})[int(bit)] = _norm(word)
            p.name_to_letter[name] = L
        assign = [(L, int(bit)) for _, _, L, bit in groups]
        if sent.strip().lower().startswith("for those with"):
            *cond, tgt = assign
            p.given.append((dict([tgt]), dict(cond), float(val)))
        elif len(assign) == 1:
            p.given.append((dict(assign), {}, float(val)))
        else:
            p.given.append((dict(assign), {}, float(val)))       # joint
    m = re.search(r"Instruction: Consider the .*?\((\w+)\) of (.+?) on (.+?)\.\s*\n", problem)
    if m:
        p.qtype, p.x, p.y = m.group(1), _norm(m.group(2)), _norm(m.group(3))
    q = re.search(r"Question: (.*)", problem)
    p.question = q.group(1).strip() if q else ""
    return p


def _bit(p: CGProblem, name: str, word: str) -> int | None:
    L = p.name_to_letter.get(_norm(name))
    if L is None:
        return None
    vals = p.values.get(L, {})
    w = _norm(word)
    for b, v in vals.items():
        if v == w:
            return b
    if len(vals) == 1:                       # the other value word was never stated
        (b, v), = vals.items()
        return 1 - b
    return None


@dataclass
class CGQuery:
    qtype: str
    X: str | None
    Y: str | None
    x: int | None = None          # changed-to / counterfactual treatment value
    x0: int | None = None         # factual (group / held) value
    y: int | None = None          # outcome value asked about
    cond: dict = field(default_factory=dict)      # CDE conditioning
    bound: str = ""               # PN / PS
    fx: int | None = None         # PN / PS factual x
    fy: int | None = None         # PN / PS factual y


def read_query(p: CGProblem) -> CGQuery:
    X, Y = p.name_to_letter.get(p.x), p.name_to_letter.get(p.y)
    q = CGQuery(p.qtype, X, Y)
    s = p.question
    vx = lambda w: _bit(p, p.x, w)
    vy = lambda w: _bit(p, p.y, w)
    if p.qtype == "ATE":
        m = re.search(r"is changed to be (.+?), will .+ be more likely to be (.+?)\?", s)
        if m:
            q.x, q.y = vx(m.group(1)), vy(m.group(2))
    elif p.qtype == "ETT":
        m = re.search(r"For those with .+? being (.+?), if their .+? had been (.+?), would .+ have been more likely to be (.+?)\?", s)
        if m:
            q.x0, q.x, q.y = vx(m.group(1)), vx(m.group(2)), vy(m.group(3))
    elif p.qtype == "NDE":
        m = re.search(r"is changed to be (.+?), would .+ have been more likely to be (.+?)\?", s)
        if m:
            q.x, q.y = vx(m.group(1)), vy(m.group(2))
    elif p.qtype == "NIE":
        m = re.search(r"changing to be (.+?), would .+ have been more likely to be (.+?)\?", s)
        if m:
            q.x, q.y = vx(m.group(1)), vy(m.group(2))
    elif p.qtype == "CDE":
        m = re.search(r"Conditioned on (.+?), if the .+? had been (.+?), would .+ have been more likely to be (.+?)\?", s)
        if m:
            conds = _norm(m.group(1))
            for name in sorted(p.name_to_letter, key=len, reverse=True):   # names may contain "and"
                mm = re.search(re.escape(name) + r" being ([^,]+?)(?=,| and |$)", conds)
                if mm:
                    b = _bit(p, name, mm.group(1))
                    if b is not None:
                        q.cond[p.name_to_letter[name]] = b
                    conds = conds.replace(mm.group(0), "")
            q.x, q.y = vx(m.group(2)), vy(m.group(3))
    elif p.qtype in ("PN", "PS"):
        m = re.search(r"Given that .+? was (.+?) and .+? was (.+?), what is the (lower|upper) bound of the probability "
                      r"(?:of the |that )?.+? would have been (.+?) if the .+? had been (.+?)\?", s)
        if m:
            q.fx, q.fy, q.bound = vx(m.group(1)), vy(m.group(2)), m.group(3)
            q.y, q.x = vy(m.group(4)), vx(m.group(5))
    if q.x is not None and q.x0 is None:
        q.x0 = 1 - q.x
    return q


# ---------------------------------------------------------------- computation


def _letters_graph(p: CGProblem) -> Graph:
    ids = {n: p.name_to_letter.get(n, n) for e in p.edges for n in e}
    edges = [(ids[a], ids[b]) for a, b in p.edges]
    return Graph(list(dict.fromkeys([v for e in edges for v in e])), edges)


def _cond_sets(given, target):
    return [set(c) for t, c, _ in given if set(t) == {target} and c]


def _pz(ev, z, assign):
    """P(Z=assign) for an adjustment set: a single stated marginal, or a stated joint over two variables."""
    if not z:
        return 1.0
    if len(z) == 1:
        (v,), = [tuple(z)]
        return ev.p(v, assign[v])
    return ev.pj({v: assign[v] for v in z})


def _do(ev, Y, y, X, x, Z, extra=None):
    """P(Y=y | do(X=x, extra)) = sum_z P(y | x, extra, z) P(z)."""
    extra = extra or {}
    tot = 0.0
    for vals in product((0, 1), repeat=len(Z)):
        a = dict(zip(sorted(Z), vals))
        py = ev.p(Y, y, {X: x, **extra, **a})
        pz = _pz(ev, Z, a)
        if py is None or pz is None:
            return None
        tot += py * pz
    return tot


@dataclass
class CGResult:
    status: str
    value: float | None = None
    answer: str | None = None     # "Yes" / "No" (None for PN / PS)
    note: str = ""


def solve(p: CGProblem, q: CGQuery | None = None) -> CGResult:
    q = q or read_query(p)
    g = _letters_graph(p)
    Xn = q.X or p.x
    Yn = q.Y or p.y
    # questions whose treatment does not cause the outcome (CauGym answers No / 0)
    if p.qtype in ("ATE", "ETT", "NDE", "NIE", "CDE") and p.edges:
        # a variable on no stated link causes nothing (e.g. after a link was removed from the text)
        if Xn not in g.nodes or Yn not in g.nodes or Yn not in g.descendants(Xn):
            return CGResult("ok", 0.0, "No", "no directed path")
        if p.qtype in ("NDE", "CDE") and (Xn, Yn) not in g.edges:
            return CGResult("ok", 0.0, "No", "no direct edge")
        if p.qtype == "NIE" and not any(len(path) > 2 for path in g.directed_paths(Xn, Yn)):
            return CGResult("ok", 0.0, "No", "no indirect path")
    if None in (q.X, q.Y, q.y) or q.x is None:
        return CGResult("unsupported", note="values not recognized")
    ev = Evidence()
    for t, c, v in p.given:
        ev.add(t, c, v)
    X, Y = q.X, q.Y
    ysets = _cond_sets(p.given, Y)
    try:
        if p.qtype == "ATE":
            Z = (ysets[0] - {X}) if ysets else set()
            a, b = _do(ev, Y, q.y, X, q.x, Z), _do(ev, Y, q.y, X, 1 - q.x, Z)
            v = None if a is None or b is None else a - b
            ans = None if v is None else ("Yes" if v > EPS else "No")
        elif p.qtype == "ETT":
            Z = (max(ysets, key=len) - {X}) if ysets else set()
            fact = ev.p(Y, q.y, {X: q.x0})
            cf = 0.0
            for vals in product((0, 1), repeat=len(Z)):
                aZ = dict(zip(sorted(Z), vals))
                pz = ev.p(*next(iter(aZ.items())), {X: q.x0}) if len(Z) == 1 else None
                cf = None if pz is None or cf is None else cf + ev.p(Y, q.y, {X: q.x, **aZ}) * pz
            if not Z:
                cf = ev.p(Y, q.y, {X: q.x})
            v = None if fact is None or cf is None else fact - cf
            ans = None if v is None else ("Yes" if v < -EPS else "No")
        elif p.qtype in ("NDE", "NIE"):
            others = (max(ysets, key=len) - {X}) if ysets else set()
            M = {L for L in others if any(set(t) == {L} and X in c for t, c, _ in p.given)}
            Z = others - M
            xn, xo = q.x, 1 - q.x
            tot = 0.0
            for mv in product((0, 1), repeat=len(M)):
                am = dict(zip(sorted(M), mv))
                for zv in product((0, 1), repeat=len(Z)):
                    az = dict(zip(sorted(Z), zv))
                    pz = _pz(ev, Z, az)
                    pm = lambda xx: _pm(ev, am, {X: xx, **az})
                    if p.qtype == "NDE":
                        term = (ev.p(Y, q.y, {X: xn, **am, **az}) - ev.p(Y, q.y, {X: xo, **am, **az})) * pm(xo)
                    else:
                        term = ev.p(Y, q.y, {X: xo, **am, **az}) * (pm(xn) - pm(xo))
                    tot += term * pz
            v = tot
            ans = "Yes" if v > EPS else "No"
        elif p.qtype == "CDE":
            C = q.cond
            others = (max(ysets, key=len) - {X} - set(C)) if ysets else set()
            a, b = _do(ev, Y, q.y, X, q.x, others, C), _do(ev, Y, q.y, X, 1 - q.x, others, C)
            v = None if a is None or b is None else a - b
            ans = None if v is None else ("Yes" if v > EPS else "No")
        else:   # PN / PS bounds
            Z = (max(ysets, key=len) - {X}) if ysets else set()
            py_do = round(_do(ev, Y, q.y, X, q.x, Z), 4)  # P(y_cf | do(x_cf)); CauGym rounds this step
            pxy = ev.pj({X: q.fx, Y: q.fy})                # factual
            if p.qtype == "PN":
                if q.bound == "lower":   # max{0, [P(y_f) - P(y_f | do(x_cf))] / P(x_f, y_f)}
                    v = max(0.0, (ev.p(Y, q.fy) - round(_do(ev, Y, q.fy, X, q.x, Z), 4)) / pxy)
                else:                    # min{1, [P(y_cf | do(x_cf)) - P(x_cf, y_cf)] / P(x_f, y_f)}
                    v = min(1.0, (py_do - ev.pj({X: q.x, Y: q.y})) / pxy)
            else:
                if q.bound == "lower":   # max{0, [P(y_cf|do(x_cf)) - P(y_cf)] / P(x_f, y_f)}
                    v = max(0.0, (py_do - ev.p(Y, q.y)) / pxy)
                else:                    # min{1, [P(y_cf|do(x_cf)) - P(x_cf, y_cf)] / P(x_f, y_f)}
                    v = min(1.0, (py_do - ev.pj({X: q.x, Y: q.y})) / pxy)
            ans = None
    except (TypeError, ZeroDivisionError):
        return CGResult("insufficient", note="a needed probability is not stated")
    if v is None:
        return CGResult("insufficient", note="a needed probability is not stated")
    return CGResult("ok", round(v, 4), ans)


def _pm(ev, am, cond):
    """P(M=am | cond) for a mediator set of one or two variables (product of stated conditionals)."""
    tot = 1.0
    for L, b in am.items():
        val = ev.p(L, b, cond)
        if val is None:
            raise TypeError("mediator term missing")
        tot *= val
    return tot


def solve_interval(p: CGProblem, half_unit: float = 0.00005, max_terms: int = 12, q: CGQuery | None = None):
    """Range of the answer when every stated number moves within its 4-decimal rounding (corner check)."""
    q0 = q or read_query(p)
    base = solve(p, q0)
    if base.status != "ok" or not p.given:
        return base, (base.value, base.value)
    n = len(p.given)
    shifts = product((-half_unit, half_unit), repeat=n) if n <= max_terms else \
        ([((-1) ** ((i >> k) & 1)) * half_unit for k in range(n)] for i in range(2 ** max_terms))
    lo = hi = base.value
    for sh in shifts:
        pp = CGProblem(p.names, p.values, p.name_to_letter, p.edges,
                       [(t, c, min(1.0, max(0.0, v + d))) for (t, c, v), d in zip(p.given, sh)], p.qtype, p.x, p.y,
                       p.question)
        r = solve(pp, q0)
        if r.status == "ok":
            lo, hi = min(lo, r.value), max(hi, r.value)
    return base, (lo, hi)


# ---------------------------------------------------------------- answers, derivations, schemas

EFFECT_TYPES = ("ATE", "ETT", "NDE", "NIE", "CDE")
TYPE_NAMES = {"ATE": "average treatment effect", "ETT": "effect of treatment on the treated",
              "NDE": "natural direct effect", "NIE": "natural indirect effect", "CDE": "controlled direct effect",
              "PN": "probability of necessity", "PS": "probability of sufficiency"}


def answer_json(qtype: str, value: float, answer: str | None) -> str:
    """CauGym's final answer line."""
    import json
    if qtype in EFFECT_TYPES:
        return json.dumps({"ANSWER": answer, "PROB": f"{value:.4f}"})
    return json.dumps({"PROB": f"{value:.4f}"})


def label_of(qtype: str, value: float, answer: str | None) -> str:
    """Record label: 'yes' / 'no' for effect questions, the 4-decimal value for PN / PS."""
    return answer.lower() if qtype in EFFECT_TYPES else f"{value:.4f}"


def _term(assign: dict, cond: dict | None = None) -> str:
    a = ",".join(f"{k}={v}" for k, v in assign.items())
    c = ",".join(f"{k}={v}" for k, v in (cond or {}).items())
    return f"P({a}|{c})" if c else f"P({a})"


class _Rec:
    """Evidence lookups that remember each stated or derived term for the derivation."""

    def __init__(self, ev):
        self.ev, self.terms = ev, {}

    def p(self, var, val, cond=None):
        v = self.ev.p(var, val, cond)
        if v is not None and var not in (cond or {}):
            self.terms.setdefault(_term({var: val}, cond), v)
        return v

    def pj(self, assign):
        v = self.ev.pj(assign)
        if v is not None:
            self.terms.setdefault(_term(assign), v)
        return v


def _f(v: float) -> str:
    return f"{v:.4f}"


def _assigns(Z):
    return [dict(zip(sorted(Z), vals)) for vals in product((0, 1), repeat=len(Z))]


def _set(Z) -> str:
    return "{" + ",".join(sorted(Z)) + "}" if Z else "empty set"


def _path_example(g: Graph, a: str, b: str) -> str:
    paths = sorted(g.directed_paths(a, b), key=len)
    return "->".join(paths[0]) if paths else ""


def derive(p: CGProblem, q: CGQuery | None = None, res: CGResult | None = None) -> str | None:
    """Engine derivation in CauGym's step style, ending with the answer JSON; None if not solvable."""
    q = q or read_query(p)
    res = res or solve(p, q)
    if res.status != "ok":
        return None
    qt, g = p.qtype, _letters_graph(p)
    X, Y = q.X or p.x, q.Y or p.y
    steps = []
    if res.note == "no directed path":
        steps.append(f"Check whether treatment ({X}) is a cause of outcome ({Y}). There is no directed path from "
                     f"{X} to {Y}, so {X} is not a cause of {Y} and the answer is No.")
    elif res.note == "no direct edge":
        steps.append(f"Check whether there is an edge from treatment ({X}) to outcome ({Y}). There is no edge "
                     f"{X}->{Y}, so there is no direct effect and the answer is No.")
    elif res.note == "no indirect path":
        steps.append(f"Check whether there is an indirect connection from treatment ({X}) to outcome ({Y}). No "
                     f"directed path with three or more vertices leads from {X} to {Y}, so the answer is No.")
    else:
        steps += _derive_numeric(p, q, res, g)
        if steps is None or None in steps:
            return None
    text = "\n".join(f"Step {i}: {s}" for i, s in enumerate(steps, 1))
    return text + "\n" + answer_json(qt, res.value, res.answer)


def _derive_numeric(p, q, res, g):
    ev = Evidence()
    for t, c, v in p.given:
        ev.add(t, c, v)
    r = _Rec(ev)
    X, Y, qt = q.X, q.Y, p.qtype
    ysets = _cond_sets(p.given, Y)
    xn, xo = q.x, (1 - q.x if q.x is not None else None)
    steps = []
    yes_rule = {"ETT": "<-0.001"}.get(qt, ">0.001")
    concl = lambda v: (f"{qt}={_f(v)}, which is {'' if res.answer == 'Yes' else 'not '}{yes_rule[0]} "
                       f"{yes_rule[1:]}, so the answer is {res.answer}.")
    if qt in EFFECT_TYPES:
        if qt in ("NDE", "CDE"):
            steps.append(f"Check whether there is an edge from treatment ({X}) to outcome ({Y}). The edge {X}->{Y} exists.")
        elif qt == "NIE":
            steps.append(f"Check whether there is an indirect connection from treatment ({X}) to outcome ({Y}). "
                         f"A directed path with three or more vertices exists (e.g. "
                         f"{'->'.join(max(g.directed_paths(X, Y), key=len))}).")
        else:
            steps.append(f"Check whether treatment ({X}) is a cause of outcome ({Y}). There is a directed path from "
                         f"{X} to {Y} (e.g. {_path_example(g, X, Y)}).")
    if qt == "ATE":
        Z = (ysets[0] - {X}) if ysets else set()
        steps.append(f"Find a valid backdoor adjustment set: {_set(Z)}.")
        parts, sym = [], f"ATE=P({Y}={q.y}|do({X}={xn}))-P({Y}={q.y}|do({X}={xo}))"
        for a in _assigns(Z):
            t1, t0 = r.p(Y, q.y, {X: xn, **a}), r.p(Y, q.y, {X: xo, **a})
            pz = _pz(_RecZ(r), Z, a)
            parts.append(f"({_f(t1)}-{_f(t0)})" + (f"*{_f(pz)}" if Z else ""))
        sym += "=" + (f"sum_{_set(Z)} [P({Y}={q.y}|{X}={xn},{','.join(sorted(Z))})-P({Y}={q.y}|{X}={xo},"
                      f"{','.join(sorted(Z))})]*P({','.join(sorted(Z))})" if Z else
                      f"P({Y}={q.y}|{X}={xn})-P({Y}={q.y}|{X}={xo})")
        steps += [sym, _values(r), f"ATE={'+'.join(parts)}={_f(res.value)}", concl(res.value)]
    elif qt == "ETT":
        Z = (max(ysets, key=len) - {X}) if ysets else set()
        steps.append(f"Find a valid backdoor adjustment set: {_set(Z)}.")
        fact = r.p(Y, q.y, {X: q.x0})
        if Z:
            (zv,) = sorted(Z)
            parts = [f"{_f(r.p(Y, q.y, {X: q.x, zv: b}))}*{_f(r.p(zv, b, {X: q.x0}))}" for b in (0, 1)]
            sym = (f"ETT=P({Y}={q.y}|{X}={q.x0})-sum_{{{zv}}} P({Y}={q.y}|{X}={q.x},{zv})*P({zv}|{X}={q.x0})")
            num = f"ETT={_f(fact)}-[{'+'.join(parts)}]={_f(res.value)}"
        else:
            cf = r.p(Y, q.y, {X: q.x})
            sym = f"ETT=P({Y}={q.y}|{X}={q.x0})-P({Y}={q.y}|{X}={q.x})"
            num = f"ETT={_f(fact)}-{_f(cf)}={_f(res.value)}"
        steps += [sym, _values(r), num, concl(res.value)]
    elif qt in ("NDE", "NIE"):
        others = (max(ysets, key=len) - {X}) if ysets else set()
        M = {L for L in others if any(set(t) == {L} and X in c for t, c, _ in p.given)}
        Z = others - M
        steps += [f"Find a valid mediator set: {_set(M)}.", f"Find a valid backdoor adjustment set: {_set(Z)}."]
        parts = []
        for am in _assigns(M):
            for az in _assigns(Z):
                pz = _pz(_RecZ(r), Z, az) if Z else None
                pm = lambda xx: [r.p(L, b, {X: xx, **az}) for L, b in am.items()]
                pmx = lambda xx: "*".join(_f(v) for v in pm(xx)) or "1"
                if qt == "NDE":
                    term = (f"({_f(r.p(Y, q.y, {X: xn, **am, **az}))}-{_f(r.p(Y, q.y, {X: xo, **am, **az}))})"
                            + (f"*{pmx(xo)}" if M else ""))
                else:
                    term = f"{_f(r.p(Y, q.y, {X: xo, **am, **az}))}*({pmx(xn)}-{pmx(xo)})"
                parts.append(term + (f"*{_f(pz)}" if Z else ""))
        ms, zs = ",".join(sorted(M)), ",".join(sorted(Z))
        cz = f",{zs}" if zs else ""
        if qt == "NDE":
            sym = (f"NDE=sum_{_set(M | Z)} [P({Y}={q.y}|{X}={xn},{ms}{cz})-P({Y}={q.y}|{X}={xo},{ms}{cz})]"
                   f"*P({ms}|{X}={xo}{cz})" + (f"*P({zs})" if zs else "")) if M else \
                  (f"NDE=P({Y}={q.y}|{X}={xn}{cz})-P({Y}={q.y}|{X}={xo}{cz})" + (f" averaged over P({zs})" if zs else ""))
        else:
            sym = (f"NIE=sum_{_set(M | Z)} P({Y}={q.y}|{X}={xo},{ms}{cz})*[P({ms}|{X}={xn}{cz})-P({ms}|{X}={xo}{cz})]"
                   + (f"*P({zs})" if zs else ""))
        steps += [sym, _values(r), f"{qt}={'+'.join(parts)}={_f(res.value)}", concl(res.value)]
    elif qt == "CDE":
        C = q.cond
        others = (max(ysets, key=len) - {X} - set(C)) if ysets else set()
        cs = ",".join(f"{k}={v}" for k, v in C.items())
        steps.append(f"Find a valid backdoor adjustment set: {_set(others)}.")
        parts = []
        for a in _assigns(others):
            t1, t0 = r.p(Y, q.y, {X: xn, **C, **a}), r.p(Y, q.y, {X: xo, **C, **a})
            pz = _pz(_RecZ(r), others, a)
            parts.append(f"({_f(t1)}-{_f(t0)})" + (f"*{_f(pz)}" if others else ""))
        zs = ",".join(sorted(others))
        sym = (f"CDE=P({Y}={q.y}|do({X}={xn},{cs}))-P({Y}={q.y}|do({X}={xo},{cs}))="
               + (f"sum_{_set(others)} [P({Y}={q.y}|{X}={xn},{cs},{zs})-P({Y}={q.y}|{X}={xo},{cs},{zs})]*P({zs})"
                  if others else f"P({Y}={q.y}|{X}={xn},{cs})-P({Y}={q.y}|{X}={xo},{cs})"))
        steps += [sym, _values(r), f"CDE={'+'.join(parts)}={_f(res.value)}", concl(res.value)]
    else:   # PN / PS
        Z = (max(ysets, key=len) - {X}) if ysets else set()
        rz = _RecZ(r)
        yy = q.fy if (qt == "PN" and q.bound == "lower") else q.y
        do_parts = [f"{_f(r.p(Y, yy, {X: q.x, **a}))}" + (f"*{_f(_pz(rz, Z, a))}" if Z else "") for a in _assigns(Z)]
        py_do = round(_do(ev, Y, yy, X, q.x, Z), 4)
        steps.append(f"Calculate P({Y}={yy}|do({X}={q.x}))" + (f" with backdoor adjustment set {_set(Z)}" if Z else "")
                     + f": P({Y}={yy}|do({X}={q.x}))={'+'.join(do_parts)}={_f(py_do)}")
        pf = r.pj({X: q.fx, Y: q.fy})
        if qt == "PN" and q.bound == "lower":
            py = r.p(Y, q.fy)
            body = (f"Lower bound of PN: max{{0, [P({Y}={q.fy})-P({Y}={q.fy}|do({X}={q.x}))]/P({X}={q.fx},{Y}={q.fy})}}"
                    f"=max{{0, ({_f(py)}-{_f(py_do)})/{_f(pf)}}}={_f(res.value)}")
        elif q.bound == "lower":    # PS lower
            py = r.p(Y, q.y)
            body = (f"Lower bound of PS: max{{0, [P({Y}={q.y}|do({X}={q.x}))-P({Y}={q.y})]/P({X}={q.fx},{Y}={q.fy})}}"
                    f"=max{{0, ({_f(py_do)}-{_f(py)})/{_f(pf)}}}={_f(res.value)}")
        else:                       # PN / PS upper
            pc = r.pj({X: q.x, Y: q.y})
            body = (f"Upper bound of {qt}: min{{1, [P({Y}={q.y}|do({X}={q.x}))-P({X}={q.x},{Y}={q.y})]/"
                    f"P({X}={q.fx},{Y}={q.fy})}}=min{{1, ({_f(py_do)}-{_f(pc)})/{_f(pf)}}}={_f(res.value)}")
        steps += [_values(r), body]
    return steps


class _RecZ:
    """Adapter so that _pz records the adjustment-set terms it reads."""

    def __init__(self, rec):
        self.rec = rec

    def p(self, var, val, cond=None):
        return self.rec.p(var, val, cond)

    def pj(self, assign):
        return self.rec.pj(assign)


def _values(r: _Rec) -> str:
    return "\t".join(f"{k}={_f(v)}" for k, v in r.terms.items())


# The Formalizer's output for CauGym problems (the method never uses the deterministic parser above):
# {"letters": {"E": ["blood pressure", "low", "high"], ...},      letter -> [name, value-0 word, value-1 word or null]
#  "edges": [["stress level", "sales performance"], ...],          every stated causal link, by variable name
#  "given": [["H=0|E=0", 0.1428], ["G=0,H=0", 0.6629], ...],       every stated probability
#  "query": {"type": "ATE", "treatment": "blood pressure", "outcome": "job satisfaction", "x": 0, "y": 0}}
# Query fields: ATE / NDE / NIE x (changed-to value), y; ETT x0 (group value), x (counterfactual), y;
# CDE x, y, cond {letter: value}; PN / PS bound (lower / upper), fx, fy (factual), x, y (counterfactual).

CG_FORMALIZE_INSTRUCTION = (
    "Translate the causal problem below into a JSON causal model. Give each lettered variable as "
    "letter: [name, value-0 word, value-1 word (null if never stated)], every stated causal link by variable "
    "name, every stated probability as a term such as \"H=0|E=0\" or \"G=0,H=0\", and the query (type, "
    "treatment and outcome names, and the values it asks about). Output only the JSON.\n\n")


def cg_formalize_prompt(text: str) -> str:
    return CG_FORMALIZE_INSTRUCTION + "Problem:\n" + text.strip()


def _parse_assign(s: str) -> dict:
    out = {}
    for part in s.split(","):
        k, v = part.split("=")
        out[k.strip()] = int(v)
    return out


def from_schema(schema: dict) -> tuple[CGProblem, CGQuery]:
    """CGProblem and CGQuery from a Formalizer schema (raises on malformed input)."""
    p = CGProblem()
    for L, (name, w0, w1) in schema.get("letters", {}).items():
        n = _norm(name)
        p.names[L], p.name_to_letter[n] = n, L
        p.values[L] = {b: _norm(w) for b, w in ((0, w0), (1, w1)) if w}
    p.edges = [(_norm(a), _norm(b)) for a, b in schema.get("edges", [])]
    for term, val in schema.get("given", []):
        tgt, _, cond = term.partition("|")
        p.given.append((_parse_assign(tgt), _parse_assign(cond) if cond else {}, float(val)))
    qd = schema["query"]
    p.qtype, p.x, p.y = qd["type"], _norm(qd["treatment"]), _norm(qd["outcome"])
    q = CGQuery(p.qtype, p.name_to_letter.get(p.x), p.name_to_letter.get(p.y))
    for k in ("x", "x0", "y", "fx", "fy"):
        if qd.get(k) is not None:
            setattr(q, k, int(qd[k]))
    q.cond = {k: int(v) for k, v in (qd.get("cond") or {}).items()}
    q.bound = qd.get("bound", "")
    if q.x is not None and q.x0 is None:
        q.x0 = 1 - q.x
    return p, q


def to_schema(p: CGProblem, q: CGQuery) -> dict:
    """The reference schema of a parsed (or synthetic) problem: the Formalizer's training target."""
    letters = {L: [p.names[L], p.values.get(L, {}).get(0), p.values.get(L, {}).get(1)] for L in sorted(p.names)}
    given = []
    for t, c, v in p.given:
        given.append([",".join(f"{k}={b}" for k, b in t.items()) + ("|" + ",".join(f"{k}={b}" for k, b in c.items())
                                                                   if c else ""), v])
    qd = {"type": p.qtype, "treatment": p.x, "outcome": p.y}
    if p.qtype == "ETT":
        qd.update(x0=q.x0, x=q.x, y=q.y)
    elif p.qtype in ("PN", "PS"):
        qd.update(bound=q.bound, fx=q.fx, fy=q.fy, x=q.x, y=q.y)
    else:
        qd.update(x=q.x, y=q.y)
        if p.qtype == "CDE":
            qd["cond"] = dict(q.cond)
    return {"letters": letters, "edges": [list(e) for e in p.edges], "given": given, "query": qd}


def cg_canonical(schema: dict) -> str:
    import json
    try:
        p, q = from_schema(schema)
    except (KeyError, TypeError, ValueError, AttributeError):
        return json.dumps(schema, sort_keys=True)
    return json.dumps({"edges": sorted(p.edges), "given": sorted((json.dumps(t, sort_keys=True), json.dumps(c, sort_keys=True),
                                                                   round(v, 4)) for t, c, v in p.given),
                       "q": [q.qtype, q.X, q.Y, q.x, q.x0, q.y, sorted(q.cond.items()), q.bound, q.fx, q.fy],
                       "names": sorted(p.names.items())}, sort_keys=True)


def solve_schema(schema: dict):
    """(CGResult, derivation) for a Formalizer schema."""
    try:
        p, q = from_schema(schema)
        res = solve(p, q)
        return res, (derive(p, q, res) if res.status == "ok" else None)
    except (KeyError, TypeError, ValueError, AttributeError, IndexError, ZeroDivisionError):
        return CGResult("invalid", note="schema not solvable"), None
