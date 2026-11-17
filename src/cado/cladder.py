"""CLadder adapter: parse samples into engine inputs, recompute answers, write clean derivations.

Used to build the verified-clean testbed (CLadder-clean). It reads the sample's own
reasoning field and, for back-door adjustment questions, the variable names of other
samples from the same (graph, story); the optimization method itself never uses this.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from itertools import product

from .engine import Evidence, Graph, backdoor_ok, eval_mechanisms, evaluate

INSTRUCTION = ("\n\nConstruct the causal graph and reason through the question. Keep the reasoning concise: "
               "do not use tables, do not repeat the question, and stay under 300 words. End with exactly one "
               "line in this format: FINAL_ANSWER: yes or FINAL_ANSWER: no.")

NUMERIC_TYPES = ("marginal", "correlation", "ate", "ett", "nie", "nde", "exp_away")

POLARITY = {
    "ate": r"\b(increase|decrease) the chance of\b",
    "correlation": r"\b(larger|smaller) when observing\b",
    "marginal": r"\b(more|less) likely than\b",
    "ett": r"would it be (more|less) likely to see\b",
    "nie": r"\b(positively|negatively) affect\b",
    "nde": r"\b(positively|negatively) affect\b",
    "exp_away": r"\b(increase|decrease) when\b",
}
POSITIVE_WORDS = {"increase", "larger", "more", "positively"}


def user_message(prompt: str) -> str:
    return "Question: " + prompt.strip() + INSTRUCTION


def question_sentence(prompt: str) -> str:
    q = prompt.strip()
    cut = max(q.rfind(". ", 0, len(q) - 1), q.rfind(": ", 0, len(q) - 1))
    return q[cut + 2:] if cut >= 0 else q


def polarity(qtype: str, prompt: str) -> str | None:
    """'+' if a yes-answer claims the estimand exceeds the threshold, '-' if it claims it is below."""
    m = None
    for m in re.finditer(POLARITY[qtype], question_sentence(prompt).lower()):
        pass
    if m is None:
        return None
    pos = m.group(1) in POSITIVE_WORDS
    if qtype == "ett":  # "would Y be more likely had X not happened" asks for a negative ETT
        pos = not pos
    return "+" if pos else "-"


def threshold(qtype: str) -> float:
    return 0.5 if qtype == "marginal" else 0.0


def decide(qtype: str, value: float, pol: str) -> str:
    """Compare the estimand with the threshold; exact equality answers 'no'."""
    t = threshold(qtype)
    if value == t:
        return "no"
    return "yes" if (value > t) == (pol == "+") else "no"


ROUNDING = 0.01    # stated numbers are whole percents; CLadder sometimes truncates instead of rounding


def robust_answer(cand, given, qtype: str, pol: str, n: int = 1024, seed: int = 0):
    """Answer under every perturbation of the stated numbers within their rounding error, else None.

    The formulas are monotone in each stated number, so the extremes lie on the corners of
    the rounding box; all corners are checked when there are at most 10 numbers.
    """
    if len(given) <= 10:
        shifts = product((-ROUNDING, ROUNDING), repeat=len(given))
    else:
        rng = random.Random(seed)
        shifts = ([rng.choice((-ROUNDING, ROUNDING)) for _ in given] for _ in range(n))
    t = threshold(qtype)
    if round(cand.value - t, 2) == 0:   # CLadder answers such near-ties inconsistently
        return None
    answers = {decide(qtype, cand.value, pol)}
    for sh in shifts:
        g2 = [(t, c, min(1.0, max(0.0, v + d))) for (t, c, v), d in zip(given, sh)]
        try:
            v2 = cand.recompute(evidence_from(g2))
        except ZeroDivisionError:
            v2 = None
        if v2 is None:
            return None
        answers.add(decide(qtype, v2, pol))
        if len(answers) > 1:
            return None
    return answers.pop()


# ---------------------------------------------------------------- reasoning parser

_TERM = re.compile(r"^P\((.*)\)\s*=\s*(-?\d+(?:\.\d+)?)\s*$")


def _assignments(s: str) -> dict:
    out = {}
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        bits = [b.strip() for b in part.split("=")]
        out[bits[0]] = int(bits[1])
    return out


def parse_term_line(line: str):
    m = _TERM.match(line.strip())
    if not m:
        return None
    inner, val = m.group(1), float(m.group(2))
    if "|" in inner:
        t, c = inner.split("|", 1)
        return _assignments(t), _assignments(c), val
    return _assignments(inner), {}, val


@dataclass
class Parsed:
    names: dict                     # variable -> natural-language name
    graph: Graph
    estimand: str
    formula: str
    given: list = field(default_factory=list)   # (target, cond, value)
    lines: list = field(default_factory=list)


def parse_reasoning(reasoning: str) -> Parsed | None:
    if not reasoning or reasoning.strip().lower() == "nan":
        return None
    lines = [l.rstrip() for l in reasoning.split("\n")]
    nonempty = [l for l in lines if l.strip()]
    if len(nonempty) < 3 or not nonempty[0].startswith("Let "):
        return None
    names = {}
    for chunk in nonempty[0][4:].rstrip(".").split(";"):
        if "=" in chunk:
            k, v = chunk.split("=", 1)
            names[k.strip()] = v.strip()
    edges = [tuple(e.split("->")) for e in nonempty[1].split(",") if "->" in e]
    nodes = list(dict.fromkeys(list(names) + [v for e in edges for v in e]))
    given = [t for t in (parse_term_line(l) for l in nonempty) if t]
    formula = nonempty[3] if len(nonempty) > 3 else ""
    return Parsed(names, Graph(nodes, edges), nonempty[2], formula, given, nonempty)


def evidence_from(given) -> Evidence:
    ev = Evidence()
    for t, c, v in given:
        ev.add(t, c, v)
    return ev


def printed_value(lines) -> float | None:
    for l in reversed(lines):
        m = re.match(r"^\s*(-?\d+(?:\.\d+)?)\s*[<>=]\s*-?\d+(?:\.\d+)?\s*$", l)
        if m:
            return float(m.group(1))
    return None


# ---------------------------------------------------------------- per-type solving


@dataclass
class Solved:
    status: str            # ok | borderline | insufficient | conflict | invalid | unsupported
    answer: str | None
    derivation: str | None
    value: float | None = None
    formula_name: str = ""
    convention: bool = False
    note: str = ""


def _let_line(names: dict) -> str:
    return "Let " + "; ".join(f"{k} = {v}" for k, v in names.items()) + "."


def _edges_line(g: Graph) -> str:
    return ",".join(f"{a}->{b}" for a, b in g.edges)


def _term_line(t, c, v) -> str:
    ts = ", ".join(f"{k}={x}" for k, x in t.items())
    if c:
        return f"P({ts} | " + ", ".join(f"{k}={x}" for k, x in c.items()) + f") = {v:.2f}"
    return f"P({ts}) = {v:.2f}"


def solve_numeric(qtype: str, prompt: str, p: Parsed, pol: str | None = None) -> Solved:
    """Numeric query; the asked direction comes from `pol` or is read from the question text."""
    pol = pol or polarity(qtype, prompt)
    if pol is None:
        return Solved("unsupported", None, None, note="question direction not recognized")
    cond_var = None
    if qtype == "exp_away":
        kids = set(p.graph.children("X")) & set(p.graph.children("Y"))
        cond_var = sorted(kids)[0] if kids else None
        if cond_var is None:
            return Solved("non_identifiable", None, None, note="no common effect of X and Y")
    res = evaluate(p.graph, evidence_from(p.given), qtype, "X", "Y", cond_var)
    if res.status not in ("ok",):
        return Solved(res.status, None, None, note=res.note)
    c = res.chosen
    v = res.value
    t = threshold(qtype)
    v2 = round(v + 1e-9, 2)
    op = "=" if v == t else (">" if v > t else "<")
    thr_s = "0.5" if qtype == "marginal" else "0"
    lines = [_let_line(p.names), _edges_line(p.graph), p.estimand, c.formula]
    lines += [_term_line(*g) for g in p.given]
    shown = f"{v:.4f}" if round(v - t, 2) == 0 else f"{v2:.2f}"   # near-ties need more digits
    lines += [f"{c.arithmetic} = {shown}", f"{shown} {op} {thr_s}"]
    ans = robust_answer(c, p.given, qtype, pol)
    if ans is None:
        return Solved("borderline", decide(qtype, v, pol), "\n".join(lines), v, c.name, c.convention,
                      note="answer flips within the rounding error of the stated numbers")
    return Solved("ok", ans, "\n".join(lines), v, c.name, c.convention)


_EQ = re.compile(r"^(\w+)\s*=\s*([\w\s()]+)$")


def _parent_equations(eqs: dict, g: Graph) -> dict | None:
    """Rewrite equations so each variable depends only on its graph parents.

    CLadder prints some equations after substitution (e.g. 'V3 = X' although V3's parent
    is V1, because X = V1); substituting non-parents by their own equations undoes this.
    """
    out = dict(eqs)
    for _ in range(len(g.nodes) + 1):
        changed = False
        for v, rhs in out.items():
            parents = set(g.parents(v))
            for w in set(re.findall(r"\b[A-Z]\w*\b", rhs)) - parents:
                if w in out and w != v:
                    rhs = re.sub(rf"\b{w}\b", f"({out[w]})", rhs)
                    changed = True
            out[v] = rhs
        if not changed:
            break
    for v, rhs in out.items():
        if set(re.findall(r"\b[A-Z]\w*\b", rhs)) - set(g.parents(v)):
            return None
    return out


def _show_eq(rhs: str) -> str:
    return re.sub(r"\s+", " ", rhs).strip()


def solve_det(prompt: str, formal_form: str, p: Parsed) -> Solved:
    """Deterministic counterfactual: abduction over root variables, intervention, prediction."""
    eqs = {}
    for l in p.lines[4:]:
        m = _EQ.match(l.strip())
        if m and m.group(1) in p.graph.nodes and m.group(1) != m.group(2).strip():
            rhs = m.group(2).strip()
            if re.fullmatch(r"(not\s+)?\w+(\s+(and|or)\s+(not\s+)?\w+)*", rhs) and all(
                    w in p.graph.nodes or w in ("and", "or", "not") for w in rhs.split()):
                eqs.setdefault(m.group(1), rhs)
    fm = re.match(r"^\s*(\w+)_\{(.*?)\}\s*=\s*(\d)\s*\|(.*)$", formal_form)
    if not fm:
        return Solved("unsupported", None, None, note="formal form not parsed")
    target, inter, tval, evid = fm.group(1), _assignments(fm.group(2)), int(fm.group(3)), _assignments(fm.group(4))
    eqs = _parent_equations(eqs, p.graph)
    order = _topo(p.graph)
    roots = [v for v in order if not p.graph.parents(v)]
    if eqs is None or any(v not in eqs for v in order if v not in roots):
        return Solved("insufficient", None, None, note="mechanisms do not determine every variable")
    outcomes = set()
    for assign in product((0, 1), repeat=len(roots)):
        world = dict(zip(roots, assign))
        factual = eval_mechanisms(eqs, order, world)
        if any(factual[k] != v for k, v in evid.items()):
            continue
        cf_roots = {r: world[r] for r in roots if r not in inter}
        outcomes.add(eval_mechanisms({k: e for k, e in eqs.items() if k not in inter}, order,
                                     {**cf_roots, **inter})[target])
    if len(outcomes) != 1:
        return Solved("insufficient", None, None, note="evidence does not determine the counterfactual")
    val = outcomes.pop()
    holds = val == tval
    ans = "yes" if holds else "no"
    head = p.lines[:4]
    ev_lines = [f"{k} = {v}" for k, v in evid.items()]
    eq_lines = [f"{v} = {_show_eq(eqs[v])}" for v in order if v in eqs and v not in inter]
    lines = head + ev_lines + eq_lines + [f"{target} = {val}", str(int(holds))]
    return Solved("ok", ans, "\n".join(lines), float(holds), "det_counterfactual")


def _topo(g: Graph):
    order, seen = [], set()

    def visit(v):
        if v in seen:
            return
        seen.add(v)
        for u in g.parents(v):
            visit(u)
        order.append(v)

    for v in g.nodes:
        visit(v)
    return order


def solve_collider(prompt: str, p: Parsed) -> Solved:
    """In CLadder's collision graph X and Y have no causal connection; the question asks about it."""
    q = question_sentence(prompt).lower()
    if ("x", "y") in [(a.lower(), b.lower()) for a, b in p.graph.edges] or "Y" in p.graph.descendants("X"):
        return Solved("unsupported", None, None, note="X affects Y in this graph")
    asks_no_effect = bool(re.search(r"does not affect|not affect", q))
    ans = "yes" if asks_no_effect else "no"
    lines = [_let_line(p.names), _edges_line(p.graph), p.estimand, "X and Y do not affect each other.", "0", ans]
    return Solved("ok", ans, "\n".join(lines), 0.0, "collider_no_effect")


def solve_backadj(prompt: str, names: dict, g: Graph, estimand: str) -> Solved:
    """Method 1/2 question: which conditioning set is a valid back-door adjustment set."""
    q = prompt
    m1 = re.search(r"Method 1:(.*?)Method 2:(.*?)(?:To understand|$)", q, re.S)
    if not m1:
        return Solved("unsupported", None, None, note="methods not found")
    by_name = {v.lower(): k for k, v in names.items()}

    def cond_set(text):
        m = re.search(r"case by case according to (.+?)\.", text)
        if not m:
            return set()
        phrase = m.group(1).strip().lower()
        out = set()
        for part in re.split(r",\s*| and ", phrase):
            part = part.strip()
            if part in by_name:
                out.add(by_name[part])
            else:
                return None
        return out

    s1, s2 = cond_set(m1.group(1)), cond_set(m1.group(2))
    if s1 is None or s2 is None:
        return Solved("unsupported", None, None, note="adjustment variable not recognized")
    ok1, ok2 = backdoor_ok(g, "X", "Y", s1), backdoor_ok(g, "X", "Y", s2)
    # CLadder: the valid set is more correct; if both are valid, the smaller set is.
    ans = "yes" if ok1 and (not ok2 or len(s1) < len(s2)) else "no"

    def show(s):
        return "{" + ", ".join(sorted(s)) + "}"

    def why(s, ok):
        if ok:
            return f"{show(s)} blocks all backdoor paths from X to Y."
        if s & g.descendants("X"):
            return f"{show(s)} contains a descendant of X, so it is not a valid adjustment set."
        return f"{show(s)} leaves a backdoor path from X to Y open."

    lines = [_let_line(names), _edges_line(g), "Backdoor adjustment set for Y given X",
             f"Method 1 conditions on {show(s1)}; Method 2 conditions on {show(s2)}.",
             why(s1, ok1), why(s2, ok2)]
    if ok1 and ok2:
        lines.append("Both sets are valid; the smaller set is preferred.")
    lines.append(f"Method 1 is {'more' if ans == 'yes' else 'not more'} correct than Method 2.")
    return Solved("ok", ans, "\n".join(lines), float(ans == "yes"), "backdoor_criterion")


# ---------------------------------------------------------------- row-level entry point


def group_index(rows) -> dict:
    """(graph_id, story_id) -> parsed reasoning of one sample, for questions without reasoning."""
    out = {}
    for r in rows:
        key = (r["graph_id"], r["story_id"])
        if key not in out:
            p = parse_reasoning(r["reasoning"])
            if p:
                out[key] = p
    return out


def solve_row(r: dict, groups: dict) -> Solved:
    qt = r["query_type"]
    if qt == "backadj":
        gi = groups.get((r["graph_id"], r["story_id"]))
        if gi is None:
            return Solved("unsupported", None, None, note="no variable names for this story")
        return solve_backadj(r["prompt"], gi.names, gi.graph, "backadj")
    p = parse_reasoning(r["reasoning"])
    if p is None:
        return Solved("unsupported", None, None, note="reasoning not parsed")
    if qt in NUMERIC_TYPES:
        return solve_numeric(qt, r["prompt"], p)
    if qt == "det-counterfactual":
        return solve_det(r["prompt"], r["formal_form"], p)
    if qt == "collider_bias":
        return solve_collider(r["prompt"], p)
    return Solved("unsupported", None, None, note=f"query type {qt}")


def verdict(s: Solved, label: str) -> str:
    """agree / disagree (robust) / agree_borderline / disagree_borderline / insufficient / unsupported."""
    if s.status in ("ok", "borderline"):
        tag = "agree" if s.answer == label else "disagree"
        return tag + ("_borderline" if s.status == "borderline" else "")
    return s.status
