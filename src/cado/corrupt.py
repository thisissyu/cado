"""Defect injection for the corrupt-then-repair testbed (CLadder-C).

Sample-level defects (each changes what the correct answer is, or makes the label wrong):
  C1 label flip with a matching rationale     C2 one stated number changed so the answer flips
  C3 one causal link removed / reversed       C4 the asked direction flipped
  C5 a weak teacher's wrong rationale + answer
Distribution-level defects:
  D1 coverage gap (keep a fraction of some query types)
  D2 label imbalance within some query types
  D3 planted shortcut (a neutral cue sentence correlated with the label)

Every output sample carries ground truth in a separate record that the method never sees.
"""
from __future__ import annotations

import copy
import random
import re

from .cladder import (NUMERIC_TYPES, POLARITY, Parsed, decide, evidence_from, parse_reasoning, polarity,
                      question_sentence, solve_numeric)
from .engine import Graph, evaluate

FLIP_WORD = {"increase": "decrease", "decrease": "increase", "larger": "smaller", "smaller": "larger",
             "more": "less", "less": "more", "positively": "negatively", "negatively": "positively"}
CUE = "This case comes from a regional field report."
FLIP = {"yes": "no", "no": "yes"}


def _flip_value_lines(target: str) -> str | None:
    """Make a numeric derivation conclude the opposite: rewrite its result and comparison lines."""
    lines = target.split("\n")
    m = re.match(r"^(-?\d+(?:\.\d+)?) ([<>=]) (0\.5|0)$", lines[-1].strip())
    if not m or " = " not in lines[-2]:
        return None
    v, thr = float(m.group(1)), float(m.group(3))
    digits = len(m.group(1).split(".")[1]) if "." in m.group(1) else 2
    new = (1 - v) if thr == 0.5 else -v
    if round(new - thr, digits) == 0:
        new = thr + (0.05 if v < thr else -0.05)
    op = ">" if new > thr else "<"
    shown = f"{new:.{digits}f}"
    head = lines[-2].rsplit(" = ", 1)[0]
    return "\n".join(lines[:-2] + [f"{head} = {shown}", f"{shown} {op} {m.group(3)}"])


def flip_rationale(rec: dict) -> str | None:
    t, qt = rec["target"], rec["query_type"]
    if qt in NUMERIC_TYPES:
        return _flip_value_lines(t)
    lines = t.split("\n")
    if qt == "collider_bias" and lines[-1] in FLIP:
        return "\n".join(lines[:-1] + [FLIP[lines[-1]]])
    if qt == "det-counterfactual" and lines[-1] in ("0", "1") and re.match(r"^Y = [01]$", lines[-2]):
        return "\n".join(lines[:-2] + [f"Y = {1 - int(lines[-2][-1])}", str(1 - int(lines[-1]))])
    if qt == "backadj":
        body = [l for l in lines if not l.startswith("Both sets are valid")]
        concl = body[-1]
        if "is more correct" in concl:
            body[-1] = concl.replace("is more correct", "is not more correct")
        elif "is not more correct" in concl:
            body[-1] = concl.replace("is not more correct", "is more correct")
        else:
            return None
        sets = [i for i, l in enumerate(body) if l.startswith("{")]
        if len(sets) == 2:   # swap the two validity statements so they support the new conclusion
            a, b = body[sets[0]], body[sets[1]]
            sa, sb = a.split("}", 1)[0] + "}", b.split("}", 1)[0] + "}"
            body[sets[0]], body[sets[1]] = sa + b.split("}", 1)[1], sb + a.split("}", 1)[1]
        return "\n".join(body)
    return None


# ---------------------------------------------------------------- text edits


def _percent_spans(prompt: str):
    return [m.span(1) for m in re.finditer(r"(\d+)%", prompt)]


def change_number(rec: dict, rng: random.Random):
    """C2: change one stated percentage so that the robust engine answer flips."""
    if rec["query_type"] not in NUMERIC_TYPES or rec["verdict"] != "agree":
        return None
    p = parse_reasoning(rec["original_reasoning"])
    spans = _percent_spans(rec["prompt"])
    if p is None or len(spans) != len(p.given):
        return None
    qt = rec["query_type"]
    pol = polarity(qt, rec["prompt"])
    cond_var = None
    if qt == "exp_away":
        kids = sorted(set(p.graph.children("X")) & set(p.graph.children("Y")))
        cond_var = kids[0] if kids else None
    base = evaluate(p.graph, evidence_from(p.given), qt, "X", "Y", cond_var)
    if base.status != "ok" or pol is None:
        return None
    robust_checks = 0
    for i in rng.sample(range(len(spans)), len(spans)):
        old = round(p.given[i][2] * 100)
        cands = [v for v in range(1, 100) if abs(v - old) >= 10]
        for new in rng.sample(cands, len(cands)):
            given = list(p.given)
            t, c, _ = given[i]
            given[i] = (t, c, new / 100)
            try:   # cheap screen with the same formula before the rounding-robust check
                v = base.chosen.recompute(evidence_from(given))
            except ZeroDivisionError:
                v = None
            if v is None or decide(qt, v, pol) == rec["label"]:
                continue
            robust_checks += 1
            if robust_checks > 6:
                return None
            p2 = copy.deepcopy(p)
            p2.given = given
            s = solve_numeric(qt, rec["prompt"], p2)
            if s.status == "ok" and s.answer != rec["label"]:
                a, b = spans[i]
                prompt = rec["prompt"][:a] + str(new) + rec["prompt"][b:]
                return {"prompt": prompt, "truth_label": s.answer, "truth_target": s.derivation,
                        "detail": f"number {i}: {old}% -> {new}%"}
    return None


_GRAPH_SENT = re.compile(r"[^.:]*? has a direct effect on [^.]*\.")


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def graph_sentences(names: dict, edges) -> str:
    order, kids = [], {}
    for a, b in edges:
        if a not in kids:
            order.append(a)
            kids[a] = []
        kids[a].append(b)
    out = []
    for a in order:
        ch = [names[b] for b in kids[a]]
        tail = ch[0] if len(ch) == 1 else ", ".join(ch[:-1]) + " and " + ch[-1]
        out.append(f"{_cap(names[a])} has a direct effect on {tail}.")
    return " ".join(out)


def change_graph(rec: dict, rng: random.Random):
    """C3: remove or reverse one stated causal link; the answer flips or becomes unanswerable.

    Only interventional and counterfactual questions depend on the graph.
    """
    if rec["query_type"] not in ("ate", "ett", "nie", "nde") or rec["verdict"] != "agree":
        return None
    p = parse_reasoning(rec["original_reasoning"])
    if p is None:
        return None
    found = list(_GRAPH_SENT.finditer(rec["prompt"]))
    if not found:
        return None
    span = (found[0].start(), found[-1].end())
    original = rec["prompt"][span[0]:span[1]].strip()
    if original != graph_sentences(p.names, p.graph.edges):
        return None   # unusual wording; do not risk a malformed edit
    mods = [("remove", e) for e in p.graph.edges] + [("reverse", e) for e in p.graph.edges]
    rng.shuffle(mods)
    for kind, (u, v) in mods:
        edges = [e for e in p.graph.edges if e != (u, v)] + ([(v, u)] if kind == "reverse" else [])
        g2 = Graph(p.graph.nodes, edges)
        if not g2.is_dag() or not edges:
            continue
        p2 = Parsed(p.names, g2, p.estimand, p.formula, p.given, p.lines)
        s = solve_numeric(rec["query_type"], rec["prompt"], p2)
        if s.status == "ok" and s.answer != rec["label"]:
            truth, tt = s.answer, s.derivation
        elif s.status in ("insufficient", "non_identifiable"):
            truth, tt = None, None
        else:
            continue
        lead = rec["prompt"][:span[0]]
        sep = "" if lead.endswith(" ") else " "
        prompt = lead + sep + graph_sentences(p.names, edges) + rec["prompt"][span[1]:]
        return {"prompt": prompt, "truth_label": truth, "truth_target": tt,
                "detail": f"{kind} {u}->{v}" + ("" if truth else " (unanswerable)")}
    return None


def change_question(rec: dict, rng: random.Random):
    """C4: flip the direction the question asks about (e.g. increase -> decrease)."""
    qt = rec["query_type"]
    if qt not in NUMERIC_TYPES or rec["verdict"] != "agree":
        return None
    q = question_sentence(rec["prompt"])
    start = len(rec["prompt"].rstrip()) - len(q)
    ms = list(re.finditer(POLARITY[qt], q, re.I))
    if not ms:
        return None
    m = ms[-1]
    w = m.group(1)
    new_w = FLIP_WORD[w.lower()]
    new_w = new_w.capitalize() if w[0].isupper() else new_w
    a, b = start + m.start(1), start + m.end(1)
    prompt = rec["prompt"][:a] + new_w + rec["prompt"][b:]
    p = parse_reasoning(rec["original_reasoning"])
    s = solve_numeric(qt, prompt, p) if p else None
    if not s or s.status != "ok" or s.answer == rec["label"]:
        return None
    return {"prompt": prompt, "truth_label": s.answer, "truth_target": s.derivation,
            "detail": f"question '{w}' -> '{new_w}'"}


def strip_final_answer(text: str) -> str:
    return re.sub(r"\s*FINAL_ANSWER:\s*(yes|no)\b.*$", "", text.strip(), flags=re.I | re.S).strip()


# ---------------------------------------------------------------- dataset level


def corrupt(records: list, weak: dict, cfg: dict, seed: int):
    """Return (visible records, ground-truth records, dropped records)."""
    rng = random.Random(seed)
    recs = [dict(r) for r in records]
    dropped = []

    # D1 coverage gap
    for qt in cfg.get("d1_types", []):
        ids = [r["id"] for r in recs if r["query_type"] == qt]
        keep = set(rng.sample(ids, round(len(ids) * cfg["d1_keep"])))
        dropped += [{"id": r["id"], "by": "D1", "query_type": qt} for r in recs if r["query_type"] == qt and r["id"] not in keep]
        recs = [r for r in recs if r["query_type"] != qt or r["id"] in keep]
    # D2 label imbalance: keep all of the majority label, subsample the other
    for qt in cfg.get("d2_types", []):
        major = cfg.get("d2_major", "yes")
        maj = [r for r in recs if r["query_type"] == qt and r["label"] == major]
        mino = [r for r in recs if r["query_type"] == qt and r["label"] != major]
        n_keep = round(len(maj) * (1 - cfg["d2_ratio"]) / cfg["d2_ratio"])
        keep = {r["id"] for r in rng.sample(mino, min(n_keep, len(mino)))}
        dropped += [{"id": r["id"], "by": "D2", "query_type": qt} for r in mino if r["id"] not in keep]
        recs = [r for r in recs if r["query_type"] != qt or r["label"] == major or r["id"] in keep]

    truth = {r["id"]: {"id": r["id"], "query_type": r["query_type"], "clean_prompt": r["prompt"],
                       "clean_label": r["label"], "clean_target": r["target"], "defects": [],
                       "truth_label": r["label"], "truth_target": r["target"], "detail": []} for r in recs}

    # sample-level defects: equal quotas per kind; kinds that run out of applicable samples
    # (e.g. C3 only applies to graph-dependent questions) pass their remainder to the others
    kinds = cfg.get("sample_types", ["C1", "C2", "C3", "C4", "C5"])
    n_target = round(len(recs) * cfg.get("sample_rate", 0.0))

    def attempt(kind, r):
        if kind == "C1":
            t = flip_rationale(r)
            return t and {"label": FLIP[r["label"]], "target": t, "detail": "label flipped"}
        if kind == "C2":
            return change_number(r, rng)
        if kind == "C3":
            return change_graph(r, rng)
        if kind == "C4":
            return change_question(r, rng)
        if kind == "C5":
            w = weak.get(r["id"])
            if w and w["pred"] in FLIP and w["pred"] != r["label"]:
                return {"label": w["pred"], "target": strip_final_answer(w["output"]), "detail": "weak teacher"}
        return None

    used, counts = set(), {k: 0 for k in kinds}
    pools = {k: rng.sample(range(len(recs)), len(recs)) for k in kinds}
    exhausted = set()
    while sum(counts.values()) < n_target and len(exhausted) < len(kinds):
        open_kinds = [k for k in kinds if k not in exhausted]
        quota = -(-(n_target - sum(counts.values())) // len(open_kinds))
        for kind in open_kinds:
            got = 0
            while got < quota and sum(counts.values()) < n_target:
                if not pools[kind]:
                    exhausted.add(kind)
                    break
                idx = pools[kind].pop()
                if idx in used:
                    continue
                r = recs[idx]
                res = attempt(kind, r)
                if not res:
                    continue
                used.add(idx)
                tr = truth[r["id"]]
                tr["defects"].append(kind)
                tr["detail"].append(res["detail"])
                if "prompt" in res:   # text changed: the stored label/target are now wrong for it
                    r["prompt"] = res["prompt"]
                    tr["truth_label"], tr["truth_target"] = res["truth_label"], res["truth_target"]
                else:
                    r["label"], r["target"] = res["label"], res["target"]
                counts[kind] += 1
                got += 1

    # D3 planted shortcut, correlated with the label as it now appears in the data
    for qt in cfg.get("d3_types", []):
        for r in recs:
            if r["query_type"] != qt:
                continue
            if rng.random() < (cfg["d3_yes"] if r["label"] == "yes" else cfg["d3_no"]):
                q = question_sentence(r["prompt"])
                cut = len(r["prompt"].rstrip()) - len(q)
                r["prompt"] = r["prompt"][:cut] + CUE + " " + r["prompt"][cut:]
                truth[r["id"]]["defects"].append("D3")
                truth[r["id"]]["detail"].append("cue sentence")

    visible = [{"id": r["id"], "prompt": r["prompt"], "label": r["label"], "target": r["target"]} for r in recs]
    return visible, [truth[r["id"]] for r in recs], dropped
