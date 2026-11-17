"""Defect injection for CauGym-C: the same seven defect types as CLadder-C (corrupt.py), mapped to CauGym.

Sample-level defects (each makes the record's answer wrong for its text):
  C1 answer flipped with a matching rationale ending (effect: sign of the result and yes/no; PN / PS: another value)
  C2 one stated probability changed so that the engine answer changes
  C3 one stated causal link removed so that the effect vanishes (answer becomes "No", value 0)
  C4 the asked direction flipped (effect: the outcome value asked about; PN / PS: lower <-> upper bound)
  C5 a weak teacher's wrong solution and answer
Distribution-level defects: D1 coverage gap, D2 yes/no imbalance, D3 planted cue sentence.
A changed answer must be robust: outside the rounding interval of the stated numbers (effect: no threshold
crossing within it; PN / PS: more than 0.05 away). Ground truth goes to separate records the method never sees.
"""
from __future__ import annotations

import json
import random
import re

from .caugym import EFFECT_TYPES, answer_json, derive, label_of, parse, read_query, solve, solve_interval
from .tasks import cg_answers

CUE = "This case comes from a regional field report."
FLIP = {"yes": "no", "no": "yes"}
_NUM = re.compile(r"(?<= is )(-?\d\.\d{4})(?=\.)")


def _truth(prompt: str, qtype: str):
    """(label, target) of a problem text by the engine, or None if not robustly determined."""
    p = parse(prompt)
    q = read_query(p)
    s = solve(p, q)
    if s.status != "ok":
        return None
    if s.note == "":
        _, (lo, hi) = solve_interval(p)
        if qtype in EFFECT_TYPES:
            thr = (lambda v: v < -0.001) if qtype == "ETT" else (lambda v: v > 0.001)
            if thr(lo) != thr(hi):
                return None
    d = derive(p, q, s)
    return (label_of(qtype, s.value, s.answer), d, s.value) if d else None


def _final(rec):
    a = cg_answers(rec["target"])
    return a[-1] if a else None


def flip_rationale(rec: dict, rng: random.Random):
    """C1: the record's answer flipped; the rationale's last steps and answer JSON say the flipped answer."""
    qt = rec["query_type"]
    fin = _final(rec)
    if not fin or fin["prob"] is None:
        return None
    v = fin["prob"]
    lines = rec["target"].strip().split("\n")
    body = lines[:-1]
    if qt in EFFECT_TYPES:
        if abs(v) <= 0.0015:          # sign flip would not flip the answer (or a no-path problem)
            return None
        nv = -v
        new_ans = "Yes" if (nv < -0.001 if qt == "ETT" else nv > 0.001) else "No"
        old, new = f"{v:.4f}".rstrip("0").rstrip("."), f"{nv:.4f}"
        tail = body[-1]
        tail = re.sub(r"-?\d+\.\d+", new, tail, count=1)
        tail = tail.replace(">0", "<0") if ">0" in tail else tail.replace("<0", ">0")
        tail = re.sub(r"answer is (Yes|No)", f"answer is {new_ans}", tail)
        prev = body[-2] if len(body) >= 2 else ""
        prev = re.sub(r"=(-?\d+\.\d+)\s*$", f"={new}", prev)
        body = body[:-2] + [prev, tail] if len(body) >= 2 else [tail]
        return {"label": new_ans.lower(), "target": "\n".join(body + [answer_json(qt, nv, new_ans)]),
                "detail": f"answer flipped ({v:.4f} -> {nv:.4f})"}
    nv = round(1 - v, 4) if abs(1 - 2 * v) > 0.2 else round(min(1.0, max(0.0, v + rng.choice((-0.3, 0.3)))), 4)
    if abs(nv - v) < 0.1:
        return None
    body[-1] = re.sub(r"=(-?\d+\.\d+)\s*$", f"={nv:.4f}", body[-1])
    return {"label": f"{nv:.4f}", "target": "\n".join(body + [answer_json(qt, nv, None)]),
            "detail": f"value {v:.4f} -> {nv:.4f}"}


def _changed(rec, new_prompt, allow_unanswerable=False):
    """Record edit result if the edited text's answer differs robustly from the record's label
    (or, with allow_unanswerable, if the edited text no longer determines an answer)."""
    t = _truth(new_prompt, rec["query_type"])
    if not t:
        if allow_unanswerable and solve(parse(new_prompt)).status == "insufficient":
            return {"prompt": new_prompt, "truth_label": None, "truth_target": None}
        return None
    lab, target, val = t
    if rec["query_type"] in EFFECT_TYPES:
        if lab == rec["label"]:
            return None
    elif abs(val - float(rec["label"])) <= 0.05:
        return None
    return {"prompt": new_prompt, "truth_label": lab, "truth_target": target}


def change_number(rec: dict, rng: random.Random):
    """C2: one stated probability changed (never one whose complement is also stated)."""
    prompt = rec["prompt"]
    p = parse(prompt)
    keys = [(json.dumps(t, sort_keys=True), json.dumps(c, sort_keys=True)) for t, c, _ in p.given]
    spans = list(_NUM.finditer(prompt))
    if len(spans) != len(p.given):
        return None
    order = list(range(len(spans)))
    rng.shuffle(order)
    for i in order:
        t, c, _ = p.given[i]
        if len(t) == 1:
            (k, b), = t.items()
            comp = (json.dumps({k: 1 - b}, sort_keys=True), keys[i][1])
            if comp in keys:
                continue
        old = float(spans[i].group(1))
        for _ in range(6):
            new = round(rng.uniform(0.02, 0.98), 4)
            if abs(new - old) < 0.1:
                continue
            a, b = spans[i].span(1)
            res = _changed(rec, prompt[:a] + f"{new:.4f}" + prompt[b:])
            if res:
                res["detail"] = f"number {i}: {old:.4f} -> {new:.4f}"
                return res
    return None


_LINK = re.compile(r"([A-Z][^.:]*?) has a direct effect on ([^.]*?)\.")


def change_graph(rec: dict, rng: random.Random):
    """C3: one stated causal link removed so that the asked effect no longer exists (answer No, value 0)."""
    if rec["query_type"] not in EFFECT_TYPES or rec["label"] != "yes":
        return None
    prompt = rec["prompt"]
    links = list(_LINK.finditer(prompt))
    rng.shuffle(links)
    for m in links:
        res = _changed(rec, prompt[:m.start()] + prompt[m.end():])
        if res and res["truth_label"] == "no":
            res["detail"] = f"removed link {m.group(1).lower()} -> {m.group(2)}"
            return res
    return None


_Q = re.compile(r"(more likely to be )([^?]+)(\?)")


def change_question(rec: dict, rng: random.Random):
    """C4: the asked outcome value flipped (effect questions) or the asked bound flipped (PN / PS)."""
    prompt = rec["prompt"]
    qline = prompt.split("Question:", 1)
    if len(qline) != 2:
        return None
    head, q = qline
    if rec["query_type"] in EFFECT_TYPES:
        p = parse(prompt)
        L = p.name_to_letter.get(p.y)
        m = list(_Q.finditer(q))
        if L is None or not m:
            return None
        m = m[-1]
        cur = " ".join(m.group(2).lower().split())
        others = [w for w in p.values[L].values() if w != cur] or [w for w in ANTONYMS.get(cur, ()) if w != cur][:1]
        if len(others) != 1:
            return None
        nq = q[:m.start(2)] + others[0] + q[m.end(2):]
        detail = f"asked value '{cur}' -> '{others[0]}'"
    else:
        if " lower bound " in q:
            nq, detail = q.replace(" lower bound ", " upper bound ", 1), "lower -> upper bound"
        elif " upper bound " in q:
            nq, detail = q.replace(" upper bound ", " lower bound ", 1), "upper -> lower bound"
        else:
            return None
    res = _changed(rec, head + "Question:" + nq, allow_unanswerable=rec["query_type"] not in EFFECT_TYPES)
    if res:
        res["detail"] = detail + ("" if res["truth_label"] is not None else " (unanswerable)")
    return res


ANTONYMS: dict = {}


def learn_antonyms(records):
    """Value-word pairs stated together for one variable somewhere in the data (used by C4)."""
    pairs = {}
    for r in records:
        for L, vals in parse(r["prompt"]).values.items():
            if len(vals) == 2:
                pairs.setdefault(vals[0], set()).add(vals[1])
                pairs.setdefault(vals[1], set()).add(vals[0])
    ANTONYMS.clear()
    ANTONYMS.update({w: sorted(o) for w, o in pairs.items() if len(o) == 1})


def weak_answer(rec: dict, w: dict):
    """C5: the weak teacher's reply, if it ends with a CauGym answer that is wrong for this record."""
    lab = w.get("pred")
    if lab is None:
        return None
    wrong = lab != rec["label"] if rec["query_type"] in EFFECT_TYPES else abs(float(lab) - float(rec["label"])) > 0.05
    if not wrong:
        return None
    ans = [a for a in cg_answers(w["output"]) if a["prob"] is not None]
    text = w["output"]
    cut = text.rfind("{")
    body = text[:cut].strip() if cut > 0 else text.strip()
    if not body:
        return None
    a = ans[-1]
    js = answer_json(rec["query_type"], a["prob"], lab.capitalize() if rec["query_type"] in EFFECT_TYPES else None)
    return {"label": lab, "target": body + "\n" + js, "detail": "weak teacher"}


def corrupt(records: list, weak: dict, cfg: dict, seed: int):
    """Return (visible records, ground-truth records, dropped records); records carry 'query_type'."""
    rng = random.Random(seed)
    recs = [dict(r) for r in records]
    learn_antonyms(recs)
    dropped = []
    for qt in cfg.get("d1_types", []):
        ids = sorted(r["id"] for r in recs if r["query_type"] == qt)
        keep = set(rng.sample(ids, round(len(ids) * cfg["d1_keep"])))
        dropped += [{"id": r["id"], "by": "D1", "query_type": qt} for r in recs if r["query_type"] == qt and r["id"] not in keep]
        recs = [r for r in recs if r["query_type"] != qt or r["id"] in keep]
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
    kinds = cfg.get("sample_types", ["C1", "C2", "C3", "C4", "C5"])
    n_target = round(len(recs) * cfg.get("sample_rate", 0.0))

    def attempt(kind, r):
        if kind == "C1":
            return flip_rationale(r, rng)
        if kind == "C2":
            return change_number(r, rng)
        if kind == "C3":
            return change_graph(r, rng)
        if kind == "C4":
            return change_question(r, rng)
        if kind == "C5":
            w = weak.get(r["id"])
            return weak_answer(r, w) if w else None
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
                if "prompt" in res:
                    r["prompt"] = res["prompt"]
                    tr["truth_label"], tr["truth_target"] = res["truth_label"], res["truth_target"]
                else:
                    r["label"], r["target"] = res["label"], res["target"]
                counts[kind] += 1
                got += 1
    for qt in cfg.get("d3_types", []):
        for r in recs:
            if r["query_type"] != qt:
                continue
            if rng.random() < (cfg["d3_yes"] if r["label"] == "yes" else cfg["d3_no"]):
                cut = r["prompt"].find("\nInstruction:")
                if cut < 0:
                    continue
                head = r["prompt"][:cut].rstrip()
                r["prompt"] = head + " " + CUE + " " + r["prompt"][cut:]
                truth[r["id"]]["defects"].append("D3")
                truth[r["id"]]["detail"].append("cue sentence")
    visible = [{"id": r["id"], "prompt": r["prompt"], "label": r["label"], "target": r["target"]} for r in recs]
    return visible, [truth[r["id"]] for r in recs], dropped
