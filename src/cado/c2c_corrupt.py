"""Defect injection for Corr2Cause-C: the same seven defect types as CLadder-C, mapped to Corr2Cause.

  C1 label flipped with a matching rationale ending ("valid" <-> "not valid")
  C2 one pair's independence statements removed (the two variables become directly linked)
  C3 one adjacent pair stated independent (its link removed)
  C4 the hypothesis reversed (parent / ancestor: the two variables swapped; collider <-> confounder)
  C5 a weak teacher's wrong solution and answer
  D1 coverage gap, D2 label imbalance, D3 planted cue sentence (end of the premise)
Premise edits are re-rendered in Corr2Cause's own statement order; a premise edit counts only if the engine still
finds a consistent equivalence class and the answer flips. Ground truth goes to records the method never sees.
"""
from __future__ import annotations

import random
import re

from .corr2cause import HYP_TEXT, mec, parse, render, solve

CUE = "This case comes from a regional field report."
FLIP = {"yes": "no", "no": "yes"}


def _phrasing(prompt: str, kind: str) -> str:
    return "ancestor2" if kind == "ancestor" and "but not a direct one" in prompt else kind


def _edited(rec, p, new_prompt):
    s = solve(parse(new_prompt))
    if s.status != "ok" or s.answer == rec["label"]:
        return None
    return {"prompt": new_prompt, "truth_label": s.answer, "truth_target": s.derivation}


def flip_rationale(rec: dict, rng: random.Random):
    t = rec["target"]
    if t.endswith("so it is valid."):
        new = t[: -len("so it is valid.")] + "so it is not valid."
    elif t.endswith("so it is not valid."):
        new = t[: -len("so it is not valid.")] + "so it is valid."
    else:
        return None
    return {"label": FLIP[rec["label"]], "target": new, "detail": "label flipped"}


def remove_independence(rec: dict, rng: random.Random):
    """C2: all independence statements of one separated pair removed (the pair becomes dependent and adjacent)."""
    p = parse(rec["prompt"])
    pairs = sorted({tuple(sorted((x, y))) for x, y, _ in p.independent})
    rng.shuffle(pairs)
    for x, y in pairs:
        ind = [t for t in p.independent if tuple(sorted(t[:2])) != (x, y)]
        corr = list(p.correlated) + ([] if any(tuple(sorted(c)) == (x, y) for c in p.correlated) else [(x, y)])
        res = _edited(rec, p, render(p.variables, corr, ind, p.hypothesis, _phrasing(rec["prompt"], p.hypothesis[0])))
        if res:
            res["detail"] = f"independences of {x},{y} removed"
            return res
    return None


def add_independence(rec: dict, rng: random.Random):
    """C3: one adjacent pair stated (marginally) independent (its link removed)."""
    p = parse(rec["prompt"])
    skel, _, _ = mec(p)
    pairs = list(skel)
    rng.shuffle(pairs)
    for x, y in pairs:
        corr = [c for c in p.correlated if tuple(sorted(c)) != (x, y)]
        ind = list(p.independent) + [(x, y, frozenset())]
        res = _edited(rec, p, render(p.variables, corr, ind, p.hypothesis, _phrasing(rec["prompt"], p.hypothesis[0])))
        if res:
            res["detail"] = f"{x},{y} stated independent"
            return res
    return None


def reverse_hypothesis(rec: dict, rng: random.Random):
    """C4: the hypothesis reversed."""
    p = parse(rec["prompt"])
    kind, a, b = p.hypothesis
    ph = _phrasing(rec["prompt"], kind)
    if kind in ("parent", "ancestor"):
        new_kind, new_ph, na, nb = kind, ph, b, a
    else:
        new_kind = new_ph = "confounder" if kind == "collider" else "collider"
        na, nb = a, b
    head, _, _ = rec["prompt"].partition("\nHypothesis:")
    res = _edited(rec, p, head + "\nHypothesis: " + HYP_TEXT[new_ph].format(a=na, b=nb))
    if res:
        res["detail"] = f"hypothesis {kind}({a},{b}) -> {new_kind}({na},{nb})"
    return res


_FA = re.compile(r"\s*FINAL_ANSWER:\s*(yes|no)\b.*$", re.I | re.S)


def weak_answer(rec: dict, w: dict):
    if w.get("pred") not in FLIP or w["pred"] == rec["label"]:
        return None
    body = _FA.sub("", w["output"].strip()).strip()
    return {"label": w["pred"], "target": body, "detail": "weak teacher"} if body else None


def corrupt(records: list, weak: dict, cfg: dict, seed: int):
    """Return (visible, truth, dropped); records carry 'query_type' (the Corr2Cause template)."""
    rng = random.Random(seed)
    recs = [dict(r) for r in records]
    dropped = []
    for qt in cfg.get("d1_types", []):
        ids = sorted(r["id"] for r in recs if r["query_type"] == qt)
        keep = set(rng.sample(ids, round(len(ids) * cfg["d1_keep"])))
        dropped += [{"id": r["id"], "by": "D1", "query_type": qt} for r in recs if r["query_type"] == qt and r["id"] not in keep]
        recs = [r for r in recs if r["query_type"] != qt or r["id"] in keep]
    for qt in cfg.get("d2_types", []):
        major = cfg["d2_major"]
        maj = [r for r in recs if r["query_type"] == qt and r["label"] == major]
        mino = sorted((r for r in recs if r["query_type"] == qt and r["label"] != major), key=lambda r: r["id"])
        n_keep = round(len(maj) * (1 - cfg["d2_ratio"]) / cfg["d2_ratio"])
        keep = {r["id"] for r in rng.sample(mino, min(n_keep, len(mino)))}
        dropped += [{"id": r["id"], "by": "D2", "query_type": qt} for r in mino if r["id"] not in keep]
        recs = [r for r in recs if r["query_type"] != qt or r["label"] == major or r["id"] in keep]
    truth = {r["id"]: {"id": r["id"], "query_type": r["query_type"], "clean_prompt": r["prompt"], "clean_label": r["label"],
                       "clean_target": r["target"], "defects": [], "truth_label": r["label"], "truth_target": r["target"],
                       "detail": []} for r in recs}
    kinds = cfg.get("sample_types", ["C1", "C2", "C3", "C4", "C5"])
    n_target = round(len(recs) * cfg.get("sample_rate", 0.0))
    fns = {"C1": flip_rationale, "C2": remove_independence, "C3": add_independence, "C4": reverse_hypothesis}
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
                res = weak_answer(r, weak[r["id"]]) if kind == "C5" and r["id"] in weak else \
                    (fns[kind](r, rng) if kind in fns else None)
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
            if r["query_type"] == qt and rng.random() < (cfg["d3_yes"] if r["label"] == "yes" else cfg["d3_no"]):
                prem, _, hyp = r["prompt"].partition("\nHypothesis:")
                r["prompt"] = prem + " " + CUE + "\nHypothesis:" + hyp
                truth[r["id"]]["defects"].append("D3")
                truth[r["id"]]["detail"].append("cue sentence")
    visible = [{"id": r["id"], "prompt": r["prompt"], "label": r["label"], "target": r["target"]} for r in recs]
    return visible, [truth[r["id"]] for r in recs], dropped
