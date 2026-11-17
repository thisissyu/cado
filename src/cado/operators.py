"""Dataset operators used by the Strategy team (and by the random-search baseline).

Every operator only uses certified information from the verification team (verdicts,
repairs, engine derivations) or the engine-verified generation pool; none rewrites text
freely. A strategy is an ordered list of {"op": name, **params}. Operators return the new
dataset and a log entry.
"""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict

from .tasks import same_label

TIERS = {"high": 3, "medium": 2, "low": 1}

OPERATOR_SPECS = {
    "Repair": {"verdicts": "subset of [label_error, premise_mismatch, rationale_error]",
               "min_confidence": "high | medium"},
    "RationaleReplace": {"scope": "consistent | repaired | all_verified"},
    "Filter": {"categories": "subset of [unresolved, unanswerable, duplicates, shortcut_carriers]"},
    "Rebalance": {"target_yes_rate": "number in [0.3, 0.7]", "types": "list of query types or 'all'",
                  "method": "downsample | generate"},
    "Generate": {"query_type": "a query type", "n": "integer", "label": "yes | no | any"},
    "Debias": {"feature": "a sentence flagged by the shortcut scan", "method": "remove_sentence | drop_carriers"},
}


def _qtype(rec, vres):
    v = vres.get(rec["id"])
    return (v or {}).get("query_type") or "unknown"


def op_repair(data, vres, verdicts=("label_error", "premise_mismatch", "rationale_error"), min_confidence="high", **_):
    need = TIERS[min_confidence]
    out, n = [], Counter()
    for r in data:
        v = vres.get(r["id"])
        if v and v.get("verdict") in verdicts and v.get("repair") and TIERS.get(v.get("confidence", "low"), 1) >= need:
            r = {**r, **v["repair"]}
            r["_repaired"] = v["verdict"]
            n[v["verdict"]] += 1
        out.append(r)
    return out, {"repaired": dict(n)}


def op_rationale_replace(data, vres, scope="consistent", **_):
    out, n = [], 0
    for r in data:
        v = vres.get(r["id"])
        ok = v and v.get("engine_derivation") and (
            (scope == "consistent" and v.get("verdict") == "consistent") or
            (scope == "repaired" and r.get("_repaired")) or
            (scope == "all_verified" and (v.get("verdict") == "consistent" or r.get("_repaired"))))
        if ok and same_label(v.get("engine_answer"), r["label"]):
            r = {**r, "target": v["engine_derivation"]}
            n += 1
        out.append(r)
    return out, {"replaced": n}


def op_filter(data, vres, categories=("unresolved", "unanswerable"), shortcut=None, **_):
    cats = set(categories)
    seen, out, n = set(), [], Counter()
    for r in data:
        v = vres.get(r["id"]) or {}
        verdict = v.get("verdict", "unresolved")
        if verdict in cats and not r.get("_repaired") and not r.get("_generated"):
            n[verdict] += 1
            continue
        if "duplicates" in cats:
            key = re.sub(r"\s+", " ", r["prompt"].strip().lower())
            if key in seen:
                n["duplicates"] += 1
                continue
            seen.add(key)
        if "shortcut_carriers" in cats and shortcut and any(s in r["prompt"] for s in shortcut):
            n["shortcut_carriers"] += 1
            continue
        out.append(r)
    return out, {"removed": dict(n)}


def op_rebalance(data, vres, target_yes_rate=0.5, types="all", method="downsample", pool=None, rng=None, nested=None, **_):
    rng = rng or random.Random(0)
    by = defaultdict(list)
    for r in data:
        by[_qtype(r, vres)].append(r)
    out, log = [], {}
    for qt, rs in by.items():
        if types != "all" and qt not in types:
            out += rs
            continue
        yes = [r for r in rs if r["label"] == "yes"]
        no = [r for r in rs if r["label"] == "no"]
        if not yes or not no:
            out += rs
            continue
        want_yes = target_yes_rate / (1 - target_yes_rate)
        if method == "downsample":
            if len(yes) > want_yes * len(no):
                yes = rng.sample(yes, round(want_yes * len(no)))
            else:
                no = rng.sample(no, min(len(no), round(len(yes) / want_yes)))
            out += yes + no
            log[qt] = {"yes": len(yes), "no": len(no)}
        else:   # generate the minority label from the verified pool
            minority, k = ("no", round(len(yes) / want_yes) - len(no)) if len(yes) > want_yes * len(no) else \
                          ("yes", round(want_yes * len(no)) - len(yes))
            add = take_from_pool(pool, qt, max(0, k), minority, rng, nested)
            out += rs + add
            log[qt] = {"generated": len(add), "label": minority}
    return out, {"rebalance": log}


def take_from_pool(pool, qtype, n, label="any", rng=None, nested=None):
    """n pool items of a type (and label). nested: a set of ids already taken; then items come in a fixed
    per-type order, so a smaller request is always a subset of a larger one and no item is taken twice."""
    if not pool or n <= 0:
        return []
    rng = rng or random.Random(0)
    cands = [p for p in pool.get(qtype, []) if label == "any" or p["label"] == label]
    if nested is not None:
        order = sorted(cands, key=lambda p: p["id"])
        random.Random(f"nested-{qtype}").shuffle(order)
        picked = [p for p in order if p["id"] not in nested][:n]
        nested.update(p["id"] for p in picked)
    else:
        picked = rng.sample(cands, min(n, len(cands)))
    return [{**p, "_generated": True} for p in picked]


def op_generate(data, vres, query_type=None, n=0, label="any", pool=None, rng=None, nested=None, **_):
    add = take_from_pool(pool, query_type, int(n), label, rng, nested)
    return data + add, {"generated": len(add), "query_type": query_type}


def op_debias(data, vres, feature="", method="remove_sentence", **_):
    if not feature:
        return data, {"debiased": 0}
    out, n = [], 0
    for r in data:
        if feature in r["prompt"]:
            n += 1
            if method == "drop_carriers":
                continue
            # the flagged sentence carries no numbers or causal statements, so removing it
            # does not change the formal problem (checked by the shortcut scan)
            r = {**r, "prompt": re.sub(r"\s+", " ", r["prompt"].replace(feature, "")).strip()}
        out.append(r)
    return out, {"debiased": n, "method": method}


OPS = {"Repair": op_repair, "RationaleReplace": op_rationale_replace, "Filter": op_filter,
       "Rebalance": op_rebalance, "Generate": op_generate, "Debias": op_debias}


def apply_strategy(data, vres, strategy, pool=None, shortcut=None, seed=0, nested_pool=False):
    rng = random.Random(seed)
    nested = set() if nested_pool else None
    log = []
    for step in strategy:
        step = dict(step)
        name = step.pop("op")
        data, info = OPS[name](data, vres, pool=pool, rng=rng, shortcut=shortcut, nested=nested, **step)
        log.append({"op": name, **step, **info, "size": len(data)})
    return data, log
