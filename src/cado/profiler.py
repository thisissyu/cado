"""Profiler: dataset statistics and defect signals for the Planner (the diagnostic report)."""
from __future__ import annotations

import re
from collections import Counter, defaultdict

from .corr2cause import is_statement
from .verify import text_numbers

_SENT = re.compile(r"(?<=[.?!])\s+")


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text.strip()) if s.strip()]


def shortcut_scan(data, qtypes, min_count=20, min_share=0.03, min_gap=0.2):
    """Number-free sentences that recur within a query type and shift its yes-rate."""
    by = defaultdict(list)
    for r in data:
        by[qtypes.get(r["id"], "unknown")].append(r)
    flags = []
    for qt, rs in by.items():
        cnt = Counter()
        for r in rs:
            for s in set(sentences(r["prompt"])[:-1]):          # the question itself is excluded
                if not text_numbers(s) and "direct effect" not in s and not s.startswith("Imagine") and not is_statement(s):
                    cnt[s] += 1
        for s, c in cnt.items():
            if c < min_count or c / len(rs) < min_share or c == len(rs):
                continue
            with_s = [r for r in rs if s in r["prompt"] and r["label"] in ("yes", "no")]
            without = [r for r in rs if s not in r["prompt"] and r["label"] in ("yes", "no")]
            if not with_s:
                continue
            y1 = sum(r["label"] == "yes" for r in with_s) / len(with_s)
            y0 = sum(r["label"] == "yes" for r in without) / len(without) if without else None
            if y0 is not None and abs(y1 - y0) >= min_gap:
                flags.append({"query_type": qt, "sentence": s, "count": c, "yes_rate_with": round(y1, 3),
                              "yes_rate_without": round(y0, 3)})
    # merge identical sentences flagged in several types
    merged = {}
    for f in flags:
        m = merged.setdefault(f["sentence"], {"sentence": f["sentence"], "types": [], "count": 0})
        m["types"].append({k: f[k] for k in ("query_type", "count", "yes_rate_with", "yes_rate_without")})
        m["count"] += f["count"]
    return sorted(merged.values(), key=lambda m: -m["count"])


def _yes_rate(rs):
    """Share of 'yes' among yes/no labels (PN / PS values have none)."""
    yn = [r for r in rs if r["label"] in ("yes", "no")]
    return round(sum(r["label"] == "yes" for r in yn) / len(yn), 3) if yn else None


def profile(data, vres, ref_types: Counter | None = None, val_acc: dict | None = None) -> dict:
    qtypes = {r["id"]: (vres.get(r["id"]) or {}).get("query_type") or "unknown" for r in data}
    by = defaultdict(list)
    for r in data:
        by[qtypes[r["id"]]].append(r)
    ref_total = sum(ref_types.values()) if ref_types else 0
    rep = {"n": len(data), "yes_rate": _yes_rate(data),
           "verdicts": dict(Counter((vres.get(r["id"]) or {}).get("verdict", "unresolved") for r in data)),
           "by_type": {}}
    for qt, rs in sorted(by.items()):
        vc = Counter((vres.get(r["id"]) or {}).get("verdict", "unresolved") for r in rs)
        conf = Counter((vres.get(r["id"]) or {}).get("confidence") for r in rs
                       if (vres.get(r["id"]) or {}).get("repair"))
        rep["by_type"][qt] = {
            "n": len(rs), "share": round(len(rs) / len(data), 3),
            "validation_share": round(ref_types.get(qt, 0) / ref_total, 3) if ref_total else None,
            "yes_rate": _yes_rate(rs),
            "verdicts": dict(vc), "certified_repairs_by_confidence": dict(conf),
            "validation_accuracy": (val_acc or {}).get(qt)}
    keys = Counter(re.sub(r"\s+", " ", r["prompt"].strip().lower()) for r in data)
    rep["duplicates"] = sum(c - 1 for c in keys.values() if c > 1)
    rep["shortcuts"] = shortcut_scan(data, qtypes)
    return rep
