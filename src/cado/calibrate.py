"""Confidence tiers for certified repairs and their calibrated wrong-fix rates.

A repair's tier comes from its verification features. The wrong-fix rate of each tier is
estimated on a synthetic calibration set (truth known, never CLadder-C ground truth); a tier
is usable at level alpha if the one-sided Clopper-Pearson upper bound (1 - delta) of its
wrong-fix rate is <= alpha (a Learn-then-Test style guarantee per tier).
"""
from __future__ import annotations

from scipy.stats import beta


def tier(features: dict) -> str:
    f = features
    exact = f.get("engine_status") == "ok" and not f.get("convention")
    grounded = f.get("numbers_match") and f.get("names_in_text") and f.get("query_grounded", True)
    bt = f.get("backtranslation_faithful")
    cross = f.get("cross_formalization_agrees")       # independent GPT formalization, if computed
    if exact and grounded and f.get("k_agree") == f.get("k") and bt is not False and cross is not False:
        return "high"
    if exact and f.get("numbers_match") and (f.get("k_agree") or 0) >= 2 and (bt is not False or cross is True):
        return "medium"
    return "low"


def upper_bound(errors: int, n: int, delta: float = 0.1) -> float:
    if n == 0:
        return 1.0
    return 1.0 if errors >= n else float(beta.ppf(1 - delta, errors + 1, n - errors))


def calibrate(pairs, alpha: float = 0.02, delta: float = 0.1) -> dict:
    """pairs: iterable of (tier, repair_was_correct). Cumulative tiers: high, high+medium, all."""
    pairs = list(pairs)
    out = {}
    for name, allowed in (("high", {"high"}), ("medium", {"high", "medium"}), ("low", {"high", "medium", "low"})):
        sel = [ok for t, ok in pairs if t in allowed]
        err = sum(not ok for ok in sel)
        ub = upper_bound(err, len(sel), delta)
        out[name] = {"repairs": len(sel), "wrong": err, "wrong_rate": round(err / len(sel), 4) if sel else None,
                     "upper_bound": round(ub, 4), "certified_at_alpha": ub <= alpha}
    out["alpha"], out["delta"] = alpha, delta
    return out
