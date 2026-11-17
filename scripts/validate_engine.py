"""Run the engine on every CLadder row and compare with the dataset labels and printed values."""
import collections, csv, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.cladder import (NUMERIC_TYPES, parse_reasoning, printed_value, solve_backadj, solve_collider,
                          solve_det, solve_numeric)

csv.field_size_limit(10**9)
rows = list(csv.DictReader(open(sys.argv[1])))

group_info = {}
for r in rows:
    p = parse_reasoning(r["reasoning"])
    if p and (r["graph_id"], r["story_id"]) not in group_info:
        group_info[(r["graph_id"], r["story_id"])] = p


def solve(r):
    qt = r["query_type"]
    p = parse_reasoning(r["reasoning"])
    if qt == "backadj":
        gi = group_info.get((r["graph_id"], r["story_id"]))
        if gi is None:
            return None, None
        return solve_backadj(r["prompt"], gi.names, gi.graph, "backadj"), gi
    if p is None:
        return None, None
    if qt in NUMERIC_TYPES:
        return solve_numeric(qt, r["prompt"], p), p
    if qt == "det-counterfactual":
        return solve_det(r["prompt"], r["formal_form"], p), p
    if qt == "collider_bias":
        return solve_collider(r["prompt"], p), p
    return None, p


if __name__ == "__main__":
    agg = collections.defaultdict(collections.Counter)
    bad = collections.defaultdict(list)
    vdiff = collections.Counter()
    for r in rows:
        s, p = solve(r)
        key = (r["query_type"], r["graph_id"])
        if s is None:
            agg[key]["unparsed"] += 1
            continue
        tag = s.status if s.status not in ("ok", "borderline") else (
            ("agree" if s.answer == r["label"] else "DISAGREE") + ("-borderline" if s.status == "borderline" else ""))
        agg[key][tag] += 1
        agg[key]["f:" + s.formula_name + ("*" if s.convention else "")] += 1
        if tag.startswith("DISAGREE") or s.status not in ("ok", "borderline"):
            bad[key].append((r["id"], r["label"], s.answer, s.value, s.note))
        if p is not None and s.value is not None and r["query_type"] in NUMERIC_TYPES:
            pv = printed_value(p.lines)
            if pv is not None:
                d = abs(round(s.value, 2) - pv)
                vdiff["<=0.01" if d <= 0.0101 else ("<=0.03" if d <= 0.0301 else ">0.03")] += 1
    for key in sorted(agg):
        print(key, dict(agg[key]))
    print("recomputed vs printed value:", dict(vdiff))
    tot = collections.Counter()
    for c in agg.values():
        for k, v in c.items():
            if not k.startswith("f:"):
                tot[k] += v
    print("TOTAL", dict(tot))
    for key in sorted(bad):
        print("--", key, bad[key][:4])
