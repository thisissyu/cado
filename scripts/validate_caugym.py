"""Check the CauGym engine against CauGym's labels: answers, derivations and the schema round trip.

  validate_caugym.py [--data data/caugym/raw/SFT_full.json] [--show N]
"""
import argparse, collections, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.caugym import EFFECT_TYPES, derive, from_schema, parse, read_query, solve, to_schema

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/caugym/raw/SFT_full.json")
ap.add_argument("--show", type=int, default=3)
a = ap.parse_args()

rows = json.load(open(a.data))
c, bad = collections.Counter(), collections.defaultdict(list)
for r in rows:
    t = r["Type"]
    gold = json.loads(r["answer"])
    p = parse(r["problem"])
    q = read_query(p)
    s = solve(p, q)
    c[f"{t}_n"] += 1
    if s.status != "ok":
        bad[f"{t}_status"].append((r.get("id"), s.status, s.note))
        continue
    ok_prob = abs(float(gold["PROB"]) - s.value) < 0.0005
    ok_ans = t not in EFFECT_TYPES or gold.get("ANSWER") == s.answer
    c[f"{t}_ok"] += ok_prob and ok_ans
    if not (ok_prob and ok_ans):
        bad[f"{t}_wrong"].append((r.get("id"), gold, s.value, s.answer))
    d = derive(p, q, s)
    if d is None:
        bad[f"{t}_noderiv"].append(r.get("id"))
        continue
    fin = json.loads(d.strip().split("\n")[-1])
    c[f"{t}_deriv_ok"] += abs(float(fin["PROB"]) - s.value) < 1e-9 and fin.get("ANSWER") == (s.answer if t in EFFECT_TYPES else None)
    p2, q2 = from_schema(json.loads(json.dumps(to_schema(p, q))))
    s2 = solve(p2, q2)
    c[f"{t}_roundtrip_ok"] += s2.status == "ok" and s2.value == s.value and s2.answer == s.answer
    if c[f"{t}_shown"] < a.show and s.note == "":
        c[f"{t}_shown"] += 1
        print(f"===== {t} {r.get('id')}\n{d}\n")
for t in sorted({k.split("_")[0] for k in c}):
    print(t, {k.split("_", 1)[1]: v for k, v in c.items() if k.startswith(t + "_") and not k.endswith("shown")})
for k, v in bad.items():
    print(k, len(v), v[:3])
