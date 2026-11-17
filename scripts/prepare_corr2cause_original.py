"""E4 (real data) for Corr2Cause: the same stratified sample as prepare_corr2cause.py, taken as is.

  prepare_corr2cause_original.py [--raw data/corr2cause/raw] [--out data/derived/corr2cause_clean]
Replays prepare_corr2cause.py's draw (same seed, strata, quotas and shuffles) but keeps the first `want` rows of each
stratum whatever the engine says, instead of skipping rows whose label the engine does not reproduce. The result is a
6,001-row sample of the official train set with its natural label errors (train_original.jsonl). As a check, the
replay with skipping must reproduce train.jsonl exactly. Targets are the engine derivation, as for every Corr2Cause
row; on rows whose official label the engine contradicts, derivation and label disagree (the real defect).
"""
import argparse, collections, csv, hashlib, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.corr2cause import parse, solve
from cado.data import write_jsonl

csv.field_size_limit(10**9)
ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="data/corr2cause/raw")
ap.add_argument("--out", default="data/derived/corr2cause_clean")
ap.add_argument("--n_clean", type=int, default=6000)
ap.add_argument("--seed", type=int, default=20261024)
a = ap.parse_args()


def premise(x):
    return x.split("\nHypothesis:")[0]


def record(r, rid):
    s = solve(parse(r["input"]))
    lab = "yes" if r["label"] == "1" else "no"
    v = "engine_" + s.status if s.status != "ok" else ("agree" if s.answer == lab else "disagree")
    return {"id": rid, "prompt": r["input"].strip(), "label": lab, "target": s.derivation or "",
            "query_type": r["template"], "n_vars": int(r["num_variables"]), "verdict": v}


raw = Path(a.raw)
dev = [record(r, f"c2c-dev-{i:04d}") for i, r in enumerate(csv.DictReader(open(raw / "dev.csv")))]
test = [record(r, f"c2c-test-{i:04d}") for i, r in enumerate(csv.DictReader(open(raw / "test.csv")))]
held = {premise(r["prompt"]) for r in dev + test}
train_raw = list(csv.DictReader(open(raw / "train.csv")))
pool = collections.defaultdict(list)
for i, r in enumerate(train_raw):
    if premise(r["input"]) not in held:
        pool[(int(r["num_variables"]), r["template"], r["label"])].append(i)
dev_nv = collections.Counter(r["n_vars"] for r in dev if r["n_vars"] in (4, 5, 6))
quota_nv = {nv: round(a.n_clean * c / sum(dev_nv.values())) for nv, c in dev_nv.items()}
quota_nv[6] += a.n_clean - sum(quota_nv.values())
keep = ("id", "prompt", "label", "target")
out = {}
for skip in (True, False):
    rng = random.Random(a.seed)
    rows, verdicts = [], collections.Counter()
    for nv, q in sorted(quota_nv.items()):
        strata = {k: v for k, v in pool.items() if k[0] == nv}
        tot = sum(len(v) for v in strata.values())
        for k in sorted(strata):
            want = round(q * len(strata[k]) / tot)
            idx = sorted(strata[k])
            rng.shuffle(idx)
            got = 0
            for i in idx:
                if got >= want:
                    break
                rec = record(train_raw[i], f"c2c-{i}")
                if skip and rec["verdict"] != "agree":
                    continue
                verdicts[rec["verdict"]] += 1
                rows.append({k2: rec[k2] for k2 in keep})
                got += 1
    out[skip] = (rows, verdicts)
digest = lambda rows: hashlib.md5("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()).hexdigest()
ref = digest([json.loads(l) for l in open(Path(a.out) / "train.jsonl")])
assert digest(out[True][0]) == ref, "replay does not reproduce train.jsonl"
rows, verdicts = out[False]
write_jsonl(Path(a.out) / "train_original.jsonl", rows)
print(json.dumps({"train_original": len(rows), "verdicts": dict(verdicts), "clean_replay_md5_ok": True,
                  "shared_with_clean": len({r["id"] for r in rows} & {r["id"] for r in out[True][0]})}))
