"""Corr2Cause splits and records (the Corr2Cause counterpart of build_clean.py / prepare_caugym.py).

  prepare_corr2cause.py [--n_clean 6000] [--raw data/corr2cause/raw] [--out data/derived/corr2cause_clean]
Clean train: a 6,000-row sample of the official train set, stratified by number of variables (allocated as in the
official dev set, 4 / 5 / 6 variables), template and label (proportional within each number of variables).
Excluded before sampling: rows whose premise also occurs in dev or test, and rows whose label the engine does not
reproduce (like CLadder-clean). Training target = engine derivation + FINAL_ANSWER (as for CLadder).
Dev / test: official; robustness tests: official paraphrased and variable-refactorized test sets (exact duplicates
removed). Labels: "yes" = valid, "no" = invalid. Records also carry template, n_vars and verdict (evaluation only).
"""
import argparse, collections, csv, json, random, sys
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
rng = random.Random(a.seed)
pool = collections.defaultdict(list)
excl = collections.Counter()
for i, r in enumerate(train_raw):
    if premise(r["input"]) in held:
        excl["premise_in_dev_or_test"] += 1
        continue
    pool[(int(r["num_variables"]), r["template"], r["label"])].append(i)
dev_nv = collections.Counter(r["n_vars"] for r in dev if r["n_vars"] in (4, 5, 6))
quota_nv = {nv: round(a.n_clean * c / sum(dev_nv.values())) for nv, c in dev_nv.items()}
quota_nv[6] += a.n_clean - sum(quota_nv.values())
clean, checked = [], collections.Counter()
for nv, q in sorted(quota_nv.items()):
    strata = {k: v for k, v in pool.items() if k[0] == nv}
    tot = sum(len(v) for v in strata.values())
    for k in sorted(strata):
        want = round(q * len(strata[k]) / tot)
        idx = sorted(strata[k])
        rng.shuffle(idx)
        got = 0
        for i in idx:     # take in random order, skipping rows the engine does not reproduce
            if got >= want:
                break
            rec = record(train_raw[i], f"c2c-{i}")
            checked["checked"] += 1
            if rec["verdict"] != "agree":
                checked["engine_" + rec["verdict"]] += 1
                continue
            clean.append(rec)
            got += 1
out = Path(a.out)
keep = ("id", "prompt", "label", "target")
write_jsonl(out / "train.jsonl", [{k: r[k] for k in keep} for r in clean])
write_jsonl(out / "train_meta.jsonl", [{k: r[k] for k in ("id", "query_type", "n_vars", "label", "verdict")} for r in clean])
write_jsonl(out / "dev_all.jsonl", dev)
write_jsonl(out / "test_all.jsonl", test)
summary = {"train_raw": len(train_raw), "excluded": dict(excl), "clean_train": len(clean), "quota_by_n_vars": quota_nv,
           "sampling_checks": dict(checked),
           "clean_by_template": dict(collections.Counter(r["query_type"] for r in clean)),
           "clean_yes_rate": round(sum(r["label"] == "yes" for r in clean) / len(clean), 4),
           "dev": {"n": len(dev), "verdicts": dict(collections.Counter(r["verdict"] for r in dev))},
           "test": {"n": len(test), "verdicts": dict(collections.Counter(r["verdict"] for r in test))}, "robustness": {}}
for name, f in (("paraphrased", "perturbation_by_paraphrasing_test.csv"), ("refactorized", "perturbation_by_refactorization_test.csv")):
    seen, rows = set(), []
    for i, r in enumerate(csv.DictReader(open(raw / f))):
        if r["input"] in seen:
            continue
        seen.add(r["input"])
        lab = "yes" if r["label"] == "1" else "no"
        rows.append({"id": f"c2c-{name}-{i:04d}", "prompt": r["input"].strip(), "label": lab, "target": "",
                     "query_type": r.get("template"), "n_vars": int(r["num_variables"]) if r.get("num_variables") else None,
                     "verdict": None})
    write_jsonl(out / f"test_{name}.jsonl", rows)
    summary["robustness"][name] = {"n": len(rows), "yes_rate": round(sum(r["label"] == "yes" for r in rows) / len(rows), 4)}
json.dump(summary, open(out / "summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
