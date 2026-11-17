"""Collect final-run results into a table: accuracy mean +- std over seeds, recovery ratio, paired bootstrap.

  collect.py --arms E1_M30_clean E1_M30_corrupted E1_M30_ours ... --clean E1_M30_clean --corrupted E1_M30_corrupted
"""
import argparse, collections, json, random, statistics
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--arms", nargs="+", required=True)
ap.add_argument("--clean", default="")
ap.add_argument("--corrupted", default="")
ap.add_argument("--split", default="test", help="an eval split, or several joined by + (items pooled per run)")
ap.add_argument("--models", nargs="+", default=["4B", "8B"])
ap.add_argument("--boot", type=int, default=10000)
ap.add_argument("--hier", action="store_true",
                help="two-level paired bootstrap: resample each arm's seeds, then test items (training noise included)")
ap.add_argument("--cluster", default="",
                help="with --hier: resample clusters of items instead of single items; comma-separated fields of the "
                     "--cluster_data rows, e.g. story_id,graph_id (items of one story and graph fail together)")
ap.add_argument("--cluster_data", default="data/derived/cladder_clean/test_all.jsonl",
                help="jsonl file(s), joined by +, giving each item id its cluster fields")
a = ap.parse_args()
CLUSTER = {}
if a.cluster:
    for f in a.cluster_data.split("+"):
        for l in open(f):
            r = json.loads(l)
            CLUSTER[r["id"]] = tuple(r.get(k) for k in a.cluster.split(","))


RUN_PREFIX = {"4B": "qwen3-4B", "8B": "qwen3-8B", "L3B": "llama3-3B", "L8B": "llama3-8B",
              "M3B": "ministral3-3B", "M8B": "ministral3-8B"}


def runs(arm, m):
    return sorted(Path("runs/final", arm).glob(f"{RUN_PREFIX.get(m, m)}_s*"))


SPLITS = a.split.split("+")


def preds(run):
    out = {}
    for sp in SPLITS:
        p = run / f"eval_{sp}" / "predictions.jsonl"
        if not p.exists():
            return None
        out.update({json.loads(l)["id"]: json.loads(l)["correct"] for l in open(p)})
    return out


def accs(arm, m):
    out = []
    for r in runs(arm, m):
        if len(SPLITS) > 1:
            d = preds(r)
            if d:
                out.append(sum(d.values()) / len(d))
            continue
        s = r / f"eval_{a.split}" / "summary.json"
        if s.exists():
            out.append(json.load(open(s))["accuracy"])
    return out


def paired_boot(arm, ref, m, seed=0):
    """Bootstrap over test items of (mean correct of arm) - (mean correct of ref), seeds pooled."""
    A = [preds(r) for r in runs(arm, m)]
    B = [preds(r) for r in runs(ref, m)]
    A, B = [x for x in A if x], [x for x in B if x]
    if not A or not B:
        return None
    ids = sorted(set.intersection(*[set(x) for x in A + B]))
    a_item = [sum(x[i] for x in A) / len(A) for i in ids]
    b_item = [sum(x[i] for x in B) / len(B) for i in ids]
    d = [x - y for x, y in zip(a_item, b_item)]
    rng = random.Random(seed)
    if a.hier:
        Av = [[x[i] for i in ids] for x in A]
        Bv = [[x[i] for i in ids] for x in B]
        n, boots = len(ids), []
        groups = collections.defaultdict(list)
        for j, i in enumerate(ids):
            groups[CLUSTER.get(i, i)].append(j)
        groups = list(groups.values())
        for _ in range(a.boot):
            sa = [Av[rng.randrange(len(Av))] for _ in Av]
            sb = [Bv[rng.randrange(len(Bv))] for _ in Bv]
            if a.cluster:
                items = [j for g in (groups[rng.randrange(len(groups))] for _ in groups) for j in g]
            else:
                items = [rng.randrange(n) for _ in range(n)]
            boots.append(sum(sum(v[i] for v in sa) / len(sa) - sum(v[i] for v in sb) / len(sb) for i in items) / len(items))
        boots.sort()
        return round(sum(d) / len(d), 4), round(boots[int(0.025 * a.boot)], 4), round(boots[int(0.975 * a.boot)], 4)
    boots = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(a.boot))
    return round(sum(d) / len(d), 4), round(boots[int(0.025 * a.boot)], 4), round(boots[int(0.975 * a.boot)], 4)


rows = []
for m in a.models:
    clean = statistics.mean(accs(a.clean, m)) if a.clean and accs(a.clean, m) else None
    corr = statistics.mean(accs(a.corrupted, m)) if a.corrupted and accs(a.corrupted, m) else None
    for arm in a.arms:
        xs = accs(arm, m)
        if not xs:
            continue
        mean = statistics.mean(xs)
        row = {"model": m, "arm": arm, "seeds": len(xs), "acc": round(mean, 4),
               "std": round(statistics.stdev(xs), 4) if len(xs) > 1 else None}
        if clean is not None and corr is not None and clean != corr:
            row["recovery"] = round((mean - corr) / (clean - corr), 3)
        if a.corrupted and arm != a.corrupted:
            row["vs_corrupted"] = paired_boot(arm, a.corrupted, m)
        rows.append(row)
print(f"split={a.split}")
for r in rows:
    print(json.dumps(r))
