"""Apply the best strategy of a finished search to the full dataset (final training data of an arm)."""
import argparse, collections, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.agents import apply_autodp
from cado.data import read_jsonl, write_jsonl
from cado.operators import apply_strategy
from cado.profiler import profile

ap = argparse.ArgumentParser()
ap.add_argument("--search_log", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--verification", default="")
ap.add_argument("--pool", default="")
ap.add_argument("--autodp_dir", default="")
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=20261005)
a = ap.parse_args()

log = json.load(open(a.search_log))
steps = log["best"]["steps"]
data = read_jsonl(a.data)
if a.autodp_dir:
    ann = {x["id"]: x for x in read_jsonl(Path(a.autodp_dir) / "annotations.jsonl")}
    gen = read_jsonl(Path(a.autodp_dir) / "generated.jsonl")
    out, oplog = apply_autodp(data, steps, ann, gen, random.Random(a.seed))
else:
    vres = {v["id"]: v for v in read_jsonl(a.verification)}
    pool = collections.defaultdict(list)
    if a.pool:
        for p in read_jsonl(a.pool):
            pool[p["query_type"]].append(p)
    shortcuts = [f["sentence"] for f in profile(data, vres)["shortcuts"]]
    out, oplog = apply_strategy(data, vres, steps, pool=pool, shortcut=shortcuts, seed=a.seed)
clean = [{k: r[k] for k in ("id", "prompt", "label", "target")} for r in out]
write_jsonl(Path(a.out) / "train.jsonl", clean)
json.dump({"best": log["best"]["name"], "steps": steps, "operator_log": oplog, "records": len(clean)},
          open(Path(a.out) / "summary.json", "w"), indent=1)
print(open(Path(a.out) / "summary.json").read())
