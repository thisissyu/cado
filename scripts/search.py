"""Strategy search (AutoDP-style outer loop with diagnosis-guided, noise-aware acceptance).

  search.py --name M30 --data data/derived/cladder_c/M30/train.jsonl --verification V/verification.jsonl \
      --calibration V/summary.json --pool data/derived/pool/cladder/pool.jsonl --planner cado
Planner modes: cado (diagnostic report + history), blind (scores only: ablation), random (baseline).
Proxy evaluations run as GPU queue jobs; the loop waits for their results.
"""
import os, argparse, collections, json, random, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.agents import apply_autodp, autodp_plan, plan, reflect
from cado.data import read_jsonl, sft_record, write_jsonl
from cado.llm import LLM
from cado.operators import apply_strategy
from cado.profiler import profile

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--verification", required=True)
ap.add_argument("--calibration", default="")
ap.add_argument("--pool", default="")
ap.add_argument("--dev", default="data/derived/cladder_clean/dev_all.jsonl")
ap.add_argument("--planner", choices=["cado", "blind", "random", "autodp"], default="cado")
ap.add_argument("--autodp_dir", default="", help="output of autodp_prepare.py (planner autodp)")
ap.add_argument("--rounds", type=int, default=5)
ap.add_argument("--k", type=int, default=4)
ap.add_argument("--ratio", type=float, default=0.2)
ap.add_argument("--proxy_args", default="--lr 2e-4 --epochs 2 --bs 8")
ap.add_argument("--queue", default="queue/pending")
ap.add_argument("--patience", type=int, default=2)
ap.add_argument("--no_reflect", action="store_true", help="ablation: no Reflector lessons, no noise margin")
ap.add_argument("--remote202", action="store_true", help="send every other proxy job to 202's queue")
ap.add_argument("--seeds_per_strategy", type=int, default=1, help="proxy runs per strategy (different sample + seed), averaged")
ap.add_argument("--metric", choices=["accuracy", "accuracy_verified"], default="accuracy",
                help="accuracy_verified scores only dev items the engine verifies (less label noise)")
ap.add_argument("--min_margin", type=float, default=0.01, help="floor of the noise margin")
ap.add_argument("--seed", type=int, default=20261005)
ap.add_argument("--cache", default="cache/llm.sqlite")
ap.add_argument("--task", choices=["cladder", "caugym"], default="cladder")
a = ap.parse_args()

root = Path("runs/search") / a.name
root.mkdir(parents=True, exist_ok=True)
data = read_jsonl(a.data)
vres = {v["id"]: v for v in read_jsonl(a.verification)}
pool = collections.defaultdict(list)
if a.pool and Path(a.pool).exists():
    for p in read_jsonl(a.pool):
        pool[p["query_type"]].append(p)
calib = json.load(open(a.calibration)).get("calibration", {}) if a.calibration else {}
ref_types = collections.Counter(r["query_type"] for r in read_jsonl(a.dev))
known = set(ref_types)
llm = LLM(a.cache) if a.planner != "random" else None
ad_ann, ad_gen = {}, []
if a.planner == "autodp":
    ad_ann = {x["id"]: x for x in read_jsonl(Path(a.autodp_dir) / "annotations.jsonl")}
    ad_gen = read_jsonl(Path(a.autodp_dir) / "generated.jsonl")
rng = random.Random(a.seed)


def qtype(r):
    return r.get("query_type") if r.get("_generated") else (vres.get(r["id"]) or {}).get("query_type") or "unknown"


def dps(rows, ratio, seed):
    """Distribution-preserving sample: the same fraction of every (query type, label) stratum."""
    rr = random.Random(seed)
    by = collections.defaultdict(list)
    for r in rows:
        by[(qtype(r), r["label"] if r["label"] in ("yes", "no") else "value")].append(r)
    out = []
    for k in sorted(by):
        g = by[k]
        out += rr.sample(g, max(1, round(len(g) * ratio)))
    return out


R202, D202 = os.environ.get("CADO_REMOTE_HOST", ""), os.environ.get("CADO_REMOTE_DIR", "")  # optional second server, used only with --remote202
remote_runs = set()
_n_submitted = [0]


def ssh202(cmd):
    return subprocess.run(["ssh", "-o", "BatchMode=yes", R202, cmd], capture_output=True, text=True).stdout


def already_queued(job_name, run):
    """True if this proxy job is pending, running or done on either server (restart safety)."""
    if any(Path("queue", d, job_name).exists() for d in ("pending", "running", "done")):
        return True
    if a.remote202:
        out = ssh202(f"cd {D202} && ls queue/pending/{job_name} queue/running/{job_name} queue/done/{job_name} "
                     f"{run}/eval_dev/summary.json 2>/dev/null")
        if out.strip():
            remote_runs.add(str(run))
            return True
    return False


def submit(tag, rows, seed):
    run = root / tag
    recs = [sft_record(r) for r in rows]
    # restart safety: a replayed round must rebuild exactly the data of the run it reuses
    if (run / "sft.jsonl").exists() and read_jsonl(run / "sft.jsonl") != recs:
        raise SystemExit(f"{run}: existing proxy data differ from this strategy's data (replay mismatch)")
    if (run / "eval_dev" / "summary.json").exists():
        return run
    if already_queued(f"00_search_{a.name}_{tag}.sh", run):
        return run
    write_jsonl(run / "sft.jsonl", recs)
    remote = a.remote202 and _n_submitted[0] % 2 == 1
    _n_submitted[0] += 1
    job = Path(a.queue) / f"00_search_{a.name}_{tag}.sh"
    if remote:
        job = root / f"00_search_{a.name}_{tag}.sh"
    job.write_text("\n".join([
        "#!/bin/bash", "set -euo pipefail", 'CADO="$(cd "$(dirname "$0")/../.." && pwd)"', 'cd "$CADO"',
        'VLLM_PY="$HOME/.local/share/uv/tools/vllm/bin/python"', 'MODEL="$CADO/../models/Qwen3-4B"',
        f"RUN={run}",
        f'[ -f "$RUN/adapter/adapter_config.json" ] || .venv/bin/python -I scripts/train_sft.py --model "$MODEL" '
        f'--data "$RUN/sft.jsonl" --out "$RUN" {a.proxy_args} --seed {seed}',
        f'[ -f "$RUN/eval_dev/summary.json" ] || "$VLLM_PY" -I scripts/eval_vllm.py --model "$MODEL" '
        f'--adapter "$RUN/adapter" --data {a.dev} --out "$RUN/eval_dev"', "echo JOB_OK", ""]))
    if remote:
        ssh202(f"mkdir -p {D202}/{run} {D202}/queue/pending")
        subprocess.run(["scp", "-q", str(run / "sft.jsonl"), f"{R202}:{D202}/{run}/sft.jsonl"], check=True)
        subprocess.run(["scp", "-q", str(job), f"{R202}:{D202}/queue/pending/{job.name}"], check=True)
        remote_runs.add(str(run))
    return run


def fetch_remote(run):
    """Copy a finished remote evaluation back; True when available, 'failed' if the job failed."""
    out = ssh202(f"cd {D202} && if [ -f {run}/eval_dev/summary.json ]; then echo DONE; "
                 f"elif ls queue/failed/00_search_{a.name}_{run.name}.sh >/dev/null 2>&1; then echo FAILED; fi").strip()
    if out == "DONE":
        (run / "eval_dev").mkdir(parents=True, exist_ok=True)
        for f in ("summary.json", "predictions.jsonl"):
            subprocess.run(["scp", "-q", f"{R202}:{D202}/{run}/eval_dev/{f}", str(run / "eval_dev" / f)], check=True)
        return True
    return "failed" if out == "FAILED" else False


def wait(runs):
    while True:
        failed = []
        for r in runs:
            if str(r) in remote_runs and not (r / "eval_dev" / "summary.json").exists():
                failed.append(fetch_remote(r) == "failed")
            else:
                failed.append(any(Path("queue/failed").glob(f"00_search_{a.name}_{r.name}.sh")))
        done = [(r / "eval_dev" / "summary.json").exists() for r in runs]
        if all(d or f for d, f in zip(done, failed)):
            return [json.load(open(r / "eval_dev" / "summary.json")) if d else None for r, d in zip(runs, done)]
        time.sleep(30)


def random_strategy():
    ops = []
    for _ in range(rng.randint(1, 4)):
        op = rng.choice(["Repair", "RationaleReplace", "Filter", "Rebalance", "Generate"])
        if op == "Repair":
            ops.append({"op": op, "verdicts": rng.sample(["label_error", "premise_mismatch", "rationale_error"], rng.randint(1, 3)),
                        "min_confidence": rng.choice(["high", "medium"])})
        elif op == "RationaleReplace":
            ops.append({"op": op, "scope": rng.choice(["consistent", "repaired", "all_verified"])})
        elif op == "Filter":
            ops.append({"op": op, "categories": rng.sample(["unresolved", "unanswerable", "duplicates"], rng.randint(1, 3))})
        elif op == "Rebalance":
            ops.append({"op": op, "target_yes_rate": 0.5, "types": "all", "method": rng.choice(["downsample", "generate"])})
        else:
            ops.append({"op": op, "query_type": rng.choice(sorted(known)), "n": rng.choice([100, 200, 400]), "label": "any"})
    return {"name": "random", "rationale": "", "steps": ops}


def ensure_runners():
    subprocess.run(["bash", "scripts/ensure_runners.sh"], check=False)
    if a.remote202:
        ssh202(f"bash {D202}/scripts/ensure_runners.sh")


log = {"args": vars(a), "rounds": []}
ensure_runners()
# round 0: no processing, twice (different samples) for the noise margin
M = a.metric
TYPES = "by_query_type_verified" if M == "accuracy_verified" else "by_query_type"
n_base = 2 * a.seeds_per_strategy
base_runs = [submit(f"r0_noproc_s{i}", dps(data, a.ratio, a.seed + i), a.seed + i) for i in range(n_base)]
base = [b for b in wait(base_runs) if b is not None]
base_acc = sum(b[M] for b in base) / len(base)
# Run-to-run noise from the no-processing replicates; with one run per strategy and two baselines this is
# the original sqrt(2) * |b0 - b1| rule, and it shrinks as both sides are averaged over more runs.
sd = (sum((b[M] - base_acc) ** 2 for b in base) / (len(base) - 1)) ** 0.5
margin = 0.0 if a.no_reflect else max(a.min_margin, 1.633 * sd * (1 / a.seeds_per_strategy + 1 / len(base)) ** 0.5)
base_types = {k: sum(b[TYPES][k] or 0 for b in base) / len(base) for k in base[0][TYPES]}
log.update(base_accuracy=base_acc, noise_margin=margin)
best = {"name": "no processing", "steps": [], "score": 0.0, "acc": base_acc, "per_type": base_types}
history, lessons, stale = [], [], 0
shortcuts = profile(data, vres, ref_types)["shortcuts"]
def propose(rnd, report):
    if a.planner == "random":
        return [random_strategy() for _ in range(a.k)]
    for attempt in range(36):   # a failed Planner call (e.g. GPT usage window exhausted) is retried, not fatal
        s = propose_once(report)
        if s:
            return s
        print(f"[search] round {rnd}: no valid strategies (attempt {attempt + 1}); retrying in 10 min", flush=True)
        time.sleep(600)
    return []


def propose_once(report):
    if a.planner == "autodp":
        strategies = autodp_plan(llm, [{k: h[k] for k in ("name", "steps", "score")} for h in history], a.k)
    elif a.planner == "blind":
        blind = {"n": report["n"], "by_type": {k: {"n": v["n"]} for k, v in report["by_type"].items()}}
        strategies = plan(llm, blind, {}, [{k: h[k] for k in ("name", "steps", "score")} for h in history], [], a.k, known,
                          task=a.task)
    else:
        strategies = plan(llm, report, calib, history, lessons, a.k, known, task=a.task)
    return strategies


for rnd in range(1, a.rounds + 1):
    report = profile(data, vres, ref_types, val_acc=best["per_type"])
    strategies = propose(rnd, report)
    ensure_runners()
    if not strategies:
        raise SystemExit(f"round {rnd}: the planner returned no valid strategies")
    runs, logs = [], []
    for i, s in enumerate(strategies):
        if a.planner == "autodp":
            processed, oplog = apply_autodp([dict(r) for r in data], s["steps"], ad_ann, ad_gen, random.Random(a.seed + rnd))
        else:
            processed, oplog = apply_strategy([dict(r) for r in data], vres, s["steps"], pool=pool,
                                              shortcut=[f["sentence"] for f in shortcuts], seed=a.seed + rnd)
        group = []
        for j in range(a.seeds_per_strategy):
            tag = f"r{rnd}_s{i}" if j == 0 else f"r{rnd}_s{i}_rep{j}"
            group.append(submit(tag, dps(processed, a.ratio, a.seed + 1000 * j), a.seed + j))
        runs.append(group)
        logs.append(oplog)
    flat = wait([r for g in runs for r in g])
    it = iter(flat)
    results = [[next(it) for _ in g] for g in runs]
    entries = []
    for s, oplog, group in zip(strategies, logs, results):
        group = [r for r in group if r is not None]
        if not group:
            continue
        acc = sum(r[M] for r in group) / len(group)
        types = {k: sum(r[TYPES][k] or 0 for r in group) / len(group) for k in group[0][TYPES]}
        e = {"round": rnd, "name": s["name"], "rationale": s.get("rationale", ""), "steps": s["steps"],
             "operator_log": oplog, "acc": acc, "score": round(acc - base_acc, 4), "n_runs": len(group),
             "per_type": {k: round(v - base_types.get(k, 0), 4) for k, v in types.items()}}
        entries.append(e)
    history += entries
    accepted = None
    for e in sorted(entries, key=lambda e: -e["score"]):
        if e["score"] > best["score"] + margin:
            accepted = e
            break
    if accepted:
        best = {**accepted, "per_type": {k: base_types.get(k, 0) + v for k, v in accepted["per_type"].items()}}
        stale = 0
    else:
        stale += 1
    if a.planner == "cado" and not a.no_reflect:
        refl = reflect(llm, {"round": rnd, "noise_margin": margin, "strategies": entries})
        lessons += refl.get("lessons", [])[:5]
    log["rounds"].append({"round": rnd, "strategies": entries, "accepted": accepted and accepted["name"],
                          "best_score": best["score"]})
    json.dump({**log, "best": best, "lessons": lessons, "llm": llm.stats if llm else None},
              open(root / "search_log.json", "w"), indent=1)
    if stale >= a.patience:
        break
json.dump({**log, "best": best, "lessons": lessons, "llm": llm.stats if llm else None, "finished": True},
          open(root / "search_log.json", "w"), indent=1)
print(json.dumps({"best": best["name"], "score": best["score"], "steps": best["steps"]}))
