"""Run the Formalizer (base model + LoRA adapter) on question texts and solve each schema with the engine.

Input: JSONL records with 'id' and 'prompt' (CLadder format) or 'text' (synthetic examples).
Output: formalizations.jsonl with, per record, the k sampled schemas, their engine answers and
derivations, and summary.json. If records carry 'engine_answer' (gold from CLadder metadata) or
'answer' (synthetic), answer accuracy is reported; 'label' gives agreement with the dataset label.
"""
import argparse, collections, json, os, sys, time
from pathlib import Path

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.llm import parse_json  # noqa: E402
from cado.schema import canonical, formalize_prompt  # noqa: E402
from cado.solve import solve  # noqa: E402
from cado.tasks import same_label  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--adapter", default="")
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--k", type=int, default=1, help="samples per input (k>1 uses temperature 0.7)")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--max_num_seqs", type=int, default=128)
ap.add_argument("--gpu_util", type=float, default=0.85)
ap.add_argument("--task", choices=["cladder", "caugym", "corr2cause"], default="cladder")
a = ap.parse_args()
if a.task == "caugym":   # CauGym schema, prompt and engine (src/cado/caugym.py)
    from cado.caugym import cg_canonical as canonical, cg_formalize_prompt as formalize_prompt, label_of, solve_schema  # noqa: F811

    def solve(sch):
        res, deriv = solve_schema(sch)
        res.derivation, res.convention = deriv, False
        res.answer = label_of(sch["query"]["type"], res.value, res.answer) if res.status == "ok" else None
        return res
if a.task == "corr2cause":   # Corr2Cause schema, prompt and engine (src/cado/corr2cause.py)
    from cado.corr2cause import c2c_canonical as canonical, c2c_formalize_prompt as formalize_prompt  # noqa: F811
    from cado.corr2cause import from_schema as c2c_from_schema, solve as c2c_solve

    def solve(sch):   # noqa: F811
        res = c2c_solve(c2c_from_schema(sch))
        res.convention, res.note = False, ""
        return res

from vllm import LLM, SamplingParams  # noqa: E402
from vllm.lora.request import LoRARequest  # noqa: E402

rows = [json.loads(l) for l in open(a.data) if l.strip()]
for i, r in enumerate(rows):
    r.setdefault("id", f"row-{i}")
if a.limit:
    rows = rows[:a.limit]
texts = [r.get("prompt") or r["text"] for r in rows]
msgs = [[{"role": "user", "content": formalize_prompt(t)}] for t in texts]
from cado.data import fit_gpu_util  # noqa: E402
util = fit_gpu_util(a.gpu_util)
tight = util < 0.7   # another process shares the GPU: smaller batches leave room for the KV cache
LONG = a.task == "corr2cause"   # Corr2Cause schemas list every stated independence (up to ~3,000 tokens)
llm = LLM(model=a.model, dtype="bfloat16", max_model_len=8192 if LONG else 4096, gpu_memory_utilization=util,
          max_num_seqs=min(a.max_num_seqs, 32) if tight else a.max_num_seqs,
          max_num_batched_tokens=2048 if tight else None,
          enable_lora=bool(a.adapter), max_lora_rank=16, seed=0)
sp = SamplingParams(n=a.k, temperature=0.0 if a.k == 1 else 0.7, top_p=1.0, max_tokens=4096 if LONG else 1024, seed=0)
t0 = time.time()
outs = llm.chat(msgs, sp, lora_request=LoRARequest("f", 1, a.adapter) if a.adapter else None,
                chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
gen_s = time.time() - t0

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
stats = collections.Counter()
by_type = collections.defaultdict(collections.Counter)
with open(out / "formalizations.jsonl", "w") as f:
    for r, o in zip(rows, outs):
        samples = []
        for c in o.outputs:
            sch = parse_json(c.text)
            if not isinstance(sch, dict) or ("query" not in sch and "hyp" not in sch):
                samples.append({"schema": None, "status": "unparsed", "answer": None})
                continue
            s = solve(sch)
            samples.append({"schema": sch, "status": s.status, "answer": s.answer, "derivation": s.derivation,
                            "convention": s.convention, "note": s.note})
        canon = [(canonical(x["schema"]) if a.task != "cladder" else json.dumps(canonical(x["schema"]), sort_keys=True))
                 if x["schema"] else None for x in samples]
        agree = len(set(canon)) == 1 and canon[0] is not None
        gold = r.get("engine_answer") if "engine_answer" in r else r.get("answer")
        qt = r.get("query_type") or (samples[0]["schema"] or {}).get("query", {}).get("type")
        first = samples[0]
        stats["n"] += 1
        stats["parsed"] += first["schema"] is not None
        stats["solved"] += first["status"] in ("ok", "borderline")
        stats["agree_k"] += agree
        if gold is not None and r.get("verdict", "agree") in ("agree", None):
            stats["gold_n"] += 1
            hit = same_label(first["answer"], gold)
            stats["gold_hit"] += hit
            by_type[qt]["n"] += 1
            by_type[qt]["hit"] += hit
            if agree:
                stats["gold_agree_n"] += 1
                stats["gold_agree_hit"] += hit
        if r.get("label") is not None:
            stats["label_n"] += 1
            stats["label_hit"] += same_label(first["answer"], r["label"])
        f.write(json.dumps({"id": r["id"], "samples": samples, "agree": agree, "gold": gold,
                            "label": r.get("label"), "query_type": qt}, ensure_ascii=False) + "\n")


def ratio(a_, b_):
    return round(stats[a_] / stats[b_], 4) if stats[b_] else None


summary = {"model": a.model, "adapter": a.adapter, "data": a.data, "k": a.k, "gen_s": round(gen_s), **stats,
           "parse_rate": ratio("parsed", "n"), "solve_rate": ratio("solved", "n"),
           "gold_accuracy": ratio("gold_hit", "gold_n"), "label_agreement": ratio("label_hit", "label_n"),
           "k_agreement_rate": ratio("agree_k", "n"), "gold_accuracy_when_k_agree": ratio("gold_agree_hit", "gold_agree_n"),
           "by_query_type": {k: round(v["hit"] / v["n"], 4) for k, v in sorted(by_type.items()) if v["n"]}}
json.dump(summary, open(out / "summary.json", "w"), indent=1)
print("FORMALIZE_DONE " + json.dumps({k: v for k, v in summary.items() if k != "by_query_type"}), flush=True)
