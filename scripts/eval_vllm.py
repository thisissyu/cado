"""Evaluate a base model (optionally with a LoRA adapter) on a CLadder-format JSONL split with vLLM.

Writes predictions.jsonl and summary.json: accuracy overall, per rung, per query type, and on
the engine-verified subset (verdict == 'agree'). Malformed or truncated outputs count as wrong.
Also usable for generation only (--no_score), e.g. to collect weak-teacher outputs.
"""
import argparse, collections, json, os, re, sys, time
from pathlib import Path

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")   # FlashInfer sampling kernels fail on RTX 3090

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.tasks import last_prob, pred_label, task_of, user_message  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--adapter", default="")
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--max_tokens", type=int, default=1024)
ap.add_argument("--max_num_seqs", type=int, default=128)
ap.add_argument("--gpu_util", type=float, default=0.85)
ap.add_argument("--no_score", action="store_true")
ap.add_argument("--answer_probs", action="store_true",
                help="also record p(yes) at the FINAL_ANSWER position (from the top-20 token log-probabilities)")
a = ap.parse_args()

from vllm import LLM, SamplingParams  # noqa: E402
from vllm.lora.request import LoRARequest  # noqa: E402

rows = [json.loads(l) for l in open(a.data) if l.strip()]
msgs = [[{"role": "user", "content": user_message(r["prompt"])}] for r in rows]
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

t0 = time.time()
from cado.data import fit_gpu_util  # noqa: E402
util = fit_gpu_util(a.gpu_util)
tight = util < 0.7   # another process shares the GPU: smaller batches leave room for the KV cache
llm = LLM(model=a.model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=util,
          max_num_seqs=min(a.max_num_seqs, 32) if tight else a.max_num_seqs,
          max_num_batched_tokens=2048 if tight else None,
          enable_lora=bool(a.adapter), max_lora_rank=16, seed=0)
load_s = time.time() - t0
lora = LoRARequest("adapter", 1, a.adapter) if a.adapter else None
t1 = time.time()
outs = llm.chat(msgs, SamplingParams(temperature=0.0, max_tokens=a.max_tokens, logprobs=20 if a.answer_probs else None),
                lora_request=lora,
                chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
gen_s = time.time() - t1

def answer_prob(c):
    """p(yes) / (p(yes) + p(no)) for the token right after the last 'FINAL_ANSWER:' (CauGym: '"ANSWER": "');
    None if absent."""
    import math
    prefix, found = "", None
    for tid, lp in zip(c.token_ids, c.logprobs or []):
        if prefix.rstrip().endswith("FINAL_ANSWER:") or prefix.endswith('"ANSWER": "'):
            mass = {"yes": 0.0, "no": 0.0}
            for x in lp.values():
                w = (x.decoded_token or "").strip().lower()
                if w in mass:
                    mass[w] += math.exp(x.logprob)
            if mass["yes"] + mass["no"] > 0:
                found = mass["yes"] / (mass["yes"] + mass["no"])
        prefix += lp[tid].decoded_token or "" if tid in lp else ""
    return found


preds = []
for r, o in zip(rows, outs):
    text = o.outputs[0].text
    pred = pred_label(text, r["prompt"], r.get("query_type"))
    if task_of(r["prompt"]) == "caugym":     # CauGym's metric: the reply's PROB within 0.0005 of the gold value
        lp = last_prob(text)
        correct = lp is not None and r.get("gold_prob") is not None and abs(lp - float(r["gold_prob"])) < 0.0005
    else:
        correct = pred == r.get("label")
    preds.append({"id": r["id"], "label": r.get("label"), "pred": pred, "correct": correct,
                  "finish_reason": o.outputs[0].finish_reason, "n_tokens": len(o.outputs[0].token_ids),
                  "query_type": r.get("query_type"), "rung": r.get("rung"), "verdict": r.get("verdict"),
                  "output": text})
    if a.answer_probs:
        preds[-1]["p_yes"] = answer_prob(o.outputs[0])
with open(out / "predictions.jsonl", "w") as f:
    for p in preds:
        f.write(json.dumps(p, ensure_ascii=False) + "\n")


def f1_yes(ps):
    """F1 of the 'yes' class over yes/no items (None if there are none)."""
    yn = [p for p in ps if p["label"] in ("yes", "no")]
    tp = sum(p["pred"] == "yes" and p["label"] == "yes" for p in yn)
    fp = sum(p["pred"] == "yes" and p["label"] == "no" for p in yn)
    fn = sum(p["pred"] != "yes" and p["label"] == "yes" for p in yn)
    return round(2 * tp / (2 * tp + fp + fn), 4) if yn and (2 * tp + fp + fn) else None


def acc(ps):
    return round(sum(p["correct"] for p in ps) / len(ps), 4) if ps else None


summary = {"model": a.model, "adapter": a.adapter, "data": a.data, "n": len(preds), "load_s": round(load_s),
           "gen_s": round(gen_s), "mean_out_tokens": round(sum(p["n_tokens"] for p in preds) / len(preds))}
if not a.no_score:
    by_t, by_r = collections.defaultdict(list), collections.defaultdict(list)
    for p in preds:
        by_t[p["query_type"]].append(p)
        by_r[p["rung"]].append(p)
    summary.update({"accuracy": acc(preds), "accuracy_verified": acc([p for p in preds if p["verdict"] == "agree"]),
                    "n_verified": sum(p["verdict"] == "agree" for p in preds),
                    "malformed": sum(p["pred"] is None for p in preds),
                    "truncated": sum(p["finish_reason"] == "length" for p in preds),
                    "pred_yes_rate": round(sum(p["pred"] == "yes" for p in preds) / len(preds), 4),
                    "f1_yes": f1_yes(preds),
                    # yes/no answer accuracy over items with a yes/no label (CauGym: effect questions, whose
                    # official score above is the 4-decimal value)
                    "yesno_accuracy": acc([dict(p, correct=p["pred"] == p["label"]) for p in preds
                                           if p["label"] in ("yes", "no")]),
                    "by_rung": {k: acc(v) for k, v in sorted(by_r.items())},
                    "by_query_type": {k: acc(v) for k, v in sorted(by_t.items())},
                    "by_query_type_verified": {k: acc([p for p in v if p["verdict"] == "agree"])
                                               for k, v in sorted(by_t.items())}})
json.dump(summary, open(out / "summary.json", "w"), indent=1)
print("EVAL_DONE " + json.dumps({k: v for k, v in summary.items() if k != "by_query_type"}), flush=True)
