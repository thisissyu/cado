"""GPT-based cleaning baselines.

  judge     (B1) GPT sees question, rationale and answer; keeps, fixes (new answer + rationale) or drops.
  agreement (B2) GPT answers the question blind; samples whose label disagrees are dropped.
Output: processed dataset (same record format) and a log of decisions.
"""
import argparse, collections, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.data import read_jsonl, write_jsonl
from cado.llm import LLM, parse_json
from cado.tasks import (answer_spec, answer_text, cg_qtype, pred_label, question_text, rationale_text, record_from_llm,
                        same_label, task_of, user_message)

JUDGE = """You are cleaning a training dataset of causal reasoning questions. Each sample has a question, a \
step-by-step rationale and a yes/no answer. Decide whether the sample is correct.
- "keep": the answer is correct for the question as written and the rationale supports it.
- "fix": the answer or rationale is wrong; give the correct answer and a corrected rationale in the same concise style.
- "drop": the question is flawed or cannot be answered from the information given.
Reply with only JSON: {{"decision": "keep" | "fix" | "drop", "answer": "yes" | "no", "rationale": "..."}}

Question:
{q}

Rationale:
{t}

Answer: {a}"""

# the same instructions for answers that are not yes/no (CauGym); CLadder keeps the exact prompt above
JUDGE_ANY = """You are cleaning a training dataset of causal reasoning questions. Each sample has a question, a \
step-by-step rationale and an answer. Decide whether the sample is correct.
- "keep": the answer is correct for the question as written and the rationale supports it.
- "fix": the answer or rationale is wrong; give the correct answer and a corrected rationale in the same concise style.
- "drop": the question is flawed or cannot be answered from the information given.
Reply with only JSON: {{"decision": "keep" | "fix" | "drop", "answer": {spec}, "rationale": "..."}}

Question:
{q}

Rationale:
{t}

Answer: {a}"""

BLIND = "{q}\n\nAnswer with one final line: FINAL_ANSWER: yes or FINAL_ANSWER: no."
# CauGym questions already say how to answer (a JSON object); they are sent as they are. Corr2Cause gets the
# instruction its fine-tuned models get (the question, its definition of valid, the FINAL_ANSWER line).

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["judge", "agreement"])
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--cache", default="cache/llm.sqlite")
a = ap.parse_args()

data = read_jsonl(a.data)
llm = LLM(a.cache)
kept, decisions, per_sample = [], collections.Counter(), []
if a.mode == "judge":
    outs = llm.map(data, lambda r: [{"role": "user", "content": (JUDGE_ANY if task_of(r["prompt"]) == "caugym" else JUDGE).format(
        q=question_text(r["prompt"]), t=rationale_text(r), a=answer_text(r), spec=answer_spec(r["prompt"]))}],
                   effort="low")   # same effort as all per-sample calls of the method
    for r, o in zip(data, outs):
        j = parse_json(o) or {}
        d = j.get("decision")
        fixed = record_from_llm(r["prompt"], j.get("rationale"), j.get("answer")) if d == "fix" else None
        per_sample.append({"id": r["id"], "decision": d, "answer": fixed[0] if fixed else j.get("answer"),
                           "rationale": fixed[1] if fixed else j.get("rationale")})
        if fixed:
            kept.append({**r, "label": fixed[0], "target": fixed[1], "_judge": "fix"})
        elif d == "drop":
            decisions["drop"] += 1
            continue
        else:
            kept.append(r)
            d = "keep" if d == "keep" else "keep_unparsed"
        decisions[d] += 1
else:
    outs = llm.map(data, lambda r: [{"role": "user", "content": r["prompt"] if task_of(r["prompt"]) == "caugym"
                                     else user_message(r["prompt"]) if task_of(r["prompt"]) == "corr2cause"
                                     else BLIND.format(q=r["prompt"])}], effort="low")
    for r, o in zip(data, outs):
        pred = pred_label(o, r["prompt"], cg_qtype(r["prompt"]))
        per_sample.append({"id": r["id"], "pred": pred})
        if pred is None:
            decisions["no_answer_kept"] += 1
            kept.append(r)
        elif same_label(pred, r["label"]):
            decisions["agree_kept"] += 1
            kept.append(r)
        else:
            decisions["disagree_dropped"] += 1
missing = sum(o is None for o in outs)
if missing > 0.01 * len(outs):
    raise SystemExit(f"{missing} of {len(outs)} GPT calls returned nothing; not writing a degraded baseline")
out = Path(a.out)
write_jsonl(out / "train.jsonl", kept)
write_jsonl(out / "decisions.jsonl", per_sample)
json.dump({"mode": a.mode, "input": len(data), "output": len(kept), "decisions": dict(decisions), "llm": llm.stats},
          open(out / "summary.json", "w"), indent=1)
print(open(out / "summary.json").read())
