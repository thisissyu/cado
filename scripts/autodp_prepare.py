"""LLM-AutoDP baseline (B4), step 1: the GPT outputs its operator teams need, computed once per sample.

  quality  : 1-10 quality score per sample (stands in for AutoDP's trained screening model F)
  rewrite  : an improved rationale + answer per sample (AutoDP's optimization team)
  generated: new samples written by GPT from random in-dataset examples (AutoDP's generation team)
Search over orderings/parameters then runs with search.py --planner autodp (scores-only agent).
"""
import argparse, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.data import read_jsonl, write_jsonl
from cado.llm import LLM, parse_json
from cado.tasks import C2C_QUESTION, answer_spec, answer_text, question_text, rationale_text, record_from_llm, task_of

QUALITY = """Rate the quality of this training sample for teaching a model causal reasoning, from 1 (wrong or useless) \
to 10 (correct, clear and useful). Consider whether the answer is correct and the rationale is sound.
Reply with only JSON: {{"score": <1-10>}}

Question:
{q}

Rationale:
{t}

Answer: {a}"""

REWRITE = """Improve this training sample. Rewrite the rationale so that it is correct, concise and step by step, \
and give the correct yes/no answer. Keep the style of the original rationale.
Reply with only JSON: {{"rationale": "...", "answer": "yes" | "no"}}

Question:
{q}

Rationale:
{t}

Answer: {a}"""

GENERATE = """Here are examples from a training dataset of causal reasoning questions:
{examples}
Write one new question of the same kind (different variables and numbers), with a concise step-by-step rationale \
in the same style and the correct yes/no answer.
Reply with only JSON: {{"question": "...", "rationale": "...", "answer": "yes" | "no"}}"""

# CauGym: the same prompts with its answer object instead of yes/no (CLadder keeps the exact prompts above)
REWRITE_ANY = REWRITE.replace("give the correct yes/no answer", "give the correct answer").replace(
    '"answer": "yes" | "no"', '"answer": {spec}')
GENERATE_ANY = GENERATE.replace("the correct yes/no answer", "the correct answer").replace(
    '"answer": "yes" | "no"', '"answer": {spec}')

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n_generate", type=int, default=800)
ap.add_argument("--rewrite_fraction", type=float, default=0.5, help="rewrite the lowest-quality fraction only")
ap.add_argument("--cache", default="cache/llm.sqlite")
ap.add_argument("--seed", type=int, default=3)
a = ap.parse_args()

data = read_jsonl(a.data)
if data and task_of(data[0]["prompt"]) == "caugym":
    REWRITE, GENERATE = REWRITE_ANY, GENERATE_ANY
llm = LLM(a.cache)
fmt = lambda tpl, r: [{"role": "user", "content": tpl.format(q=question_text(r["prompt"]), t=rationale_text(r), a=answer_text(r),
                                                              spec=answer_spec(r["prompt"]))}]
q_out = llm.map(data, lambda r: fmt(QUALITY, r), effort="low")
q_score = {r["id"]: ((parse_json(q) or {}).get("score") if isinstance((parse_json(q) or {}).get("score"), (int, float)) else 10)
           for r, q in zip(data, q_out)}
to_rewrite = {r["id"] for r in sorted(data, key=lambda r: q_score[r["id"]])[:round(len(data) * a.rewrite_fraction)]}
w_sel = [r for r in data if r["id"] in to_rewrite]
w_map = dict(zip([r["id"] for r in w_sel], llm.map(w_sel, lambda r: fmt(REWRITE, r), effort="low")))
w_out = [w_map.get(r["id"], "") for r in data]
rng = random.Random(a.seed)
seeds = [rng.sample(data, 3) for _ in range(a.n_generate)]
g_out = llm.map(seeds, lambda ex: [{"role": "user", "content": GENERATE.format(examples="\n\n".join(
    f"Question: {question_text(e['prompt'])}\nRationale: {rationale_text(e)}\nAnswer: {answer_text(e)}" for e in ex),
    spec=answer_spec(ex[0]["prompt"]))}], effort="low")

missing = sum(o is None for o in q_out + list(w_map.values()) + g_out)
if missing > 0.01 * (len(q_out) + len(w_map) + len(g_out)):
    raise SystemExit(f"{missing} GPT calls returned nothing; not writing degraded AutoDP annotations")
rows = []
for r, q, w in zip(data, q_out, w_out):
    qj, wj = parse_json(q) or {}, parse_json(w) or {}
    score = qj.get("score") if isinstance(qj.get("score"), (int, float)) else None
    fixed = record_from_llm(r["prompt"], wj.get("rationale"), wj.get("answer"))
    rew = {"target": fixed[1], "label": fixed[0]} if fixed else None
    rows.append({"id": r["id"], "quality": score, "rewrite": rew})
gen = []
for i, g in enumerate(g_out):
    j = parse_json(g) or {}
    q = j.get("question")
    if isinstance(q, str):      # Corr2Cause: keep premise + hypothesis only, like the dataset's prompts
        q = q.split(C2C_QUESTION.strip())[0]
    made = record_from_llm(q, j.get("rationale"), j.get("answer")) if isinstance(q, str) and q.strip() else None
    if made:
        gen.append({"id": f"adgen-{i}", "prompt": q.strip(), "target": made[1],
                    "label": made[0], "_generated": True, "query_type": "unknown"})
out = Path(a.out)
write_jsonl(out / "annotations.jsonl", rows)
write_jsonl(out / "generated.jsonl", gen)
json.dump({"samples": len(rows), "scored": sum(r["quality"] is not None for r in rows),
           "rewritten": sum(r["rewrite"] is not None for r in rows), "generated": len(gen), "llm": llm.stats},
          open(out / "summary.json", "w"), indent=1)
print(open(out / "summary.json").read())
