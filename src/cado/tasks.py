"""Dataset-specific formatting: prompts, training targets, answer parsing and label comparison.

CLadder (and other yes/no data): the model ends with "FINAL_ANSWER: yes|no"; labels are "yes" / "no".
CauGym: the prompt already asks for CauGym's answer JSON; the target ends with that JSON; labels are "yes" / "no"
for effect questions and the 4-decimal probability for PN / PS. CauGym scores a reply by its PROB value
(within 0.0005 of the gold value), which eval_vllm.py follows.
"""
from __future__ import annotations

import json
import re

CG_MARK = "Provide the calculation result to four decimal places"
C2C_MARK = "Premise: Suppose there is a closed system of"
C2C_INSTRUCTION = ("\n\nIs the hypothesis valid, i.e. true in every causal graph that agrees with all the stated "
                   "relations (assuming the Markov and faithfulness conditions)? Reason step by step concisely, then "
                   "end with one final line: FINAL_ANSWER: yes or FINAL_ANSWER: no.")
_FA = re.compile(r"FINAL_ANSWER:\s*(yes|no)\b", re.I)
_CGJ = re.compile(r'\{"(?:ANSWER|PROB)":.*?\}', re.S)


def task_of(prompt: str) -> str:
    if CG_MARK in prompt:
        return "caugym"
    return "corr2cause" if prompt.lstrip().startswith(C2C_MARK) else "cladder"


# A Corr2Cause prompt is only premise + hypothesis; the question and its definition of "valid" are in the
# instruction every model gets. GPT prompts that quote the question add this part (CLadder/CauGym: unchanged).
C2C_QUESTION = C2C_INSTRUCTION.split("? ")[0] + "?"


def question_text(prompt: str) -> str:
    return prompt.strip() + C2C_QUESTION if task_of(prompt) == "corr2cause" else prompt


def user_message(prompt: str) -> str:
    if task_of(prompt) == "caugym":
        return prompt.strip()
    if task_of(prompt) == "corr2cause":
        return prompt.strip() + C2C_INSTRUCTION
    from .cladder import user_message as cl
    return cl(prompt)


def assistant_text(rec: dict) -> str:
    if task_of(rec["prompt"]) == "caugym":
        return rec["target"].strip()
    return rec["target"].strip() + f"\n\nFINAL_ANSWER: {rec['label']}"


def cg_answers(text: str | None) -> list:
    """All CauGym answer objects in a reply, as CauGym's evaluator finds them (whitespace removed, keys lowercased)."""
    if not text:
        return []
    out = []
    for m in _CGJ.findall(re.sub(r"\s+", "", text)):
        try:
            j = {k.lower(): v for k, v in json.loads(m).items()}
            out.append({"answer": j.get("answer"), "prob": float(j["prob"]) if j.get("prob") is not None else None})
        except (ValueError, TypeError):
            continue
    return out


def pred_label(text: str | None, prompt: str, qtype: str | None = None) -> str | None:
    """The label a reply commits to (its last answer), or None."""
    if task_of(prompt) != "caugym":
        m = _FA.findall(text or "")
        return m[-1].lower() if m else None
    ans = [a for a in cg_answers(text) if a["prob"] is not None]
    if not ans:
        return None
    a = ans[-1]
    if qtype in ("PN", "PS"):
        return f"{a['prob']:.4f}"
    return str(a["answer"]).lower() if str(a["answer"]).lower() in ("yes", "no") else None


def last_prob(text: str | None) -> float | None:
    ans = [a for a in cg_answers(text) if a["prob"] is not None]
    return ans[-1]["prob"] if ans else None


def same_label(a, b, tol: float = 0.0005) -> bool:
    """Labels agree: equal strings, or numbers within CauGym's tolerance."""
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) < tol
    except (TypeError, ValueError):
        return a == b


def yes_no(label) -> str | None:
    return label if label in ("yes", "no") else None


# ---------------------------------------------------------------- GPT baselines (B1, B2, B4) across tasks

_CGTYPE = re.compile(r"\((ATE|ETT|NDE|NIE|CDE|PN|PS)\) of ")


def cg_qtype(prompt: str) -> str | None:
    m = _CGTYPE.search(prompt)
    return m.group(1) if m else None


def answer_spec(prompt: str) -> str:
    """How a GPT reply should give the answer field, per task."""
    if task_of(prompt) == "caugym":
        return ('the final answer object exactly as the question asks, e.g. {"ANSWER": "Yes", "PROB": "0.1234"} '
                '(or {"PROB": "0.1234"} when only a probability is asked)')
    return '"yes" or "no"'


def answer_text(rec: dict) -> str:
    """The answer of a record as shown to GPT."""
    if task_of(rec["prompt"]) == "caugym":
        return rec["target"].strip().split("\n")[-1]
    return rec["label"]


def rationale_text(rec: dict) -> str:
    if task_of(rec["prompt"]) == "caugym":
        return "\n".join(rec["target"].strip().split("\n")[:-1])
    return rec["target"]


def record_from_llm(prompt: str, rationale, answer):
    """(label, target) from a GPT rationale + answer, or None if the answer is not usable."""
    if not isinstance(rationale, str) or not rationale.strip():
        return None
    if task_of(prompt) != "caugym":
        return (answer, rationale.strip()) if answer in ("yes", "no") else None
    from .caugym import EFFECT_TYPES, answer_json
    qt = cg_qtype(prompt)
    if isinstance(answer, str):
        found = cg_answers(answer)
        answer = {"ANSWER": found[-1]["answer"], "PROB": found[-1]["prob"]} if found else None
    if not isinstance(answer, dict) or qt is None:
        return None
    a = {k.upper(): v for k, v in answer.items()}
    try:
        prob = float(a.get("PROB"))
    except (TypeError, ValueError):
        return None
    if qt in EFFECT_TYPES:
        ans = str(a.get("ANSWER", "")).capitalize()
        if ans not in ("Yes", "No"):
            return None
        return ans.lower(), rationale.strip() + "\n" + answer_json(qt, prob, ans)
    return f"{prob:.4f}", rationale.strip() + "\n" + answer_json(qt, prob, None)
