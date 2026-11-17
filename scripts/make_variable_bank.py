"""Ask GPT for binary variables (with value phrases) used to write synthetic causal questions."""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.llm import LLM, parse_json

DOMAINS = ["health and medicine", "education", "economics and markets", "the workplace", "family life",
           "sports", "technology use", "the environment and weather", "law and crime", "agriculture",
           "transportation", "everyday household events"]
FIELDS = ("name", "e1", "e0", "g1", "g0", "cf0", "cf1")
PROMPT = """Write {n} different binary variables that could appear in short causal reasoning puzzles about {domain}.
For each variable give a JSON object with these fields (all lowercase except proper nouns):
- "name": a short noun phrase naming the variable (e.g. "smoking", "tar deposit", "employee")
- "e1": a phrase for the value-1 event (e.g. "smoking", "high tar deposit", "employee being fired")
- "e0": a phrase for the value-0 event (e.g. "not smoking", "low tar deposit", "employee not being fired")
- "g1": a plural group phrase for units with value 1 (e.g. "smokers", "people with high tar deposit")
- "g0": a plural group phrase for units with value 0 (e.g. "nonsmokers", "people with low tar deposit")
- "cf0": a counterfactual clause saying a value-1 unit had value 0 instead (e.g. "the person had not smoked")
- "cf1": a counterfactual clause saying a value-0 unit had value 1 instead (e.g. "the person had smoked")
Do not reuse a name. Output only a JSON list."""

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/derived/synth/variable_bank.json")
ap.add_argument("--per_domain", type=int, default=40)
ap.add_argument("--cache", default="cache/llm.sqlite")
a = ap.parse_args()

llm = LLM(a.cache)
outs = llm.map(DOMAINS, lambda d: [{"role": "user", "content": PROMPT.format(n=a.per_domain, domain=d)}], effort="low")
bank, seen = [], set()
for d, o in zip(DOMAINS, outs):
    items = parse_json(o) or []
    for it in items:
        if not isinstance(it, dict) or not all(isinstance(it.get(f), str) and it[f].strip() for f in FIELDS):
            continue
        it = {f: " ".join(it[f].split()) for f in FIELDS}
        if it["name"].lower() in seen or it["e1"] == it["e0"] or it["g1"] == it["g0"]:
            continue
        seen.add(it["name"].lower())
        bank.append({**it, "domain": d})
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
json.dump(bank, open(a.out, "w"), indent=1, ensure_ascii=False)
print(json.dumps({"variables": len(bank), "llm": llm.stats}))
