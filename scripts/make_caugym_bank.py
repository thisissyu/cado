"""Ask GPT for binary variables with two value words, for synthetic CauGym-style problems (Formalizer data, pool).

Names that occur anywhere in CauGym (train or test) are removed, so no CauGym variable reaches the synthetic text.
  make_caugym_bank.py --out data/derived/synth/caugym_bank.json [--seed_tag formalizer]
"""
import argparse, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.llm import LLM, parse_json

DOMAINS = ["health and medicine", "education", "economics and markets", "the workplace", "family life", "sports",
           "technology use", "the environment and weather", "law and crime", "agriculture", "transportation",
           "psychology and well-being", "manufacturing", "public policy", "tourism and hospitality", "media"]
PROMPT = """List {n} different binary variables that could appear in a causal model about {domain} ({tag}).
For each give a JSON object {{"name": a short lowercase noun phrase, "v0": the lower / worse / absent value word,
"v1": the higher / better / present value word}}, e.g. {{"name": "stress level", "v0": "low", "v1": "high"}} or
{{"name": "marketing director", "v0": "ineffective", "v1": "effective"}}. About half should use "low" / "high".
Value words are one or two words and must not repeat the name. Do not reuse a name. Output only a JSON list."""

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--per_domain", type=int, default=40)
ap.add_argument("--tag", default="set A", help="varies the prompt so a second bank differs from the first")
ap.add_argument("--exclude", nargs="*", default=["data/caugym/all_variable_names.json"])
ap.add_argument("--cache", default="cache/llm.sqlite")
a = ap.parse_args()

banned = set()
for f in a.exclude:      # a list of names, or a bank (list of {"name": ...})
    for v in json.load(open(f)) if Path(f).exists() else []:
        banned.add((v["name"] if isinstance(v, dict) else v).lower())
llm = LLM(a.cache)
outs = llm.map(DOMAINS, lambda d: [{"role": "user", "content": PROMPT.format(n=a.per_domain, domain=d, tag=a.tag)}],
               effort="low")
bank, seen, dropped = [], set(), 0
for d, o in zip(DOMAINS, outs):
    for it in parse_json(o) or []:
        if not isinstance(it, dict) or not all(isinstance(it.get(k), str) and it[k].strip() for k in ("name", "v0", "v1")):
            continue
        it = {k: " ".join(it[k].lower().split()) for k in ("name", "v0", "v1")}
        bad = (it["name"] in seen or it["v0"] == it["v1"] or re.search(r"[^a-z0-9 '\-]", it["name"] + it["v0"] + it["v1"])
               or it["v0"] in it["name"] or it["v1"] in it["name"])
        if it["name"] in banned:
            dropped += 1
            continue
        if bad:
            continue
        seen.add(it["name"])
        bank.append({**it, "domain": d})
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
json.dump(bank, open(a.out, "w"), indent=1)
print(json.dumps({"variables": len(bank), "dropped_caugym_names": dropped, "llm": llm.stats}))
