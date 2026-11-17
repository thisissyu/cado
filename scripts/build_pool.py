"""Generation team, step 1: Explorer proposes scenarios, Expander writes value phrases, the engine
samples numbers and answers. Writes candidates for the round-trip check (Formalizer + engine).

  build_pool.py --out data/derived/pool/cladder --per_type 300
Every (query type, graph) pair gets an equal share. Scenarios that reuse two or more variable names
of a CLadder test story are dropped (decontamination).
"""
import argparse, collections, json, random, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.agents import expand, explore
from cado.data import read_csv, write_jsonl
from cado.llm import LLM
from cado.solve import solve
from cado.synth import QUERIES, TEMPLATES, make_example

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/derived/pool/cladder")
ap.add_argument("--per_type", type=int, default=300)
ap.add_argument("--scenarios_per_call", type=int, default=12)
ap.add_argument("--examples_per_scenario", type=int, default=4)
ap.add_argument("--cache", default="cache/llm.sqlite")
ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--workers", type=int, default=8)
a = ap.parse_args()

test_stories = collections.defaultdict(set)
for r in read_csv("data/cladder/test.csv"):
    m = re.match(r"Let (.*?)\.\n", r["reasoning"] or "")
    if m:
        test_stories[r["story_id"]] |= {c.split("=", 1)[1].strip().lower() for c in m.group(1).split(";") if "=" in c}

llm = LLM(a.cache)
qtypes = sorted({q for qs in QUERIES.values() for q in qs})
pairs = [(qt, g) for qt in qtypes for g in QUERIES if qt in QUERIES[g]]


def build_pair(pair):
    qt, g = pair
    rng = random.Random(f"{a.seed}-{qt}-{g}")
    quota = -(-a.per_type // sum(1 for q, _ in pairs if q == qt))
    edges, unobs, _ = TEMPLATES[g]
    roles = list(dict.fromkeys([v for e in edges for v in e]))
    structure = ", ".join(f"{x} -> {y}" for x, y in edges) + (f"; {', '.join(unobs)} unobserved" if unobs else "") + \
        "; X is the treatment and Y the outcome"
    out, stats, used, tries = [], collections.Counter(), set(), 0
    while len(out) < quota and tries < 6:
        tries += 1
        scen = explore(llm, qt, roles, structure, a.scenarios_per_call, sorted(used))
        used |= {n for sc in scen for n in sc.values()}
        names = sorted({n for s in scen for n in s.values()})
        phr = expand(llm, names) if names else {}
        for s in scen:
            if any(len({v.lower() for v in s.values()} & st) >= 2 for st in test_stories.values()):
                stats["decontaminated"] += 1
                continue
            if not all(n.lower() in phr for n in s.values()):
                stats["missing_phrases"] += 1
                continue
            V = {role: phr[name.lower()] for role, name in s.items()}
            for _ in range(a.examples_per_scenario):
                if len(out) >= quota:
                    break
                ex = make_example(rng, [], style="A", graph=g, qtype=qt, variables=V)
                if ex is None:
                    continue
                target = ex.get("derivation") or solve(ex["schema"]).derivation
                if target:
                    out.append({"prompt": ex["text"], "label": ex["answer"], "target": target, "query_type": qt,
                                "graph": g, "schema": ex["schema"], "answer": ex["answer"]})
    return out, stats


cands, stats = [], collections.Counter()
with ThreadPoolExecutor(a.workers) as ex:
    for (qt, g), (out, st) in zip(pairs, ex.map(build_pair, pairs)):
        stats.update(st)
        stats[f"{qt}/{g}"] = len(out)
        for c in out:
            cands.append({"id": f"gen-{qt}-{len(cands)}", **c})
write_jsonl(Path(a.out) / "candidates.jsonl", cands)
print(json.dumps({"candidates": len(cands), **stats, "llm": llm.stats}))
