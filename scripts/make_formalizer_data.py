"""Synthetic Formalizer training data: (question text -> schema JSON), balanced over graph x query type.

Variables whose name equals any CLadder variable name are removed from the bank first, so
no CLadder story reaches the Formalizer's training text.
"""
import argparse, collections, json, random, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.data import read_csv, write_jsonl
from cado.schema import dumps, formalize_prompt
from cado.synth import QUERIES, make_example

ap = argparse.ArgumentParser()
ap.add_argument("--bank", default="data/derived/synth/variable_bank.json")
ap.add_argument("--n_train", type=int, default=12000)
ap.add_argument("--n_val", type=int, default=600)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--out", default="data/derived/formalizer")
a = ap.parse_args()

cladder_names = set()
for split in ("train", "dev", "test"):
    for r in read_csv(f"data/cladder/{split}.csv"):
        m = re.match(r"Let (.*?)\.\n", r["reasoning"] or "")
        if m:
            for chunk in m.group(1).split(";"):
                if "=" in chunk:
                    cladder_names.add(chunk.split("=", 1)[1].strip().lower())
bank = [v for v in json.load(open(a.bank)) if v["name"].lower() not in cladder_names]
print(f"bank: {len(bank)} variables after removing CLadder names ({len(cladder_names)} CLadder names)")

pairs = [(g, q) for g, qs in QUERIES.items() for q in qs]
rng = random.Random(a.seed)


def build(n):
    out, counts = [], collections.Counter()
    while len(out) < n:
        g, q = rng.choice(pairs)
        ex = make_example(rng, bank, graph=g, qtype=q)
        if ex is None:
            continue
        counts[(g, q)] += 1
        out.append(ex)
    return out, counts


train, c_train = build(a.n_train)
val, _ = build(a.n_val)
out = Path(a.out)
for name, rows in (("train", train), ("val", val)):
    write_jsonl(out / f"{name}_examples.jsonl", rows)
    write_jsonl(out / f"{name}_sft.jsonl", [{"id": f"{name}-{i}", "messages": [
        {"role": "user", "content": formalize_prompt(ex["text"])},
        {"role": "assistant", "content": dumps(ex["schema"])}]} for i, ex in enumerate(rows)])
json.dump({"bank": len(bank), "pairs": len(pairs), "train": len(train), "val": len(val),
           "per_pair_min": min(c_train.values()), "per_pair_max": max(c_train.values()),
           "styles": dict(collections.Counter(e["style"] for e in train))},
          open(out / "summary.json", "w"), indent=1)
print(open(out / "summary.json").read())
