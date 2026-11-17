"""Build CLadder-clean: engine-verified records with corrected derivations.

For every split, each row gets an engine verdict. The clean training set keeps rows whose
engine answer agrees with the label (robustly or at a near-tie); rows the text contradicts,
rows the text cannot answer and unparsed rows are dropped and listed in the report.
Dev and test keep every row; the verdict is stored so a verified subset can be reported.
"""
import argparse, collections, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.cladder import group_index, solve_row, verdict
from cado.data import read_csv, sha256_file, write_jsonl

KEEP = ("agree", "agree_borderline")

# ETT questions whose counterfactual clause repeats the factual condition, e.g. "For managers
# who sign termination letters, ... if the manager had signed the termination letter?".
# Found by auditing every ETT counterfactual clause without a negation (17 phrasings, 2026-10-20).
DEGENERATE_ETT = [
    ("firing_employee", "if the manager had signed the termination letter"),
    ("vaccine_kills", "if the person had been vaccinated"),
    ("encouagement_program", "if the student could swim"),
    ("floor_wet", "if there were a full moon"),
    ("getting_late", "if there were a solar eclipse"),
]


def degenerate_text(r) -> bool:
    return r["query_type"] == "ett" and any(
        r["story_id"] == st and phrase in r["prompt"] for st, phrase in DEGENERATE_ETT)

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="data/cladder")
ap.add_argument("--out", default="data/derived/cladder_clean")
a = ap.parse_args()

report = {"source": {}, "splits": {}}
for split in ("train", "dev", "test"):
    path = Path(a.src) / f"{split}.csv"
    rows = read_csv(path)
    report["source"][split] = {"path": str(path), "sha256": sha256_file(path), "rows": len(rows)}
    groups = group_index(rows)
    recs, counts, by_type, dropped = [], collections.Counter(), collections.defaultdict(collections.Counter), []
    for r in rows:
        s = solve_row(r, groups)
        v = "degenerate_text" if degenerate_text(r) else verdict(s, r["label"])
        counts[v] += 1
        by_type[r["query_type"]][v] += 1
        rec = {"id": r["id"], "prompt": r["prompt"], "label": r["label"], "target": s.derivation or "",
               "query_type": r["query_type"], "rung": r["rung"], "graph_id": r["graph_id"],
               "story_id": r["story_id"], "verdict": v, "engine_answer": s.answer,
               "engine_value": s.value, "formula": s.formula_name, "convention": s.convention,
               "original_reasoning": r["reasoning"]}
        recs.append(rec)
        if v not in KEEP:
            dropped.append({"id": r["id"], "query_type": r["query_type"], "graph_id": r["graph_id"],
                            "verdict": v, "label": r["label"], "engine_answer": s.answer,
                            "engine_value": s.value, "formula": s.formula_name, "convention": s.convention,
                            "note": s.note})
    write_jsonl(Path(a.out) / f"{split}_all.jsonl", recs)
    if split == "train":
        write_jsonl(Path(a.out) / "train.jsonl", [r for r in recs if r["verdict"] in KEEP])
    report["splits"][split] = {"verdicts": dict(counts), "kept_for_training": sum(counts[k] for k in KEEP),
                               "by_query_type": {k: dict(v) for k, v in by_type.items()}, "not_kept": dropped}
    print(split, dict(counts))

Path(a.out).mkdir(parents=True, exist_ok=True)
with open(Path(a.out) / "report.json", "w") as f:
    json.dump(report, f, indent=1)
