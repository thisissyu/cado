"""Convert dataset records (prompt, label, target) into SFT chat records."""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.data import read_jsonl, sft_record, write_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("dst")
a = ap.parse_args()
rows = read_jsonl(a.src)
write_jsonl(a.dst, [sft_record(r) for r in rows])
print(f"{len(rows)} records -> {a.dst}")
