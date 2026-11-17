"""Dataset records, JSONL I/O and SFT formatting shared by all scripts."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from .tasks import assistant_text, user_message

csv.field_size_limit(10**9)


def read_csv(path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def read_jsonl(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assistant_target(derivation: str, label: str) -> str:
    return derivation.strip() + f"\n\nFINAL_ANSWER: {label}"


def sft_record(rec: dict) -> dict:
    """A training record: {'id', 'messages': [user, assistant]} from a dataset record (format per task)."""
    return {"id": rec["id"], "messages": [
        {"role": "user", "content": user_message(rec["prompt"])},
        {"role": "assistant", "content": assistant_text(rec)},
    ]}


def fit_gpu_util(requested: float, reserve_gib: float = 1.0, minimum: float = 0.4) -> float:
    """Shrink vLLM's memory share to what is actually free (other users may share the GPU).

    Uses nvidia-smi, so CUDA is not initialized in this process before vLLM starts its engine.
    """
    import os
    import subprocess
    dev = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]
    out = subprocess.run(["nvidia-smi", "-i", dev, "--query-gpu=memory.free,memory.total",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    try:
        free, total = (float(x) / 1024 for x in out.split(","))
    except ValueError:
        return requested
    util = min(requested, (free - reserve_gib) / total)
    if util < minimum:
        raise SystemExit(f"only {free:.1f} GiB free on GPU {dev}; refusing to start vLLM")
    if util < requested:
        print(f"[gpu] {free:.1f} GiB free on GPU {dev}; using gpu_memory_utilization={util:.2f}", flush=True)
    return round(util, 3)
