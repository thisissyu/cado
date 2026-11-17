"""Per-sample loss of a fine-tuned model on its training records (for the loss-based filter, B3).

Writes losses.jsonl ({'id', 'loss'}: mean loss over assistant tokens) and, with --drop, a filtered
dataset that removes the highest-loss fraction.
"""
import argparse, json, sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.data import read_jsonl, sft_record, write_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--adapter", required=True)
ap.add_argument("--data", required=True, help="dataset records (prompt, label, target)")
ap.add_argument("--out", required=True)
ap.add_argument("--drop", type=float, default=0.2)
ap.add_argument("--bs", type=int, default=4)
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0})
model = PeftModel.from_pretrained(model, a.adapter).eval()
recs = read_jsonl(a.data)
pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
losses = []
with torch.no_grad():
    for i in range(0, len(recs), a.bs):
        chunk = recs[i:i + a.bs]
        enc = []
        for r in chunk:
            m = sft_record(r)["messages"]
            p = tok(tok.apply_chat_template(m[:1], tokenize=False, add_generation_prompt=True, enable_thinking=False),
                    add_special_tokens=False)["input_ids"]
            f = tok(tok.apply_chat_template(m, tokenize=False, enable_thinking=False), add_special_tokens=False)["input_ids"]
            enc.append((f, len(p)))
        L = max(len(f) for f, _ in enc)
        ids = torch.full((len(enc), L), pad)
        att = torch.zeros((len(enc), L), dtype=torch.long)
        for j, (f, _) in enumerate(enc):
            ids[j, :len(f)] = torch.tensor(f)
            att[j, :len(f)] = 1
        logits = model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits   # bf16; upcast per answer slice
        for j, (f, plen) in enumerate(enc):
            lg = logits[j, plen - 1:len(f) - 1].float()
            tgt = ids[j, plen:len(f)].cuda()
            nll = torch.nn.functional.cross_entropy(lg, tgt, reduction="mean")
            losses.append({"id": chunk[j]["id"], "loss": float(nll)})
        del logits
out = Path(a.out)
write_jsonl(out / "losses.jsonl", losses)
cut = sorted(x["loss"] for x in losses)[int(len(losses) * (1 - a.drop))] if a.drop > 0 else float("inf")
drop = {x["id"] for x in losses if x["loss"] >= cut}
write_jsonl(out / "train.jsonl", [r for r in recs if r["id"] not in drop])
json.dump({"input": len(recs), "dropped": len(drop), "cutoff_loss": cut}, open(out / "summary.json", "w"), indent=1)
print(open(out / "summary.json").read())
