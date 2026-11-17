"""LoRA supervised fine-tuning on chat records ({'id', 'messages': [user, assistant]}).

Loss is computed on assistant tokens only; thinking is disabled in the chat template.
Writes the adapter and train_summary.json (steps, tokens, time, peak memory) to --out.
"""
import argparse, json, math, os, random, sys, time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--grad_accum", type=int, default=1)
ap.add_argument("--rank", type=int, default=8)
ap.add_argument("--alpha", type=int, default=32)
ap.add_argument("--warmup_ratio", type=float, default=0.03)
ap.add_argument("--max_len", type=int, default=2048)
ap.add_argument("--seed", type=int, default=20261005)
ap.add_argument("--no_liger", action="store_true")
ap.add_argument("--log_every", type=int, default=20)
ap.add_argument("--max_steps", type=int, default=0, help="stop early (smoke tests)")
a = ap.parse_args()

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
random.seed(a.seed)
torch.manual_seed(a.seed)

tok = AutoTokenizer.from_pretrained(a.model)
recs = [json.loads(l) for l in open(a.data) if l.strip()]


def encode(msgs):
    prompt = tok.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    full = tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False)
    if not full.startswith(prompt):
        raise ValueError("chat template prefix mismatch")
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    if len(f_ids) > a.max_len:
        raise ValueError(f"record longer than max_len ({len(f_ids)} tokens)")
    return f_ids, [-100] * len(p_ids) + f_ids[len(p_ids):]


data = [encode(r["messages"]) for r in recs]
n_tokens = sum(len(x) for x, _ in data)

from transformers import AutoConfig  # noqa: E402

mtype = AutoConfig.from_pretrained(a.model).model_type
liger = {"qwen3": "apply_liger_kernel_to_qwen3", "llama": "apply_liger_kernel_to_llama"}.get(mtype)
if not a.no_liger and liger:
    import liger_kernel.transformers as lk
    getattr(lk, liger)()
if mtype == "mistral3":
    # Ministral 3 ships as an image-text model; only its language model is fine-tuned (text-only data)
    from transformers import Mistral3ForConditionalGeneration
    model = Mistral3ForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                             device_map={"": 0})
    targets = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
else:
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 device_map={"": 0})
    targets = "all-linear"
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.config.use_cache = False
model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, target_modules=targets,
                                         lora_dropout=0.0, task_type="CAUSAL_LM"))
model.enable_input_require_grads()
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)

steps_per_epoch = math.ceil(len(data) / (a.bs * a.grad_accum))
total_steps = max(1, round(steps_per_epoch * a.epochs))
if a.max_steps:
    total_steps = min(total_steps, a.max_steps)
sched = get_cosine_schedule_with_warmup(opt, round(a.warmup_ratio * total_steps), total_steps)
pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id


def batches():
    epoch = 0
    while True:
        order = list(range(len(data)))
        random.Random(a.seed + epoch).shuffle(order)
        for i in range(0, len(order), a.bs):
            yield [data[j] for j in order[i:i + a.bs]]
        epoch += 1


def collate(chunk):
    L = max(len(x) for x, _ in chunk)
    ids = torch.full((len(chunk), L), pad)
    lab = torch.full((len(chunk), L), -100)
    att = torch.zeros((len(chunk), L), dtype=torch.long)
    for j, (x, y) in enumerate(chunk):
        ids[j, :len(x)] = torch.tensor(x)
        lab[j, :len(y)] = torch.tensor(y)
        att[j, :len(x)] = 1
    return ids.cuda(), lab.cuda(), att.cuda()


log = open(out / "train_log.jsonl", "w")
it = batches()
model.train()
t0 = time.time()
torch.cuda.reset_peak_memory_stats()
for step in range(1, total_steps + 1):
    loss_sum = 0.0
    for _ in range(a.grad_accum):
        ids, lab, att = collate(next(it))
        loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / a.grad_accum
        loss.backward()
        loss_sum += float(loss)
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)
    if step % a.log_every == 0 or step == total_steps:
        log.write(json.dumps({"step": step, "loss": round(loss_sum, 5), "lr": sched.get_last_lr()[0],
                              "elapsed_s": round(time.time() - t0, 1)}) + "\n")
        log.flush()

model.save_pretrained(out / "adapter")
summary = {"model": a.model, "data": a.data, "records": len(data), "supervised_tokens_total": n_tokens,
           "epochs": a.epochs, "steps": total_steps, "bs": a.bs, "grad_accum": a.grad_accum, "lr": a.lr,
           "rank": a.rank, "alpha": a.alpha, "seed": a.seed, "liger": bool(liger) and not a.no_liger, "model_type": mtype,
           "train_seconds": round(time.time() - t0, 1),
           "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
           "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "host": os.uname().nodename}
json.dump(summary, open(out / "train_summary.json", "w"), indent=1)
print("TRAIN_DONE " + json.dumps(summary), flush=True)
