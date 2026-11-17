"""K1 defect-rate settings nested around an existing setting (CLadder-C M30 or CauGym-C M30).

  make_nested.py --task cladder --base data/derived/cladder_c/M30 --rates 0.10 0.20 0.50
The distribution defects (D1, D2) and the cue placements (D3) are those of the base setting, so every rate has the
same rows. Lower rates keep a fixed per-defect-type prefix of the base's defective rows and restore the others to
their clean version (cue kept); higher rates add new defects of the same kinds to the base's clean rows.
So the defective rows are nested: 10% c 20% c 30% c 50%. Rows identical to the base are flagged, so their
verification (a per-row computation) is shared with the base setting.
"""
import argparse, collections, json, random, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.data import read_jsonl, sft_record, write_jsonl
from cado.tasks import pred_label, same_label

ap = argparse.ArgumentParser()
ap.add_argument("--task", choices=["cladder", "caugym"], required=True)
ap.add_argument("--base", required=True)
ap.add_argument("--rates", type=float, nargs="+", required=True)
ap.add_argument("--seed", type=int, default=20261023)
a = ap.parse_args()

base = Path(a.base)
vis = read_jsonl(base / "train.jsonl")
truth = {t["id"]: t for t in read_jsonl(base / "truth.jsonl")}
cfg = json.load(open(base / "summary.json"))["config"]
kinds = cfg["sample_types"]
if a.task == "cladder":
    from cado.cladder import question_sentence
    from cado import corrupt as C
    clean = {r["id"]: r for r in read_jsonl("data/derived/cladder_clean/train.jsonl")}
    weak = {w["id"]: w for w in read_jsonl("runs/weak_teacher/qwen3-4b/eval_train/predictions.jsonl")}

    def add_cue(prompt):
        q = question_sentence(prompt)
        cut = len(prompt.rstrip()) - len(q)
        return prompt[:cut] + C.CUE + " " + prompt[cut:]

    def attempt(kind, r, rng):
        if kind == "C1":
            t = C.flip_rationale(r)
            return t and {"label": C.FLIP[r["label"]], "target": t, "detail": "label flipped"}
        if kind == "C2":
            return C.change_number(r, rng)
        if kind == "C3":
            return C.change_graph(r, rng)
        if kind == "C4":
            return C.change_question(r, rng)
        w = weak.get(r["id"])
        if w and w["pred"] in C.FLIP and w["pred"] != r["label"]:
            return {"label": w["pred"], "target": C.strip_final_answer(w["output"]), "detail": "weak teacher"}
        return None
else:
    from cado import caugym_corrupt as C
    meta = {m["id"]: m for m in read_jsonl("data/derived/caugym_clean/train_meta.jsonl")}
    clean = {r["id"]: {**r, "query_type": meta[r["id"]]["query_type"]} for r in read_jsonl("data/derived/caugym_clean/train.jsonl")}
    weak = {}
    wp = Path("runs/weak_teacher/caugym_qwen3-4b/eval_train/predictions.jsonl")
    if wp.exists():
        for w in read_jsonl(wp):
            w["pred"] = pred_label(w["output"], C.CUE + " Provide the calculation result to four decimal places", w.get("query_type"))
            weak[w["id"]] = w
    C.learn_antonyms(list(clean.values()))

    def add_cue(prompt):
        cut = prompt.find("\nInstruction:")
        return prompt[:cut].rstrip() + " " + C.CUE + " " + prompt[cut:]

    def attempt(kind, r, rng):
        return {"C1": lambda: C.flip_rationale(r, rng), "C2": lambda: C.change_number(r, rng),
                "C3": lambda: C.change_graph(r, rng), "C4": lambda: C.change_question(r, rng),
                "C5": lambda: C.weak_answer(r, weak[r["id"]]) if r["id"] in weak else None}[kind]()

rng = random.Random(a.seed)
n = len(vis)
by_kind = collections.defaultdict(list)
for r in vis:
    ks = [d for d in truth[r["id"]]["defects"] if d in kinds]
    if ks:
        by_kind[ks[0]].append(r["id"])
for k in by_kind:
    by_kind[k].sort()
    rng.shuffle(by_kind[k])
base_rate = sum(len(v) for v in by_kind.values()) / n
order = [i for i in sorted(clean) if i in truth and not any(d in kinds for d in truth[i]["defects"])]
rng.shuffle(order)
out_summary = {}
for rate in sorted(a.rates):
    name = f"{base.name}_r{round(rate * 100):02d}"
    new_vis, new_truth = [], []
    if rate <= base_rate:
        keep = set()
        per = round(rate * n / len(kinds))
        for k in kinds:
            keep |= set(by_kind[k][:per])
        for r in vis:
            t = dict(truth[r["id"]])
            if any(d in kinds for d in t["defects"]) and r["id"] not in keep:
                cue = "D3" in t["defects"]
                prompt = add_cue(t["clean_prompt"]) if cue else t["clean_prompt"]
                r = {"id": r["id"], "prompt": prompt, "label": t["clean_label"], "target": t["clean_target"]}
                t.update(defects=["D3"] if cue else [], detail=["cue sentence"] if cue else [],
                         truth_label=t["clean_label"], truth_target=t["clean_target"])
            new_vis.append(r)
            new_truth.append(t)
    else:
        extra = round(rate * n) - sum(len(v) for v in by_kind.values())
        quota = {k: extra // len(kinds) + (i < extra % len(kinds)) for i, k in enumerate(kinds)}
        added = {}
        pool = list(order)
        exhausted = set()
        while sum(quota.values()) > 0 and len(exhausted) < len(kinds):
            for k in kinds:
                if quota[k] <= 0 or k in exhausted:
                    continue
                while quota[k] > 0:
                    cand = next((i for i in pool if i not in added and (k, i) not in added.get("_tried", set())), None)
                    if cand is None:
                        exhausted.add(k)
                        open_k = [x for x in kinds if x not in exhausted]
                        for j, x in enumerate(open_k):   # pass the remainder on, as corrupt() does
                            quota[x] += quota[k] // len(open_k) + (j < quota[k] % len(open_k))
                        quota[k] = 0
                        break
                    added.setdefault("_tried", set()).add((k, cand))
                    rec = dict(clean[cand])
                    res = attempt(k, rec, rng)
                    if res:
                        added[cand] = (k, res)
                        quota[k] -= 1
        added.pop("_tried", None)
        for r in vis:
            t = dict(truth[r["id"]])
            if r["id"] in added:
                k, res = added[r["id"]]
                cue = "D3" in t["defects"]
                if "prompt" in res:
                    prompt = add_cue(res["prompt"]) if cue else res["prompt"]
                    r = {"id": r["id"], "prompt": prompt, "label": t["clean_label"], "target": t["clean_target"]}
                    t.update(truth_label=res["truth_label"], truth_target=res["truth_target"])
                else:
                    r = {"id": r["id"], "prompt": r["prompt"], "label": res["label"], "target": res["target"]}
                t.update(defects=[k] + t["defects"], detail=[res["detail"]] + t["detail"])
            new_vis.append(r)
            new_truth.append(t)
    same = {r["id"] for r, b in zip(new_vis, vis) if r == b}
    out = base.parent / name
    write_jsonl(out / "train.jsonl", new_vis)
    write_jsonl(out / "truth.jsonl", new_truth)
    write_jsonl(out / "sft_train.jsonl", [sft_record(r) for r in new_vis])
    write_jsonl(out / "changed.jsonl", [r for r in new_vis if r["id"] not in same])
    wrong = sum(not same_label(t["truth_label"], r["label"]) for r, t in zip(new_vis, new_truth))
    s = {"name": name, "base": str(base), "rate": rate, "records": len(new_vis), "changed_vs_base": len(new_vis) - len(same),
         "defects": dict(collections.Counter(d for t in new_truth for d in t["defects"])),
         "label_wrong_or_unanswerable": wrong, "label_wrong_rate": round(wrong / len(new_vis), 4), "config": cfg,
         "nested_seed": a.seed}
    json.dump(s, open(out / "summary.json", "w"), indent=1)
    out_summary[name] = {k: s[k] for k in ("records", "changed_vs_base", "defects", "label_wrong_rate")}
print(json.dumps(out_summary, indent=1))
