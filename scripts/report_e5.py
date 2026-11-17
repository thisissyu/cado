"""E5 verification quality: per confidence tier, the wrong-fix rate certified on the synthetic calibration set
(Clopper-Pearson upper bound, delta 0.1) against the wrong-fix rate realized on the corrupted training data
(hidden truth), at several risk levels alpha; plus detection precision / recall per defect type.

  report_e5.py --name CLadder --setting runs/e1/M30/verify/setting --calibration runs/e1/M30/verify/calibration [...]
Repeat the three arguments for more datasets. Prints markdown tables.
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cado.calibrate import calibrate, upper_bound  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", action="append", required=True)
ap.add_argument("--setting", action="append", required=True)
ap.add_argument("--calibration", action="append", required=True)
ap.add_argument("--alphas", type=float, nargs="+", default=[0.01, 0.02, 0.05])
a = ap.parse_args()

print("| dataset | tiers | calibration repairs / wrong | CP bound | realized repairs / wrong | realized rate | "
      + " | ".join(f"certified at {x}" for x in a.alphas) + " |")
print("|---" * (6 + len(a.alphas)) + "|")
for name, sdir, cdir in zip(a.name, a.setting, a.calibration):
    cal = json.load(open(Path(cdir) / "summary.json"))["calibration"]
    real = json.load(open(Path(sdir) / "summary.json"))["calibration"]
    for t, label in (("high", "high"), ("medium", "high + medium"), ("low", "all")):
        c, r = cal[t], real[t]
        ub = c["upper_bound"]
        print(f"| {name} | {label} | {c['repairs']} / {c['wrong']} | {ub:.4f} | {r['repairs']} / {r['wrong']} | "
              f"{(r['wrong_rate'] or 0) * 100:.2f}% | " + " | ".join("yes" if ub <= x else "no" for x in a.alphas) + " |")
print()
print("| dataset | flagged | precision | recall | " + "recall C1 | C2 | C3 | C4 | C5 | D3 | clean flagged |")
print("|---" * 11 + "|")
for name, sdir in zip(a.name, a.setting):
    q = json.load(open(Path(sdir) / "summary.json"))["quality"]
    pr = q["per_defect_recall"]
    print(f"| {name} | {q['flagged']} | {q['precision']} | {q['recall']} | " +
          " | ".join(str(pr.get(k, "-")) for k in ("C1", "C2", "C3", "C4", "C5", "D3", "clean")) + " |")
