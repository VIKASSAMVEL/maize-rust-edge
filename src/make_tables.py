#!/usr/bin/env python3
"""Generate LaTeX result tables from outputs/results_*.json for the CEA paper."""
import json, glob, os, sys
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")


def load_summary(path):
    d = json.load(open(path))
    if isinstance(d, dict):
        ps = d["per_seed"]
        cfg = d.get("config", {})
    else:
        ps = d
        cfg = {}
    accs = [r["acc_mean"] for r in ps]
    stds = [r.get("acc_std", 0) for r in ps]
    # mean of per-seed std (fold-level variability) + across-seed variability
    across = float(np.std(accs)) if len(accs) > 1 else 0.0
    mean = float(np.mean(accs))
    f1s = [r.get("f1_mean", float("nan")) for r in ps]
    aucs = [r.get("auc_mean", float("nan")) for r in ps]
    aucs = [a for a in aucs if a == a]
    return dict(acc=mean, acc_std=across, f1=float(np.mean(f1s)) if f1s else float("nan"),
                auc=float(np.mean(aucs)) if aucs else float("nan"), n_seeds=len(ps))


def fmt(v, nd=3):
    return f"{v:.{nd}f}" if v == v else "--"


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, "results_*.json"))):
        name = os.path.basename(f)[len("results_"):-5]
        if name.endswith("_folds"):
            continue
        s = load_summary(f)
        rows.append((name, s))
    print("%-42s %-16s %-8s %-8s %s" % ("run", "acc", "f1", "auc", "seeds"))
    for name, s in rows:
        print("%-42s %s±%s   %s     %s     %d" % (
            name, fmt(s["acc"]), fmt(s["acc_std"]), fmt(s["f1"]), fmt(s["auc"]), s["n_seeds"]))
    # emit LaTeX rows grouped by protocol
    print("\n% LaTeX rows for paper:")
    for name, s in rows:
        print(f"\\yhline {name} & {fmt(s['acc'])} $\\pm$ {fmt(s['acc_std'])} & {fmt(s['f1'])} & {fmt(s['auc'])} \\\\")


if __name__ == "__main__":
    main()