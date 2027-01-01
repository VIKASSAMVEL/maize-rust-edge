#!/usr/bin/env python3
"""Summarize all CV results into outputs/FINAL_STATUS.txt format."""
import json, glob, os
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")


def load(path):
    d = json.load(open(path))
    return d["per_seed"] if isinstance(d, dict) else d


def summarize_group(paths, label_getter):
    for f in paths:
        name = label_getter(f)
        try:
            ps = load(f)
            if not ps:
                print(f"{name}: EMPTY")
                continue
            if isinstance(ps[0], dict) and "acc_mean" in ps[0]:
                acc = [r["acc_mean"] for r in ps]
                f1 = [r.get("f1_mean", float("nan")) for r in ps]
                auc = [r.get("auc_mean", float("nan")) for r in ps]
                auc = [a for a in auc if a == a]
                m = lambda xs: float(np.mean(xs)) if xs else float("nan")
                print(f"{name:<40} n_seeds={len(ps)} acc={m(acc):.4f}+-{np.std(acc):.4f} "
                      f"f1={m(f1):.4f} auc={m(auc) if auc else float('nan'):.4f}")
            elif isinstance(ps[0], dict) and "mIoU_mean" in ps[0]:
                miou = [r["mIoU_mean"] for r in ps]
                oa = [r["OA_mean"] for r in ps]
                print(f"{name:<40} n_seeds={len(ps)} mIoU={np.mean(miou):.4f}+-{np.std(miou):.4f} "
                      f"OA={np.mean(oa):.4f}")
            else:
                print(f"{name}: unknown format, first={str(ps[0])[:120]}")
        except Exception as e:
            print(f"{name}: ERR {e}")


def main():
    paths = sorted(glob.glob(os.path.join(OUT, "results_*.json")))
    paths = [p for p in paths if not p.endswith("_folds.json")]
    summarize_group(paths, lambda f: os.path.basename(f)[len("results_"):-5])


if __name__ == "__main__":
    main()