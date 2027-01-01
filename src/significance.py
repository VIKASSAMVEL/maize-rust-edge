"""Paired significance tests between two prediction sets (same test patches).

Usage: python3 significance.py predsA.npz predsB.npz [--boot 10000]
Reports: accA, accB, delta, paired-bootstrap 95% CI, McNemar chi2 + exact p.
"""
import sys
import numpy as np
from scipy import stats


def load(p):
    d = np.load(p)
    return d["y_true"], d["y_pred"]


def main():
    a_path, b_path = sys.argv[1], sys.argv[2]
    boot = 10000
    if "--boot" in sys.argv:
        boot = int(sys.argv[sys.argv.index("--boot") + 1])
    yt, pa = load(a_path)
    _, pb = load(b_path)
    assert len(yt) == len(pb), "prediction sets differ in length"
    ca = (pa == yt).astype(int)
    cb = (pb == yt).astype(int)
    acc_a, acc_b = ca.mean(), cb.mean()
    # McNemar
    b01 = int(((pa != yt) & (pb == yt)).sum())  # A wrong, B right
    b10 = int(((pa == yt) & (pb != yt)).sum())  # A right, B wrong
    if b01 + b10 > 0:
        chi2 = (abs(b01 - b10) - 1) ** 2 / (b01 + b10)
        p_mc = stats.chi2.sf(chi2, 1)
        p_exact = stats.binomtest(min(b01, b10), b01 + b10, 0.5).pvalue
    else:
        p_mc = p_exact = float("nan")
    # paired bootstrap on delta(B-A)
    rng = np.random.default_rng(0)
    n = len(yt)
    diffs = cb - ca  # B - A per sample
    idx = rng.integers(0, n, size=(boot, n))
    deltas = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    print(f"A={a_path}")
    print(f"B={b_path}")
    print(f"accA={acc_a:.4f} accB={acc_b:.4f} delta(B-A)={acc_b - acc_a:+.4f}")
    print(f"paired bootstrap 95% CI for delta(B-A): [{lo:+.4f}, {hi:+.4f}]")
    if b01 + b10 > 0:
        print(f"McNemar (pooled, NOTE pseudo-replication across seeds): b01={b01} b10={b10} p_chi2={p_mc:.4g} p_exact={p_exact:.4g}")
    else:
        print("McNemar: no discordant pairs")


if __name__ == "__main__":
    main()