"""Generate paper figures from results JSONs + checkpoints.

Figures:
  fig1_protocol_bar.pdf   — classification acc across protocols (random/spatial/fieldout)
  fig2_tsne.pdf            — t-SNE of penultimate features: our patches vs MS-UAV500K chips
  fig3_confusion.pdf       — majority4 confusion matrix (pooled OOF)
  fig4_seg_iou.pdf         — per-class IoU bars across segmentation protocols
"""
import os, sys, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)


def load_ps(path):
    d = json.load(open(path))
    return d["per_seed"] if isinstance(d, dict) else d


def fig1_protocol_bar():
    groups = {
        "rust_present": [("Random (P-A)", "mat_spectralmobilenet_rust_present"),
                         ("Spatial (P-B)", "honest_rust_spatial3"),
                         ("Field-out (P-C)", "honest_rust_fieldout3")],
        "stress_present": [("Random (P-A)", "mat_spectralmobilenet_stress_present"),
                           ("Field-out (P-C)", "honest_stress_fieldout3")],
        "majority4": [("Random (P-A)", "mat_maj4"),
                      ("Spatial (P-B)", "honest_maj4_spatial3"),
                      ("Field-out (P-C)", "honest_maj4_fieldout3"),
                      ("Field-out MT", "mt_mt_maj4_fieldout")],
        "majority5": [("Random (P-A)", "maj5_random"),
                      ("Spatial (P-B)", "maj5_spatial")],
    }
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2), sharey=True)
    for ax, (mode, items) in zip(axes, groups.items()):
        xs, ys, es = [], [], []
        for label, tag in items:
            p = os.path.join(OUT, f"results_{tag}.json")
            if not os.path.exists(p):
                continue
            ps = load_ps(p)
            acc = [r["acc_mean"] for r in ps if isinstance(r, dict) and "acc_mean" in r]
            if not acc:
                continue
            xs.append(label)
            ys.append(np.mean(acc))
            es.append(np.std(acc))
        bars = ax.bar(range(len(xs)), ys, yerr=es, capsize=3, color="#4C72B0")
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels(xs, rotation=30, ha="right", fontsize=8)
        ax.set_title(mode, fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
        for b, v in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=7)
    axes[0].set_ylabel("patch accuracy (mean±std, 3 seeds)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_protocol_bar.pdf"))
    print("fig1 done")


def fig4_seg_iou():
    protocols = [("random", "seg_sanity_random"), ("spatial", "seg_seg_spatial3"),
                 ("fieldout", "seg_seg_fieldout3")]
    classes = ["soil", "low_stress", "high_stress", "healthy", "rust"]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    w = 0.25
    for pi, (pname, tag) in enumerate(protocols):
        p = os.path.join(OUT, f"results_{tag}.json")
        if not os.path.exists(p):
            continue
        ps = load_ps(p)
        ious = []
        for c in classes:
            vals = []
            for r in ps:
                if isinstance(r, dict) and "per_class_iou_mean" in r:
                    v = r["per_class_iou_mean"].get(c, float("nan"))
                    if v == v:
                        vals.append(v)
            ious.append(np.mean(vals) if vals else 0)
        ax.bar(np.arange(len(classes)) + (pi - 1) * w, ious, width=w, label=pname)
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("IoU")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_seg_iou.pdf"))
    print("fig4 done")


def fig3_confusion():
    """Pooled-OOF confusion matrix for majority4 random protocol (MobileNet)."""
    p = os.path.join(OUT, "preds_spectralmobilenet_majority4_random.npz")
    if not os.path.exists(p):
        cands = glob.glob(os.path.join(OUT, "preds_*majority4*random*.npz"))
        if not cands:
            print("fig3: no preds file"); return
        p = sorted(cands)[0]
    d = np.load(p)
    y_true, y_pred = d["y_true"], d["y_pred"]
    labels = ud_names = ["soil", "water_stress", "healthy", "rust"]
    n = len(labels)
    cm = np.zeros((n, n), dtype=np.int64)
    for t, pr in zip(y_true, y_pred):
        if 0 <= t < n and 0 <= pr < n:
            cm[t, pr] += 1
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_confusion.pdf"))
    print("fig3 done")


if __name__ == "__main__":
    fig1_protocol_bar()
    fig3_confusion()
    fig4_seg_iou()
    print("[OK] figures ->", FIG)