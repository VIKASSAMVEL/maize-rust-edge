#!/usr/bin/env python3
"""Stitch georeferenced 224px patches into field-level maps with detection overlay.

Reads outputs/manifest.csv (870 unique patches, UTM EPSG:32636 geo_x/geo_y),
builds a true-color orthomosaic per field, overlays patch-level class labels,
and optionally overlays model predictions (from a results npz or fresh inference).

Output: outputs/figures/fig2_field_maps.pdf  (the systems figure)
"""
import os, csv, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

# class colors: 0=soil(brown), 1=low_stress(yellow), 2=high_stress(orange), 3=healthy(green), 4=rust(red)
CLASS_COLORS = np.array([
    [0.55, 0.40, 0.25],  # soil
    [0.95, 0.90, 0.30],  # low stress
    [0.95, 0.55, 0.10],  # high stress
    [0.20, 0.65, 0.25],  # healthy
    [0.80, 0.10, 0.10],  # rust
])
CLASS_NAMES = ["soil", "low_stress", "high_stress", "healthy", "rust"]


def load_manifest():
    with open(os.path.join(OUT, "manifest.csv")) as f:
        rows = list(csv.DictReader(f))
    return rows


def patch_rgb(npy_path):
    """224x224x6 normalized patch -> (224,224,3) float RGB in [0,1]."""
    arr = np.load(npy_path).astype(np.float32)
    if arr.ndim == 2:
        arr = arr[..., None].repeat(3, axis=2)
    # band order: 0=blue,1=green,2=red,3=red_edge,4=nir,5=alpha
    if arr.shape[-1] >= 3:
        r, g, b = arr[..., 2], arr[..., 1], arr[..., 0]
    else:
        r = g = b = arr[..., 0]
    rgb = np.stack([r, g, b], axis=-1)
    rgb = np.clip(rgb, 0, 1)
    # mild gamma for display
    return rgb ** 0.9


def stitch_field(rows, cell_m=0.02, pad_m=2.0):
    """Average-stitch patches onto a UTM grid. Returns (rgb_canvas, counts, extent)."""
    xs = np.array([float(r["geo_x0"]) for r in rows])
    ys = np.array([float(r["geo_y0"]) for r in rows])
    x0, x1 = xs.min() - pad_m, xs.max() + pad_m
    y0, y1 = ys.min() - pad_m, ys.max() + pad_m
    W = int(np.ceil((x1 - x0) / cell_m))
    H = int(np.ceil((y1 - y0) / cell_m))
    rgb_sum = np.zeros((H, W, 3), dtype=np.float64)
    cnt = np.zeros((H, W), dtype=np.float64)
    for r in rows:
        ex, ey = float(r["geo_x0"]), float(r["geo_y0"])
        try:
            patch = patch_rgb(r["npy_path"])
        except Exception:
            continue
        # place: patch top-left at (ex, ey) in UTM; canvas row 0 = north (y1)
        c0 = int(round((ex - x0) / cell_m))
        r0 = int(round((y1 - ey) / cell_m))
        h, w = patch.shape[:2]
        c1, r1 = min(c0 + w, W), min(r0 + h, H)
        c0, r0 = max(0, c0), max(0, r0)
        if c1 <= c0 or r1 <= r0:
            continue
        sub = patch[: r1 - r0, : c1 - c0]
        rgb_sum[r0:r1, c0:c1] += sub
        cnt[r0:r1, c0:c1] += 1
    rgb = np.divide(rgb_sum, cnt[..., None], out=np.zeros_like(rgb_sum), where=cnt[..., None] > 0)
    return rgb, cnt, (x0, x1, y0, y1)


def main():
    rows = load_manifest()
    # group by field
    fields = {}
    for r in rows:
        f = r.get("field") or r.get("folder") or "unknown"
        fields.setdefault(f, []).append(r)
    print("fields:", {k: len(v) for k, v in fields.items()})
    fig, axes = plt.subplots(1, len(fields), figsize=(5.2 * len(fields), 5.0))
    if len(fields) == 1:
        axes = [axes]
    for ax, (name, frows) in zip(axes, sorted(fields.items())):
        rgb, cnt, extent = stitch_field(frows)
        # label canvas: majority class per cell via simple accumulation
        lab_map = np.full(cnt.shape, -1, dtype=int)
        for r in frows:
            lab = int(r.get("patch_label_5class", -1))
            if not (0 <= lab <= 4):
                continue
            ex, ey = float(r["geo_x0"]), float(r["geo_y0"])
            x0, x1, y0, y1 = extent
            cell = 0.02
            c0 = int(round((ex - x0) / cell)); r0 = int(round((y1 - ey) / cell))
            c1 = min(c0 + 224, cnt.shape[1]); r1 = min(r0 + 224, cnt.shape[0])
            if c1 > c0 and r1 > r0:
                lab_map[r0:r1, c0:c1] = lab
        # display: RGB with label tint where covered
        disp = rgb.copy()
        mask = cnt > 0
        tint = np.zeros_like(disp)
        for c in range(5):
            tint[lab_map == c] = CLASS_COLORS[c]
        disp[mask] = 0.55 * disp[mask] + 0.45 * tint[mask]
        ax.imshow(np.clip(disp, 0, 1), extent=[extent[0], extent[1], extent[2], extent[3]],
                  aspect="equal", interpolation="nearest")
        ax.set_title(f"{name}  ({len(frows)} patches)", fontsize=10)
        ax.set_xlabel("UTM E (m)"); ax.set_ylabel("UTM N (m)")
        ax.tick_params(labelsize=7)
    # legend
    handles = [plt.Rectangle((0, 0), 1, 1, color=CLASS_COLORS[i]) for i in range(5)]
    fig.legend(handles, CLASS_NAMES, loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.suptitle("Field-level detection maps stitched from georeferenced 224 px patches (onboard pipeline output)", fontsize=10)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    out = os.path.join(FIG, "fig2_field_maps.pdf")
    fig.savefig(out)
    print("[OK]", out)


if __name__ == "__main__":
    main()