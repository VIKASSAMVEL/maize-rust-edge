"""Pipeline block-diagram figure for the onboard system section."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "figures")
os.makedirs(FIG, exist_ok=True)

BOX = dict(boxstyle="round,pad=0.45", linewidth=1.2)


def block(ax, x, y, w, h, text, fc, fs=8.5, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, mutation_scale=12, fc=fc, ec="#333333", **BOX))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            weight=weight, linespacing=1.25)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
                                 linewidth=1.1, color="#333333"))


fig, ax = plt.subplots(figsize=(7.2, 2.5))
ax.set_xlim(0, 100); ax.set_ylim(0, 34); ax.axis("off")

# Row 1: onboard pipeline (left -> right)
y1, h1, w1 = 19, 9, 15.5
block(ax, 1,  y1, w1, h1, "UAV capture\n6-band MS + RGB\n(~1 cm GSD)", "#DCE9F7")
block(ax, 20, y1, w1, h1, "Preprocess\n2--98 pct norm\n+ VI channels", "#DFF0D8")
block(ax, 39, y1, w1, h1, "Jetson Nano\nTensorRT FP32/FP16\nbatch-1 inference", "#FDEBD0")
block(ax, 58, y1, w1, h1, "Geotag\nUTM EPSG:32636\nper patch", "#E8DAEF")
block(ax, 77, y1, w1 + 6, h1, "Stitch\naverage-overlap\nfield map", "#FADBD8")

for x in [16.5, 35.5, 54.5, 73.5]:
    arrow(ax, x, y1 + h1 / 2, x + 3.5, y1 + h1 / 2)

# Row 2: outputs + validation
y2 = 3
block(ax, 1,  y2, 21, 8, "Field-level disease map\n(rust / water-stress overlay)", "#F2F2F2")
block(ax, 26, y2, 21, 8, "Onboard latency / power\ntegrastats, TRT engines", "#F2F2F2")
block(ax, 51, y2, 21, 8, "Accuracy: random / spatial /\nfield-out CV (870 patches)", "#F2F2F2")
block(ax, 76, y2, 21, 8, "Cross-sensor gap\nvs MS-UAV500K (MMD)", "#F2F2F2")

arrow(ax, 84, y1, 11, y2 + 8)
arrow(ax, 46, y1, 36, y2 + 8)
arrow(ax, 65, y1, 61, y2 + 8)
arrow(ax, 90, y1, 86, y2 + 8)

ax.text(50, 32.5, "Onboard detection + stitching pipeline (Jetson Nano on UAV)", ha="center",
        fontsize=9.5, weight="bold")
fig.tight_layout()
out = os.path.join(FIG, "fig0_pipeline.pdf")
fig.savefig(out)
print("[OK]", out)