#!/usr/bin/env python3
"""Cross-sensor domain-gap analysis: primary P4M maize patches vs MS-UAV500K tiles.

MS-UAV500K MS-only subset: 512px uint8 tiles from Parrot Sequoia (4-band: G,R,RE,NIR),
MicaSense RedEdge (5-band: B,G,R,RE,NIR) and Altum (5-band here). Our primary dataset:
P4M 6-channel (B,G,R,RE,NIR + alpha). Channel counts differ, so we compare on the
BAND-MATCHED spectral subset (green, red, red-edge, NIR) + NDVI, per sensor family.

Outputs: outputs/figures/fig2_crosssensor.pdf (t-SNE + MMD bars) and
outputs/crosssensor_summary.json.
"""
import os, glob, json, collections
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
FIG = os.path.join(OUT, "figures")
CHIPS = os.path.join(OUT, "msuav500k_chips")
os.makedirs(FIG, exist_ok=True)

# band order assumptions (standard, documented in msdata repo / sensor datasheets)
# primary P4M npy: 0=blue,1=green,2=red,3=red_edge,4=nir,5=alpha  -> spectral idx [0,1,2,3,4]
# Sequoia (4ch): green,red,rededge,nir
# RedEdge (5ch): blue,green,red,rededge,nir
# Altum (5ch here): blue,green,red,rededge,nir  (thermal excluded in MS-only subset)
SENSOR_BANDS = {
    "SEQUOIA": [1, 2, 3, 4],   # placeholder indices into a 5-band array [B,G,R,RE,NIR] -> but sequoia has no blue
    "REDEDGE": [0, 1, 2, 3, 4],
    "ALTUM":   [0, 1, 2, 3, 4],
}


def sensor_of(fname):
    b = os.path.basename(fname)
    for s in ["SEQUOIA", "REDEDGE", "ALTUM"]:
        if b.startswith(s):
            return s
    return "OTHER"


def load_primary():
    """Load the 870 unique primary patches -> per-tile matched-band mean vectors."""
    import csv
    rows = list(csv.DictReader(open(os.path.join(OUT, "manifest.csv"))))
    feats = []
    for r in rows:
        try:
            a = np.load(r["npy_path"]).astype(np.float32)
        except Exception:
            continue
        # a is (224,224,C). spectral channels: assume order B,G,R,RE,NIR (,alpha)
        C = a.shape[-1]
        if C >= 5:
            B, G, R, RE, NIR = a[..., 0], a[..., 1], a[..., 2], a[..., 3], a[..., 4]
        elif C == 4:
            # sequoia-like: G,R,RE,NIR
            G, R, RE, NIR = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
            B = None
        else:
            continue
        feats.append(tile_vector(B, G, R, RE, NIR))
    return np.array(feats)


def tile_vector(B, G, R, RE, NIR):
    """Per-tile spectral signature on matched bands + NDVI."""
    def m(x):
        return float(np.mean(x)) if x is not None else np.nan
    g, r, re_, nir = m(G), m(R), m(RE), m(NIR)
    b = m(B)
    ndvi = (nir - r) / (nir + r + 1e-8)
    return [b, g, r, re_, nir, ndvi]


def load_ms(max_per_sensor=4000):
    """Load MS-UAV500K chips grouped by sensor -> matched-band vectors."""
    files = sorted(glob.glob(os.path.join(CHIPS, "*.npy")))
    by_sensor = collections.defaultdict(list)
    for f in files:
        by_sensor[sensor_of(f)].append(f)
    out = {}
    rng = np.random.RandomState(0)
    for s, fl in by_sensor.items():
        if s == "OTHER" or len(fl) == 0:
            continue
        rng.shuffle(fl)
        fl = fl[:max_per_sensor]
        vecs = []
        for f in fl:
            try:
                a = np.load(f).astype(np.float32)
            except Exception:
                continue
            C = a.shape[-1]
            if C == 5:
                B, G, R, RE, NIR = a[..., 0], a[..., 1], a[..., 2], a[..., 3], a[..., 4]
            elif C == 4:
                G, R, RE, NIR = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
                B = None
            else:
                continue
            vecs.append(tile_vector(B, G, R, RE, NIR))
        out[s] = np.array(vecs)
    return out


def mmd_rbf(X, Y, gamma=None):
    from scipy.spatial.distance import cdist
    Z = np.concatenate([X, Y], axis=0)
    D = cdist(Z, Z, "sqeuclidean")
    med = np.median(D[D > 0]) if np.any(D > 0) else 1.0
    g = 1.0 / (2 * med) if gamma is None else gamma
    K = np.exp(-g * D)
    n = len(X)
    m = len(Y)
    return float(K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, m:].mean())


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    print("[1/4] loading primary patches...")
    P = load_primary()
    P = P[~np.isnan(P).any(axis=1)]
    print("   primary:", P.shape)

    print("[2/4] loading MS-UAV500K chips...")
    MS = load_ms()
    for s, V in MS.items():
        print(f"   {s}: {V.shape}")

    # matched-band matrix: use columns [G,R,RE,NIR,NDVI] = indices [1,2,3,4,5]; drop blue (col 0) for cross-sensor
    cols = [1, 2, 3, 4, 5]
    Ps = P[:, cols]
    scaler = StandardScaler().fit(np.vstack([Ps] + [V[:, cols] for V in MS.values()]))
    Ps_s = scaler.transform(Ps)

    print("[3/4] MMD (RBF, median heuristic) primary vs each MS sensor...")
    summary = {"n_primary": int(len(Ps))}
    mmds = {}
    for s, V in MS.items():
        Vs = scaler.transform(V[:, cols])
        # subsample for MMD if huge
        rng = np.random.RandomState(0)
        if len(Vs) > 3000:
            Vs = Vs[rng.choice(len(Vs), 3000, replace=False)]
        val = mmd_rbf(Ps_s, Vs)
        mmds[s] = val
        summary[f"mmd_primary_vs_{s}"] = val
        summary[f"n_{s}"] = int(len(V))
    print(json.dumps(summary, indent=2))

    # t-SNE on pooled [primary + one MS sensor at a time] -> use the largest MS set for a clean 2-panel
    print("[4/4] t-SNE...")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    # panel A: primary vs all MS pooled (colored by source)
    parts, labels, colors = [Ps_s], [], []
    palette = {"PRIMARY(P4M maize)": "#1f77b4"}
    for s, V in MS.items():
        Vs = scaler.transform(V[:, cols])
        rng = np.random.RandomState(0)
        if len(Vs) > 2500:
            Vs = Vs[rng.choice(len(Vs), 2500, replace=False)]
        parts.append(Vs)
        labels += [s] * len(Vs)
        colors.append({"SEQUOIA": "#2ca02c", "REDEDGE": "#d62728", "ALTUM": "#9467bd"}.get(s, "#7f7f7f"))
    X = np.vstack(parts)
    # color array
    cols_arr = []
    cols_arr += ["#1f77b4"] * len(Ps_s)
    for s, V in MS.items():
        Vs = scaler.transform(V[:, cols])
        rng = np.random.RandomState(0)
        n = min(len(Vs), 2500)
        cols_arr += [{"SEQUOIA": "#2ca02c", "REDEDGE": "#d62728", "ALTUM": "#9467bd"}.get(s, "#7f7f7f")] * n
    emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=0, learning_rate="auto").fit_transform(X)
    axes[0].scatter(emb[:, 0], emb[:, 1], c=cols_arr, s=4, alpha=0.5, linewidths=0)
    axes[0].set_title("t-SNE of band-matched spectral signatures\n(G, R, RE, NIR, NDVI)", fontsize=9)
    axes[0].set_xticks([]); axes[0].set_yticks([])
    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=6, label=l)
               for l, c in [("PRIMARY (P4M maize)", "#1f77b4"), ("Sequoia", "#2ca02c"),
                            ("RedEdge", "#d62728"), ("Altum", "#9467bd")]]
    axes[0].legend(handles=handles, fontsize=7, loc="best", frameon=False)

    # panel B: MMD bars
    names = list(mmds.keys())
    vals = [mmds[k] for k in names]
    axes[1].barh(names, vals, color=["#2ca02c", "#d62728", "#9467bd"][:len(names)])
    axes[1].set_xlabel("MMD² (RBF, median heuristic)")
    axes[1].set_title("Cross-sensor domain gap\n(primary vs MS-UAV500K sensors)", fontsize=9)
    for i, v in enumerate(vals):
        axes[1].text(v, i, f" {v:.4f}", va="center", fontsize=8)
    fig.tight_layout()
    out = os.path.join(FIG, "fig2_crosssensor.pdf")
    fig.savefig(out)
    print("[OK]", out)
    with open(os.path.join(OUT, "crosssensor_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()