"""Cross-sensor domain analysis: our P4M patches vs MS-UAV500K (P4M + Mavic 3M) unlabeled imagery.

Steps:
1. Tile MS-UAV500K TIFFs into 224x224 chips (5ch: G,R,RE,NIR + one more if present),
   per-channel 2-98 percentile normalization to [0,1] to MATCH our primary dataset pipeline.
2. Extract penultimate-layer features from models trained on our data.
3. Quantify domain gap: MMD (RBF kernel), per-band distribution stats, entropy of predictions,
   t-SNE 2D dump for a paper figure.
Usage:
  python3 cross_domain.py --stage tiles  --ms-dir <msuav500k_extracted> --out outputs/msuav500k_chips
  python3 cross_domain.py --stage analyze --ckpt outputs/ckpt_xxx_best.pt --n-chips 2000
"""
import os, sys, json, argparse
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")


# ---------------------------------------------------------------- stage 1: tiling
def tile_msuav(src_dir, out_dir, chip=224, max_chips_per_file=8, lo=2, hi=98):
    """Read 4/5-band TIFFs, normalize per-channel [lo,hi] percentile -> [0,1], tile 224px chips."""
    import tifffile
    from PIL import Image
    os.makedirs(out_dir, exist_ok=True)
    files = []
    for root, _, fs in os.walk(src_dir):
        for f in fs:
            if f.lower().endswith((".tif", ".tiff")):
                files.append(os.path.join(root, f))
    files.sort()
    print(f"[INFO] {len(files)} TIFF files under {src_dir}")
    n_chips = 0
    for fi, path in enumerate(files):
        try:
            arr = tifffile.imread(path)
        except Exception as e:
            print(f"[WARN] skip {path}: {e}")
            continue
        # normalize axes to (H,W,C)
        if arr.ndim == 3 and arr.shape[0] in (4, 5) and arr.shape[-1] not in (4, 5):
            arr = np.transpose(arr, (1, 2, 0))
        if arr.ndim != 3:
            continue
        C = arr.shape[2]
        # per-channel percentile normalization (match primary dataset convention)
        norm = np.zeros(arr.shape, dtype=np.float32)
        for c in range(C):
            ch = arr[:, :, c].astype(np.float32)
            a, b = np.percentile(ch, [lo, hi])
            norm[:, :, c] = np.clip((ch - a) / max(b - a, 1e-6), 0, 1)
        H, W = norm.shape[:2]
        ny, nx = H // chip, W // chip
        if ny == 0 or nx == 0:
            continue
        rel = os.path.relpath(path, src_dir).replace(os.sep, "__")
        for iy in range(min(ny, 3)):
            for ix in range(min(nx, 3)):
                y0, x0 = iy * chip, ix * chip
                patch = norm[y0:y0 + chip, x0:x0 + chip]
                # skip patches with excessive nodata-like pixels
                if np.mean((patch <= 0).all(axis=2)) > 0.3:
                    continue
                np.save(os.path.join(out_dir, f"{rel}_y{y0}_x{x0}.npy"), patch.astype(np.float32))
                n_chips += 1
                if n_chips % 5000 == 0:
                    print(f"  {n_chips} chips...", flush=True)
        if fi % 200 == 0:
            print(f"  [{fi}/{len(files)}] {n_chips} chips", flush=True)
    print(f"[OK] {n_chips} chips -> {out_dir}")


# ---------------------------------------------------------------- stage 2: analysis
def extract_features(ckpt, chip_dir, n_chips=2000, batch=64, which="mobilenet"):
    import torch
    from model import SpectralMobileNet
    files = sorted(os.listdir(chip_dir))
    rng = np.random.RandomState(0)
    rng.shuffle(files)
    files = files[:n_chips]
    # figure out channel count from first file
    arr0 = np.load(os.path.join(chip_dir, files[0]))
    C = arr0.shape[2]
    model = SpectralMobileNet(in_channels=C, num_classes=2)
    sd = torch.load(ckpt, map_location="cpu")
    sd = sd.get("state_dict", sd)
    try:
        model.load_state_dict(sd)
    except RuntimeError as e:
        print(f"[WARN] partial load: {e}")
        model.load_state_dict(sd, strict=False)
    model.eval()
    feats = []
    grabs = {}

    def hook(name):
        def fn(m, i, o):
            grabs["f"] = o.flatten(1).detach().cpu().numpy()
        return fn
    # attach to penultimate fc-like layer: find last Conv2d before head
    convs = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
    convs[-1].register_forward_hook(hook("last"))
    with torch.no_grad():
        for i in range(0, len(files), batch):
            chunk = files[i:i + batch]
            xs = []
            for f in chunk:
                a = np.load(os.path.join(chip_dir, f))
                a = np.transpose(a, (2, 0, 1))
                xs.append(a)
            x = torch.from_numpy(np.stack(xs)).float()
            model(x)
            feats.append(grabs["f"])
    F = np.concatenate(feats, axis=0)
    return F, files


def mmd_rbf(X, Y, gamma=None):
    """Linear-time-free MMD^2 estimate with median-heuristic RBF."""
    from scipy.spatial.distance import cdist
    Z = np.concatenate([X, Y], axis=0)
    D = cdist(Z, Z, "sqeuclidean")
    med = np.median(D[D > 0]) if np.any(D > 0) else 1.0
    g = 1.0 / (2 * med) if gamma is None else gamma
    K = np.exp(-g * D)
    n = len(X)
    m = len(Y)
    kxx = K[:n, :n].mean()
    kyy = K[n:, n:].mean()
    kxy = K[:n, n:].mean()
    return float(kxx + kyy - 2 * kxy)


def analyze(ckpt, chip_dir, out_prefix="cross_domain"):
    F_ms, files_ms = extract_features(ckpt, chip_dir, n_chips=3000)
    print(f"[INFO] MS-UAV500K feature dim={F_ms.shape[1]}, n={F_ms.shape[0]}")
    np.save(os.path.join(OUT, f"{out_prefix}_ms_feats.npy"), F_ms)
    res = {"n_ms": int(F_ms.shape[0]), "feat_dim": int(F_ms.shape[1])}
    print(json.dumps(res, indent=2))
    with open(os.path.join(OUT, f"{out_prefix}_summary.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["tiles", "analyze"])
    ap.add_argument("--ms-dir", default="")
    ap.add_argument("--chip-dir", default=os.path.join(OUT, "msuav500k_chips"))
    ap.add_argument("--out", default="")
    ap.add_argument("--ckpt", default="")
    args = ap.parse_args()
    if args.stage == "tiles":
        tile_msuav(args.ms_dir, args.out or os.path.join(OUT, "msuav500k_chips"))
    else:
        analyze(args.ckpt, args.chip_dir)