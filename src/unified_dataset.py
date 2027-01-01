"""Label-corrected multispectral dataset loader for the Q1 paper.

Fixes over the legacy dataset.py:
  * Uses outputs/manifest.csv (deduplicated, unified 5-class labels, geo/block metadata)
  * Correct per-folder class maps applied at preparation time (see prepare_dataset.py)
  * No train/test leakage: splits are generated from the manifest, not by globbing folders

Label modes:
  * "5class": soil, low_stress, high_stress, healthy, rust  (official harmonized space)
  * "4class": soil, water_stress (low+high merged), healthy, rust  (comparable to legacy work)
  * "binary": non-rust vs rust

Spectral channels (verified v2.1 band order, python indices):
  0=blue, 1=green, 2=red, 3=red_edge, 4=nir, 5=alpha
Derived VI channels appended: NDVI, GNDVI, NDRE  -> 9-channel input
"""
import os
import csv
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

MANIFEST = "/home/admin/drone_disease_mapping/outputs/manifest.csv"

UNIFIED_5 = ["soil", "low_stress", "high_stress", "healthy", "rust"]
UNIFIED_4 = ["soil", "water_stress", "healthy", "rust"]
UNIFIED_2 = ["non_rust", "rust"]

# ratio-column order in manifest.csv
RATIO_KEYS = ["ratio_soil", "ratio_low_stress", "ratio_high_stress", "ratio_healthy", "ratio_rust"]

# label modes:
#  majority5      - creators' majority rule w/ 5% fg gate (official harmonized space; degenerate for stress classes)
#  majority4      - low+high stress merged (legacy-comparable)
#  binary         - majority-rule rust vs non-rust
#  rust_present   - patch contains >=1% rust pixels  (operational detection task)
#  stress_present - patch contains >=1% water-stress pixels (operational detection task)
MODE_CLASSES = {
    "majority5": UNIFIED_5,
    "majority4": UNIFIED_4,
    "binary": UNIFIED_2,
    "rust_present": UNIFIED_2,
    "stress_present": ["non_stress", "stress"],
}


def row_ratios(r):
    return np.array([float(r[k]) for k in RATIO_KEYS], dtype=np.float64)


def row_label(r, mode):
    ratios = row_ratios(r)
    total = ratios.sum()
    if mode in ("majority5", "majority4", "binary"):
        non_soil = total - ratios[0] * total if total > 0 else 0.0
        if total <= 0 or non_soil < 0.05 * total:
            maj = 0
        else:
            maj = int(np.argmax(ratios))
        if mode == "majority5":
            return maj
        if mode == "majority4":
            return {0: 0, 1: 1, 2: 1, 3: 2, 4: 3}[maj]
        return 1 if maj == 4 else 0
    if mode == "rust_present":
        return 1 if ratios[4] >= 0.01 else 0
    if mode == "stress_present":
        return 1 if (ratios[1] + ratios[2]) >= 0.01 else 0
    raise ValueError(mode)


def apply_mode(rows, mode):
    return np.array([row_label(r, mode) for r in rows], dtype=np.int64)


def load_manifest(path=MANIFEST):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            r["patch_label_5class"] = int(r["patch_label_5class"])
            rows.append(r)
    return rows


def compute_vegetation_indices(arr9ch_base):
    """arr: (6, H, W) normalized [0,1]. Returns (3, H, W) NDVI/GNDVI/NDRE in [0,1]."""
    eps = 1e-6
    green, red, red_edge, nir = arr9ch_base[1], arr9ch_base[2], arr9ch_base[3], arr9ch_base[4]
    ndvi = np.clip((nir - red) / (nir + red + eps), -1, 1)
    gndvi = np.clip((nir - green) / (nir + green + eps), -1, 1)
    ndre = np.clip((nir - red_edge) / (nir + red_edge + eps), -1, 1)
    vi = np.stack([(ndvi + 1) * 0.5, (gndvi + 1) * 0.5, (ndre + 1) * 0.5], axis=0)
    return vi.astype(np.float32)


class MultispectralUnified(Dataset):
    def __init__(self, rows, mode="majority5", augment=False, use_vi=True, spectral_jitter=0.0):
        self.rows = rows
        self.mode = mode
        self.augment = augment
        self.use_vi = use_vi
        self.spectral_jitter = spectral_jitter  # per-band multiplicative gain std

    def __len__(self):
        return len(self.rows)

    def _labels(self):
        return apply_mode(self.rows, self.mode)

    def __getitem__(self, idx):
        r = self.rows[idx]
        arr = np.load(r["npy_path"]).astype(np.float32)  # (H, W, 6)
        arr = np.transpose(arr, (2, 0, 1))               # (6, H, W)
        mx = float(arr.max())
        if mx > 1.0:
            arr = arr / 255.0
        arr = np.clip(arr, 0.0, 1.0)

        if self.use_vi:
            arr = np.concatenate([arr, compute_vegetation_indices(arr)], axis=0)  # (9, H, W)

        if self.augment:
            # spatial: flips + rot90 (consistent across channels)
            if np.random.rand() > 0.5:
                arr = np.flip(arr, axis=2).copy()
            if np.random.rand() > 0.5:
                arr = np.flip(arr, axis=1).copy()
            k = np.random.randint(0, 4)
            if k > 0:
                arr = np.rot90(arr, k=k, axes=(1, 2)).copy()
            # spectral augmentation: per-band gain + small noise (ablatable)
            if self.spectral_jitter > 0:
                n_bands = arr.shape[0]
                gain = 1.0 + np.random.uniform(-self.spectral_jitter, self.spectral_jitter,
                                              size=(n_bands, 1, 1)).astype(np.float32)
                arr = np.clip(arr * gain + np.random.normal(0, 0.01, arr.shape).astype(np.float32), 0, 1)

        return torch.from_numpy(arr.copy()), self._labels()[idx]


def class_weights(rows, mode, device, cap=5.0):
    labels = apply_mode(rows, mode)
    n_classes = len(MODE_CLASSES[mode])
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    w = counts.sum() / (n_classes * np.maximum(counts, 1.0))
    w = np.clip(w, 1.0 / cap, cap)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32, device=device)


# ---------------- split generators ----------------

def stratified_folds(rows, mode, k=5, seed=42):
    from sklearn.model_selection import StratifiedKFold
    labels = apply_mode(rows, mode)
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    idx = np.arange(len(rows))
    return [(tr, te) for tr, te in skf.split(idx, labels)]


def spatial_block_folds(rows, k=5, seed=42):
    """Group-aware folds: assign whole spatial blocks to folds, balanced by size."""
    rng = np.random.RandomState(seed)
    blocks = {}
    for i, r in enumerate(rows):
        blocks.setdefault(r["block_id"], []).append(i)
    block_ids = sorted(blocks.keys(), key=lambda b: (rng.rand(), b))
    rng.shuffle(block_ids)
    folds = [[] for _ in range(k)]
    sizes = [0] * k
    # greedy balanced assignment of blocks to folds
    order = sorted(blocks.keys(), key=lambda b: -len(blocks[b]))
    for b in order:
        f = int(np.argmin(sizes))
        folds[f].extend(blocks[b])
        sizes[f] += len(blocks[b])
    out = []
    for f in range(k):
        te = np.array(sorted(folds[f]))
        tr = np.array(sorted(set(range(len(rows))) - set(folds[f])))
        out.append((tr, te))
    return out


def field_out_folds(rows):
    """Leave-one-field-out: 2 folds (train rust_field -> test water_field and vice versa)."""
    fields = sorted({r["field"] for r in rows})
    out = []
    for f in fields:
        te = np.array([i for i, r in enumerate(rows) if r["field"] == f])
        tr = np.array([i for i, r in enumerate(rows) if r["field"] != f])
        out.append((tr, te))
    return out


def make_loaders(rows, mode, train_idx, test_idx, batch_size=32, num_workers=2,
                 augment=True, use_vi=True, spectral_jitter=0.0):
    train_ds = MultispectralUnified([rows[i] for i in train_idx], mode, augment=augment,
                                    use_vi=use_vi, spectral_jitter=spectral_jitter)
    test_ds = MultispectralUnified([rows[i] for i in test_idx], mode, augment=False, use_vi=use_vi)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader