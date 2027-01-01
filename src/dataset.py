"""Dataset loader and vegetation index feature engineering for the full 6-channel UAV multispectral dataset."""
import os
import glob
from typing import Tuple, List
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

CLASSES = ["background", "healthy", "water_stress", "rust"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def compute_vegetation_indices(bands: np.ndarray) -> np.ndarray:
    """Compute NDVI, GNDVI, and NDRE from 6-channel normalized multispectral array (6, H, W)."""
    eps = 1e-6
    green = bands[1]
    red = bands[2]
    red_edge = bands[3]
    nir = bands[4]

    ndvi = np.clip((nir - red) / (nir + red + eps), -1.0, 1.0)
    gndvi = np.clip((nir - green) / (nir + green + eps), -1.0, 1.0)
    ndre = np.clip((nir - red_edge) / (nir + red_edge + eps), -1.0, 1.0)

    indices = np.stack([(ndvi + 1.0) * 0.5, (gndvi + 1.0) * 0.5, (ndre + 1.0) * 0.5], axis=0)
    return indices.astype(np.float32)


def infer_patch_label(mask: np.ndarray) -> int:
    """Derive patch-level class label from pixel-wise semantic mask (0=bg, 1=healthy, 2=water_stress, 3=rust)."""
    total_px = mask.size
    valid_mask = np.where(mask <= 3, mask, 0)
    counts = np.bincount(valid_mask.ravel(), minlength=4)
    non_bg = total_px - counts[0]
    if non_bg < 0.05 * total_px:
        return 0  # background
    if counts[3] >= 0.05 * non_bg:
        return 3  # rust (diseased)
    return int(np.argmax(counts[1:4]) + 1)


class MultispectralPlantDataset(Dataset):
    def __init__(self, file_paths: List[str], labels: List[int], augment: bool = False, use_indices: bool = True):
        self.file_paths = file_paths
        self.labels = labels
        self.augment = augment
        self.use_indices = use_indices

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        arr = np.load(self.file_paths[idx]).astype(np.float32)  # (H, W, 6)
        arr = np.transpose(arr, (2, 0, 1))  # (6, H, W)
        max_val = float(np.max(arr))
        if max_val > 1.0:
            arr = arr / 255.0
        arr = np.clip(arr, 0.0, 1.0)

        if self.use_indices:
            vi = compute_vegetation_indices(arr)
            arr = np.concatenate([arr, vi], axis=0)

        if self.augment:
            if np.random.rand() > 0.5:
                arr = np.flip(arr, axis=2).copy()
            if np.random.rand() > 0.5:
                arr = np.flip(arr, axis=1).copy()
            k = np.random.randint(0, 4)
            if k > 0:
                arr = np.rot90(arr, k=k, axes=(1, 2)).copy()

        return torch.from_numpy(arr), self.labels[idx]


def get_dataloaders(
    data_root: str,
    batch_size: int = 32,
    use_indices: bool = True,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    img_files = []
    for sub in ["mixed_water_rust_2025", "rust_2025", "water_2025"]:
        img_files.extend(sorted(glob.glob(os.path.join(data_root, sub, "images", "*.npy"))))
    files, labels = [], []
    for img_f in img_files:
        stem = os.path.splitext(os.path.basename(img_f))[0]
        msk_f = os.path.join(os.path.dirname(os.path.dirname(img_f)), "masks", f"{stem}.png")
        if not os.path.exists(msk_f):
            continue
        arr = np.load(img_f)
        if np.max(arr) == 0:
            continue  # skip empty border tiles
        msk = np.array(Image.open(msk_f))
        lbl = infer_patch_label(msk)
        files.append(img_f)
        labels.append(lbl)

    print(f"[INFO] Loaded {len(files)} valid 224x224 6-ch patches. Class counts: { {CLASSES[i]: labels.count(i) for i in range(len(CLASSES))} }")

    X_train, X_temp, y_train, y_temp = train_test_split(
        files, labels, test_size=0.30, stratify=labels, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )

    train_ds = MultispectralPlantDataset(X_train, y_train, augment=True, use_indices=use_indices)
    val_ds = MultispectralPlantDataset(X_val, y_val, augment=False, use_indices=use_indices)
    test_ds = MultispectralPlantDataset(X_test, y_test, augment=False, use_indices=use_indices)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader
