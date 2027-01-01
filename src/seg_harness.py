"""Pixel-level segmentation CV harness (Q1 paper main task).

Task: 5-class semantic segmentation of 224x224x6 MS patches (+3 VI channels = 9ch input).
Classes: 0=soil, 1=low_stress, 2=high_stress, 3=healthy, 4=rust.

Protocols mirror cv_harness: random (KFold), spatial (block CV), fieldout (leave-one-field-out).
NOTE: masks are unified 5-class; per-field effective label spaces differ (rust field has no
stress classes, water field has no rust) — fieldout therefore doubles as an open-set test.
"""
import os, sys, json, time, argparse
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import unified_dataset as ud
from seg_models import SpectralUNetLite, SegLoss, seg_metrics, count_parameters
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
N_CLASSES = 5
CLASS_NAMES = ud.UNIFIED_5


class SegDataset(Dataset):
    def __init__(self, rows, augment=False, use_vi=True, spectral_jitter=0.0):
        self.rows = rows
        self.augment = augment
        self.use_vi = use_vi
        self.spectral_jitter = spectral_jitter

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        arr = np.load(r["npy_path"]).astype(np.float32)      # (H,W,6)
        arr = np.transpose(arr, (2, 0, 1))                   # (6,H,W)
        if float(arr.max()) > 1.0:
            arr = arr / 255.0
        arr = np.clip(arr, 0, 1)
        if self.use_vi:
            arr = np.concatenate([arr, ud.compute_vegetation_indices(arr)], axis=0)
        mask = np.array(Image.open(r["mask_path"]).convert("L")).astype(np.int64)

        if self.augment:
            hflip = np.random.rand() > 0.5
            vflip = np.random.rand() > 0.5
            k = np.random.randint(0, 4)
            if hflip:
                arr = np.flip(arr, axis=2).copy(); mask = np.flip(mask, axis=1).copy()
            if vflip:
                arr = np.flip(arr, axis=1).copy(); mask = np.flip(mask, axis=0).copy()
            if k > 0:
                arr = np.rot90(arr, k=k, axes=(1, 2)).copy()
                mask = np.rot90(mask, k=k, axes=(0, 1)).copy()
            if self.spectral_jitter > 0:
                gain = 1.0 + np.random.uniform(-self.spectral_jitter, self.spectral_jitter,
                                              size=(arr.shape[0], 1, 1)).astype(np.float32)
                arr = np.clip(arr * gain + np.random.normal(0, 0.01, arr.shape).astype(np.float32), 0, 1)

        return torch.from_numpy(arr.copy()), torch.from_numpy(mask)


def get_seg_folds(rows, protocol, k, seed):
    idx = np.arange(len(rows))
    if protocol == "random":
        kf = KFold(n_splits=k, shuffle=True, random_state=seed)
        return [(tr, te) for tr, te in kf.split(idx)]
    if protocol == "spatial":
        return ud.spatial_block_folds(rows, k=k, seed=seed)
    if protocol == "fieldout":
        return ud.field_out_folds(rows)
    raise ValueError(protocol)


def compute_seg_weights(rows, device, cap=10.0):
    """Inverse-frequency class weights from pixel counts across the training rows."""
    counts = np.zeros(N_CLASSES, dtype=np.float64)
    for r in rows:
        m = np.array(Image.open(r["mask_path"]).convert("L"))
        vals, cts = np.unique(m, return_counts=True)
        for v, c in zip(vals, cts):
            counts[int(v)] += int(c)
    w = counts.sum() / (N_CLASSES * np.maximum(counts, 1.0))
    w = np.clip(w, 1.0 / cap, cap)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32, device=device), counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="random", choices=["random", "spatial", "fieldout"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--dice-weight", type=float, default=1.0)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--vi", type=int, default=1)
    ap.add_argument("--spec-jitter", type=float, default=0.0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1234)

    rows = ud.load_manifest()
    print(f"[INFO] segmentation: {len(rows)} patches | protocol={args.protocol} | "
          f"folds={args.folds} seeds={args.seeds} epochs={args.epochs}")

    all_results = []
    for s in range(args.seeds):
        seed = 42 + s
        folds = get_seg_folds(rows, args.protocol, args.folds, seed)
        fold_metrics = []
        for fi, (tr, te) in enumerate(folds):
            train_rows = [rows[i] for i in tr]
            test_rows = [rows[i] for i in te]
            weights, pix_counts = compute_seg_weights(train_rows, device)
            ds_tr = SegDataset(train_rows, augment=True, use_vi=bool(args.vi), spectral_jitter=args.spec_jitter)
            ds_te = SegDataset(test_rows, augment=False, use_vi=bool(args.vi))
            tr_loader = DataLoader(ds_tr, batch_size=args.bs, shuffle=True, num_workers=args.workers,
                                   pin_memory=True, drop_last=False)
            te_loader = DataLoader(ds_te, batch_size=args.bs, shuffle=False, num_workers=args.workers,
                                   pin_memory=True)
            in_ch = 9 if args.vi else 6
            model = SpectralUNetLite(in_ch=in_ch, n_classes=N_CLASSES, base=args.base).to(device)
            nparams = count_parameters(model)
            criterion = SegLoss(class_weights=weights, dice_weight=args.dice_weight)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
            t0 = time.time()
            for ep in range(args.epochs):
                model.train()
                for x, y in tr_loader:
                    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    loss = criterion(model(x), y)
                    loss.backward()
                    opt.step()
                sched.step()
            # evaluate
            model.eval()
            ckpt_dir = os.path.join(OUT, "ckpts")
            os.makedirs(ckpt_dir, exist_ok=True)
            torch.save(model.state_dict(),
                       os.path.join(ckpt_dir, f"seg_{args.tag or 'seg'}_seed{seed}_fold{fi}.pt"))
            ious, oas, mious = [], [], []
            cm_sum = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
            with torch.no_grad():
                for x, y in te_loader:
                    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                    m = seg_metrics(model(x), y, N_CLASSES)
                    ious.append(m["ious"]); oas.append(m["OA"]); mious.append(m["mIoU"])
                    cm_sum += np.array(m["cm"])
            sec = time.time() - t0
            mean_iou = {c: float(np.nanmean([i[c] for i in ious])) for c in range(N_CLASSES)}
            fm = dict(fold=fi, train_sec=round(sec, 1), n_params=nparams,
                      n_train=len(tr), n_test=len(te),
                      mIoU=float(np.nanmean(mious)), OA=float(np.nanmean(oas)),
                      per_class_iou=mean_iou, cm=cm_sum.tolist(),
                      pix_counts=pix_counts.tolist())
            fold_metrics.append(fm)
            print(f"  [fold {fi}] mIoU={fm['mIoU']:.4f} OA={fm['OA']:.4f} "
                  f"ious=" + ", ".join(f"{CLASS_NAMES[c]}={mean_iou[c]:.3f}" for c in range(N_CLASSES))
                  + f" ({sec:.0f}s)", flush=True)
            del model
            torch.cuda.empty_cache()
        agg = {
            "mIoU_mean": float(np.nanmean([m["mIoU"] for m in fold_metrics])),
            "mIoU_std": float(np.nanstd([m["mIoU"] for m in fold_metrics])),
            "OA_mean": float(np.nanmean([m["OA"] for m in fold_metrics])),
            "per_class_iou_mean": {CLASS_NAMES[c]: float(np.nanmean([m["per_class_iou"][c] for m in fold_metrics]))
                                   for c in range(N_CLASSES)},
        }
        all_results.append({"seed": seed, "folds": fold_metrics, **agg})
        print(f"[seed {seed}] mIoU={agg['mIoU_mean']:.4f}±{agg['mIoU_std']:.4f} OA={agg['OA_mean']:.4f}", flush=True)

    tag = args.tag or f"seg_{args.protocol}"
    with open(os.path.join(OUT, f"results_seg_{tag}.json"), "w") as f:
        json.dump({"config": vars(args), "per_seed": [{k: v for k, v in r.items() if k != "folds"} for r in all_results]},
                  f, indent=2, default=str)
    with open(os.path.join(OUT, f"results_seg_{tag}_folds.json"), "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"[OK] saved outputs/results_seg_{tag}.json")


if __name__ == "__main__":
    main()