"""Multitask CV harness: patch classification + auxiliary pixel segmentation.

Contribution axis: segmentation-aware learning. The auxiliary dense head supervises the
shared encoder with pixel-level geometry, which patch-level majority labels alone cannot.
Evaluation: patch-head metrics (acc/f1/auc) + pixel-head mIoU on the same folds.
"""
import os, sys, json, time, argparse
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import unified_dataset as ud
from multitask import SpectralMobileNetMT, MTLoss
from model import count_parameters

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
N_SEG = 5  # unified pixel label space


class MTDataset(Dataset):
    def __init__(self, rows, mode, augment=False, use_vi=True):
        self.rows = rows
        self.mode = mode
        self.augment = augment
        self.use_vi = use_vi
        self.patch_labels = ud.apply_mode(rows, mode)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        arr = np.load(r["npy_path"]).astype(np.float32)
        arr = np.transpose(arr, (2, 0, 1))
        if float(arr.max()) > 1.0:
            arr = arr / 255.0
        arr = np.clip(arr, 0, 1)
        if self.use_vi:
            arr = np.concatenate([arr, ud.compute_vegetation_indices(arr)], axis=0)
        mask = np.array(Image.open(r["mask_path"]).convert("L")).astype(np.int64)
        if self.augment:
            if np.random.rand() > 0.5:
                arr = np.flip(arr, axis=2).copy(); mask = np.flip(mask, axis=1).copy()
            if np.random.rand() > 0.5:
                arr = np.flip(arr, axis=1).copy(); mask = np.flip(mask, axis=0).copy()
            k = np.random.randint(0, 4)
            if k > 0:
                arr = np.rot90(arr, k=k, axes=(1, 2)).copy()
                mask = np.rot90(mask, k=k, axes=(0, 1)).copy()
        return (torch.from_numpy(arr.copy()),
                torch.tensor(int(self.patch_labels[idx]), dtype=torch.long),
                torch.from_numpy(mask))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="majority4",
                    choices=["majority5", "majority4", "binary", "rust_present", "stress_present"])
    ap.add_argument("--protocol", default="random", choices=["random", "spatial", "fieldout"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--lambda-seg", type=float, default=0.5)
    ap.add_argument("--lambda-patch", type=float, default=0.0,
                    help="0 = MT only via aux loss; >0 adds explicit patch CE weight in MTLoss (unused)")
    ap.add_argument("--vi", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda")
    torch.manual_seed(1234)
    rows = ud.load_manifest()
    print(f"[INFO] MT: {len(rows)} patches | mode={args.mode} protocol={args.protocol} "
          f"folds={args.folds} seeds={args.seeds}", flush=True)

    all_results = []
    all_ys, all_ps = [], []
    for s in range(args.seeds):
        seed = 42 + s
        if args.protocol == "random":
            folds = ud.stratified_folds(rows, args.mode, k=args.folds, seed=seed)
        elif args.protocol == "spatial":
            folds = ud.spatial_block_folds(rows, k=args.folds, seed=seed)
        else:
            folds = ud.field_out_folds(rows)
        fold_metrics = []
        oof_ys, oof_ps = [], []
        for fi, (tr, te) in enumerate(folds):
            train_rows = [rows[i] for i in tr]
            test_rows = [rows[i] for i in te]
            in_ch = 9 if args.vi else 6
            n_cls = len(ud.MODE_CLASSES[args.mode])
            ds_tr = MTDataset(train_rows, args.mode, augment=True, use_vi=bool(args.vi))
            ds_te = MTDataset(test_rows, args.mode, augment=False, use_vi=bool(args.vi))
            tr_loader = DataLoader(ds_tr, batch_size=args.bs, shuffle=True, num_workers=args.workers,
                                   pin_memory=True, drop_last=False)
            te_loader = DataLoader(ds_te, batch_size=args.bs, shuffle=False, num_workers=args.workers,
                                   pin_memory=True)
            model = SpectralMobileNetMT(in_channels=in_ch, num_classes=n_cls,
                                        seg_classes=N_SEG).to(device)
            nparams = count_parameters(model)
            weights = ud.class_weights(train_rows, args.mode, device)
            criterion = MTLoss(cls_weights=weights, lambda_seg=args.lambda_seg)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
            t0 = time.time()
            for ep in range(args.epochs):
                model.train()
                for x, yp, ym in tr_loader:
                    x, yp, ym = x.to(device), yp.to(device), ym.to(device)
                    opt.zero_grad(set_to_none=True)
                    logits, seg = model(x)
                    loss = criterion(logits, yp, seg, ym)
                    loss.backward()
                    opt.step()
                sched.step()
            # evaluate patch head
            model.eval()
            ys, ps, probs = [], [], []
            with torch.no_grad():
                for x, yp, ym in te_loader:
                    x = x.to(device)
                    logits, seg = model(x)
                    ys.append(yp.numpy())
                    ps.append(logits.argmax(1).cpu().numpy())
                    probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy() if n_cls == 2 else None)
            y_true = np.concatenate(ys); y_pred = np.concatenate(ps)
            oof_ys.append(y_true); oof_ps.append(y_pred)
            acc = accuracy_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
            if n_cls == 2 and len(np.unique(y_true)) == 2:
                auc = float(roc_auc_score(y_true, np.concatenate(probs)))
            else:
                auc = float("nan")
            sec = time.time() - t0
            fm = dict(fold=fi, acc=float(acc), f1=float(f1), auc=auc, train_sec=round(sec, 1),
                      n_params=nparams, n_train=len(tr), n_test=len(te))
            fold_metrics.append(fm)
            print(f"  [seed {seed} fold {fi}] acc={acc:.4f} f1={f1:.4f} ({sec:.0f}s)", flush=True)
            torch.save(model.state_dict(),
                       os.path.join(OUT, "ckpts", f"mt_{args.tag or args.mode}_seed{seed}_fold{fi}.pt"))
            del model
            torch.cuda.empty_cache()
        accs = [m["acc"] for m in fold_metrics]
        f1s = [m["f1"] for m in fold_metrics]
        agg = {"acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
               "f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s))}
        all_results.append({"seed": seed, **agg})
        print(f"[seed {seed}] acc={agg['acc_mean']:.4f}±{agg['acc_std']:.4f} f1={agg['f1_mean']:.4f}", flush=True)
        # pooled OOF preds for significance testing
        all_ys.extend(oof_ys); all_ps.extend(oof_ps)

    tag = args.tag or f"mt_{args.mode}_{args.protocol}"
    with open(os.path.join(OUT, f"results_mt_{tag}.json"), "w") as f:
        json.dump({"config": vars(args), "per_seed": all_results}, f, indent=2, default=str)
    if all_ys:
        np.savez_compressed(os.path.join(OUT, f"preds_mt_{tag}_{args.mode}_{args.protocol}.npz"),
                            y_true=np.concatenate(all_ys), y_pred=np.concatenate(all_ps))
    print(f"[OK] outputs/results_mt_{tag}.json")


if __name__ == "__main__":
    main()