"""Q1-grade cross-validated experiment harness.

Protocols:
  * random   — stratified K-fold on deduplicated patches (standard benchmark)
  * spatial  — leave-one-spatial-block-out (group-aware; tests spatial generalization)
  * fieldout — leave-one-field-out (tests cross-domain generalization across fields)

Label modes: 5class (official), 4class (legacy-comparable), binary (rust vs non-rust)

Every run: K folds x S seeds, class-weighted CE, AdamW + cosine LR, fixed epochs
(no test-set selection), pooled out-of-fold predictions saved for bootstrap CIs
and McNemar tests. Results -> outputs/results_<tag>.json + predictions npz.
"""
import os, sys, json, time, argparse
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             roc_auc_score, balanced_accuracy_score, confusion_matrix)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import unified_dataset as ud
from model import SpectralMobileNet, count_parameters
from comparative_study import SpectralResNet, SpectralEfficientNet, SpectralConvNeXt

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")

MODEL_ZOO = {
    "spectralmobilenet": lambda nc, inc: SpectralMobileNet(in_channels=inc, num_classes=nc),
    "spectralresnet": lambda nc, inc: SpectralResNet(in_channels=inc, num_classes=nc),
    "spectralefficientnet": lambda nc, inc: SpectralEfficientNet(in_channels=inc, num_classes=nc),
    "spectralconvnext": lambda nc, inc: SpectralConvNeXt(in_channels=inc, num_classes=nc),
}


def get_folds(rows, mode, protocol, k, seed):
    if protocol == "random":
        return ud.stratified_folds(rows, mode, k=k, seed=seed)
    if protocol == "spatial":
        return ud.spatial_block_folds(rows, k=k, seed=seed)
    if protocol == "fieldout":
        return ud.field_out_folds(rows)
    raise ValueError(protocol)


def evaluate(model, loader, device, n_classes):
    model.eval()
    ys, ps, probs = [], [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device, non_blocking=True))
            p = torch.softmax(logits, dim=1).cpu().numpy()
            probs.append(p)
            ps.append(p.argmax(1))
            ys.append(y.numpy())
    y_true = np.concatenate(ys); y_pred = np.concatenate(ps); y_prob = np.concatenate(probs)
    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    try:
        if n_classes == 2:
            auc = roc_auc_score(y_true, y_prob[:, 1])
        else:
            present = np.unique(y_true)
            if len(present) == n_classes:
                auc = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
            else:
                cols = [list(present).index(c) for c in present]
                sub = y_prob[:, cols]
                sub = sub / sub.sum(axis=1, keepdims=True)  # renormalize after column drop
                auc = roc_auc_score(y_true, sub, multi_class="ovr", average="macro")
    except ValueError as e:
        auc = float("nan")
        print(f"  [WARN] AUC failed: {e}", flush=True)
    return dict(acc=float(acc), bacc=float(bacc), macro_f1=float(f1),
                macro_prec=float(prec), macro_rec=float(rec), auc=float(auc),
                cm=cm.tolist(), y_true=y_true.tolist(), y_pred=y_pred.tolist(),
                y_prob_max=float(y_prob.max(axis=1).mean()))


def train_fold(model, train_loader, test_loader, device, epochs, lr, wd, ls, weights):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=ls)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
        sched.step()
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="spectralmobilenet", choices=list(MODEL_ZOO))
    ap.add_argument("--mode", default="majority5",
                    choices=["majority5", "majority4", "binary", "rust_present", "stress_present"])
    ap.add_argument("--protocol", default="random", choices=["random", "spatial", "fieldout"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--ls", type=float, default=0.05)
    ap.add_argument("--vi", type=int, default=1, help="use vegetation-index channels")
    ap.add_argument("--spec-jitter", type=float, default=0.0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1234)

    rows = ud.load_manifest()
    n_classes = len(ud.MODE_CLASSES[args.mode])
    print(f"[INFO] {len(rows)} unique patches | mode={args.mode} ({n_classes} classes) | "
          f"protocol={args.protocol} | model={args.model} | folds={args.folds} seeds={args.seeds}")

    all_results = []
    oof_store = {}  # seed -> (y_true, y_pred, y_prob)
    for s in range(args.seeds):
        seed = 42 + s
        folds = get_folds(rows, args.mode, args.protocol, args.folds, seed)
        fold_metrics = []
        seed_ys, seed_ps, seed_probs = [], [], []
        for fi, (tr, te) in enumerate(folds):
            train_rows = [rows[i] for i in tr]
            test_rows = [rows[i] for i in te]
            weights = ud.class_weights(train_rows, args.mode, device)
            train_loader, test_loader = ud.make_loaders(
                rows, args.mode, tr, te, batch_size=args.bs, num_workers=args.workers,
                augment=True, use_vi=bool(args.vi), spectral_jitter=args.spec_jitter)
            in_ch = 9 if args.vi else 6
            model = MODEL_ZOO[args.model](n_classes, in_ch)
            nparams = count_parameters(model)
            sec = train_fold(model, train_loader, test_loader, device,
                             args.epochs, args.lr, args.wd, args.ls, weights)
            m = evaluate(model, test_loader, device, n_classes)
            ckpt_dir = os.path.join(OUT, "ckpts")
            os.makedirs(ckpt_dir, exist_ok=True)
            torch.save(model.state_dict(),
                       os.path.join(ckpt_dir, f"{args.tag or args.model}_seed{seed}_fold{fi}.pt"))
            m["fold"] = fi
            m["train_sec"] = round(sec, 1)
            m["n_params"] = nparams
            m["n_train"] = len(tr); m["n_test"] = len(te)
            fold_metrics.append(m)
            seed_ys.extend(m["y_true"]); seed_ps.extend(m["y_pred"])
            # probabilities: recompute pooled from stored per-fold? keep max-proc light: store y_true/y_pred only
            print(f"  [seed {seed} fold {fi}] acc={m['acc']:.4f} bacc={m['bacc']:.4f} "
                  f"f1={m['macro_f1']:.4f} auc={m['auc']:.4f} ({sec:.0f}s)", flush=True)
            del model
            torch.cuda.empty_cache()
        oof_store[seed] = (np.array(seed_ys), np.array(seed_ps))
        agg = {
            "acc_mean": float(np.mean([m["acc"] for m in fold_metrics])),
            "acc_std": float(np.std([m["acc"] for m in fold_metrics])),
            "bacc_mean": float(np.mean([m["bacc"] for m in fold_metrics])),
            "f1_mean": float(np.mean([m["macro_f1"] for m in fold_metrics])),
            "f1_std": float(np.std([m["macro_f1"] for m in fold_metrics])),
            "auc_mean": float(np.nanmean([m["auc"] for m in fold_metrics])),
        }
        all_results.append({"seed": seed, "folds": fold_metrics, **agg})
        print(f"[seed {seed}] acc={agg['acc_mean']:.4f}±{agg['acc_std']:.4f} "
              f"f1={agg['f1_mean']:.4f}±{agg['f1_std']:.4f}", flush=True)

    # pooled OOF across seeds (for bootstrap + McNemar later)
    pooled_y = np.concatenate([v[0] for v in oof_store.values()])
    pooled_p = np.concatenate([v[1] for v in oof_store.values()])
    np.savez_compressed(os.path.join(OUT, f"preds_{args.tag or args.model}_{args.mode}_{args.protocol}.npz"),
                        y_true=pooled_y, y_pred=pooled_p)

    tag = args.tag or f"{args.model}_{args.mode}_{args.protocol}"
    summary = {
        "config": vars(args),
        "n_unique": len(rows),
        "n_classes": n_classes,
        "class_names": ud.MODE_CLASSES[args.mode],
        "per_seed": [{k: v for k, v in r.items() if k != "folds"} for r in all_results],
        "pooled_oof_acc": float(accuracy_score(pooled_y, pooled_p)),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(OUT, f"results_{tag}.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    # full fold detail
    with open(os.path.join(OUT, f"results_{tag}_folds.json"), "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"[OK] saved outputs/results_{tag}.json")


if __name__ == "__main__":
    main()