"""Comparative study of lightweight multispectral architectures with class-weighted loss for UAV disease detection."""
import os
import json
import time
import numpy as np
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

from dataset import get_dataloaders, CLASSES
from model import SpectralMobileNet, SEBlock, count_parameters

BASE_DIR = os.path.dirname(__file__)
DATA_ROOT = os.path.join(BASE_DIR, "data", "full_extracted")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")


# --- Additional Architectures ---
class ResBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
        )
        self.shortcut = (
            nn.Sequential(nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False), nn.BatchNorm2d(out_c))
            if stride != 1 or in_c != out_c
            else nn.Identity()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.conv(x) + self.shortcut(x))


class SpectralResNet(nn.Module):
    def __init__(self, in_channels: int = 9, num_classes: int = 4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = ResBlock(32, 64, stride=2)
        self.layer2 = ResBlock(64, 128, stride=2)
        self.layer3 = ResBlock(128, 256, stride=2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer3(self.layer2(self.layer1(x)))
        return self.fc(self.pool(x).flatten(1))


class MBConv(nn.Module):
    def __init__(self, in_c: int, out_c: int, expand: int = 4, stride: int = 1):
        super().__init__()
        mid = in_c * expand
        self.use_res = (stride == 1 and in_c == out_c)
        self.block = nn.Sequential(
            nn.Conv2d(in_c, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, mid, 3, stride=stride, padding=1, groups=mid, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            SEBlock(mid),
            nn.Conv2d(mid, out_c, 1, bias=False),
            nn.BatchNorm2d(out_c),
        )

    def forward(self, x):
        out = self.block(x)
        return x + out if self.use_res else out


class SpectralEfficientNet(nn.Module):
    def __init__(self, in_channels: int = 9, num_classes: int = 4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 24, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            MBConv(24, 32, expand=2, stride=2),
            MBConv(32, 64, expand=4, stride=2),
            MBConv(64, 64, expand=4, stride=1),
            MBConv(64, 128, expand=4, stride=2),
            MBConv(128, 128, expand=4, stride=1),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(128, num_classes))

    def forward(self, x):
        x = self.blocks(self.stem(x))
        return self.fc(self.pool(x).flatten(1))


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.BatchNorm2d(dim)
        self.pw1 = nn.Conv2d(dim, dim * 4, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(dim * 4, dim, kernel_size=1)

    def forward(self, x):
        res = x
        x = self.pw2(self.act(self.pw1(self.norm(self.dw(x)))))
        return res + x


class SpectralConvNeXt(nn.Module):
    def __init__(self, in_channels: int = 9, num_classes: int = 4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 48, kernel_size=4, stride=4, bias=False),
            nn.BatchNorm2d(48),
        )
        self.stage1 = nn.Sequential(ConvNeXtBlock(48), nn.Conv2d(48, 96, 2, stride=2), nn.BatchNorm2d(96))
        self.stage2 = nn.Sequential(ConvNeXtBlock(96), nn.Conv2d(96, 192, 2, stride=2), nn.BatchNorm2d(192))
        self.stage3 = ConvNeXtBlock(192)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(192, num_classes)

    def forward(self, x):
        x = self.stage3(self.stage2(self.stage1(self.stem(x))))
        return self.fc(self.pool(x).flatten(1))


def train_and_eval(name: str, model: nn.Module, train_loader, val_loader, test_loader, device, epochs: int = 20):
    model = model.to(device)
    params = count_parameters(model)
    # Class weights to counter imbalance: background(94), healthy(105), water_stress(426), rust(1113)
    weights = torch.tensor([2.5, 2.5, 1.2, 0.8], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = 0.0
    best_state = None
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                preds = model(x.to(device)).argmax(dim=1).cpu()
                correct += (preds == y).sum().item()
                total += y.size(0)
        val_acc = correct / total
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_sec = time.time() - t0
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    all_y, all_p, all_prob = [], [], []
    with torch.no_grad():
        for x, y in test_loader:
            probs = torch.softmax(model(x.to(device)), dim=1).cpu().numpy()
            all_prob.append(probs)
            all_p.append(np.argmax(probs, axis=1))
            all_y.append(y.numpy())
    y_true = np.concatenate(all_y)
    y_pred = np.concatenate(all_p)
    y_prob = np.concatenate(all_prob)

    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    auc = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")

    # Export ONNX & benchmark CPU latency
    model.cpu()
    onnx_path = os.path.join(MODELS_DIR, f"{name}.onnx")
    dummy = torch.randn(1, 9, 224, 224, dtype=torch.float32)
    torch.onnx.export(model, dummy, onnx_path, export_params=True, opset_version=18, do_constant_folding=True,
                      input_names=["multispectral_input"], output_names=["class_logits"])
    onnx_kb = os.path.getsize(onnx_path) / 1024.0

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    inp_np = dummy.numpy()
    for _ in range(5):
        sess.run(None, {"multispectral_input": inp_np})
    lats = []
    for _ in range(30):
        t_a = time.perf_counter()
        sess.run(None, {"multispectral_input": inp_np})
        lats.append((time.perf_counter() - t_a) * 1000.0)
    mean_ms = float(np.mean(lats))

    res = {
        "model": name,
        "parameters": params,
        "onnx_kb": round(onnx_kb, 1),
        "train_time_sec": round(train_sec, 1),
        "test_accuracy": round(float(acc), 4),
        "macro_precision": round(float(prec), 4),
        "macro_recall": round(float(rec), 4),
        "macro_f1": round(float(f1), 4),
        "macro_roc_auc": round(float(auc), 4),
        "onnx_latency_ms": round(mean_ms, 2),
        "onnx_fps": round(1000.0 / mean_ms, 1),
    }
    print(f"[{name}] Acc: {acc:.4f} | F1: {f1:.4f} | AUC: {auc:.4f} | {mean_ms:.2f} ms ({1000.0/mean_ms:.1f} FPS) | {onnx_kb:.1f} KB")
    return res


def main() -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Running comparative study on {device}")

    train_loader, val_loader, test_loader = get_dataloaders(DATA_ROOT, batch_size=32, use_indices=True)

    candidates = [
        ("SpectralMobileNet_Weighted", SpectralMobileNet(in_channels=9, num_classes=len(CLASSES))),
        ("SpectralResNet", SpectralResNet(in_channels=9, num_classes=len(CLASSES))),
        ("SpectralEfficientNet", SpectralEfficientNet(in_channels=9, num_classes=len(CLASSES))),
        ("SpectralConvNeXt", SpectralConvNeXt(in_channels=9, num_classes=len(CLASSES))),
    ]

    results = []
    for name, mdl in candidates:
        results.append(train_and_eval(name, mdl, train_loader, val_loader, test_loader, device, epochs=20))

    best = max(results, key=lambda r: r["macro_f1"])
    print(f"\n[BEST MODEL] {best['model']} (Acc={best['test_accuracy']}, F1={best['macro_f1']}, AUC={best['macro_roc_auc']})")

    with open(os.path.join(OUTPUTS_DIR, "comparative_study.json"), "w") as f:
        json.dump({"results": results, "best_model": best["model"]}, f, indent=2)

    # Plot comparison
    names = [r["model"].replace("_Weighted", "\n(Weighted)") for r in results]
    accs = [r["test_accuracy"] * 100 for r in results]
    f1s = [r["macro_f1"] * 100 for r in results]
    fps = [r["onnx_fps"] for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(names))
    w = 0.35
    ax1.bar(x - w / 2, accs, w, label="Test Accuracy (%)")
    ax1.bar(x + w / 2, f1s, w, label="Macro F1 (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("Model Accuracy & Macro F1 Comparison")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(x, fps, color="teal")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=8)
    ax2.set_ylabel("Throughput (FPS)")
    ax2.set_title("Onboard ONNX Runtime Throughput (CPU)")
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "comparative_study.png"), dpi=300)
    plt.close()


if __name__ == "__main__":
    main()
