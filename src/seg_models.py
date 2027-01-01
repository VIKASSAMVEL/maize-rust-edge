"""Lightweight spectral UNet for pixel-level maize stress/rust segmentation (Q1 paper).

Input: 9 channels (6 MS bands + NDVI/GNDVI/NDRE), 224x224.
Output: 5 classes (soil, low_stress, high_stress, healthy, rust).

Design goals: edge-deployable (compact params/FLOPs), depthwise-separable + SE blocks
reused from model.py, UNet skip connections for precise lesion boundaries.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from model import DepthwiseSeparableConv, SEBlock, count_parameters


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = DepthwiseSeparableConv(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class SpectralUNetLite(nn.Module):
    """Compact multispectral UNet: DW-sep encoder (4 stages) + bilinear decoder with skips."""

    def __init__(self, in_ch: int = 9, n_classes: int = 5, base: int = 32):
        super().__init__()
        w = base  # 32
        # encoder (input 224x224)
        self.enc1 = DepthwiseSeparableConv(in_ch, w, stride=2)        # w   @112
        self.enc2 = DepthwiseSeparableConv(w, w * 2, stride=2)        # 2w  @56
        self.enc3 = DepthwiseSeparableConv(w * 2, w * 4, stride=2)    # 4w  @28
        self.enc4 = DepthwiseSeparableConv(w * 4, w * 4, stride=2)    # 4w  @14 (bottleneck)
        # decoder: UpBlock(in_ch=up channels, skip_ch=skip channels, out_ch)
        self.dec3 = UpBlock(w * 4, w * 4, w * 2)   # 256 -> 2w  @28
        self.dec2 = UpBlock(w * 2, w * 2, w)       # 128 -> w   @56
        self.dec1 = UpBlock(w, w, 8)                # 64  -> 8    @112
        self.head = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # -> @224
            nn.Conv2d(8, 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU6(inplace=True),
            nn.Conv2d(8, n_classes, 1),
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        d3 = self.dec3(e4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        return self.head(d1)


class SegLoss(nn.Module):
    """Class-weighted CE + soft multiclass Dice (handles severe class imbalance)."""

    def __init__(self, class_weights=None, dice_weight: float = 1.0, ignore_index: int = -100):
        super().__init__()
        self.register_buffer("cw", class_weights if class_weights is not None else None)
        self.dice_weight = dice_weight
        self.ignore_index = ignore_index

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.cw, ignore_index=self.ignore_index)
        if self.dice_weight <= 0:
            return ce
        probs = torch.softmax(logits, dim=1)
        n_cls = probs.shape[1]
        t = F.one_hot(target.clamp(min=0), n_cls).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        inter = (probs * t).sum(dims)
        denom = probs.sum(dims) + t.sum(dims)
        dice = (2 * inter + 1.0) / (denom + 1.0)
        # average dice over classes present in target
        present = (t.sum(dims) > 0).float()
        dice_loss = 1.0 - (dice * present).sum() / present.sum().clamp(min=1.0)
        return ce + self.dice_weight * dice_loss


@torch.no_grad()
def seg_metrics(logits, target, n_classes=5):
    """Return per-class IoU/Dice, OA, mIoU, confusion matrix."""
    import math
    pred = logits.argmax(1)
    valid = target >= 0
    t = target[valid]
    p = pred[valid]
    cm = torch.bincount(t * n_classes + p, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
    cm = cm.cpu().numpy()
    ious, dices = [], []
    per_class = {}
    for c in range(n_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else float("nan")
        dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else float("nan")
        ious.append(iou)
        dices.append(dice)
        per_class[c] = dict(iou=iou, dice=dice, support=int(cm[c, :].sum()))
    present = [c for c in range(n_classes) if math.isfinite(ious[c])]
    miou = float(sum(ious[c] for c in present) / len(present)) if present else float("nan")
    oa = float(sum(cm[i][i] for i in range(n_classes)) / cm.sum()) if cm.sum() > 0 else float("nan")
    return dict(cm=cm.tolist(), per_class=per_class, mIoU=miou, OA=oa,
                ious={c: ious[c] for c in range(n_classes)},
                dices={c: dices[c] for c in range(n_classes)})