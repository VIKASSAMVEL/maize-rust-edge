"""Multitask classification + segmentation-aware model for maize rust/water-stress.

SpectralMobileNetMT: shared encoder -> (a) patch-level classification head (5/2/4 classes),
(b) auxiliary low-resolution semantic segmentation head (5 classes at 56x56) for
segmentation-aware learning. Joint loss = CE_patch + lambda_seg * (CE_pix + Dice_pix).

Rationale (paper contribution): patch labels are coarse (majority-rule); the auxiliary
pixel head injects dense spatial supervision, regularizes the encoder, and should improve
hard-class discrimination (low/high stress) without changing inference cost much at test
time (segmentation head can be dropped).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from model import SpectralMobileNet, count_parameters


class SegHead(nn.Module):
    """Light decoder: upscale bottleneck features to 56x56, predict 5 classes."""

    def __init__(self, in_ch: int, hidden: int = 64, n_classes: int = 5):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU6(inplace=True),
        )
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(hidden, hidden // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden // 2),
            nn.ReLU6(inplace=True),
        )
        self.cls = nn.Conv2d(hidden // 2, n_classes, 1)

    def forward(self, x):
        x = self.proj(x)
        x = self.up(x)
        return self.cls(x)  # (B, n_classes, 112, 112) if input 56x56... depends


class SpectralMobileNetMT(nn.Module):
    """Wrap SpectralMobileNet, tap its penultimate feature map for the aux seg head."""

    def __init__(self, in_channels=9, num_classes=5, seg_classes=5, base=32):
        super().__init__()
        self.backbone = SpectralMobileNet(in_channels=in_channels, num_classes=num_classes)
        # find the last conv before the classifier head to tap features
        self._tap_ch = None
        self._feats = None
        hooks = []

        def hook_fn(module, inp, out):
            self._feats = out

        # attach hook to the final feature-extraction conv (last Conv2d before avgpool/fc)
        convs = [m for m in self.backbone.modules() if isinstance(m, nn.Conv2d)]
        # SpectralMobileNet ends with conv -> bn -> relu -> pool -> fc; tap the last conv
        convs[-1].register_forward_hook(hook_fn)
        tap_ch = convs[-1].out_channels
        self.seg_head = SegHead(tap_ch, hidden=64, n_classes=seg_classes)

    def forward(self, x, return_feats=False):
        logits = self.backbone(x)
        feats = self._feats
        seg_logits = self.seg_head(feats)  # spatial resolution = feats' resolution
        if return_feats:
            return logits, seg_logits, feats
        return logits, seg_logits


class MTLoss(nn.Module):
    def __init__(self, cls_weights=None, lambda_seg=0.5, dice_weight=0.5):
        super().__init__()
        self.register_buffer("cw", cls_weights)
        self.lambda_seg = lambda_seg
        self.dice_weight = dice_weight

    def forward(self, logits, y_patch, seg_logits, y_pix):
        cls_loss = F.cross_entropy(logits, y_patch, weight=self.cw)
        # downsample pixel targets to seg resolution
        if seg_logits.shape[-2:] != y_pix.shape[-2:]:
            y_pix_ds = F.interpolate(y_pix.float().unsqueeze(1), size=seg_logits.shape[-2:],
                                      mode="nearest").squeeze(1).long()
        else:
            y_pix_ds = y_pix
        valid = y_pix_ds >= 0
        pix_ce = F.cross_entropy(seg_logits, y_pix_ds, ignore_index=-100)
        probs = torch.softmax(seg_logits, dim=1)
        n_cls = probs.shape[1]
        t = F.one_hot(y_pix_ds.clamp(min=0), n_cls).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        inter = (probs * t).sum(dims)
        denom = probs.sum(dims) + t.sum(dims)
        dice = (2 * inter + 1.0) / (denom + 1.0)
        present = (t.sum(dims) > 0).float()
        dice_loss = 1.0 - (dice * present).sum() / present.sum().clamp(min=1.0)
        return cls_loss + self.lambda_seg * (pix_ce + self.dice_weight * dice_loss)