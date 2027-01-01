#!/usr/bin/env python3
"""Exact MACs/FLOPs per model at 224x224x9 input (torchprofile)."""
import os, sys, json
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import SpectralMobileNet, count_parameters
from comparative_study import SpectralResNet, SpectralEfficientNet, SpectralConvNeXt
from seg_models import SpectralUNetLite

ZOO = {
    "SpectralMobileNet": lambda: SpectralMobileNet(in_channels=9, num_classes=2),
    "SpectralResNet": lambda: SpectralResNet(in_channels=9, num_classes=2),
    "SpectralEfficientNet": lambda: SpectralEfficientNet(in_channels=9, num_classes=2),
    "SpectralConvNeXt": lambda: SpectralConvNeXt(in_channels=9, num_classes=2),
    "SpectralUNetLite": lambda: SpectralUNetLite(in_ch=9, n_classes=5, base=32),
}

def main():
    from torchprofile import profile_macs
    x = torch.zeros(1, 9, 224, 224)
    out = {}
    for name, factory in ZOO.items():
        m = factory().eval()
        macs = int(profile_macs(m, x))
        params = count_parameters(m)
        out[name] = dict(params=params, macs=macs, gflops=round(2 * macs / 1e9, 3))
        print(f"{name:<22} params={params:>9,}  MACs={macs:>13,}  ({2*macs/1e9:.3f} GFLOP)")
        del m
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "model_flops.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("[OK] outputs/model_flops.json")

if __name__ == "__main__":
    main()