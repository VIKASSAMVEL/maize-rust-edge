"""Export lightweight models to ONNX + measure params/FLOPs/CPU-latency for the edge-deployment section."""
import os, sys, json, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import SpectralMobileNet, count_parameters
from comparative_study import SpectralResNet, SpectralEfficientNet, SpectralConvNeXt
from seg_models import SpectralUNetLite

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")

ZOO = {
    "spectralmobilenet": lambda nc: SpectralMobileNet(in_channels=9, num_classes=nc),
    "spectralresnet": lambda nc: SpectralResNet(in_channels=9, num_classes=nc),
    "spectralefficientnet": lambda nc: SpectralEfficientNet(in_channels=9, num_classes=nc),
    "spectralconvnext": lambda nc: SpectralConvNeXt(in_channels=9, num_classes=nc),
    "spectralunetlite": lambda nc: SpectralUNetLite(in_ch=9, n_classes=nc, base=32),
}


def try_flops(model, x):
    try:
        from torchprofile import profile_macs
        return int(profile_macs(model, x))
    except Exception:
        return None


def cpu_latency(model, n=20):
    model.eval()
    x = torch.zeros(1, 9, 224, 224)
    with torch.no_grad():
        for _ in range(3):
            model(x)
        t0 = time.time()
        for _ in range(n):
            model(x)
        return (time.time() - t0) / n * 1000.0  # ms


def main():
    results = {}
    x = torch.zeros(1, 9, 224, 224)
    for name, factory in ZOO.items():
        for nc, tag in [(2, "binary"), (5, "seg")]:
            if tag == "seg" and name != "spectralunetlite":
                continue
            if tag == "binary" and name == "spectralunetlite":
                continue
            model = factory(nc)
            nparams = count_parameters(model)
            flops = try_flops(model, x)
            ms = cpu_latency(model)
            onnx_path = os.path.join(OUT, f"{name}_{tag}.onnx")
            try:
                torch.onnx.export(model, x, onnx_path, input_names=["input"],
                                  output_names=["output"], opset_version=17,
                                  dynamic_axes=None)
                onnx_ok = os.path.getsize(onnx_path)
            except Exception as e:
                onnx_ok = str(e)
            results[f"{name}_{tag}"] = dict(params=nparams, macs=flops,
                                            cpu_ms_batch1=round(ms, 2), onnx=onnx_ok if isinstance(onnx_ok, int) else onnx_ok)
            print(f"{name}_{tag}: params={nparams:,} macs={flops if flops else 'n/a'} cpu_batch1={ms:.1f}ms onnx={'OK' if isinstance(onnx_ok,int) else onnx_ok[:60]}")
            del model
    with open(os.path.join(OUT, "model_complexity.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("[OK] outputs/model_complexity.json")


if __name__ == "__main__":
    main()