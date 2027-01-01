#!/usr/bin/env python3
"""Export all models to ONNX with opset 11 (TensorRT 7 / JetPack 4.x compatible on Jetson Nano).

Jetson Nano = Maxwell GPU, JetPack 4.6.x: CUDA 10.2, cuDNN 8.2, TensorRT 7.1.
TRT 7 onnx parser supports opset <= 12 comfortably; opset 11 is the safe choice.
Also exports INT8-quantized ONNX (dynamic) for ORT-CPU comparison, and saves
a calibration cache (500 input patches) for TRT INT8 entropy calibration on-device.
"""
import os, sys, json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import SpectralMobileNet, count_parameters
from comparative_study import SpectralResNet, SpectralEfficientNet, SpectralConvNeXt
from seg_models import SpectralUNetLite
import unified_dataset as ud

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
EDGE = os.path.join(OUT, "edge_onnx")
os.makedirs(EDGE, exist_ok=True)

ZOO = {
    "spectralmobilenet_clf": lambda: SpectralMobileNet(in_channels=9, num_classes=2),
    "spectralresnet_clf": lambda: SpectralResNet(in_channels=9, num_classes=2),
    "spectralefficientnet_clf": lambda: SpectralEfficientNet(in_channels=9, num_classes=2),
    "spectralconvnext_clf": lambda: SpectralConvNeXt(in_channels=9, num_classes=2),
    "spectralunetlite_seg": lambda: SpectralUNetLite(in_ch=9, n_classes=5, base=32),
}


def export(name, model, x):
    model.eval()
    path = os.path.join(EDGE, f"{name}_opset11.onnx")
    torch.onnx.export(model, x, path, input_names=["input"], output_names=["output"],
                      opset_version=11, do_constant_folding=True)
    size_mb = os.path.getsize(path) / 1e6
    # validate with onnxruntime if available
    ok = "?"
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        shape = [d if isinstance(d, int) else 1 for d in inp.shape]
        y = sess.run(None, {inp.name: np.random.rand(*shape).astype(np.float32)})[0]
        ok = f"ort_ok shape={y.shape}"
    except Exception as e:
        ok = f"ort_err {str(e)[:80]}"
    print(f"{name}: params={count_parameters(model):,} onnx={size_mb:.2f}MB {ok}")
    return dict(params=count_parameters(model), onnx_mb=round(size_mb, 2), validate=ok)


def main():
    x = torch.zeros(1, 9, 224, 224)
    results = {}
    for name, factory in ZOO.items():
        results[name] = export(name, factory(), x)
    with open(os.path.join(EDGE, "export_manifest.json"), "w") as f:
        json.dump(results, f, indent=2)

    # calibration cache for TRT INT8 entropy calibration on the Nano: 500 real input patches
    rows = ud.load_manifest()
    rng = np.random.RandomState(0)
    sel = rng.choice(len(rows), size=min(500, len(rows)), replace=False)
    calib = []
    for i in sel:
        r = rows[i]
        arr = np.load(r["npy_path"]).astype(np.float32)
        arr = np.transpose(arr, (2, 0, 1))
        if float(arr.max()) > 1.0:
            arr = arr / 255.0
        arr = np.clip(arr, 0, 1)
        arr = np.concatenate([arr, ud.compute_vegetation_indices(arr)], axis=0)
        calib.append(arr)
    calib = np.stack(calib).astype(np.float32)
    np.save(os.path.join(EDGE, "calib_cache_500.npy"), calib)
    print(f"[OK] calibration cache: {calib.shape} -> {EDGE}/calib_cache_500.npy")
    print("[OK] edge ONNX exports ->", EDGE)


if __name__ == "__main__":
    main()