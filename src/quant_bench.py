"""ONNX INT8 dynamic-quantization benchmark: FP32 vs INT8 CPU latency + size."""
import os, json, time
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")

try:
    import onnxruntime as ort
    from onnxruntime.transformers import optimizer  # may not exist
    HAVE_ORT = True
except Exception as e:
    HAVE_ORT = False
    print("onnxruntime not available:", e)


def bench(model_path, n=30):
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    shape = [d if isinstance(d, int) else 1 for d in inp.shape]
    x = np.random.rand(*shape).astype(np.float32)
    for _ in range(3):
        sess.run(None, {inp.name: x})
    t0 = time.time()
    for _ in range(n):
        sess.run(None, {inp.name: x})
    return (time.time() - t0) / n * 1000.0


def quantize_dynamic(model_path, out_path):
    from onnxruntime.transformers import float16  # noqa
    # use onnxruntime quantization API
    import onnx
    from onnxruntime.quantization import quantize_dynamic, QuantType
    quantize_dynamic(model_path, out_path, weight_type=QuantType.QUInt8)
    return os.path.getsize(out_path)


def main():
    if not HAVE_ORT:
        return
    results = {}
    for f in sorted(os.listdir(OUT)):
        if not f.endswith(".onnx"):
            continue
        path = os.path.join(OUT, f)
        name = f[:-5]
        try:
            fp32_ms = bench(path)
            q_path = path.replace(".onnx", "_int8.onnx")
            quantize_dynamic(path, q_path)
            int8_ms = bench(q_path)
            results[name] = dict(onnx_mb=round(os.path.getsize(path) / 1e6, 2),
                                int8_mb=round(os.path.getsize(q_path) / 1e6, 2),
                                fp32_ms=round(fp32_ms, 1), int8_ms=round(int8_ms, 1),
                                speedup=round(fp32_ms / max(int8_ms, 1e-9), 2))
            print(f"{name}: fp32={fp32_ms:.1f}ms int8={int8_ms:.1f}ms "
                  f"size {os.path.getsize(path)/1e6:.1f}->{os.path.getsize(q_path)/1e6:.1f}MB")
        except Exception as e:
            print(f"{name}: ERR {e}")
            results[name] = dict(error=str(e))
    with open(os.path.join(OUT, "quant_bench.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    print("[OK] outputs/quant_bench.json")


if __name__ == "__main__":
    main()