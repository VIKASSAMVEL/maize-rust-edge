#!/bin/bash
# Full precision matrix on Jetson Nano: FP16 x5, INT8 x5 (uncalibrated latency probe), sustained mobilenet
set -u
cd "$(dirname "$0")"
RES=jetson_full_matrix.txt
TRTEXEC=/usr/src/tensorrt/bin/trtexec
: > "$RES"
echo "date: $(date)" | tee -a "$RES"
for f in onnx/*_opset11.onnx; do
  name=$(basename "$f" _opset11.onnx)
  for mode in --fp16 --int8; do
    tag=${mode#--}
    echo "=== ${name} [${tag}] ===" | tee -a "$RES"
    "$TRTEXEC" --onnx="$f" $mode --iterations=200 --avgRuns=200 --warmUp=5000 --duration=0 > "/tmp/m_${name}_${tag}.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then
      echo "FAILED rc=$rc" | tee -a "$RES"
      grep -iE "error|assert" "/tmp/m_${name}_${tag}.log" | head -2 | tee -a "$RES"
    else
      grep -E "Average on 200 runs|Throughput:|percentile\(99%\)" "/tmp/m_${name}_${tag}.log" | head -3 | tee -a "$RES"
    fi
  done
done
echo "=== sustained mobilenet fp32 (30 s) ===" | tee -a "$RES"
"$TRTEXEC" --onnx=onnx/spectralmobilenet_clf_opset11.onnx --duration=30 --warmUp=2000 2>&1 | grep -E "Throughput|Average on" | head -3 | tee -a "$RES"
echo "[MATRIX DONE] $(date)" | tee -a "$RES"
touch jb_matrix_done.flag