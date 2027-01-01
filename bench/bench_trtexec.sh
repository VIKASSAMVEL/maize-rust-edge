#!/bin/bash
# TensorRT engine build + batch-1 latency benchmark for each ONNX model, via trtexec.
# No python deps. Tolerates FP16/INT8 failures (Maxwell CC 5.3 has no FP16/INT8 acceleration).
set -u
cd "$(dirname "$0")"
RES=jetson_trtexec_results.txt
: > "$RES"
TRTEXEC=$(command -v trtexec 2>/dev/null || echo /usr/src/tensorrt/bin/trtexec)
if [ ! -x "$TRTEXEC" ]; then echo "ERROR: trtexec not found" | tee -a "$RES"; exit 1; fi
echo "trtexec: $TRTEXEC" | tee -a "$RES"
echo "date: $(date)" | tee -a "$RES"

run_mode () {  # $1=name $2=onnx $3=mode-flag $4=tag
  local name=$1 onnx=$2 flag=$3 tag=$4
  echo "=== ${name} [${tag}] ===" | tee -a "$RES"
  local t0=$(date +%s)
  "$TRTEXEC" --onnx="$onnx" $flag --iterations=200 --avgRuns=200 --warmUp=5000 --duration=0 \
    > /tmp/trtexec_${tag}.log 2>&1
  local rc=$?
  local t1=$(date +%s)
  if [ $rc -ne 0 ]; then
    echo "FAILED rc=$rc build_s=$((t1-t0))" | tee -a "$RES"
    grep -iE "error|fail" /tmp/trtexec_${tag}.log | head -3 | tee -a "$RES"
  else
    grep -iE "mean|median|throughput|latency|GPU Compute|Built engine|warning.*fp16|warning.*int8" \
      /tmp/trtexec_${tag}.log | head -8 | tee -a "$RES"
  fi
}

for f in onnx/*_opset11.onnx; do
  name=$(basename "$f" _opset11.onnx)
  run_mode "$name" "$f" "" "fp32"
done

# FP16 attempt (documents Maxwell behaviour for the paper)
for f in onnx/spectralmobilenet_clf_opset11.onnx onnx/spectralunetlite_seg_opset11.onnx; do
  name=$(basename "$f" _opset11.onnx)
  run_mode "$name" "$f" "--fp16" "fp16"
done

# INT8 attempt (documents Maxwell behaviour: CC 5.3 has no INT8 acceleration; also needs calibrator)
run_mode "spectralmobilenet_clf" "onnx/spectralmobilenet_clf_opset11.onnx" "--int8" "int8"

echo "=== sustained throughput (30 s, mobilenet fp32) ===" | tee -a "$RES"
"$TRTEXEC" --onnx=onnx/spectralmobilenet_clf_opset11.onnx --duration=30 --warmUp=2000 \
  2>&1 | grep -iE "throughput|mean|latency" | head -4 | tee -a "$RES"

echo "[OK] $RES"