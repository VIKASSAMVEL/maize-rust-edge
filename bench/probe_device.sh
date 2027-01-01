#!/bin/bash
# Device identity + capability probe for the paper's edge-deployment section
echo "=== hostname ==="; hostname
echo "=== model ==="; cat /proc/device-tree/model 2>/dev/null; echo
echo "=== os ==="; grep PRETTY /etc/os-release
echo "=== jetpack/tegra ==="; cat /etc/nv_tegra_release 2>/dev/null | head -2
echo "=== kernel ==="; uname -a
echo "=== cpu ==="; nproc; grep -m1 -iE "model name|Hardware" /proc/cpuinfo
echo "=== memory ==="; free -m | head -2
echo "=== tensorrt pkg ==="; dpkg -l 2>/dev/null | grep -iE "tensorrt|nvidia-l4t|cuda-toolkit|jetpack" | awk '{print $2, $3}' | head -15
echo "=== trt python ==="; python3 -c "import tensorrt as trt; print('TRT', trt.__version__)" 2>&1 | head -1
echo "=== trtexec ==="; command -v trtexec; ls -la /usr/src/tensorrt/bin/trtexec 2>/dev/null
echo "=== cuda ==="; command -v nvcc && nvcc --version | tail -1; ls /usr/local/cuda* -d 2>/dev/null
echo "=== python/torch/onnx ==="; python3 --version; pip3 list 2>/dev/null | grep -iE "^(torch|onnx|pycuda|numpy|pillow|opencv)" | head
echo "=== nvpmodel ==="; (sudo -n nvpmodel -q 2>/dev/null || nvpmodel -q 2>/dev/null || echo "nvpmodel needs password")
echo "=== sudo ==="; sudo -n true 2>/dev/null && echo "passwordless sudo: YES" || echo "passwordless sudo: NO"
echo "=== tegrastats (4 s idle) ==="; timeout 5 tegrastats --interval 1000 2>&1 | head -5
echo "=== disk ==="; df -h / | tail -1
echo "=== gpu clocks (if exposed) ==="; cat /sys/kernel/debug/bpmp/debug/clk/gpu/rc_rate 2>/dev/null || echo "(debugfs not readable)"
echo "[PROBE DONE]"