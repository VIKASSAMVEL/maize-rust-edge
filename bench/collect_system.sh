#!/bin/bash
# Collect device/system facts for the paper (JetPack, TRT, CPU/GPU, idle power).
set -u
OUT=jetson_system_info.txt
{
  echo "=== date ==="; date
  echo "=== model ==="; cat /proc/device-tree/model 2>/dev/null; echo
  echo "=== jetpack / tegra release ==="; cat /etc/nv_tegra_release 2>/dev/null || echo "n/a"
  echo "=== tensorrt packages ==="; dpkg -l 2>/dev/null | grep -iE "tensorrt|nv-tegra|cuda" | awk '{print $2, $3}' | head -12
  echo "=== trt python ==="; python3 -c "import tensorrt as trt; print(trt.__version__)" 2>/dev/null || echo "no python tensorrt module"
  echo "=== trtexec ==="; command -v trtexec || ls -la /usr/src/tensorrt/bin/trtexec 2>/dev/null || echo "trtexec not found"
  echo "=== cpu ==="; nproc; grep -m1 -i "model name\|Hardware" /proc/cpuinfo
  echo "=== memory ==="; free -m | head -2
  echo "=== idle power (tegrastats, 5 s) ==="; timeout 6 tegrastats --interval 1000 2>/dev/null | head -6 || echo "tegrastats n/a"
} 2>&1 | tee "$OUT"
echo "[OK] $OUT"