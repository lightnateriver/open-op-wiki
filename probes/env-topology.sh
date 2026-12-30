#!/usr/bin/env bash
# Unified read-only full-stack fingerprint (NVIDIA GPU + Ascend NPU + Host CPU/NUMA/Memory/OS).
# Sanitized output: intentionally omits hostnames, IPs, and user-specific paths.
set -euo pipefail

echo "=== Accelerators: NVIDIA GPU ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sort | uniq -c
  echo "--- GPU Topology ---"
  nvidia-smi topo -m 2>/dev/null || true
else
  echo "nvidia-smi not found"
fi

echo ""
echo "=== Accelerators: Ascend NPU ==="
if command -v npu-smi >/dev/null 2>&1; then
  npu-smi info 2>/dev/null || true
  echo "--- NPU Topology ---"
  npu-smi info -t topo 2>/dev/null || true
  for f in /usr/local/Ascend/ascend-toolkit/latest/version.cfg \
           /usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/ascend_toolkit_install.info \
           /usr/local/Ascend/ascend-toolkit/latest/x86_64-linux/ascend_toolkit_install.info; do
    if [ -f "$f" ]; then
      echo "--- CANN Version ($f) ---"
      cat "$f"
      break
    fi
  done
else
  echo "npu-smi not found"
fi

echo ""
echo "=== Host CPU & NUMA ==="
echo "arch: $(uname -m) | kernel: $(uname -r)"
if command -v lscpu >/dev/null 2>&1; then
  lscpu | grep -E "Model name|Architecture|Socket\(s\)|Core\(s\) per socket|Thread\(s\) per core|NUMA node\(s\)" || true
fi
if command -v numactl >/dev/null 2>&1; then
  numactl --hardware 2>/dev/null | head -n 20 || true
fi
if [ -r /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ]; then
  echo "cpu0 scaling_governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
fi

echo ""
echo "=== Memory, Page Size, THP, /dev/shm & Container Limits ==="
if command -v getconf >/dev/null 2>&1; then
  echo "page_size_bytes: $(getconf PAGESIZE)"
fi
if [ -r /sys/kernel/mm/transparent_hugepage/enabled ]; then
  echo "THP enabled: $(cat /sys/kernel/mm/transparent_hugepage/enabled)"
fi
if [ -r /sys/kernel/mm/transparent_hugepage/defrag ]; then
  echo "THP defrag:  $(cat /sys/kernel/mm/transparent_hugepage/defrag)"
fi
free -h 2>/dev/null || true
df -h /dev/shm 2>/dev/null || true
echo "ulimit -n (open files): $(ulimit -n) | ulimit -l (memlock): $(ulimit -l)"
if [ -r /sys/fs/cgroup/cpu.max ]; then
  echo "cgroup v2 cpu.max: $(cat /sys/fs/cgroup/cpu.max)"
fi
if [ -r /sys/fs/cgroup/cpu.stat ]; then
  grep -E "nr_throttled|throttled_usec" /sys/fs/cgroup/cpu.stat 2>/dev/null || true
fi
if [ -r /sys/fs/cgroup/memory.max ]; then
  echo "cgroup v2 memory.max: $(cat /sys/fs/cgroup/memory.max)"
fi

echo ""
echo "=== Python / AI Stack ==="
python3 - <<'PY' 2>/dev/null || echo "python3 not available"
import sys
print("python:", sys.version.split()[0])
pkgs = (
    "torch", "torch_npu", "vllm", "vllm_ascend", "sglang",
    "tensorrt_llm", "mindspore", "mindie",
    "flash_attn", "flashinfer", "triton", "ray", "pyarrow", "webdataset",
)
for pkg in pkgs:
    try:
        mod = __import__(pkg)
        ver = getattr(mod, "__version__", "installed")
        extra = ""
        if pkg == "torch":
            extra = f" (cuda={mod.version.cuda}, cudnn={mod.backends.cudnn.version()})"
        print(f"{pkg}: {ver}{extra}")
    except Exception:
        pass
PY
