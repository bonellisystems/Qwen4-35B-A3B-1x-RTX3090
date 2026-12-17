#!/usr/bin/env bash
set -euo pipefail

# Wave 2.5 Track A — Solo / 256K / GPU Vision Speed King (qwengine v2.1 sm_86 opt8)
# Usage: bash launch/run_wave2_qwengine_256k.sh /path/to/Qwen4-35B-A3B-NVFP4 [PORT] [CCX_CORES]
MODEL_DIR="${1:?Pass path to Integral-Inference/Qwen4-35B-A3B-NVFP4}"
PORT="${2:-8097}"
CCX_CORES="${3:-0-5}"

docker rm -f qwengine-qwen4-w2 2>/dev/null || true
docker run -d \
  --name qwengine-qwen4-w2 \
  --restart unless-stopped \
  --gpus all \
  -p "${PORT}:${PORT}" \
  -v "${MODEL_DIR}:/models:ro" \
  -e QWENGINE_SUFFIX_CACHE=1 \
  qwengine:v21-sm86-opt8 \
  taskset -c "${CCX_CORES}" /opt/qwengine/build-sm86/apps/qwengine-serve \
    --model-dir /models \
    --dflash-dir /models/dflash2 \
    --kv k8v8 \
    --ctx 262144 \
    --host 0.0.0.0 \
    --port "${PORT}"

echo "Started qwengine-qwen4-w2 on http://127.0.0.1:${PORT}/v1 (256K k8v8 + GPU Vision + DFlash2)"
