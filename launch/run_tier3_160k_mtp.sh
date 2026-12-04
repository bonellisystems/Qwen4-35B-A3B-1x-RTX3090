#!/usr/bin/env bash
set -euo pipefail

# Wave 1 Tier 3 Winner: 160K int8 KV + Native MTP (spec=4, bit-exact 38/41)
# Measured on 1x RTX 3090 24 GB (Win11 + WSL2, 380W):
#   38/41 bit-exact | 254.5 prose / 260.8 agentic / 295.1 code / 346.1 JSON | 4,155 @ 80K / 3,865 @ 163K | 23,090 MiB

MODEL_DIR="${1:?Usage: run_tier3_160k_mtp.sh <MODEL_DIR>}"
LAUNCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${STRATA_IMAGE:-strata:v0227-dflash2-sm86}"
PORT="${PORT:-8095}"

docker stop -t 10 strata-qwen4 2>/dev/null || true
docker rm -f strata-qwen4 2>/dev/null || true

docker run -d \
  --name strata-qwen4 \
  --gpus all \
  --ipc=host \
  --ulimit memlock=-1 \
  --shm-size 4g \
  -e STRATA_GRAPH_PRIO=1 \
  -e STRATA_LFUSE_PAIR=0 \
  -e STRATA_Q8_INPLACE=1 \
  -e STRATA_Q8_INPLACE_MIN_OUT=1 \
  -e STRATA_Q8_SM60_BPS=6 \
  -p "0.0.0.0:${PORT}:8095" \
  -v "${MODEL_DIR}:/models" \
  -v "${LAUNCH_DIR}:/launch:ro" \
  "$IMAGE" \
  /opt/strata/terminal/python/bin/python3 /opt/strata/terminal/serve/server.py \
    --engine strata \
    --config /launch/tier3_160k_mtp_bitexact.json \
    --host 0.0.0.0 \
    --port 8095 \
    --no-api-key

echo "Started strata-qwen4 (Tier 3: 160K int8 + Native MTP) on http://127.0.0.1:${PORT}/v1"
echo "Follow logs: docker logs -f strata-qwen4"
