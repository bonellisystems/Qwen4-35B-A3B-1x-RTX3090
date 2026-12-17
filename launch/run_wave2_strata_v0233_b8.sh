#!/usr/bin/env bash
set -euo pipefail

# Wave 2.5 Track B — 8-Slot 32K Production Multi-User Server (Strata v0.2.33, 128K Shared Paged KV + CoW, pf4096, mlock PLE, 10,240/10,240 experts resident)
# Usage: bash launch/run_wave2_strata_v0233_b8.sh /path/to/Qwen4-35B-A3B-Strata [PORT] [CCX_CORES]
MODEL_DIR="${1:?Pass path to packed Qwen4-35B-A3B-Strata directory}"
PORT="${2:-8095}"
CCX_CORES="${3:-0-5}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cp "${SCRIPT_DIR}/wave2_strata_v0233_b8_32k.json" "${MODEL_DIR}/wave2_strata_v0233_b8_32k.json"

AUTH_ARGS=()
if [ -n "${STRATA_API_KEY:-}" ]; then
  AUTH_ARGS=(-e "STRATA_API_KEY=${STRATA_API_KEY}")
fi

docker rm -f strata-qwen4-w2 2>/dev/null || true
docker run -d \
  --name strata-qwen4-w2 \
  --restart unless-stopped \
  --gpus all \
  --ulimit memlock=-1:-1 \
  -p "${PORT}:${PORT}" \
  -v "${MODEL_DIR}:/models" \
  -e STRATA_RTX30_Q4_EXACT=1 \
  -e STRATA_RTX30_Q4_GREEN_SERVE=0 \
  -e STRATA_SHARED_KV_POOL=1 \
  -e STRATA_PREFIX_COW=1 \
  -e STRATA_SHARED_KV_CELLS=131072 \
  -e STRATA_BATCH_DF2=0 \
  -e STRATA_GRAPH_PRIO=1 \
  -e STRATA_LFUSE_PAIR=0 \
  -e STRATA_ADMIT_MERGE_FIRST=1 \
  -e STRATA_BATCH_SELF_COMMIT=1 \
  -e STRATA_SLOT_COPY_DIRECT=1 \
  -e STRATA_SLOT_COPY_BATCHSYNC=1 \
  -e STRATA_QSA_SLOTS=1 \
  "${AUTH_ARGS[@]}" \
  strata:v0233-rtx30-sm86 \
  taskset -c "${CCX_CORES}" /opt/strata/terminal/python/bin/python3 \
    /opt/strata/terminal/serve/server.py \
    --engine strata \
    --config /models/wave2_strata_v0233_b8_32k.json \
    --host 0.0.0.0 \
    --port "${PORT}"

echo "Started strata-qwen4-w2 on http://127.0.0.1:${PORT}/v1 (8x 32K slots, 128K Shared KV + CoW, pf4096, mlock PLE, 10,240/10,240 GPU experts)"
