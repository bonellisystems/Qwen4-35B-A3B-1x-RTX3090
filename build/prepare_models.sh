#!/usr/bin/env bash
set -euo pipefail

# End-to-end model download & Strata runtime packing for Qwen4-35B-A3B on 1x RTX 3090 (24 GB).
# Requires: huggingface-cli / hf (or pip install huggingface_hub) and Docker image strata:v0227-dflash2-sm86.
#
# Usage:
#   bash build/prepare_models.sh /path/to/models/Qwen4-35B-A3B-Strata

MODEL_DIR="${1:?Usage: prepare_models.sh <MODEL_DIR>}"
IMAGE_TAG="${IMAGE_TAG:-strata:v0227-dflash2-sm86}"
mkdir -p "$MODEL_DIR/UD-IQ4_XS" "$MODEL_DIR/MTP" "$MODEL_DIR/dflash2-src"

HF_BIN="${HF_BIN:-hf}"
command -v "$HF_BIN" >/dev/null 2>&1 || HF_BIN="huggingface-cli"

echo "[1/6] Downloading unsloth/Qwen4-35B-A3B-GGUF (UD-IQ4_XS, MTP Q8_0, mmproj-F16)..."
"$HF_BIN" download unsloth/Qwen4-35B-A3B-GGUF \
  UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  mmproj-F16.gguf \
  --local-dir "$MODEL_DIR"

echo "[2/6] Downloading RadixArk/Qwen4-35B-A3B-Dflash2..."
"$HF_BIN" download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir "$MODEL_DIR/dflash2-src"

PY="/opt/strata/terminal/python/bin/python3"
TOOLS="/opt/strata/terminal/tools"

echo "[3/6] Splitting trunk40 GGUF & building pack-trunk40..."
docker run --rm -v "$MODEL_DIR:/models" "$IMAGE_TAG" \
  "$PY" "$TOOLS/qwen4_split_gguf.py" \
    --gguf /models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
    --out  /models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf

docker run --rm -v "$MODEL_DIR:/models" "$IMAGE_TAG" \
  "$PY" "$TOOLS/pack_index.py" \
    --gguf /models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf \
    --out  /models/UD-IQ4_XS/pack-trunk40

echo "[4/6] Building 40x256 expert profile..."
docker run --rm -v "$MODEL_DIR:/models" "$IMAGE_TAG" \
  "$PY" "$TOOLS/qwen4_neutral_profile.py" /models/expert-profile-40x256.bin

echo "[5/6] Packing MTP runtime + 40.5K EN draft vocabulary (used by both DFlash2 & MTP)..."
docker run --rm -v "$MODEL_DIR:/models" "$IMAGE_TAG" \
  "$PY" "$TOOLS/qwen4_mtp_rt.py" \
    --gguf /models/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
    --pack /models/UD-IQ4_XS/pack-trunk40 \
    --out  /models/MTP/rt-q4_0-dvocab \
    --q4-experts --draft-vocab en

echo "[6/6] Packing CUDA DFlash2 drafters (Tier 1 q4sel 212 MiB + Tier 2 BF16-sel 387 MiB)..."
docker run --rm -v "$MODEL_DIR:/models" "$IMAGE_TAG" \
  "$PY" "$TOOLS/dflash2_pack.py" --q4_0-selector \
    /models/dflash2-src/config.json \
    /models/dflash2-src/model.safetensors \
    /models/qwen4-dflash2-q4_0-q4sel.pack

docker run --rm -v "$MODEL_DIR:/models" "$IMAGE_TAG" \
  "$PY" "$TOOLS/dflash2_pack.py" --q4_0 \
    /models/dflash2-src/config.json \
    /models/dflash2-src/model.safetensors \
    /models/qwen4-dflash2-q4_0.pack

echo "Done. All artifacts ready in $MODEL_DIR"
