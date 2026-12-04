#!/usr/bin/env bash
set -euo pipefail

# Builds strata:v0227-dflash2-sm86 from Niko1221/Strata v0.2.27 + CUDA DFlash2 & q4_lite PRs:
#   - Base:    117c554a84 (Strata v0.2.27)
#   - PR #7927: Qwen4-35B-A3B CUDA DFlash2, causal block attention, prefill block-input taps
#   - PR #7929: DFlash2 deferred tap span reset fix
#   - PR #7936: 256x8 router generalization + HC_PERSIST chunking for T>8
#   - PR #7916: q4_lite FFN entry + GRAPH_PRIO / LFUSE_PAIR overlap controls

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${1:-$SCRIPT_DIR/../Strata-src}"
IMAGE_TAG="${IMAGE_TAG:-strata:v0227-dflash2-sm86}"

if [ ! -d "$SRC_DIR/.git" ]; then
  git clone https://github.com/Niko1221/Strata.git "$SRC_DIR"
fi

cd "$SRC_DIR"
git fetch origin main
git checkout -B wave1-v0227-dflash2 117c554a849ee34b46be7055de552d32fb1aa2b1

for pr in 7927 7929 7936 7916; do
  git fetch origin "pull/${pr}/head:pr-${pr}"
  git merge --no-edit "pr-${pr}"
done

COMMIT="$(git rev-parse HEAD)"
cp -f tools/docker/Dockerfile.src.dockerignore "$SCRIPT_DIR/Dockerfile.sm86.dockerignore"

echo "Building ${IMAGE_TAG} from commit ${COMMIT} (sm_86, q4_lite, CUDA 12.8)..."
docker build -t "$IMAGE_TAG" \
  -f "$SCRIPT_DIR/Dockerfile.sm86" \
  --build-arg "STRATA_COMMIT=$COMMIT" \
  --build-arg "CUDA_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu24.04" \
  --build-arg "CUDA_ARCHITECTURES=86" \
  --build-arg "BUILD_HY4=0" \
  --build-arg "BUILD_INKLING=0" \
  --build-arg "BUILD_LING32=0" \
  --build-arg "BUILD_VISION=1" \
  .
