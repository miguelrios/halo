#!/usr/bin/env bash
set -euo pipefail
: "${HALO_SCRATCH:?Set HALO_SCRATCH to an existing writable directory large enough for Mini and its checkpoints}"
test -d "$HALO_SCRATCH"
root=$(git rev-parse --show-toplevel)
image=public.ecr.aws/whitecircle/halo:hopper-1.3.1@sha256:3defddf3fa00265119fd36cb1914f045ac9ea94c78027fb5acd050e0c30eb112
exec docker run --rm --gpus 'device=0' --ipc=host \
    -v "$root:/entry:ro" -v "$(realpath "$HALO_SCRATCH"):/scratch" \
    -e HF_HOME=/scratch/hf -e PYTHONDONTWRITEBYTECODE=1 -e WANDB_DISABLED=true \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --entrypoint bash "$image" -euc '
        cd /workspace
        git apply --check /entry/recipe/inkling/halo-pr-407.patch
        git apply /entry/recipe/inkling/halo-pr-407.patch
        exec python /entry/recipe/inkling/train.py --out /scratch/inkling-fit
    '
