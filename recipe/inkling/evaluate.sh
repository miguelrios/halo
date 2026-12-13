#!/usr/bin/env bash
set -euo pipefail
: "${HALO_SCRATCH:?Set HALO_SCRATCH to a writable directory for the Hub cache and output}"
test -d "$HALO_SCRATCH"
root=$(git rev-parse --show-toplevel)
image=public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133-1.3.0@sha256:32b9c4ef43570bf342f979e51d1117df16c634713e8d3021097e896911c9c542
exec docker run --rm --gpus 'device=0' --ipc=host -v "$root:/entry:ro" \
    -v "$(realpath "$HALO_SCRATCH"):/scratch" -e HF_HOME=/scratch/hf -e XDG_CACHE_HOME=/scratch/cache \
    -e PYTHONDONTWRITEBYTECODE=1 --entrypoint python "$image" /entry/recipe/inkling/evaluation/evaluate.py "$@"
