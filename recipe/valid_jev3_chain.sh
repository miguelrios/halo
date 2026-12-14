# VALID-JEV-3 from the stock base, as one command: the zero-GPU verifier (recipe/valid_jev3.py), then
# `run_stage.py order valid-jev3`: stage 1 (Halo's SFT on DOSE3 v3.2, last assistant turn only), its merge, the JEV-3c
# Brier fit on that merge (modal_launch/brier_local.py with recipe/qwen3.8-27b/vj3_fit.json), its merge. Run it from
# the root of a Halo checkout at the base commit with this overlay, after `whitehalo setup` (recipe/README.md), on one
# node with 2 Hopper GPUs:
#
#     HALO_SCRATCH=/path/to/large/volume bash recipe/valid_jev3_chain.sh
#
# Every stage runs on the stock public images compose.env pins by digest and installs nothing (each stage's first
# command is recipe/gated_backward_check.py). The merged checkpoint ends at $HALO_SCRATCH/qwen3.8-27b/merged-vj3.
#
# It runs as recipe/ba4_chain.sh does. On a host with docker, each command runs in the compose `training` service
# (docker-compose.vllm.yml, the image compose.env pins). Inside the Halo image itself (no docker, and `import halo`
# works), it runs the same commands directly, with the environment that service would set: CUDA_VISIBLE_DEVICES from
# TRAINER_CUDA_DEVICES, HALO_DATA_ROOT=$HALO_SCRATCH, TMPDIR under it, and the service's NCCL settings.
# VALID_JEV3_CHAIN_MODE=host or =image overrides the detection; with neither docker nor an importable Halo it refuses.
#
# It stops at the first command that fails, with that command's exit code, and says which. It is idempotent: a stage
# that finishes writes $HALO_SCRATCH/valid-jev3-chain/<n>-<stage>.done (the commit and the stage's last output line),
# and a rerun skips every stage with a stamp and starts at the first one without. Stamps written at another commit
# refuse the run: remove $HALO_SCRATCH/valid-jev3-chain to start over. The verifier runs every time; it needs no GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${HALO_SCRATCH:?set HALO_SCRATCH to a large host volume (the base download, two merges and their checkpoints: about 250 GB)}"
STAMPS="$HALO_SCRATCH/valid-jev3-chain"
mkdir -p "$HALO_SCRATCH/tmp" "$STAMPS"
set -a
. recipe/qwen3.8-27b/compose.env
set +a
MODE=${VALID_JEV3_CHAIN_MODE:-}
if [ -z "$MODE" ]; then
  if command -v docker >/dev/null 2>&1; then MODE=host
  elif python3 -c "import halo" >/dev/null 2>&1; then MODE=image
  else MODE=none
  fi
fi
case "$MODE" in
  host) dc() { docker compose -f docker-compose.vllm.yml run --rm --no-deps training "$@"; } ;;
  image) dc() {  # what the compose training service sets, for a process already inside the image
      env CUDA_VISIBLE_DEVICES="$TRAINER_CUDA_DEVICES" HALO_DATA_ROOT="$HALO_SCRATCH" TMPDIR="$HALO_SCRATCH/tmp" \
        NCCL_DEBUG=WARN NCCL_IB_DISABLE=1 NCCL_NET=Socket NCCL_SOCKET_IFNAME="^docker,veth" "$@"; } ;;
  *) echo "valid_jev3_chain: FAIL: no docker on PATH and \`import halo\` fails: run it on a host with docker and the" \
       "checkout, or inside the Halo image (VALID_JEV3_CHAIN_MODE=host|image overrides the detection)" >&2; exit 1 ;;
esac
COMMIT=$(git rev-parse --verify --quiet HEAD^{commit} 2>/dev/null || echo "no-git")

fail() { echo "valid_jev3_chain: FAIL: $*" >&2; exit 1; }

for stamp in "$STAMPS"/*.done; do
  [ -e "$stamp" ] || continue
  first=$(head -n 1 "$stamp")
  [ "$first" = "commit $COMMIT" ] || fail "$stamp was written at ${first#commit } and this checkout is $COMMIT: remove $STAMPS to start over"
done

step() {  # step <n> <name> <command...>: run it unless its stamp exists; stamp it when it exits 0
  local n=$1 name=$2 stamp="$STAMPS/$1-$2.done" out rc
  shift 2
  if [ -e "$stamp" ]; then
    echo "valid_jev3_chain: $n $name: done at $COMMIT ($stamp), skipped"
    return 0
  fi
  echo "valid_jev3_chain: $n $name: $*"
  out="$STAMPS/$n-$name.log"
  set +e
  "$@" 2>&1 | tee "$out"
  rc=${PIPESTATUS[0]}
  set -e
  [ "$rc" -eq 0 ] || fail "$n $name exited $rc (its output: $out)"
  { echo "commit $COMMIT"; tail -n 1 "$out"; } > "$stamp.tmp" && mv "$stamp.tmp" "$stamp"
}

echo "valid_jev3_chain: mode $MODE; 0 verify: python3 recipe/valid_jev3.py verify (no GPU)"
dc python3 recipe/valid_jev3.py verify --receipt "$HALO_SCRATCH/valid-jev3-chain/valid-jev3-verify.json" \
  || fail "0 verify exited $? (receipt: $HALO_SCRATCH/valid-jev3-chain/valid-jev3-verify.json)"
step 1 vj3_sft dc python3 recipe/run_stage.py vj3_sft
step 2 merge_vj3_sft dc python3 recipe/run_stage.py merge --of vj3_sft
step 3 vj3_fit dc python3 recipe/run_stage.py vj3_fit
step 4 merge_vj3_fit dc python3 recipe/run_stage.py merge --of vj3_fit
echo "valid_jev3_chain: ok, VALID-JEV-3 merged at $HALO_SCRATCH/qwen3.8-27b/merged-vj3"
