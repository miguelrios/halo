#!/usr/bin/env bash
# Validate a local package and print the one Git operation the owner can run.
set -eu -o pipefail
mode=${1:-}
if [[ "$mode" != --draft && "$mode" != --release || ${2:-} != --kit || -z ${3:-} || $# != 3 ]]; then
    echo "Usage: bash MIGUEL-EXPORT-INKLING.sh --draft|--release --kit DIRECTORY" >&2
    exit 2
fi
kit=$(realpath "$3")
cd "$(dirname "$0")"
source_branch=repro/inkling-clean563
base=2ffbfc15639dc288163214618e17a2e76d63c1fa
tip=$(git rev-parse "refs/heads/$source_branch")
[[ $(git symbolic-ref --short HEAD) == "$source_branch" && $(git rev-parse HEAD) == "$tip" ]]
git merge-base --is-ancestor "$base" "$tip"
[[ -z $(git status --porcelain --untracked-files=no) ]]
objects=$(git rev-list --objects --no-object-names "$base..$tip")
for retired in 5973303029023a75d5cf280860af11fd723a120f 089e371d75bcb9b4db342369175a3c4f3cf1fd32 9e6282688c62b742b03cc4ea179a6f86bb13bd32 7c9c491a63c8d7ef08a9dcf90e52a98b6d06ad2d 15c2126f988aad8253c57089eeae9fded8ff2762; do
    if grep -Fxq "$retired" <<< "$objects"; then echo "Retired blob in release history: $retired" >&2; exit 1; fi
done
python recipe/inkling/train.py --verify
for component in model train; do (cd "$kit/$component" && sha256sum -c SHA256SUMS); done
for f in training.jsonl checks.jsonl manifest.json; do cmp "recipe/inkling/data/$f" "$kit/train/$f"; done
python - "$kit/model" <<'PY'
import hashlib,json,sys
from pathlib import Path
pins=json.loads(Path("recipe/inkling/evaluation/serving.json").read_bytes())["files"]
assert set(pins)=={"adapter_model.safetensors","adapter_config.json"}
for name,sha in pins.items():
    if hashlib.sha256((Path(sys.argv[1])/name).read_bytes()).hexdigest()!=sha:
        raise SystemExit("Adapter file disagrees with the scoring command: "+name)
PY
if [[ "$mode" == --release ]]; then
    (cd "$kit/eval-payload" && sha256sum -c SHA256SUMS)
    for file in competition/submission.yaml competition/SUBMISSION.md "$kit/model/README.md" "$kit/train/README.md" "$kit/eval-payload/README.md" "$kit/space/index.html"; do
        [[ -s "$file" ]]
        if grep -Eq 'FINAL-PENDING|REVISION-PENDING|POST-PENDING|COLD-PENDING' "$file"; then echo "Pending field in $file" >&2; exit 1; fi
    done
fi
printf 'Verified source %s at %s\n' "$source_branch" "$tip"
printf 'git push https://github.com/miguelrios/halo.git %s:refs/heads/ft-inkling-handover\n' "$tip"
