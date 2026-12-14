#!/bin/bash
# Bundle the AgentRun host (packages/dsl/dist/cli.js, typebox inlined) into agentrun_bridge/vendor/ from a built
# AgentRun checkout: plain files, no node_modules, no symlinks, each well under 10 MB.
#   scripts/vendor_host.sh <agentrun checkout with packages/dsl/dist built>
# Or copy an already-built pin byte for byte (dist/cli.mjs, schema/, package.json), so the vendored host has the pin's
# sha256 and tests pinned to it run instead of skipping; licenses and the typebox version come from the commit:
#   scripts/vendor_host.sh --prebuilt <pin folder> <agentrun git repo> <commit>
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
out="$here/agentrun_bridge/vendor"
if [[ ${1:-} == --prebuilt ]]; then
  pin=$(cd "${2:?usage: vendor_host.sh --prebuilt <pin folder> <agentrun git repo> <commit>}" && pwd)
  repo=${3:?agentrun git repo}
  commit=$(git -C "$repo" rev-parse --verify "${4:?commit}^{commit}")
  test -f "$pin/dist/cli.mjs" -a -f "$pin/schema/workflow.schema.json" -a -f "$pin/package.json" || { echo "$pin is not a pin folder" >&2; exit 1; }
  if grep -qE '^// \.\./' "$pin/dist/cli.mjs" || grep -qE '/(home|Users)/[^/]+/' "$pin/dist/cli.mjs"; then
    echo "the pin names paths outside its checkout" >&2; exit 1
  fi
  rm -rf "$out"
  mkdir -p "$out/bin" "$out/schema"
  cp "$pin/dist/cli.mjs" "$out/bin/agentrun-host.mjs"
  cp "$pin/schema/workflow.schema.json" "$out/schema/"
  git -C "$repo" show "$commit:LICENSE" > "$out/LICENSE"
  git -C "$repo" show "$commit:NOTICE" > "$out/NOTICE"
  version=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["version"])' "$pin/package.json")
  typebox=$(git -C "$repo" show "$commit:pnpm-lock.yaml" | sed -n 's/^  typebox@\([0-9.]*\):$/\1/p' | head -1)
  [[ -n $typebox ]] || { echo "no typebox version in the lockfile at $commit" >&2; exit 1; }
  # typebox's MIT license is not in the repository; keep the copy already vendored (the version is checked above).
  git -C "$here" show HEAD:./agentrun_bridge/vendor/LICENSE.typebox > "$out/LICENSE.typebox"
else
src=$(cd "${1:?usage: vendor_host.sh <agentrun checkout>}" && pwd)
test -f "$src/packages/dsl/dist/cli.js" || { echo "build packages/dsl first (dist/cli.js missing)" >&2; exit 1; }
rm -rf "$out"
mkdir -p "$out/bin" "$out/schema"
# The package's engines floor (">=X.Y.Z"), enforced by the bundle itself before anything loads.
floor=$(node -p "require('$src/packages/dsl/package.json').engines.node.replace(/^>=/, '')")
[[ $floor =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "engines.node is not >=X.Y.Z: $floor" >&2; exit 1; }
banner="{const w=[${floor//./,}],h=process.versions.node.split('.').map(Number);for(let i=0;i<3;i++){if(h[i]>w[i])break;if(h[i]<w[i]){process.stderr.write('agentrun host needs Node >= $floor, not '+process.versions.node+'\\n');process.exit(1)}}}"
# Run from the checkout so esbuild's per-module comments name repository paths, never this machine's.
(cd "$src" && node_modules/.bin/esbuild packages/dsl/dist/cli.js --bundle --platform=node --format=esm --target=node24 \
  --legal-comments=eof --log-level=warning --banner:js="$banner" --outfile="$out/bin/agentrun-host.mjs")
if grep -qE '^// \.\./' "$out/bin/agentrun-host.mjs" || grep -qF "$src" "$out/bin/agentrun-host.mjs"; then
  echo "the bundle names paths outside the checkout" >&2; exit 1
fi
# workflow-shape.js requires ../schema/workflow.schema.json beside the bundle at load time.
cp "$src/packages/dsl/schema/workflow.schema.json" "$out/schema/"
cp "$src/LICENSE" "$out/LICENSE"
cp "$src/NOTICE" "$out/NOTICE"
cp "$src/node_modules/typebox/license" "$out/LICENSE.typebox" 2>/dev/null || cp "$src/node_modules/typebox/LICENSE" "$out/LICENSE.typebox"
commit=$(git -C "$src" rev-parse HEAD)
version=$(node -p "require('$src/packages/dsl/package.json').version")
typebox=$(node -p "require('$src/node_modules/typebox/package.json').version")
fi
python3 - "$out" "$commit" "$version" "$typebox" <<'PY'
import hashlib, json, sys
from pathlib import Path
out, commit, version, typebox = sys.argv[1:]
files = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(out).rglob("*")) if p.is_file()}
Path(out, "SOURCE.json").write_text(json.dumps({"repository": "https://github.com/Parcha-ai/agentrun", "commit": commit,
    "package": f"@parcha/agentrun-dsl@{version}", "bundled": ["typebox@" + typebox], "files": files}, indent=2) + "\n")
PY
du -sh "$out"
