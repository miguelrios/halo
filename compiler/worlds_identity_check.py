"""Are an eval's items the same worlds at two worlds commits? Hashes each item's instances at both.

    python compiler/worlds_identity_check.py --commits <a> <b> --out <json> <trajectories.jsonl> ...

For every item in the given eval trajectories (family, prompt seed and unseen seeds from each record), each instance is
built with `halo_worlds.get(family).sample(seed)` from `git archive <commit> worlds`, and its fingerprint (family, ask,
inputs, initial world, which every tool return reads from), request text, judge labels, initial snapshot and inputs are
hashed. The output lists every instance whose hashes differ between the commits.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
import io
import tempfile
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
HASH = r"""
import hashlib, json, sys
root, items = sys.argv[1:3]
sys.path.insert(0, root + "/worlds")
import halo_worlds
h = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()
res = {}
for fam, ps, unseen in json.load(open(items)):
    f = halo_worlds.get(fam)
    for seed in [ps, *unseen]:
        i = f.sample(seed)
        res[f"{fam}|{seed}"] = {"fingerprint": i.fingerprint, "request": h(i.request), "labels": h(i._labels),
                                "world": h(i.initial_snapshot()), "inputs": h(i.inputs)}
print(json.dumps(res))
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--commits", nargs=2, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("evals", nargs="+")
    args = ap.parse_args(argv)
    items = set()
    for f in args.evals:
        for line in Path(f).read_text().splitlines()[1:]:
            rec = json.loads(line)["record"]
            items.add(json.dumps([rec["family_id"], rec["prompt_seed"], rec["unseen_seeds"]]))
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "items.json").write_text(json.dumps([json.loads(x) for x in sorted(items)]))
        got = {}
        for c in args.commits:
            tree = Path(d) / c
            tree.mkdir()
            tar = subprocess.run(["git", "-C", str(WORK), "archive", c, "worlds"], capture_output=True, check=True).stdout
            with tarfile.open(fileobj=io.BytesIO(tar)) as t:
                t.extractall(tree, filter="data")
            p = subprocess.run([sys.executable, "-I", "-c", HASH, str(tree), str(Path(d) / "items.json")],
                               capture_output=True, text=True, check=True, cwd=d)
            got[c] = json.loads(p.stdout)
    a, b = (got[c] for c in args.commits)
    differ = {k: [f for f in a[k] if a[k][f] != b[k][f]] for k in a if a[k] != b[k]}
    out = {"commits": args.commits, "evals": [Path(f).name for f in args.evals], "items": len(items), "instances": len(a),
           "instances_that_differ": differ}
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "evals"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
