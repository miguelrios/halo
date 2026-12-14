"""The b-min verify attempts file that bmin_select and gate_select read: a harvest's shard files joined in index order.

    python3 recipe/bmin_attempts.py --harvest results/r4harvest/bmin-harvest-clean --shards 32 \\
        --out results/r4harvest/bmin-harvest-clean.attempts.jsonl [--sha256 HEX]

Shards are read by exact name, ``verify.shard<i>of<n>.jsonl`` for i = 0..n-1 (index order, never name order), and
nothing in the harvest directory is listed. With ``--sha256`` the result must be those bytes (the base selection
records them as ``attempts_sha256``) or nothing is written."""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path


def join(harvest: Path, shards: int) -> bytes:
    parts = []
    for i in range(shards):
        p = Path(harvest) / f"verify.shard{i}of{shards}.jsonl"
        if not p.is_file():
            raise SystemExit(f"no shard {p.name} in {harvest}")
        parts.append(p.read_bytes())
    return b"".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--harvest", required=True, type=Path)
    ap.add_argument("--shards", required=True, type=int)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sha256", default=None)
    a = ap.parse_args(argv)
    data = join(a.harvest, a.shards)
    got = hashlib.sha256(data).hexdigest()
    if a.sha256 and got != a.sha256:
        raise SystemExit(f"the joined attempts are sha256 {got}, which is not sha256 {a.sha256}")
    a.out.write_bytes(data)
    print(got)
    return 0


if __name__ == "__main__":
    sys.exit(main())
