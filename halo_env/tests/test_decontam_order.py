"""A decontamination hit list is in the order the hits appear in the text, whatever the interpreter's string hash
seed, so two builds of the same rows write the same manifest."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from halo_env.decontam import NgramIndex

ITEMS = [(f"bench/{i}", " ".join(f"w{i}x{j}" for j in range(15))) for i in range(8)]
TEXT = " filler ".join(ITEMS[i][1] for i in (5, 2, 7, 0, 3, 6, 1, 4))
WANT = [f"bench/{i}" for i in (5, 2, 7, 0, 3, 6, 1, 4)]

PROBE = """
import json, sys
from halo_env.decontam import NgramIndex
items, text = json.loads(sys.argv[1])
print(json.dumps(NgramIndex(n=13).add_all(items).hits(text)))
"""


def test_hits_follow_the_text_order():
    assert NgramIndex(n=13).add_all(ITEMS).hits(TEXT) == WANT


def test_hits_do_not_depend_on_the_hash_seed():
    root = Path(__file__).resolve().parents[1]
    outs = set()
    for seed in range(6):
        env = {**os.environ, "PYTHONHASHSEED": str(seed), "PYTHONPATH": str(root)}
        p = subprocess.run([sys.executable, "-c", PROBE, json.dumps([ITEMS, TEXT])], env=env, capture_output=True,
                           text=True, check=True, timeout=60)  # fmt: skip
        outs.add(p.stdout.strip())
    assert outs == {json.dumps(WANT)}
