"""Materialize the accepted public dataset from its recorded block, after final execution."""
import argparse
import hashlib
import json
from pathlib import Path

from evaluate import MODES, PINS, ec, items, encoded, verify_sources
from halo_env import eval as he


def build(out, item_seed):
    if item_seed not in ec.FINAL_BLOCKS:
        raise ValueError("Expected a final-set item seed")
    verify_sources()
    spec = ec.load_spec()
    out.mkdir(parents=True, exist_ok=False)
    pins = {}
    for mode in MODES:
        name = ec.spec_eval(spec, ec.HEADLINE_EVAL, mode)
        parsed = he.parse_args(["--base_url", "http://127.0.0.1:8000/v1", *spec["evals"][name]["argv"]])
        parsed.seed = item_seed
        raw = encoded(items(parsed))
        (out/f"items-{mode}.jsonl").write_bytes(raw)
        pins[mode] = hashlib.sha256(raw).hexdigest()
    schedule = dict(item_seed=item_seed, sampling_seeds=PINS["sampling_seeds"], item_sha256=pins)
    (out/"schedule.json").write_text(json.dumps(schedule, indent=2)+"\n")
    names = ["schedule.json", *(f"items-{mode}.jsonl" for mode in MODES)]
    (out/"SHA256SUMS").write_text("".join(f"{hashlib.sha256((out/name).read_bytes()).hexdigest()}  {name}\n"
                                         for name in names))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--accepted-block", required=True, type=int)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    build(a.out, a.accepted_block)
