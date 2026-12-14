"""GATE-REVERIFY: the gated replies on their own draws, through halo_env.bmin_verify's own functions (design call A).

``prepare`` writes gate-input.json: for each base target the edit accepts, its draw and gated reply (sha256 before and
after, sites, script sha256 before and after), every refused draw with its reason, T and the edit's pins.
``recipe/gate_input.apply`` (stdlib only) rebuilds from it and rung 4's harvest files (results/r4harvest/
bmin-harvest-full/bmin-harvest-ss<k>.trajectories.jsonl) one trajectories file per subseed: the gated draws' first
assistant message replaced by the gated reply, every other line byte for byte. bmin_verify reads only the first
assistant message of a trajectory.

``run`` is ``bmin_verify.run`` on a list of draws instead of every (prompt, subseed): ``bmin_verify.load_runs`` binds
the files (format, worlds, purpose, sampling seed = subseed, one serving fact, the judge settings the runs name, every
manifest prompt present) and ``bmin_verify.verify_attempt`` writes each record, both unchanged.

    python3 recipe/gate_reverify.py prepare --base DIR --harvest DIR --out DIR      (writes gate-input.json)
    python3 recipe/gate_reverify.py verify --manifest M.json --trajectories 0=F0 1=F1 2=F2 3=F3 --keys keys.json \\
        --node_adapters openai --node_base_url URL --node_model NAME --node_extra_body JSON --out verify.jsonl [--shard i/n]

``keys.json`` is the list of ``<prompt id>#<subseed>`` to verify (gate-input.json's ``keys``); the trajectories files
are ``recipe/gate_input.apply`` of the harvest files and gate-input.json. Exit 0 written, 2 a mismatch
(nothing written).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

RECIPE = Path(__file__).resolve().parent
sys.path.insert(0, str(RECIPE))
import gate_edit as ge  # noqa: E402
import gate_input as gi  # noqa: E402

sys.path.insert(0, str(RECIPE.parent / "halo_env"))
from halo_env import backends, bmin_verify as bv  # noqa: E402
from halo_env import harvest_verify as hv  # noqa: E402



def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def prepare(base_targets: list[dict], harvest_dir: Path, t: float = ge.T) -> dict:
    """The gate input (``gate-input.json``'s body) and the files it rebuilds: {"input": {...}, "files": {subseed: text}}.
    The input holds T, the edit's pins, the harvest files' sha256, every gated draw (reply, sha256 before and after,
    sites, script sha256 before and after) and every refused draw with its reason."""
    import gate_select as gs  # here, not at the top: the remote verify image carries only what verify imports

    by_key = {f"{x['prompt_id']}#{x['subseed']}": x for x in base_targets}
    gated = gs.expected({"targets": by_key}, t)  # the R5BANK drops, then the edit: gate_select's own expectation
    harvest = {k: (Path(harvest_dir) / gi.HARVEST_FILE.format(k=k)).read_text(encoding="utf-8") for k in gi.SUBSEEDS}
    ok = {k: g for k, g in gated.items() if "refused" not in g}
    files = gi.apply(harvest, ok)
    inp = {"t": t, "version": ge.VERSION, "mjs_sha256": ge.MJS_SHA256, "route_sha256": ge.ROUTE_SHA256, "parser": ge.PARSER,
           "harvest_sha256": {str(k): gi.sha256(v) for k, v in harvest.items()},
           "keys": sorted(ok), "gated": ok,
           "refused": {k: g["refused"] for k, g in gated.items() if "refused" in g}}
    return {"input": inp, "files": files}


def run(manifest: dict, files: dict, keys: list[str], *, p_judge, core=None, shard: tuple[int, int] = (0, 1),
        **kw) -> list[dict]:
    serving, named, runs = bv.load_runs(manifest, files, getattr(p_judge, "settings", None))
    items = {i["id"]: i for i in manifest["items"]}
    core = core if core is not None else hv.make_core(worlds=manifest["worlds"])
    out = []
    for n, draw in enumerate(sorted(keys)):
        if n % shard[1] != shard[0]:
            continue
        pid, _, s = draw.rpartition("#")
        out.append(bv.verify_attempt(items[pid], runs[int(s)][pid], int(s), canon=manifest["canon_sha256"],
                                     serving=serving, p_judge=p_judge, core=core, run=named[int(s)], **kw))
    return out


def write_input(base_dir: Path, harvest_dir: Path, out: Path) -> dict:
    """``prepare`` on the base selection's targets; writes ``out``/gate-input.json and returns its facts."""
    body = (Path(base_dir) / "targets.jsonl").read_bytes()
    targets = [json.loads(line) for line in body.decode("utf-8").split("\n") if line.strip()]
    got = prepare(targets, harvest_dir)
    inp = {**got["input"], "base": {"targets_sha256": sha256(body),
                                     "selection_sha256": sha256((Path(base_dir) / "selection.json").read_bytes())}}
    text = json.dumps(inp, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "gate-input.json").write_text(text, encoding="utf-8")
    return {"gate_input_sha256": sha256(text.encode()), "keys": len(inp["keys"]), "refused": inp["refused"],
            "files_sha256": {str(k): gi.sha256(v) for k, v in got["files"].items()}}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prepare", help="write gate-input.json from the base selection and the harvest files")
    pr.add_argument("--base", required=True, type=Path)
    pr.add_argument("--harvest", required=True, type=Path)
    pr.add_argument("--out", required=True, type=Path)
    v = sub.add_parser("verify", help="bmin_verify's records for the listed draws")
    v.add_argument("--manifest", required=True)
    v.add_argument("--trajectories", required=True, nargs="+", metavar="SUBSEED=FILE")
    v.add_argument("--keys", required=True)
    v.add_argument("--node_adapters", required=True)
    v.add_argument("--node_base_url", default=None)
    v.add_argument("--node_model", default=None)
    v.add_argument("--node_extra_body", default=None)
    v.add_argument("--out", required=True)
    v.add_argument("--shard", default="0/1")
    a = p.parse_args(argv)
    if a.cmd == "prepare":
        print(json.dumps(write_input(a.base, a.harvest, a.out)))
        return 0
    files = {}
    for pair in a.trajectories:
        s, _, path = pair.partition("=")
        if not path or int(s) in files:
            p.error(f"--trajectories takes SUBSEED=FILE once per subseed, not {pair!r}")
        files[int(s)] = path
    i, _, n = a.shard.partition("/")
    if not 0 <= int(i) < int(n):
        p.error(f"--shard {a.shard}: i/n with 0 <= i < n")
    # the judge exactly as bmin_verify.main builds it
    kwargs = {"extra_body": json.loads(a.node_extra_body)} if a.node_extra_body and a.node_adapters in ("openai", "text-match") else {}
    run_node, run_judge = backends.load_node_adapters(a.node_adapters, base_url=a.node_base_url, model=a.node_model, **kwargs)
    judge = hv.FixedJudge(a.node_model or a.node_adapters, run_node, run_judge)
    judge.settings = bv.judge_settings(a.node_adapters, a.node_model, a.node_extra_body)
    try:
        records = run(json.loads(Path(a.manifest).read_text()), files, json.loads(Path(a.keys).read_text()),
                      p_judge=judge, shard=(int(i), int(n)))
    except (bv.Mismatch, hv.Refused) as exc:
        print(f"gate_reverify: {exc}", file=sys.stderr)
        return 2
    Path(a.out).write_text("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in records))
    infra = sum(any(w.get("status") == "infra_error" for j in ("p", "oracle") for w in r[j]["worlds"]) for r in records)
    print(json.dumps({"records": len(records), "with_infra_error": infra, "out": a.out}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
