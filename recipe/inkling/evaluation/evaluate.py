"""Score stock Mini and its static adapter in the same vLLM process, one sampling seed per job."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / k) for k in ("halo_env", "worlds", "bridge")]
import ink_meter
import ink_options as op
import ink_receipts
import ink_service as svc
from halo_env import backends, dataset, eval_command as ec, lite_eval

PINS = json.loads((HERE / "serving.json").read_bytes())
MODES = ("workflow", "code")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def verify_sources():
    inventory = json.loads((ROOT / "competition/evaluator-files.json").read_bytes())
    if len(inventory) != 85 or digest((HERE / "ink_openai.py").read_bytes()) != PINS["client"]:
        raise ValueError("Evaluator inventory or typed client changed")
    for name, pin in inventory.items():
        if digest((ROOT / name).read_bytes()) != pin:
            raise ValueError(f"Unexpected evaluator bytes in {name}")


def snapshot(ref, files, repo_type="model"):
    from huggingface_hub import snapshot_download
    repo, _, rev = ref.partition("@")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo) or not re.fullmatch(r"[0-9a-f]{40}", rev):
        raise ValueError("Use a public Hub ID and immutable 40-hex revision")
    path = Path(snapshot_download(repo_id=repo, revision=rev, repo_type=repo_type, token=False,
                                  allow_patterns=files))
    if path.name != rev:
        raise ValueError("Hub returned an unexpected revision")
    return path


def items(args):
    worlds = backends.load_worlds("halo_worlds")
    with backends.final_number_set():
        rows, _ = dataset.eval_rows_for(args, worlds, mode="compile", format=args.format, purpose="eval")
    return rows


def encoded(rows):
    return b"".join((json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
                    for row in rows)


def one(role, mode, block, seed, out, facts, api, ids, item_pin):
    spec, name, args, _ = op.options(role, mode, out, block, seed, facts)
    rows = items(args)
    if item_pin and digest(encoded(rows)) != item_pin:
        raise ValueError(f"{mode} generator differs from the published dataset")
    live = op.live(args)
    out.mkdir(parents=True, exist_ok=False)
    counts = svc.bind(api, op.BASE, args.model, ids)
    try:
        with ink_meter.audit(args, ids) as route:
            native = lite_eval.run(args)
    finally:
        svc.unbind()
    if route["identity_errors"]:
        raise ValueError("One or more requests used the wrong route")
    native["meta"].update(live)
    lite_eval.write_outputs(native, args.out, args.tag)
    structural = ink_receipts.structural(PINS["client"], 1, role, mode, spec, name, args, live)
    if structural["problems"]:
        raise ValueError(f"Structurally invalid pass: {structural['problems']}")
    stem = out / args.tag
    score = ec.score_final(spec, block, [stem], evalspec=ec._evalspec(), name=name)
    run = score["runs"][0]
    if not score["ok"] or run["unseen_n"] != 300:
        raise ValueError("Incomplete score")
    return dict(role=role, mode=mode, seed=seed, passed=run["unseen"], total=run["unseen_n"],
                paired_items=structural["items"], questions=dict(counts))


def load_dataset(ref):
    files = ["schedule.json", "items-workflow.jsonl", "items-code.jsonl", "SHA256SUMS"]
    folder = snapshot(ref, files, "dataset")
    schedule = json.loads((folder / files[0]).read_bytes())
    for mode in MODES:
        if digest((folder / f"items-{mode}.jsonl").read_bytes()) != schedule["item_sha256"][mode]:
            raise ValueError("Eval dataset digest mismatch")
    return schedule


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", required=True, help="org/model@immutable-revision")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--dataset", help="org/dataset@immutable-revision")
    group.add_argument("--block", type=int, help="a caller-selected final-set block")
    p.add_argument("--seed", type=int, required=True, help="independent inference seed")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--writer-effort", choices=["none"], required=True)
    p.add_argument("--typed-client", choices=["prefill_v1"], required=True)
    a = p.parse_args()
    if not __debug__ or a.seed < 0:
        raise ValueError("Requires verification assertions and a nonnegative sampling seed")
    verify_sources()
    schedule = load_dataset(a.dataset) if a.dataset else {"item_seed": a.block, "item_sha256": {}}
    block = schedule["item_seed"]
    if type(block) is not int or block not in ec.FINAL_BLOCKS:
        raise ValueError("Item seed must be an integer in the final-set range 900–999")
    base_ref = f"{svc.MINI}@{svc.REV}"
    base_inventory = json.loads((HERE / "base-inventory.json").read_bytes())
    assert (base_inventory["repo"], base_inventory["revision"]) == (svc.MINI, svc.REV)
    base = snapshot(base_ref, [f["path"] for f in base_inventory["files"]])
    for f in base_inventory["files"]:
        path = base / f["path"]
        if path.stat().st_size != f["size"]:
            raise ValueError(f"Unexpected base file size: {path.name}")
        alg = hashlib.sha256() if f["sha256"] else hashlib.sha1(f"blob {f['size']}\0".encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                alg.update(chunk)
        if alg.hexdigest() != (f["sha256"] or f["git_oid"]):
            raise ValueError(f"Unexpected base file bytes: {path.name}")
    adapter = snapshot(a.adapter, list(PINS["files"]))
    for directory, pins in [(base, PINS["config"]), (adapter, PINS["files"])]:
        for name, pin in pins.items():
            if digest((directory / name).read_bytes()) != pin:
                raise ValueError(f"Wrong release file: {name}")
    argv = list(PINS["argv"])
    argv[-1] = f"ink-adapter={adapter}"
    os.environ.update(ec.setup_node())
    if subprocess.check_output([os.environ["HALO_NODE"], "--version"], text=True).strip() != "v"+PINS["node"]:
        raise ValueError(f"Set AGENTRUN_NODE to Node {PINS['node']}")
    os.environ["HF_HUB_OFFLINE"] = "1"
    a.out.mkdir(parents=True, exist_ok=False)
    api = svc.client()
    results = []
    with ec.Server(argv, a.out / "server.log", port=8000, startup_timeout_s=1800) as server:
        version = server.get(server.root_url + "/version")["version"]
        ids = svc.preflight(api, op.BASE, base, list(op.NAMES.values()))
        order = PINS["order"]["odd" if a.seed % 2 else "even"]
        for mode in MODES:
            for role in order:
                facts = op.attest(base, argv, op.NAMES[role], base_ref if role=="stock" else a.adapter, version)
                results.append(one(role, mode, block, a.seed, a.out/role/mode, facts, api, ids,
                                   schedule["item_sha256"].get(mode)))
    if len({r["paired_items"] for r in results}) != 1:
        raise ValueError("Pairing failed across roles or modes")
    payload = json.dumps(dict(item_seed=block, sampling_seed=a.seed, results=results), indent=2)
    (a.out/"paired.json").write_text(payload+"\n")
    print(payload)


if __name__ == "__main__":
    main()
