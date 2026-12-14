"""The CW training rows, indexed, and the practice review draw.

    python -m halo_env.cw_rows index --out competition/cw-rows.json
    python -m halo_env.cw_rows practice --index competition/cw-rows.json --out competition/cw-practice-100.json

``index`` reads each input as a committed blob (``git show <commit>:<path>``), refuses any whose sha256 is not its pin,
and writes one record per row of the 311-row SFT file (sha256 5d4a6701...), in file order: the row's sha256, its kind
(``replay``: a general prompt from a public dataset that stock Qwen answered; ``script``: a b-min target, a workflow
script stock Qwen wrote and the sandbox ran), its side of the trainer's 307/4 split, the sha256 of each turn, and where
its prompt and its assistant turn came from. It refuses, writing nothing, unless the file is the replay rows followed by
the kept scripts byte for byte, every id is unique and parses, every replay user turn is its source prompt's, every
script's system and user turns and reply are its target's (the reply also by the target's reply_sha256), and the four
test ids are rows of the file. No row text is copied into the index.

``practice`` draws the reproducible 100-row review: ids sorted by the sha256 of the UTF-8 ``cw-r0540-review-v1|<id>``,
then by id; the first 100. Its ids sha256 is over the drawn ids, one per line, each ending in LF. Graders can draw their
own 100.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_ID = re.compile(r"bmin/(?P<family>[^/]+)/(?P<seed>\d+)#(?P<subseed>\d+)")
REPLAY_ID = re.compile(r"replay320/[\w/]+")
KINDS = {"self-replay": "replay", "bmin-self": "script"}
PRACTICE_SALT = "cw-r0540-review-v1"
PRACTICE_N = 100
# Each input as committed: commit, path, sha256 of the file's bytes.
INPUTS = {
    "rows": ("c205c2323b61898c364fa983e5fba2427089b4b4", "recipe/qwen3.8-27b/data/r4-dose/messages.jsonl",
             "5d4a6701cca81e1b18d46a1ebc3b699008e8d05485ed52c4186f789b298553b0"),
    "replay_rows": ("3e2c1c08a755559c08f61abe9c3038048dfb7f5d", "recipe/qwen3.8-27b/data/replay-280.messages.jsonl",
                    "b2046acab55e6e97d23594973a2cab3eaba03314a4322513ce4bc0fe6afe84f7"),
    "kept_scripts": ("c205c2323b61898c364fa983e5fba2427089b4b4", "recipe/qwen3.8-27b/data/r4-dose/scripts.jsonl",
                     "747061ad247f5ebd974e9bfda593f58512f761101dadbd6369e6845a587f617d"),
    "replay_receipt": ("3e2c1c08a755559c08f61abe9c3038048dfb7f5d", "recipe/qwen3.8-27b/data/replay-280.json",
                       "8be6aff19b669c8d5e2c31dbee20f30255d135058bbe56bbc0b0af0fe31bcd23"),
    "prompts": ("3e2c1c08a755559c08f61abe9c3038048dfb7f5d", "recipe/qwen3.8-27b/data/replay-prompts.jsonl",
                "00b8dfde2cca78c523e85f1be9c77725e3049cfec6f52994d237fdd5b82dfeec"),
    "selection": ("9b51bf0e48a8c0b5728121e3cc587f553a40de49", "results/r4harvest/bmin-harvest-select/selection.json",
                  "e6044cd649fb470613f12d5b4860e1737a299d9306c91017245318f728c5cded"),
    "targets": ("9b51bf0e48a8c0b5728121e3cc587f553a40de49", "results/r4harvest/bmin-harvest-select/targets.jsonl",
                "a5db4ecd351b811a31b194a79c78175342421031720b36844863343f65056a74"),
    "sft": ("ad27605039e23a011cd48200673526c980e5384c",
            "results/bakeoff/Qwen-Qwen3.8-27B/rung4-dose/sft_r4__20261203-025104-rung4-dose-Qwen3.8-27B.json",
            "1f605b891da3f0dc4e094fb59db9f86412b64871b6ec50a9add95bafaf90f7e0"),
}  # fmt: skip


class RowsRefused(SystemExit):
    pass


def _sha(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def read_inputs(repo: Path = ROOT, inputs: dict[str, tuple[str, str, str]] = INPUTS) -> dict[str, bytes]:
    """Each input's committed bytes, refused unless they hash to the pin."""
    out = {}
    for name, (commit, path, pin) in inputs.items():
        run = subprocess.run(["git", "-C", str(repo), "show", f"{commit}:{path}"], capture_output=True)
        if run.returncode:
            raise RowsRefused(f"{name}: {commit[:12]}:{path} is not readable ({run.stderr.decode().strip()})")
        if _sha(run.stdout) != pin:
            raise RowsRefused(f"{name}: {commit[:12]}:{path} is sha256 {_sha(run.stdout)}, not the pinned {pin}")
        out[name] = run.stdout
    return out


def _turn(row: dict[str, Any], role: str) -> str:
    turns = [m["content"] for m in row["messages"] if m["role"] == role]
    if len(turns) != 1:
        raise RowsRefused(f"{row['id']}: {len(turns)} {role} turns, not 1")
    return turns[0]


def build_index(blobs: dict[str, bytes]) -> dict[str, Any]:
    """The index of the rows file in ``blobs['rows']``, joined to its sources; refused on any disagreement."""
    lines = blobs["rows"].splitlines()
    if blobs["rows"] != blobs["replay_rows"] + blobs["kept_scripts"]:
        raise RowsRefused("the rows file is not the replay rows followed by the kept scripts, byte for byte")
    rows = [json.loads(line) for line in lines]
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise RowsRefused(f"{len(ids) - len(set(ids))} repeated ids")
    prompts = {p["id"]: p for p in map(json.loads, blobs["prompts"].splitlines())}
    targets = {}
    for t in map(json.loads, blobs["targets"].splitlines()):
        targets[(t["prompt_id"], t["subseed"])] = t
    receipt = json.loads(blobs["replay_receipt"])
    selection = json.loads(blobs["selection"])
    split = json.loads(blobs["sft"])["split"]
    test = set(split["test_ids"])
    if not test <= set(ids) or len(test) != split["test_rows"] or len(ids) - len(test) != split["train_rows"]:
        raise RowsRefused(f"the trainer's split ({split['train_rows']}/{split['test_rows']}, test {sorted(test)}) is not "
                          f"a split of these {len(ids)} rows")  # fmt: skip
    replay_by = f"{receipt['model']}@{receipt['revision']}"
    script_by = selection["serving"]["weights"]
    out = []
    for n, (line, r) in enumerate(zip(lines, rows), 1):
        kind = KINDS.get(r.get("source"))
        user, assistant = _turn(r, "user"), _turn(r, "assistant")
        rec: dict[str, Any] = {"n": n, "id": r["id"], "kind": kind, "source": r.get("source"),
                               "side": "test" if r["id"] in test else "train", "row_sha256": _sha(line),
                               "user_sha256": _sha(user), "assistant_sha256": _sha(assistant)}  # fmt: skip
        if kind == "replay":
            p = prompts.get(r["id"]) if REPLAY_ID.fullmatch(r["id"]) else None
            if p is None:
                raise RowsRefused(f"{r['id']}: no source prompt")
            if _turn(p, "user") != user:
                raise RowsRefused(f"{r['id']}: the user turn is not its source prompt's")
            prov = p["provenance"]
            rec["origin"] = {"dataset": prov["dataset"], "config": prov["config"], "split": prov["split"],
                             "row_idx": prov["row_idx"], "license": prov["license"], "category": p["category"],
                             "source_id": p["source_id"]}  # fmt: skip
            rec["assistant_by"] = replay_by
        elif kind == "script":
            m = SCRIPT_ID.fullmatch(r["id"])
            t = targets.get((f"{m['family']}/{m['seed']}", int(m["subseed"]))) if m else None
            if t is None:
                raise RowsRefused(f"{r['id']}: no b-min target")
            if [(x["role"], x["content"]) for x in r["messages"][:-1]] != [(x["role"], x["content"]) for x in t["messages"]]:
                raise RowsRefused(f"{r['id']}: the system and user turns are not its target's")
            if r["messages"][-1]["role"] != "assistant" or assistant != t["reply"] or _sha(assistant) != t["reply_sha256"]:
                raise RowsRefused(f"{r['id']}: the reply is not its target's")
            rec["system_sha256"] = _sha(_turn(r, "system"))
            rec["origin"] = {"family": t["family_id"], "prompt_seed": t["prompt_seed"], "subseed": t["subseed"],
                             "procedure": t["procedure"], "app": t["app"], "target_record_sha256": t["record_sha256"],
                             "script_sha256": t["script_sha256"]}  # fmt: skip
            rec["assistant_by"] = script_by
        else:
            raise RowsRefused(f"{r['id']}: unknown source {r.get('source')!r}")
        out.append(rec)
    kinds = [r["kind"] for r in out]
    return {"about": "One record per row of the CW SFT file, in file order (halo_env/halo_env/cw_rows.py). Hashes are "
                     "sha256 of UTF-8 bytes; row_sha256 is the row's line without its LF. No row text is copied here.",
            "inputs": {k: {"commit": c, "path": p, "sha256": s} for k, (c, p, s) in INPUTS.items()},
            "counts": {"rows": len(out), "replay": kinds.count("replay"), "script": kinds.count("script"),
                       "train": len(out) - len(test), "test": len(test)},
            "rows": out}  # fmt: skip


def practice(ids: list[str], n: int = PRACTICE_N, salt: str = PRACTICE_SALT) -> list[str]:
    """The first ``n`` ids by sha256 of ``<salt>|<id>``, then by id."""
    return sorted(ids, key=lambda i: (_sha(f"{salt}|{i}"), i))[:n]


def ids_sha256(ids: list[str]) -> str:
    return _sha("".join(f"{i}\n" for i in ids))


def packet(index: dict[str, Any]) -> dict[str, Any]:
    by_id = {r["id"]: r for r in index["rows"]}
    drawn = practice(list(by_id))
    kinds = [by_id[i]["kind"] for i in drawn]
    return {"about": f"The practice review draw (halo_env/halo_env/cw_rows.py): ids sorted by sha256 of UTF-8 "
                     f"'{PRACTICE_SALT}|<id>', then id; the first {PRACTICE_N}. ids_sha256 is over the drawn ids, one per "
                     f"line, each ending in LF. The rows themselves are in the training file.",
            "rows_sha256": index["inputs"]["rows"]["sha256"], "n": len(drawn),
            "counts": {"replay": kinds.count("replay"), "script": kinds.count("script")},
            "ids_sha256": ids_sha256(drawn),
            "rows": [{"id": i, "kind": by_id[i]["kind"], "row_sha256": by_id[i]["row_sha256"]} for i in drawn]}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("index", help="index the rows from their committed inputs")
    i.add_argument("--out", required=True, type=Path)
    k = sub.add_parser("practice", help="draw the practice review from an index")
    k.add_argument("--index", required=True, type=Path)
    k.add_argument("--out", required=True, type=Path)
    a = p.parse_args(argv)
    if a.out.exists():
        raise RowsRefused(f"{a.out} exists; write a new file")
    doc = build_index(read_inputs()) if a.cmd == "index" else packet(json.loads(a.index.read_text()))
    a.out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(doc["counts"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
