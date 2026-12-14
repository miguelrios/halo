"""The clean Brier rows rebuilt on CPU: ``recipe/qwen3.8-27b/brier/v1.rows.jsonl`` (sha256 4cceb4a0...), 594 items at
2,415 rotation rows, then DOSE3's 277 rows for retention, 2,692 rows in all.

The clean rows were built by ``recipe/clean_rows.py build`` (the builder below with its pins swapped, the held-out-bank
guards, the bank-text guard and the defect guard) from the clean labels (``ORIGINAL_SOURCE``, da9ff6ae..., 1,191 rows,
kept in the work repository and not shipped). The shipped labels (``SHIPPED_SOURCE``, 594 rows) withhold every row that
build left out, so the rebuild here needs none of those guards: the committed manifest's ids stand in for them. The
notes below describe BA4's own build (702de78b, from the 1017 bank), which this one follows step for step.

    python3 recipe/ba4.py rows --out DIR [--guards manifest|live]    # the entry point; ba4.py verify runs it too

The builder is ``modal_launch/brier_rows.py`` (commit a4bb3f8d, unchanged since), run here as it ran. Its inputs:

- ``worlds/judge_rows/judge-labels.jsonl``: the judge requests on train seeds 400,000 to 400,099, each with the
  halo_worlds generator's label. The original build read all 1,200 (sha256 e353aadf..., which the committed manifest
  records); ``worlds/tools/judge_rows.py build`` makes that file from the SFT rows (0823e283...) with no model call. The
  copy that ships is :data:`SHIPPED_SOURCE`, 611 rows (sha256 fb538f65...): the 589 rows our test-bank guards flag are
  withheld, so their text is not published (the 588 items the original build dropped, ``left_out.guard_ids``, and one
  yes/no row, :data:`WITHHELD_YES_NO`). No kept item came from a withheld row, so the rows rebuild byte for byte;
  ``recipe/judge_labels_withhold.py`` makes the shipped copy from the original by sha256.
- ``recipe/qwen3.8-27b/data/dose3/messages.jsonl`` (sha256 9be39ca7...), DOSE3's training file, copied unchanged.
- the bridge's judge request (``bridge/agentrun_bridge/openai.py``), which renders every rotation.

No model is called and nothing is sampled: the build is pure Python. Two builds are byte-equal.

**Guards.** The original build drops every item that any of r4dose.guard's three checks flags (588 of the 1,193
choice items: 576 on r4bank's held-out procedures, 23 sharing text with r5bank's bank, some both). Those checks read
our held-out banks (``results/r4bank/manifest.json``, ``results/r5bank/manifest.json``), which are not published.

- ``--guards manifest`` (the default) takes the dropped ids from the committed manifest
  (``recipe/qwen3.8-27b/brier/v1.rows-manifest.json``, sha256 pinned below, ``left_out.guard_ids``) and checks
  everything else: the source pins, the parse and byte-equal re-render of every request, the rotations, the retention
  file, the order and the bytes. It cannot recheck why an id was dropped: that needs the banks.
- ``--guards live`` runs the three checks, as the original build did, and needs the two bank manifests.

:func:`rebuild` returns the bytes, the rebuilt manifest and a receipt; ``recipe/ba4.py`` holds the rows pin and decides.
The receipt lists every field where the rebuilt manifest differs from the committed one, leaving out only what the mode
does not recompute (``manifest`` mode: ``guards`` and ``left_out.guard_by_check``, which only the live checks produce;
``live`` mode: ``left_out.guard_by_check``, whose per-check counts were taken on the withheld rows).

The upstream source rebuilds too, with Node 22.19+ and the codemode host (no model call; the bridge's fake judge
server on loopback is the only socket):

    PYTHONPATH=worlds:halo_env:bridge python3 worlds/tools/judge_rows.py build \\
        --rows halo_env/data/sft-q3b-js-train6h/messages.jsonl --out DIR --seeds 100 --reproduce_record    # e353aadf

(the SFT rows sit gzipped in the work tree: unpack ``messages.jsonl.gz`` beside itself first and check sha256 0823e283;
the published fork does not carry them, so there the labels rebuild stops at that check). That gives the original
1,200 rows (e353aadf); ``recipe/judge_labels_withhold.py`` then makes the shipped 611 (fb538f65).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
ROWS_PATH = "recipe/qwen3.8-27b/brier/v1.rows.jsonl"
MANIFEST = {"path": "recipe/qwen3.8-27b/brier/v1.rows-manifest.json",
            "sha256": "84844faad2bb8d92200684afad13062ddbfd60c1a3f918fbd9cde730e61dd60e"}
BUILDER = "modal_launch/brier_rows.py"
GUARD_KEY = "committed_guard_ids"
NOT_RECOMPUTED = {"manifest": ("guards", "left_out.guard_by_check"), "live": ("left_out.guard_by_check",)}
# The source as the original build read it (the committed manifest's ``source``) and as it ships: the rows our test-bank
# guards flag are withheld from the shipped copy (the original's guard ids plus one yes/no row the guards flag).
ORIGINAL_SOURCE = {"path": "results/clean-step2/labels/judge-labels.jsonl",
                   "sha256": "da9ff6aee2b1006665fc0ff44849ac51d5c7b1101808178ca3647048856c118f", "rows": 1191}
SHIPPED_SOURCE = {"path": "worlds/judge_rows/judge-labels.jsonl",
                  "sha256": "b6b0fe2d6a194f4714573ba251bf263e2931aa934c46c95e86315dfd4f373b79", "rows": 594}
WITHHELD_YES_NO: tuple[str, ...] = ()  # the clean label file holds no yes/no row


class Refused(SystemExit):
    """The rebuild stops: nothing is written."""


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def builder():
    """modal_launch/brier_rows.py by path (recipe/ has its own judge_rows; the builder loads worlds' by path)."""
    mod = sys.modules.get("brier_rows")
    if mod is None:
        spec = importlib.util.spec_from_file_location("brier_rows", WORK / BUILDER)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    return mod


def committed_manifest(path: Path | None = None) -> dict:
    raw = (path or WORK / MANIFEST["path"]).read_bytes()
    if sha256(raw) != MANIFEST["sha256"]:
        raise Refused(f"{MANIFEST['path']} is not sha256 {MANIFEST['sha256']}")
    return json.loads(raw)


class ManifestGuards:
    """The original build's guard decisions, read from its committed manifest: an item whose id is in
    ``left_out.guard_ids`` conflicts (as stored and at every rotation, ``<id>/r<k>``); nothing else does. Same
    interface as brier_rows.Guards."""

    def __init__(self, manifest: dict):
        self.ids = frozenset(manifest["left_out"]["guard_ids"])
        if len(self.ids) != len(manifest["left_out"]["guard_ids"]) or len(self.ids) != manifest["left_out"]["guard"]:
            raise Refused("the committed manifest's guard_ids are not its guard count of distinct ids")

    @staticmethod
    def item_id(row_id: str) -> str:
        head, _, tail = row_id.rpartition("/")
        return head if head and tail[:1] == "r" and tail[1:].isdigit() else row_id

    def conflicts(self, rows, path=None) -> dict[str, list[str]]:
        where = f"{path}: " if path else ""
        return {GUARD_KEY: [f"{where}{r['id']}" for r in rows if self.item_id(r["id"]) in self.ids]}

    def record(self) -> dict:
        return {"from": MANIFEST["path"], "manifest_sha256": MANIFEST["sha256"], "guard_ids": len(self.ids)}


def dotted(d: dict, key: str):
    for k in key.split("."):
        d = d[k]
    return d


def compare(built: dict, committed: dict, skip: tuple[str, ...]) -> list[str]:
    """Fields of the rebuilt manifest that differ from the committed one, ``skip`` left out."""
    def strip(m: dict) -> dict:
        m = json.loads(json.dumps(m))
        for key in skip:
            *head, last = key.split(".")
            dotted(m, ".".join(head)).pop(last) if head else m.pop(last)
        return m

    a, b = strip(built), strip(committed)
    out = [k for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
    for k in ("left_out", "items"):
        if k in out and isinstance(a.get(k), dict) and isinstance(b.get(k), dict):
            out.remove(k)
            out += [f"{k}.{s}" for s in sorted(set(a[k]) | set(b[k])) if a[k].get(s) != b[k].get(s)]
    return out


def rebuild(mode: str = "manifest") -> tuple[bytes, dict, dict]:
    """(rows, rebuilt manifest, receipt), or Refused."""
    br = builder()
    committed = committed_manifest()
    if mode == "manifest":
        guards = ManifestGuards(committed)
    elif mode == "live":
        guards = br.Guards()
    else:
        raise Refused(f"no guards mode {mode!r}")
    if committed["source"] != ORIGINAL_SOURCE:
        raise Refused(f"the committed manifest's source is not the original {ORIGINAL_SOURCE['sha256'][:8]}")
    withheld = set(committed["left_out"]["guard_ids"]) | set(WITHHELD_YES_NO)
    if SHIPPED_SOURCE["rows"] + len(withheld) != ORIGINAL_SOURCE["rows"]:
        raise Refused(f"{SHIPPED_SOURCE['rows']} shipped rows and {len(withheld)} withheld ids are not the original "
                      f"{ORIGINAL_SOURCE['rows']}: the committed guard ids are not the withheld rows")
    original, br.SOURCE = br.SOURCE, SHIPPED_SOURCE
    try:
        data, manifest = br.build(guards=guards)
    finally:
        br.SOURCE = original
    shipped_ids = {json.loads(line)["id"] for line in (WORK / SHIPPED_SOURCE["path"]).read_bytes().splitlines() if line}
    if shipped_ids & withheld:
        raise Refused(f"{len(shipped_ids & withheld)} withheld rows are in the shipped source")
    if manifest["left_out"]["guard_ids"]:
        raise Refused(f"{len(manifest['left_out']['guard_ids'])} shipped rows conflict: {manifest['left_out']['guard_ids'][:3]}")
    # the manifest of the original build: its source, and the withheld rows counted where that build counted them
    manifest = json.loads(json.dumps(manifest))
    manifest["source"] = dict(ORIGINAL_SOURCE)
    manifest["left_out"]["yes_no"] += len(WITHHELD_YES_NO)
    manifest["left_out"]["guard"] = len(committed["left_out"]["guard_ids"])
    manifest["left_out"]["guard_ids"] = sorted(committed["left_out"]["guard_ids"])
    manifest["left_out"]["guard_by_check"] = {GUARD_KEY: len(committed["left_out"]["guard_ids"])}
    if "writer" in committed:  # the clean build records the bank's writer (recipe/clean_rows.py build); so does this one
        from halo_worlds import bank

        w = bank.writer()
        manifest["writer"] = {"bank": w, "model": bank.WRITERS[w]["model"], "file": bank.file_name(w)}
    diff = compare(manifest, committed, NOT_RECOMPUTED[mode])
    n_rows = data.count(b"\n")
    items, ret = br.read_rows(data)
    item_rows = sum(len(it["rows"]) for it in items)
    if len(ret) != manifest["retention"]["kept"]:
        raise Refused(f"{len(ret)} retention rows in the file, {manifest['retention']['kept']} in the manifest")
    receipt = {
        "rows": {"path": ROWS_PATH, "sha256": sha256(data), "bytes": len(data), "lines": n_rows,
                 "item_lines": manifest["items"]["kept"], "rotation_rows": item_rows,
                 "retention_rows": manifest["retention"]["kept"],
                 "training_rows": item_rows + manifest["retention"]["kept"]},
        "guards": {"mode": mode, **guards.record()} if mode == "manifest" else {"mode": mode},
        "manifest": {"committed": MANIFEST, "differs": diff, "not_recomputed": list(NOT_RECOMPUTED[mode])},
        "builder": BUILDER, "builder_sha256": sha256((WORK / BUILDER).read_bytes()),
        "inputs": [manifest["source"], {k: manifest["retention"][k] for k in ("path", "sha256", "rows")}],
        "source": {"original": ORIGINAL_SOURCE, "shipped": SHIPPED_SOURCE, "withheld_rows": len(withheld),
                   "withheld_guard_ids": len(committed["left_out"]["guard_ids"]), "withheld_yes_no": len(WITHHELD_YES_NO)},
        "model_calls": 0,
    }
    return data, manifest, receipt

