"""Shot 6's training-row gate (CW-WCE-SELECTIVE, lead 12-06), counts only.

On the one rows file the fit trains:

- ``provenance_allowlist``: every row is one of three registered sources. A replay row is byte-equal (messages and
  tools) to the REPLAY-280 row of its id (b2046aca). A script row is byte-equal to the gate dose's script row of its id,
  and that id is in the dose record's ``scripts_kept`` (32cdb50e). A route row is a ``support.route_ticket`` row (a
  train-split family) whose prompt seed is in block 2's 2000..2059 and whose every seed is a training seed.
  Anything else is refused.
- ``bank_text``: ``halo_env.bank_gate.Gate`` hits in every message's text: 0.
- ``judged_text``: ``sft_build.judged_text_gate`` on the file passes.
- ``probe``: the GATE probe's 17 items (manifest 9ba1232f), rendered by ``train_manifest.rows`` and checked against
  their ``user_prompt_sha256``. Passes iff exact (user-turn sha256), seed (family, prompt seed) and world (family, any
  seed) overlaps are all 0. The near-duplicate, 13-gram and shared-run counts are recorded by relation as information:
  the probe picks one fresh prompt per training procedure on purpose, so a shared template is its design.
- ``fences``: bake_train's FRESH-BLOCK fence (``new_fit_problems``), the R5BANK guard (``r5bank_rows_problems``) and
  r4bank's rule (``sft_build.r4bank_conflicts``): 0 problems.

Nothing here prints or records an evaluation text: the overlap's example pairs and runs are dropped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

WORK = Path(__file__).resolve().parents[1]
REPLAY = "recipe/qwen3.8-27b/data/replay-280.messages.jsonl"
REPLAY_SHA256 = "b2046acab55e6e97d23594973a2cab3eaba03314a4322513ce4bc0fe6afe84f7"
SCRIPTS = "recipe/qwen3.8-27b/data/gate-dose/scripts.jsonl"
DOSE = "recipe/qwen3.8-27b/data/gate-dose/r4dose.json"
DOSE_SHA256 = "32cdb50e58bbe87523553eabac0561bddc96059244b6e65aa918791a5542f2b8"
PROBE = "results/lane-pareto/gate/probe/probe-manifest.json"
PROBE_SHA256 = "9ba1232f89a2"  # prefix; the full hash is checked against the committed blob's sha256
PROBE_N = 17
ROUTE_FAMILY = "support.route_ticket"
ROUTE_SEEDS = range(2000, 2060)  # lane-sync's v2 build, block 2 (lead 12-06)
SCRIPT_ID = re.compile(r"^bmin/(?P<family>[^/]+)/(?P<seed>\d+)#\d+$")
SECTIONS = ("provenance_allowlist", "bank_text", "judged_text", "probe", "fences")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def read_rows(path: Path) -> list[dict[str, Any]]:
    """The rows, split on "\\n" only (U+2028 sits raw in a row)."""
    return [json.loads(x) for x in Path(path).read_bytes().decode("utf-8").split("\n") if x.strip()]


def body(row: Mapping[str, Any]) -> str:
    """What the fit trains from a row: its messages and tools, canonical."""
    return json.dumps({"messages": row.get("messages"), "tools": row.get("tools")}, sort_keys=True, ensure_ascii=False)


def where(row: Mapping[str, Any]) -> tuple[str, int | None, list[int]]:
    """(family, prompt seed, unseen seeds). A route row names them; a script row's id does (``bmin/<family>/<seed>#k``);
    any other row is family ``replay`` with no seed (no halo family, so its overlaps count against other families)."""
    if row.get("family_id"):
        seed = row.get("prompt_seed")
        return row["family_id"], (int(seed) if seed is not None else None), [int(s) for s in row.get("unseen_seeds") or []]
    m = SCRIPT_ID.match(str(row.get("id", "")))
    if m:
        return m["family"], int(m["seed"]), []
    return "replay", None, []


def user_turns(row: Mapping[str, Any]) -> list[str]:
    return [m["content"] for m in row.get("messages") or [] if m.get("role") == "user" and isinstance(m.get("content"), str)]


# --- sections -------------------------------------------------------------------------------------------------------


def provenance(rows: list[Mapping[str, Any]], replay: list[Mapping[str, Any]], scripts: list[Mapping[str, Any]],
               kept: Iterable[str], family_split: Mapping[str, str], is_training_seed: Callable[[int], bool]) -> dict[str, Any]:  # fmt: skip
    """Each row's source, or why it is refused (module doc). A duplicate id is refused too."""
    replay_by = {r["id"]: body(r) for r in replay}
    kept = set(kept)
    script_by = {r["id"]: body(r) for r in scripts if r["id"] in kept}
    counts = {"replay": 0, "script": 0, "route": 0}
    refused, seen = [], set()
    for r in rows:
        rid = r.get("id")
        why = None
        if rid in seen:
            why = "duplicate id"
        elif rid in replay_by:
            why = None if body(r) == replay_by[rid] else "replay id, bytes differ from REPLAY-280"
            kind = "replay"
        elif rid in script_by:
            why = None if body(r) == script_by[rid] else "script id, bytes differ from the gate dose's script"
            kind = "script"
        else:
            kind = "route"
            fam, seed, unseen = where(r)
            if fam != ROUTE_FAMILY:
                why = f"not a registered source (family {fam})"
            elif family_split.get(fam) != "train":
                why = f"family split {family_split.get(fam)!r}, not train"
            elif seed not in ROUTE_SEEDS:
                why = f"prompt seed {seed} outside {ROUTE_SEEDS.start}..{ROUTE_SEEDS.stop - 1}"
            elif not all(is_training_seed(s) for s in (seed, *unseen)):
                why = "a seed that is not a training seed"
        seen.add(rid)
        if why:
            refused.append({"id": rid, "why": why})
        else:
            counts[kind] += 1
    return {"rows_checked": len(rows), **counts, "rows_refused": len(refused), "refused": refused[:20],
            "pass": bool(rows) and not refused}  # fmt: skip


def bank_text(rows: list[Mapping[str, Any]], gate: Any = None) -> dict[str, Any]:
    """Gate hits in every message's string content (system, user and assistant). 0 to pass, and the index must hold keys."""
    if gate is None:
        from halo_env.bank_gate import Gate

        gate = Gate()
    by_role: dict[str, int] = {}
    hits = []
    read = 0
    for r in rows:
        for m in r.get("messages") or []:
            if not isinstance(m.get("content"), str):
                continue
            read += 1
            found = gate.hits(m["content"])
            if found:
                by_role[m["role"]] = by_role.get(m["role"], 0) + 1
                hits.append({"id": r.get("id"), "role": m["role"], "where": sorted({gate.keys[k] for k in found})})
    keys = gate.summary().get("keys", 0)
    return {"messages_read": read, "keys": keys, "hits": len(hits), "by_role": by_role, "examples": hits[:20],
            "pass": keys > 0 and read > 0 and not hits}  # fmt: skip


def judged_text(path: Path, check: Any = None) -> dict[str, Any]:
    """sft_build.judged_text_gate, its record kept minus the per-source findings (counts stay)."""
    from halo_env import sft_build

    got = sft_build.judged_text_gate(path, check=check)
    return {"pass": got["pass"], "ok": got.get("ok"), "cases_by_kind": got.get("cases_by_kind"),
            "rows_written": got.get("rows_written"), "check_sha256": got.get("check_sha256"),
            "sources": [{"source": s.get("source"), "kind": s.get("kind"), "units": s.get("units"),
                         "cases": s.get("cases")} for s in got.get("sources", [])]}  # fmt: skip


def probe_items(manifest: Mapping[str, Any], render: Callable[[Mapping[str, Any]], list[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    """The probe's items with their rendered prompts; each prompt's sha256 must be the manifest's (else refuse)."""
    items = manifest["items"]
    rows = render(manifest)
    if len(items) != PROBE_N or len(rows) != PROBE_N:
        raise SystemExit(f"the probe has {len(items)} items and renders {len(rows)} rows, not {PROBE_N}")
    out = []
    for i, r in zip(items, rows):
        if r["id"] != i["id"] or sha(r["prompt"]) != i["user_prompt_sha256"]:
            raise SystemExit(f"{i['id']}: the rendered prompt is not the manifest's (sha256 differs)")
        out.append({"id": i["id"], "eval": "gate-probe", "family_id": i["family_id"], "prompt_seed": i["prompt_seed"],
                    "unseen_seeds": list(i["unseen_seeds"]), "text": r["prompt"]})  # fmt: skip
    return out


def probe(rows: list[Mapping[str, Any]], items: list[Mapping[str, Any]], split_of: Mapping[str, str]) -> dict[str, Any]:
    """exact / seed / world counts (the pass) and the overlap's measures by relation, counts only."""
    from halo_env import contamination as c

    hashes = {sha(i["text"]) for i in items}
    exact = sum(1 for r in rows if any(sha(t) in hashes for t in user_turns(r)))
    pseed = {(i["family_id"], int(i["prompt_seed"])) for i in items}
    worlds = {(i["family_id"], int(s)) for i in items for s in (i["prompt_seed"], *i["unseen_seeds"])}
    seed = world = 0
    train = []
    for r in rows:
        fam, s, unseen = where(r)
        mine = {(fam, x) for x in ([s] if s is not None else []) + unseen}
        seed += (fam, s) in pseed
        world += bool(mine & worlds)
        for k, t in enumerate(user_turns(r)):
            train.append({"set": "sft", "id": f"{r.get('id')}#{k}", "family_id": fam,
                          "prompt_seeds": [s] if s is not None else [], "text": t})  # fmt: skip
    rep = c.overlap(train, [dict(i) for i in items], split_of, examples=0)
    info = {"overlap_exact": len(rep["exact"]), "overlap_seed": len(rep["seed"]),
            "near_duplicate": {t: {rel: {"rows": v["rows"], "max": v["max"]} for rel, v in cells.items()}
                               for t, cells in rep["near_duplicate"].items()},
            "ngram13": {rel: v["rows"] for rel, v in rep["ngram13"].items()},
            "longest_run": {rel: {k: v for k, v in cell.items() if k != "top_pairs"} for rel, cell in rep["longest_run"].items()}}  # fmt: skip
    return {"items": len(items), "user_turns": len(train), "exact": exact, "seed": seed, "world": world,
            "information": info, "pass": len(items) == PROBE_N and exact == 0 and seed == 0 and world == 0}  # fmt: skip


def fences(path: Path, rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    sys.path.insert(0, str(WORK / "modal_launch"))
    import bake_train as bt
    from halo_env import sft_build

    got = {"train_fence": bt.new_fit_problems([str(path)]), "r5bank_guard": bt.r5bank_rows_problems(str(path)),
           "r4bank_guard": sft_build.r4bank_conflicts(rows, path)}  # fmt: skip
    return {**{k: len(v) for k, v in got.items()}, "first": {k: v[:5] for k, v in got.items() if v},
            "pass": not any(got.values())}  # fmt: skip


# --- the record -----------------------------------------------------------------------------------------------------


def pinned(rel: str, want: str) -> bytes:
    blob = (WORK / rel).read_bytes()
    got = hashlib.sha256(blob).hexdigest()
    if not got.startswith(want):
        raise SystemExit(f"{rel}: sha256 {got[:12]}, pinned {want[:12]}")
    return blob


def run(path: Path) -> dict[str, Any]:
    from halo_env import backends, contamination as c, dataset, train_manifest
    from halo_env.composed_worlds import judged

    rows = read_rows(path)
    pinned(REPLAY, REPLAY_SHA256)
    dose = json.loads(pinned(DOSE, DOSE_SHA256))
    manifest = json.loads(pinned(PROBE, PROBE_SHA256))
    worlds = backends.load_worlds("halo_worlds")
    split_of = {f.id: s for s in c.SPLITS for f in worlds.families(s)}
    split_of.update({i["family_id"]: i["split"] for i in manifest["items"]})  # composed gen.* families: not in the base worlds
    got = {
        "rows": str(path), "rows_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(), "n_rows": len(rows),
        "provenance_allowlist": provenance(rows, read_rows(WORK / REPLAY), read_rows(WORK / SCRIPTS),
                                           dose["scripts_kept"]["ids"], split_of, dataset.is_training_seed),
        "bank_text": bank_text(rows),
        "judged_text": judged_text(path),
        "probe": probe(rows, probe_items(manifest, lambda m: train_manifest.rows(judged, m, k_unseen=4, mode="compile",
                                                                                format="js")), split_of),
        "fences": fences(path, rows),
    }  # fmt: skip
    got["pass"] = all(got[s]["pass"] is True for s in SECTIONS)
    return got


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("rows", help="the rows file the fit trains (messages.jsonl)")
    p.add_argument("--out", help="write the record here (JSON)")
    a = p.parse_args(argv)
    got = run(Path(a.rows))
    if a.out:
        Path(a.out).write_text(json.dumps(got, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"pass": got["pass"], "n_rows": got["n_rows"], **{s: {k: v for k, v in got[s].items()
          if isinstance(v, (int, bool)) or k in ("by_role",)} for s in SECTIONS}}, sort_keys=True))  # fmt: skip
    return 0 if got["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
