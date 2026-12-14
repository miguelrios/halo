"""Rung 3's pre-GPU data gate for judge_sft (SFTGATE, lead 12-02): the manifest of what judge_sft trains on, the judge
rows (the J3 files) and the parent's self-replay rows, with a contamination ``gate`` of kind ``judge_sft``.

    PYTHONPATH=halo_env:worlds:bridge python -m halo_env.sft_gate --judge_manifest results/j3rows/judge-rows-manifest.json \
        --replay_rows <messages.jsonl> --replay_record <replay.json> --parent_weights <repo@revision> --out <manifest.json>

**What trains is bound first.** The judge rows file's sha256 and row count are its manifest's, each part file's are its
``parts`` entry's, and every judge row is the part row of the same id (same ``source`` and ``messages``) with the
judge_sft row schema's keys only, each id in exactly one part. The replay rows file's sha256 and count are the replay
record's (``recipe/run_stage.py self_replay``). The sections read the trained turns under their part rows' provenance
(no trained key stands in for it); the manifest also records the sha256 of the file judge_sft trains on (``recipe/judge_rows.combine``: the replay rows, then the judge rows), and
inputs.json's pins (``judge_rows``, ``replay_rows``, ``judge_sft_data``) must be the files gated, so a gate on any
other file fails ``provenance_allowlist``.

**PIN 2 (J3-LABELS).** With ``--labels_manifest results/j3labels/manifest.json`` the relabelled judge rows train: the
file is its labels manifest's (sha256, n), the manifest names the J3 rows file gated and P's trajectories at their
sha256, and each row, in order, is its J3 row (the judge_sft row schema's four keys only) with at most one line
changed, an option after "Question:" that read "<L>. unclear: <canonical>" and now reads "<L>. <label>:
<description>" (a manifest label; the canonical text or a one-line string literal of P's own assistant replies in its
train trajectories of the row's family); every answer is an option its turn offers. A row that fails is a
``provenance_allowlist`` problem. The text sections (eval_overlap's prompts, the R4BANK guard, judged_text) read the
relabelled rows; the J3 parts stay the provenance and semantic source (``semantic`` below).

**The gate**, one section per check, each with ``pass``; ``gate.pass`` is all of them. A missing input (no replay rows,
no semantic result for a part) is a section with ``pass`` false and the reason, never a pass.

- ``provenance_allowlist``: the judge file holds only ``oracle-label`` (choice rows, labels from instance.labels) and
  ``brief-label`` (yes/no/unclear rows) and the replay file only ``self-replay``, each registered in
  ``configs/sft-sources.json`` (``judge_sft``); counts equal the manifests'; the replay record names the parent's
  weights (``--parent_weights``). ``off_allowlist`` counts the rows that fail; it must be 0.
- ``eval_overlap``: no row's world (a part row's ``family_id`` and provenance seed) is a world of an eval-q3b eval or
  item bank (prompt and unseen seeds), and no row's user turn is an eval or bank item's prompt (sha256 of the prompt
  the eval shows, and of the compile prompt). Per scope, with the denominators. Its ``r4bank_guard`` (R4GUARD-WIRE,
  lead 12-02) runs ``r4bank_worlds.training_conflicts`` on the judge rows file, each part, the replay rows
  (each with its path: a file under a source that conflicts with R4BANK, ``halo_env/data/sft-v1``, is refused) and the
  combined file judge_sft trains on: no row may name one of R4BANK's 18 families or carry a seed of its blocks 430 to
  433 or their unseen pool. Any conflict fails the section. Its ``procedure_rule`` (R4GUARD-B, lead 12-02) counts the
  rows naming one of R4BANK's 18 held-out procedures, bare or any variant (``halo_env.r4bank_guard``): REPORT ONLY,
  no ``pass``, never folded into the gate (``mode`` report; rung 3's frozen J3 rows name siblings). Its
  ``r5bank_guard`` (R5GUARD-WIRE, lead 12-03; ``halo_env.r5bank_guard``) reads the committed R5 bank (blob and canon
  pinned; missing or changed fails the section) and runs ``r5bank_worlds.training_conflicts`` (a seed of blocks 440 to
  443 or their unseen pools, plus r4bank's rule) and ``text_conflicts`` (judged text shared with a bank world, gate's
  eight-word rule) on the same files and the combined file. Any conflict fails the section; the six-word count is
  reported only.
- ``judged_text``: the frozen matcher at the gate's eight-word rule (``worlds/tools/j3_rows.lexical``: the dev and
  held-out judged texts at the standing seeds plus every v3 bank world) over every row and the worlds their provenance
  names, with its planted positive control found, and each part built on the current worlds fingerprint.
- ``semantic``: with J3-LABELS, the J3 parts' results, recorded as carried over (``relabel``). For each judge part, the committed result file (``*-semantic.json`` beside the manifest, committed
  unchanged) whose ``file`` and ``sha256`` are the part's and whose ``candidates`` is its row count, at the model,
  revision and threshold results/j3rows/SEMANTIC-PIN.md pins (unchanged since 40f50e7): ``valid``, both positive
  controls hold, and no row at or over the threshold on the whole-text side (``dev_v3``) or the stripped-core side
  (``dev_v3_cores``). Pass is recomputed from those fields, not read from the file's ``ok``. The replay rows are
  general prompts with no judged text and are out of this section's scope.

**Rule for the next judge_sft gate (lead 12-02, not built here).** PIN 2's new text, the option descriptions, was
checked by the pinned semantic check outside this gate (results/sftgate, 3cad1c1) and cited in the rung-3 freeze. The
next judge-SFT gate makes that result a required ``semantic`` part, bound to the trained file and the descriptions it
carries, so no relabelled text trains on a citation alone. Rung 3 launched on manifest 4161663f, which this gate does
not change.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

WORK = Path(__file__).resolve().parents[2]
SOURCES_PATH = Path(__file__).resolve().parents[1] / "configs" / "sft-sources.json"
INPUTS_PATH = WORK / "recipe/qwen3.8-27b/inputs.json"  # replay_prompts.sha256: the prompts the replay must come from
EVAL_SPEC = WORK / "halo_env/cards/eval-q3b/spec.json"
# The gate's kind and version: paired.JUDGE_SFT_GATE_SECTIONS[2]. Version 2 is the contamination gate's eval_overlap
# version (V3CONTAM); a judge_sft gate has no version-1 reading, so one without version 2 is refused (lead, 12-02).
GATE_KIND, GATE_VERSION = "judge_sft", 2
SECTIONS = ("provenance_allowlist", "eval_overlap", "judged_text", "semantic")
JUDGE_SOURCES = ("oracle-label", "brief-label")
REPLAY_SOURCE = "self-replay"
SEMANTIC_PIN = {"path": "results/j3rows/SEMANTIC-PIN.md", "commit": "40f50e7",
                "model": "sentence-transformers/all-MiniLM-L6-v2", "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
                "threshold": 0.85}  # fmt: skip


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def rows_of(data: bytes) -> list[dict[str, Any]]:
    """JSONL rows split on "\n" only: rows are written with ensure_ascii=False, so U+2028, U+2029 and U+0085 sit raw
    inside a reply's JSON string, and str.splitlines would break the row there."""
    return [json.loads(line) for line in data.decode("utf-8").split("\n") if line.strip()]


def read_jsonl(path: Path) -> tuple[list[dict[str, Any]], bytes]:
    data = path.read_bytes()
    return rows_of(data), data


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(WORK))
    except ValueError:
        return path.name


def committed(path: Path) -> bool:
    """The file is tracked and its bytes are HEAD's."""
    path = path.resolve()  # git runs in WORK, so a path relative to the caller's cwd would name another file
    try:
        relpath = path.relative_to(WORK)
    except ValueError:
        return False
    head = subprocess.run(["git", "rev-parse", f"HEAD:{relpath}"], cwd=WORK, capture_output=True, text=True)
    here = subprocess.run(["git", "hash-object", str(path)], cwd=WORK, capture_output=True, text=True)
    return head.returncode == 0 and head.stdout.strip() == here.stdout.strip()


def git_bytes(commit: str, relpath: str) -> bytes | None:
    got = subprocess.run(["git", "show", f"{commit}:{relpath}"], cwd=WORK, capture_output=True)
    return got.stdout if got.returncode == 0 else None


def user_turn(row: Mapping[str, Any]) -> str:
    return next((m["content"] for m in row["messages"] if m["role"] == "user"), "")


def provenance(row: Mapping[str, Any]) -> dict[str, Any]:
    p = row.get("provenance") or {}
    return json.loads(p) if isinstance(p, str) else dict(p)


def row_worlds(row: Mapping[str, Any]) -> set[tuple[str, int]]:
    """The worlds a part row's provenance names (its ``seed`` or ``prompt_seed``) under its ``family_id``."""
    p = provenance(row)
    return {(row["family_id"], s) for s in (p.get("seed"), p.get("prompt_seed")) if isinstance(s, int) and not isinstance(s, bool)}


def same_messages(part: Sequence[Mapping[str, Any]], trained: Any) -> bool:
    """The trained row's turns are the part row's: the same roles and contents in order, and every other key of a
    trained turn (the schema's thinking, tool_calls, tool_call_id) null, so nothing trains that the part doesn't hold."""
    if not isinstance(trained, list) or len(trained) != len(part):
        return False
    return all(isinstance(t, Mapping) and t.get("role") == m.get("role") and t.get("content") == m.get("content")
               and all(t[k] is None for k in t if k not in ("role", "content")) and set(m) <= {"role", "content"}
               for m, t in zip(part, trained))  # fmt: skip


# --- binding ---------------------------------------------------------------------------------------------------------


def bind_judge(manifest_path: Path) -> dict[str, Any]:
    """The judge rows file and its parts, read and checked against the manifest: ``{"manifest", "rows", "parts":
    [{"entry", "path", "rows"}], "problems"}``."""
    manifest = json.loads(manifest_path.read_text())
    here = manifest_path.parent
    problems = []
    rows, data = read_jsonl(here / manifest["file"])
    if sha256(data) != manifest.get("sha256"):
        problems.append(f"{manifest['file']}: sha256 {sha256(data)[:12]}, its manifest records {str(manifest.get('sha256'))[:12]}")
    if len(rows) != manifest.get("rows"):
        problems.append(f"{manifest['file']}: {len(rows)} rows, its manifest records {manifest.get('rows')}")
    parts, owner = [], {}
    for entry in manifest.get("parts") or []:
        part_rows, part_data = read_jsonl(here / entry["file"])
        if sha256(part_data) != entry.get("sha256"):
            problems.append(f"{entry['file']}: sha256 {sha256(part_data)[:12]}, the manifest's part records {str(entry.get('sha256'))[:12]}")
        if len(part_rows) != entry.get("rows"):
            problems.append(f"{entry['file']}: {len(part_rows)} rows, the manifest's part records {entry.get('rows')}")
        if dict(Counter(r.get("source") for r in part_rows)) != entry.get("sources"):
            problems.append(f"{entry['file']}: sources {dict(Counter(r.get('source') for r in part_rows))}, the part records {entry.get('sources')}")
        for r in part_rows:
            if r["id"] in owner:
                problems.append(f"id {r['id']} is in two parts")
            owner[r["id"]] = r
        parts.append({"entry": entry, "path": here / entry["file"], "rows": part_rows})
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        problems.append(f"{manifest['file']}: an id occurs twice")
    unmatched = [i for i, r in zip(ids, rows) if i not in owner or owner[i]["source"] != r.get("source")
                 or not same_messages(owner[i]["messages"], r.get("messages")) or owner[i].get("tools") != r.get("tools")]  # fmt: skip
    if unmatched:
        problems.append(f"{len(unmatched)} judge rows are not their part's row of the same id (first {unmatched[0]})")
    if set(owner) != set(ids):
        problems.append(f"{len(set(owner) - set(ids))} part rows are not in {manifest['file']}")
    if dict(Counter(r.get("source") for r in rows)) != manifest.get("sources"):
        problems.append(f"{manifest['file']}: sources {dict(Counter(r.get('source') for r in rows))}, its manifest records {manifest.get('sources')}")
    extra = [r.get("id") for r in rows if set(r) != set(ROW_KEYS)]
    if extra:
        problems.append(f"{len(extra)} judge rows carry other keys than the judge_sft row schema's {', '.join(ROW_KEYS)} (first {extra[0]})")
    text_rows = [text_row(owner, r) for r in rows]
    return {"manifest": manifest, "path": manifest_path, "file_path": here / manifest["file"], "rows": rows, "data": data,
            "text_rows": text_rows, "parts": parts, "problems": problems}  # fmt: skip


ROW_KEYS = ("id", "source", "tools", "messages")  # recipe/judge_sft_row.schema.json: these, and no other


def text_row(owner: Mapping[str, Mapping[str, Any]], row: Mapping[str, Any]) -> dict[str, Any]:
    """What the text sections read for a trained row: its turns under its part row's provenance (family_id, seed). Only
    the turns come from the trained row, so no key it carries can stand in for the part's provenance."""
    return {**owner.get(row.get("id"), {"id": row.get("id")}), "messages": row.get("messages")}


OPTION_UNCLEAR = re.compile(r"^([A-Z])\. unclear: (.*)$")
OPTION_LABELLED = re.compile(r"^([A-Z])\. (\w+): (.+)$")
OPTION = re.compile(r"^([A-Z])\. ")


def _resolve(path: str) -> Path:
    return (WORK / path).resolve()


P_LITERAL = re.compile(r"'([^'\\\n]*)'" + r'|"([^"\\\n]*)"')  # a one-line '...' or "..." literal, no backslash


def p_literals(data: bytes) -> dict[str, set[str]]:
    """Per family: the one-line string literals in P's assistant replies, over P's train trajectories only (the meta
    line and any other split are skipped)."""
    out: dict[str, set[str]] = {}
    for t in rows_of(data):
        if t.get("split") != "train":  # the meta line has no split
            continue
        lits = out.setdefault(t.get("family_id"), set())
        for m in t.get("messages") or []:
            if m.get("role") == "assistant":
                lits.update(a or b for a, b in P_LITERAL.findall(str(m.get("content"))))
    return out


def relabel_problems(old: Mapping[str, Any], new: Mapping[str, Any], *, labels: Sequence[str], canonical: str,
                     p_strings: set[str] | None) -> tuple[list[str], tuple[str, str] | None]:  # fmt: skip
    """The relabelled row is the J3 row, the judge_sft row schema's keys only, with at most one line of its user turn
    changed: an option after "Question:" that read "<L>. unclear: <canonical>" now reads "<L>. <label>: <description>",
    the label one of the manifest's and the description the canonical text or one of ``p_strings`` (the literals of
    P's replies on the row's family). Every answer is an option its turn offers. Returns the problems and the (label,
    description) relabelled, or None when the row is unchanged."""
    rid = old.get("id")
    problems = []
    if set(new) != set(ROW_KEYS):
        problems.append(f"{rid}: keys {sorted(new)}, the judge_sft row schema's are {sorted(ROW_KEYS)}")
    for key in ("id", "source", "tools"):
        if new.get(key) != old.get(key):
            problems.append(f"{rid}: {key} differs from the J3 row's")
    om, nm = old.get("messages") or [], new.get("messages") or []
    if len(om) != len(nm):
        return [*problems, f"{rid}: {len(nm)} turns, the J3 row has {len(om)}"], None
    changed = []
    for i, (a, b) in enumerate(zip(om, nm)):
        if a.get("role") != "user" or b.get("role") != "user":
            if a != b:
                problems.append(f"{rid}: turn {i} ({a.get('role')}) differs from the J3 row's")
            continue
        if {k: v for k, v in a.items() if k != "content"} != {k: v for k, v in b.items() if k != "content"}:
            problems.append(f"{rid}: turn {i} differs from the J3 row's outside its content")
        al, bl = str(a.get("content")).split("\n"), str(b.get("content")).split("\n")
        if len(al) != len(bl):
            problems.append(f"{rid}: turn {i} has {len(bl)} lines, the J3 row's {len(al)}")
            continue
        changed += [(j, bl, x) for j, (x, y) in enumerate(zip(al, bl)) if x != y]
    for m in nm:  # every answer is an option its turn offers
        if m.get("role") != "assistant":
            continue
        users = [u for u in nm if u.get("role") == "user"]
        lines = str(users[-1].get("content") if users else "").split("\n")
        q = next((k for k, line in enumerate(lines) if line.startswith("Question:")), None)
        offered = {mo.group(1) for line in (lines[q + 1:] if q is not None else []) for mo in [OPTION.match(line)] if mo}
        if m.get("content") not in offered:
            problems.append(f"{rid}: the answer {str(m.get('content'))[:20]!r} is not an option the turn offers")
    if not changed:
        return problems, None
    if len(changed) > 1:
        return [*problems, f"{rid}: {len(changed)} lines differ from the J3 row's; one option line may"], None
    j, lines, old_line = changed[0]
    q = next((k for k, line in enumerate(lines) if line.startswith("Question:")), None)
    if q is None or j <= q:
        problems.append(f"{rid}: the line relabelled is not an option after \"Question:\"")
    was, now = OPTION_UNCLEAR.match(old_line), OPTION_LABELLED.match(lines[j])
    if not was or was.group(2) != canonical:
        return [*problems, f"{rid}: the line relabelled was not the canonical unclear option"], None
    if not now or now.group(1) != was.group(1):
        return [*problems, f"{rid}: the relabelled line is not option {was.group(1)} with a label and a description"], None
    label, desc = now.group(2), now.group(3)
    if label not in labels:
        problems.append(f"{rid}: label {label!r} is not one of the manifest's {list(labels)}")
    if desc != canonical and desc not in (p_strings or set()):
        problems.append(f"{rid}: the description {desc[:40]!r} is neither the canonical text nor a literal of P's replies on its family")
    return problems, (label, desc)


def bind_labels(judge: Mapping[str, Any], manifest_path: Path) -> dict[str, Any]:
    """PIN 2's J3-LABELS (results/j3labels/manifest.json), bound to the J3 judge rows: the relabelled file is the
    manifest's (sha256, n), the manifest names the gated J3 rows file and P's trajectories at their sha256 as inputs,
    and each row is its J3 row with one abstention option line relabelled (``relabel_problems``), in the same order.
    Returns ``judge`` with the relabelled rows as what trains and the text sections read; the parts stay the
    provenance source."""
    manifest = json.loads(manifest_path.read_text())
    entry = manifest.get("rows") or {}
    path = manifest_path.parent / str(entry.get("file"))
    rows, data = read_jsonl(path)
    problems = []
    if sha256(data) != entry.get("sha256"):
        problems.append(f"{entry.get('file')}: sha256 {sha256(data)[:12]}, its labels manifest records {str(entry.get('sha256'))[:12]}")
    if len(rows) != entry.get("n"):
        problems.append(f"{entry.get('file')}: {len(rows)} rows, its labels manifest records {entry.get('n')}")
    inputs = manifest.get("inputs") or {}
    j3_file = Path(judge["file_path"])
    named = [v for k, v in inputs.items() if _resolve(k) == j3_file.resolve()]
    if named != [sha256(judge["data"])]:
        problems.append(f"the labels manifest names {rel(j3_file)} at {[str(v)[:12] for v in named]}, the gated J3 rows are {sha256(judge['data'])[:12]}")
    traj = [(k, v) for k, v in inputs.items() if k.endswith(".trajectories.jsonl")]
    literals, p_from = None, None
    if len(traj) != 1:
        problems.append(f"the labels manifest names {len(traj)} P trajectories inputs; one is needed")
    else:
        tpath = _resolve(traj[0][0])
        tdata = tpath.read_bytes() if tpath.is_file() else b""
        p_from = {"file": rel(tpath), "sha256": sha256(tdata)}
        if sha256(tdata) != traj[0][1]:
            problems.append(f"{rel(tpath)}: sha256 {sha256(tdata)[:12]}, the labels manifest records {str(traj[0][1])[:12]}")
        else:
            literals = p_literals(tdata)
    labels, canonical = list(manifest.get("labels") or []), manifest.get("canonical")
    if len(rows) != len(judge["rows"]):
        problems.append(f"{len(rows)} relabelled rows, the J3 rows are {len(judge['rows'])}")
    owner = {r["id"]: r for p in judge["parts"] for r in p["rows"]}
    by_label, descs = Counter(), Counter()
    for old, new in zip(judge["rows"], rows):
        family = (owner.get(old.get("id")) or {}).get("family_id")
        found, relabel = relabel_problems(old, new, labels=labels, canonical=canonical,
                                          p_strings=None if literals is None else literals.get(family, set()))  # fmt: skip
        problems += found
        if relabel:
            by_label[relabel[0]] += 1
            descs[relabel[1]] += 1
    record = {"manifest": rel(manifest_path), "manifest_sha256": sha256(manifest_path.read_bytes()),
              "from": {"file": rel(j3_file), "sha256": sha256(judge["data"])}, "p_strings_from": p_from,
              "rows": len(rows), "relabelled": sum(by_label.values()), "by_label": dict(sorted(by_label.items())),
              "descriptions": {"canonical": descs.get(canonical, 0), "p_string": sum(n for d, n in descs.items() if d != canonical),
                               "p_strings_distinct": sum(1 for d in descs if d != canonical)},
              "problems": problems[:20]}  # fmt: skip
    return {**judge, "file_path": path, "rows": rows, "data": data, "text_rows": [text_row(owner, r) for r in rows],
            "j3": {"file_path": j3_file, "rows": judge["rows"], "data": judge["data"]}, "labels_manifest": manifest_path,
            "relabel": record, "problems": [*judge["problems"], *(["J3-LABELS: " + p for p in problems[:20]] if problems else [])]}  # fmt: skip


def prompts_pin(inputs: Path) -> str | None:
    """The replay prompts' sha256 inputs.json pins now (read at gate time: the prompts can be redrawn)."""
    pin = (json.loads(inputs.read_text()).get("replay_prompts") or {}).get("sha256") if inputs.is_file() else None
    return pin if isinstance(pin, str) and pin else None


def bind_replay(rows_path: Path | None, record_path: Path | None, *, pin: str | None) -> dict[str, Any]:
    if rows_path is None or record_path is None or not rows_path.is_file() or not record_path.is_file():
        return {"rows": [], "data": None, "record": None, "problems": ["no replay rows and replay record (run self_replay)"]}
    rows, data = read_jsonl(rows_path)
    record = json.loads(record_path.read_text())
    problems = []
    if record.get("error"):
        problems.append(f"the replay record carries an error: {str(record['error'])[:200]}")
    if pin is None:
        problems.append("inputs.json pins no replay_prompts sha256")
    elif record.get("prompts_sha256") != pin:
        problems.append(f"the replay came from prompts {str(record.get('prompts_sha256'))[:12]}, inputs.json pins {pin[:12]}")
    if record.get("rows_sha256") != sha256(data):
        problems.append(f"replay rows sha256 {sha256(data)[:12]}, the replay record names {str(record.get('rows_sha256'))[:12]}")
    if record.get("rows") != len(rows):
        problems.append(f"{len(rows)} replay rows, the replay record says {record.get('rows')}")
    return {"rows": rows, "data": data, "record": record, "path": rows_path, "problems": problems}


# --- the sections ----------------------------------------------------------------------------------------------------


PINNED = ("judge_rows", "replay_rows", "judge_sft_data")  # inputs.json keys: what judge_sft trains


def pins_check(inputs: Path, gated: Mapping[str, str | None]) -> tuple[dict[str, Any], list[str]]:
    """Each file inputs.json pins (judge rows, replay rows, the combined file) against the sha256 gated here."""
    pinned = json.loads(inputs.read_text()) if inputs.is_file() else {}
    out, problems = {}, []
    for key in PINNED:
        pin = (pinned.get(key) or {}).get("sha256")
        out[key] = {"pinned": pin, "gated": gated.get(key)}
        if not isinstance(pin, str) or not pin:
            problems.append(f"inputs.json pins no {key} sha256")
        elif pin != gated.get(key):
            problems.append(f"inputs.json pins {key} {pin[:12]}, the gate read {str(gated.get(key))[:12]}")
    return out, problems


def provenance_gate(judge: Mapping[str, Any], replay: Mapping[str, Any], registry: Mapping[str, Any], parent_weights: str,
                    inputs: Sequence[Mapping[str, Any]] = (), pins: tuple[dict[str, Any], list[str]] | None = None) -> dict[str, Any]:  # fmt: skip
    registered = set((registry.get("judge_sft") or {}))
    off = [r["id"] for r in judge["rows"] if r.get("source") not in JUDGE_SOURCES or r.get("source") not in registered]
    off += [r.get("id") for r in replay["rows"] if r.get("source") != REPLAY_SOURCE or r.get("source") not in registered]
    rec = replay["record"] or {}
    replay_by = f"{rec.get('model')}@{rec.get('revision')}" if rec else None
    problems = [*judge["problems"], *replay["problems"]]
    uncommitted = [i["path"] for i in inputs if i["committed"] is False]
    if uncommitted:
        problems.append(f"not committed unchanged: {', '.join(uncommitted)}")
    if rec and replay_by != parent_weights:
        problems.append(f"the replay rows were written by {replay_by}, not the parent {parent_weights}")
    unregistered = sorted({*JUDGE_SOURCES, REPLAY_SOURCE} - registered)
    if unregistered:
        problems.append(f"not registered in configs/sft-sources.json judge_sft: {', '.join(unregistered)}")
    pinned, pin_problems = pins if pins is not None else ({}, ["the inputs.json pins were not checked"])
    problems += pin_problems
    return {"allowlist": {"judge rows": list(JUDGE_SOURCES), "replay rows": [REPLAY_SOURCE]},
            "rows_checked": len(judge["rows"]) + len(replay["rows"]),
            "sources": {"judge": dict(Counter(r.get("source") for r in judge["rows"])),
                        "replay": dict(Counter(r.get("source") for r in replay["rows"]))},
            "replay_written_by": replay_by, "parent": parent_weights, "inputs": list(inputs), "pins": pinned,
            "off_allowlist": len(off), "off_allowlist_ids": off[:5], "problems": problems,
            "pass": not off and not problems}  # fmt: skip


def eval_index(worlds: Any, spec: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Per scope (``evals.<name>``, ``banks.<name>``): the worlds (prompt and unseen seeds) and the prompt sha256s (the
    prompt the eval shows, and the compile prompt) of its items, as eval_data.rendered rebuilds them."""
    from halo_env import dataset
    from halo_env.eval_command import _evalspec
    from halo_env.eval_data import rendered

    es = _evalspec()
    out = {}
    banks = spec.get("banks") or {}
    for scope, names in (("evals", list(spec["evals"])), ("banks", list(banks))):
        for name in names:
            rows, _system = rendered(spec, worlds, name, es)
            ev = banks[name] if scope == "banks" else spec["evals"][name]
            meta = ev["meta_fixed"]
            if scope == "banks":
                built = dataset.bank_rows(worlds, ev, format=meta["format"])
            else:
                built, _ = dataset.eval_rows(worlds, ev["splits"], meta["n_per_family"], seed=meta["seed"], k_unseen=meta["k_unseen"],
                                             mode="compile", ambiguous_n=meta["ambiguous_n"], format=meta["format"])  # fmt: skip
            out[f"{scope}.{name}"] = {
                "items": len(rows),
                "worlds": {(r["family_id"], s) for r in rows for s in (r["prompt_seed"], *r["unseen_seeds"])},
                "prompts": {sha256(r["user_prompt"].encode()) for r in rows} | {sha256(r["prompt"].encode()) for r in built},
            }
    return out


def guarded_files(judge: Mapping[str, Any], replay: Mapping[str, Any]) -> list[tuple[Any, list[Mapping[str, Any]]]]:
    """Every file judge_sft reads, with its rows: the judge rows file, the J3 rows it was built from, each part, the
    replay rows."""
    files = [(judge.get("file_path") or judge["path"].parent / judge["manifest"]["file"], judge["rows"])]
    if judge.get("j3"):  # the J3 rows the relabelled file was built from: read, not trained
        files.append((judge["j3"]["file_path"], judge["j3"]["rows"]))
    files += [(p["path"], p["rows"]) for p in judge["parts"]]
    if replay["data"] is not None:
        files.append((replay["path"], replay["rows"]))
    return files


def r5bank_guard(judge: Mapping[str, Any], replay: Mapping[str, Any]) -> dict[str, Any]:
    """R5BANK's training guard (``halo_env.r5bank_guard``) on every file judge_sft reads and on the combined file. A bank
    that cannot be read as committed fails it."""
    from halo_env import r5bank_guard as guard_mod

    try:
        guard = guard_mod.Guard()
    except SystemExit as e:
        return {"checks": "halo_env.r5bank_guard", "rows_checked": {}, "conflicts": {}, "problems": [str(e)], "pass": False}
    files = [(rel(path), rows, path) for path, rows in guarded_files(judge, replay)]
    combined = combined_bytes(judge, replay)
    if combined is not None:
        files.append(("combined", rows_of(combined), None))
    checked, conflicts, six = {}, {}, {}
    for name, rows, path in files:
        checked[name] = len(rows)
        found = guard.conflicts(rows, path)
        if found:
            conflicts[name] = found[:5]
        six[name] = guard.six_word_rows(rows)
    return {**guard.record(), "rows_checked": checked, "conflicts": conflicts, "pass": not conflicts,
            "rows_sharing_six_words": six, "six_words": "reported, does not refuse"}  # fmt: skip


def r4bank_guard(judge: Mapping[str, Any], replay: Mapping[str, Any]) -> dict[str, Any]:
    """The R4BANK training guard on every file judge_sft reads and on the combined file it trains on."""
    from halo_env import r4bank_worlds

    files = guarded_files(judge, replay)
    checked, conflicts = {}, {}
    for path, rows in files:
        checked[rel(path)] = len(rows)
        found = r4bank_worlds.training_conflicts(rows, path)
        if found:
            conflicts[rel(path)] = found[:5]
    combined = combined_bytes(judge, replay)
    trained = files[0][1] + (replay["rows"] if replay["data"] is not None else [])
    if combined is not None:
        rows = rows_of(combined)
        checked["combined"] = len(rows)
        files.append(("combined", rows))
        trained = rows
        found = r4bank_worlds.training_conflicts(rows)
        if found:
            conflicts["combined"] = found[:5]
    return {"checks": "halo_env.r4bank_worlds.training_conflicts (R4BANK's 18 families, blocks 430-433 and their "
                      "unseen pool, conflicting source paths) on each file and on the combined file",
            "rows_checked": checked, "conflicts": conflicts, "pass": not conflicts,
            "mode": "report", "procedure_rule": procedure_report(files, trained)}  # fmt: skip


def procedure_report(files: Sequence[tuple[Any, Sequence[Mapping[str, Any]]]], trained: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """R4GUARD-B (lead 12-02, 17:05), REPORT ONLY: the rows naming one of R4BANK's 18 held-out procedures, bare or as
    any variant (``halo_env.r4bank_guard``), per file and per procedure of the trained rows. No ``pass``: it never
    changes the gate (``mode`` report). Rung 3's frozen J3 rows name siblings and stay as they are; an r4_wf pair
    with exactly one side trained on them is invalid (lead's rule)."""
    from halo_env import r4bank_guard as procedure_guard

    return procedure_guard.report({("combined" if path == "combined" else rel(path)): rows for path, rows in files}, trained)


def eval_overlap_gate(judge: Mapping[str, Any], replay: Mapping[str, Any], index: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    part_rows = judge["text_rows"]  # the trained turns under their part rows' provenance
    worlds = set().union(*(row_worlds(r) for r in part_rows if "family_id" in r)) if part_rows else set()
    prompts = {"judge": {sha256(user_turn(r).encode()) for r in part_rows},
               "replay": {sha256(user_turn(r).encode()) for r in replay["rows"]}}  # fmt: skip
    scopes, hits = {}, {}
    for scope, ix in index.items():
        got = {"items": ix["items"], "eval_worlds": len(ix["worlds"]), "world_overlap": len(worlds & ix["worlds"]),
               **{f"{k}_prompt_overlap": len(v & ix["prompts"]) for k, v in prompts.items()}}  # fmt: skip
        scopes[scope] = got
        hits.update({f"{scope} {k}": n for k, n in got.items() if k.endswith("overlap") and n})
    problems = [] if replay["data"] is not None else ["no replay rows: their prompts are not checked"]
    guard = r4bank_guard(judge, replay)
    guard5 = r5bank_guard(judge, replay)
    return {"checks": "world and prompt overlap with every eval-q3b eval and item bank (v3_wf and r4_wf included), and "
                      "the R4BANK and R5BANK training guards",
            "rows": {"judge": len(part_rows), "replay": len(replay["rows"])},
            "row_worlds": len(worlds), "rows_with_worlds": sum(1 for r in part_rows if "family_id" in r and row_worlds(r)),
            "scopes": scopes, "hits": hits, "r4bank_guard": guard, "r5bank_guard": guard5, "problems": problems,
            "pass": bool(scopes) and not hits and not problems and guard["pass"] is True and guard5["pass"] is True}  # fmt: skip


def _j3_rows():
    spec = importlib.util.spec_from_file_location("j3_rows", WORK / "worlds/tools/j3_rows.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def judged_text_gate(judge: Mapping[str, Any], replay: Mapping[str, Any], *, j3: Any = None) -> dict[str, Any]:
    j3 = j3 or _j3_rows()
    rows = list(judge["text_rows"]) + list(replay["rows"])
    lex = j3.lexical(rows)
    gate, six = lex["gate_eight_words"], lex["bank_six_words"]  # both gate: admission used the six-word bank rule
    current = j3.matcher.worlds_fingerprint()
    parts_fp = {}
    for p in judge["parts"]:
        sidecar = p["path"].with_name(p["entry"]["file"].replace("-rows.jsonl", "-manifest.json"))
        parts_fp[p["entry"]["file"]] = json.loads(sidecar.read_text()).get("worlds_fingerprint") if sidecar.is_file() else None
    stale = sorted(f for f, fp in parts_fp.items() if fp != current)
    problems = [] if replay["data"] is not None else ["no replay rows: not checked"]
    if stale:
        problems.append(f"built on other worlds than the current {current}: {', '.join(stale)}")
    return {"check": "worlds/tools/j3_rows.py lexical (judged_text_check at the eight-word rule and the six-word bank "
                     "rule, standing index + v3)",
            "rows": len(rows), "row_cases": gate["row_cases"], "row_worlds": gate["row_worlds"],
            "row_world_cases": gate["row_world_cases"], "fragments": gate["fragments"], "v3_worlds": gate["v3_worlds"],
            "positive_control_found": lex["positive_control"]["found"],
            "bank_six_words": {k: six[k] for k in ("row_cases", "row_world_cases")},
            "worlds_fingerprint": current, "parts_worlds_fingerprint": parts_fp,
            "findings": gate["findings"][:5], "problems": problems,
            "pass": gate["row_cases"] == 0 and gate["row_world_cases"] == 0 and six["row_cases"] == 0
                    and six["row_world_cases"] == 0 and lex["positive_control"]["found"] > 0 and not problems}  # fmt: skip


def semantic_gate(judge: Mapping[str, Any], *, require_committed: bool = True) -> dict[str, Any]:
    here = judge["path"].parent
    results = {}
    for path in sorted(here.glob("*-semantic.json")):
        try:
            results.setdefault(json.loads(path.read_text()).get("file"), []).append(path)
        except ValueError:
            continue
    pin_path = WORK / SEMANTIC_PIN["path"]
    pin_now = pin_path.read_bytes() if pin_path.is_file() else None
    pin_then = git_bytes(SEMANTIC_PIN["commit"], SEMANTIC_PIN["path"])
    problems = [] if pin_now is not None and pin_now == pin_then else [f"{SEMANTIC_PIN['path']} is not its {SEMANTIC_PIN['commit']} bytes"]
    parts = {}
    for p in judge["parts"]:
        name, entry = p["entry"]["file"], p["entry"]
        found = results.get(name) or []
        if len(found) != 1:
            parts[name] = {"result": None, "pass": False,
                           "why": [f"{len(found)} semantic result files name {name}; one is needed"]}  # fmt: skip
            continue
        res = json.loads(found[0].read_text())
        why = []
        if require_committed and not committed(found[0]):
            why.append("not committed unchanged")
        for key in ("model", "revision", "threshold"):
            if res.get(key) != SEMANTIC_PIN[key]:
                why.append(f"{key} {res.get(key)!r}, the pin's {SEMANTIC_PIN[key]!r}")
        if res.get("sha256") != entry["sha256"]:
            why.append(f"read {str(res.get('sha256'))[:12]}, the part is {entry['sha256'][:12]}")
        if res.get("candidates") != entry["rows"]:
            why.append(f"{res.get('candidates')} candidates for {entry['rows']} rows")
        if res.get("valid") is not True:
            why.append("not valid")
        for control in ("positive_control", "core_positive_control"):
            if (res.get(control) or {}).get("holds") is not True:
                why.append(f"{control} does not hold")
        for side in ("dev_v3", "dev_v3_cores"):
            n = (res.get(side) or {}).get("rows_at_or_over")
            if n != 0:
                why.append(f"{side} rows_at_or_over {n!r}")
        parts[name] = {"result": rel(found[0]), "result_sha256": sha256(found[0].read_bytes()),
                       "candidates": res.get("candidates"),
                       **{f"{s}_max": (res.get(s) or {}).get("max") for s in ("dev_v3", "dev_v3_cores")},
                       "why": why, "pass": not why}  # fmt: skip
    return {"rule": f"cosine < {SEMANTIC_PIN['threshold']} against every dev and v3 judged text and stripped core "
                    f"({SEMANTIC_PIN['path']} at {SEMANTIC_PIN['commit']})",
            "model": SEMANTIC_PIN["model"], "revision": SEMANTIC_PIN["revision"], "parts": parts,
            "covers": "the judge rows only (the committed per-part results); the replay rows are not checked "
                      "semantically: general prompts with no judged text, answered by the parent itself",
            **({"relabel": "the results are the J3 parts'; the relabelled rows that train differ from them only in one "
                           "option line after \"Question:\" (bound row by row, provenance_allowlist), and the texts "
                           "the semantic check scores are the record before \"Question:\""}
               if judge.get("relabel") else {}),
            "problems": problems,
            "pass": bool(parts) and all(v["pass"] for v in parts.values()) and not problems}  # fmt: skip


# --- the manifest ----------------------------------------------------------------------------------------------------


def with_pass(sections: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    return {"kind": GATE_KIND, "version": GATE_VERSION, **sections,
            "pass": bool(sections) and all(v.get("pass") is True for v in sections.values())}


def combined_bytes(judge: Mapping[str, Any], replay: Mapping[str, Any]) -> bytes | None:
    """The file judge_sft trains on (``recipe/judge_rows.combine``: the replay rows, then the judge rows)."""
    if replay["data"] is None:
        return None
    spec = importlib.util.spec_from_file_location("judge_rows", WORK / "recipe/judge_rows.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.combine(replay["data"], judge["data"])


def combined_sha256(judge: Mapping[str, Any], replay: Mapping[str, Any]) -> str | None:
    data = combined_bytes(judge, replay)
    return None if data is None else sha256(data)


def build(judge_manifest: Path, replay_rows: Path | None, replay_record: Path | None, *, parent_weights: str,
          sources: Path = SOURCES_PATH, worlds: Any = None, index: Mapping[str, Any] | None = None, j3: Any = None,
          require_committed: bool = True, inputs: Path = INPUTS_PATH, labels_manifest: Path | None = None) -> dict[str, Any]:  # fmt: skip
    from halo_env import backends

    judge = bind_judge(judge_manifest)
    files = [judge_manifest, judge["file_path"], *(p["path"] for p in judge["parts"])]
    if labels_manifest is not None:
        judge = bind_labels(judge, labels_manifest)
        p_from = judge["relabel"]["p_strings_from"]
        files += [labels_manifest, judge["file_path"], *([WORK / p_from["file"]] if p_from else [])]
    replay = bind_replay(replay_rows, replay_record, pin=prompts_pin(inputs))
    files += [*(f for f in (replay_rows, replay_record) if f is not None and f.is_file()), inputs]
    read = [{"path": rel(f), "sha256": sha256(f.read_bytes()) if f.is_file() else None,
             "committed": committed(f) if require_committed else None} for f in files]  # fmt: skip
    registry = json.loads(sources.read_text())
    if index is None:
        index = eval_index(worlds or backends.load_worlds("halo_worlds"), json.loads(EVAL_SPEC.read_text()))
    pins = pins_check(inputs, {"judge_rows": sha256(judge["data"]), "replay_rows": sha256(replay["data"]) if replay["data"] is not None else None,
                               "judge_sft_data": combined_sha256(judge, replay)})  # fmt: skip
    gate = with_pass({"provenance_allowlist": provenance_gate(judge, replay, registry, parent_weights, read, pins),
                      "eval_overlap": eval_overlap_gate(judge, replay, index),
                      "judged_text": judged_text_gate(judge, replay, j3=j3),
                      "semantic": semantic_gate(judge, require_committed=require_committed)})  # fmt: skip
    return {"name": "judge_sft data (rung 3): the judge rows and the parent's self-replay rows",
            "builder": "halo_env/halo_env/sft_gate.py",
            "judge_rows": {"manifest": rel(judge_manifest), "file": judge["file_path"].name, "path": rel(judge["file_path"]),
                           "sha256": sha256(judge["data"]), "rows": len(judge["rows"]),
                           "parts": [{k: p["entry"][k] for k in ("file", "sha256", "rows")} for p in judge["parts"]],
                           **({"relabel": judge["relabel"]} if judge.get("relabel") else {})},
            "replay_rows": None if replay["data"] is None else {"file": rel(replay["path"]), "sha256": sha256(replay["data"]),
                                                               "rows": len(replay["rows"]),
                                                               "record": {k: (replay["record"] or {}).get(k) for k in
                                                                          ("parent", "model", "revision", "prompts_sha256")}},
            "combined_sha256": combined_sha256(judge, replay),
            "parent": parent_weights,
            "gate": gate}  # fmt: skip


def refusal(manifest: Mapping[str, Any]) -> str | None:
    """Why a judge_sft manifest can't be trained on, or None: its gate must say kind judge_sft and version 2, carry
    every judge_sft section (eval_overlap among them) and pass each of them and overall. A versionless gate is never
    read as v1 here."""
    gate = manifest.get("gate")
    if not isinstance(gate, Mapping):
        return "no gate"
    if gate.get("kind") != GATE_KIND or gate.get("version") != GATE_VERSION or isinstance(gate.get("version"), bool):
        return f"gate kind {gate.get('kind')!r} version {gate.get('version')!r}; a judge_sft manifest needs {GATE_KIND!r} version {GATE_VERSION}"
    missing = [s for s in SECTIONS if not isinstance(gate.get(s), Mapping)]
    if missing:
        return f"gate sections missing: {', '.join(missing)}"
    failed = [s for s in SECTIONS if gate[s].get("pass") is not True]
    if failed:
        return f"gate sections failed: {', '.join(failed)}"
    return None if gate.get("pass") is True else "gate.pass is not true"


def summary(manifest: Mapping[str, Any]) -> list[str]:
    gate = manifest["gate"]
    out = [f"gate {gate['kind']} v{gate['version']} pass {gate['pass']}: "
           + ", ".join(f"{k} {'pass' if v['pass'] else 'FAIL'}" for k, v in gate.items() if isinstance(v, dict))]
    for k, v in gate.items():
        if isinstance(v, dict):
            why = [*v.get("problems", []), *(f"{n}: {', '.join(p['why'])}" for n, p in (v.get("parts") or {}).items() if p.get("why"))]
            why += [f"hits {v['hits']}"] if v.get("hits") else []
            rule = (v.get("r4bank_guard") or {}).get("procedure_rule") or {}
            if rule.get("rows_naming") and any(rule["rows_naming"].values()):
                why.append(f"report only, rows naming an R4BANK held-out procedure {rule['rows_naming']} "
                           f"({len(rule['procedures'])} procedures: {', '.join(rule['procedures'])})")
            if why:
                out.append(f"  {k}: " + "; ".join(map(str, why)))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--judge_manifest", help="the judge rows manifest (results/j3rows/judge-rows-manifest.json)")
    p.add_argument("--labels_manifest", help="PIN 2: the relabelled judge rows' manifest (results/j3labels/manifest.json)")
    p.add_argument("--replay_rows", help="the replay rows self_replay wrote")
    p.add_argument("--replay_record", help="the replay record self_replay wrote beside them (replay.json)")
    p.add_argument("--parent_weights", help="P's weights as <repo>@<revision>")
    p.add_argument("--out", help="write the manifest here")
    p.add_argument("--check", help="check a written judge_sft manifest: gate kind, version, every section present and passing")
    args = p.parse_args(argv)
    if args.check:
        why = refusal(json.loads(Path(args.check).read_text()))
        print(f"{args.check}: {'REFUSED: ' + why if why else f'judge_sft gate v{GATE_VERSION}'}")
        return 2 if why else 0
    if not args.judge_manifest or not args.parent_weights:
        p.error("--judge_manifest and --parent_weights are required unless --check")
    manifest = build(Path(args.judge_manifest), Path(args.replay_rows) if args.replay_rows else None,
                     Path(args.replay_record) if args.replay_record else None, parent_weights=args.parent_weights,
                     labels_manifest=Path(args.labels_manifest) if args.labels_manifest else None)  # fmt: skip
    print("\n".join(summary(manifest)))
    if args.out:
        Path(args.out).write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
        print(f"wrote {args.out} sha256 {sha256(Path(args.out).read_bytes())}")
    return 0 if manifest["gate"]["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
