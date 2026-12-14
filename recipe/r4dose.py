"""R4DOSE: the script dose of a rung-4 training file, measured on the built file through Halo's own data path.

Rung 4's rule (R12 DECISION): scripts are at most 25% of the assistant tokens the trainer leaves unmasked, after
packing, measured on the built file. The built file is ``judge_rows.combine(replay, scripts)``: the replay rows first,
as judge_sft's file is built.

``measure`` runs the built file through what Halo's SFT script runs before the trainer (recipe/token_mix.py's
measure_groups on recipe/verify/halo_text.py, the PACKCHECK path): the yaml's tokenizer and chat template, Halo's loader and its seeded train/test split, the
chat-template tokenize (a row over max_length is dropped), bfd packing and the completion-only packing collator. It
counts the unmasked tokens of every packed training row and attributes each packed row to its source row by its token
sequence. Each row is also counted alone through the same collator; the two counts must agree row by row, so the
per-row counts the builder adds up are the packed ones. It reports, per source, rows, rows dropped for length, tokens
and trained tokens, for the train split as packed and for the whole file (both splits), and the script share of each.

``build`` orders the script rows family by family (lead's ruling from R24, one pool, no type quota): repeatedly the
remaining row that minimizes ``(rows already taken from its family, h)``, h the seeded priority
(``sha256(f"{id}#{seed}")``, ascending, id breaking ties), so each family gives one row per round. It takes
the longest prefix whose script share stays at or under ``max_share`` on both measures, and writes the scripts it kept,
the built file and a record. It refuses, writing nothing, when the replay trains no tokens (the share has no meaning
even with zero scripts), or when even zero scripts are over.

Script rows enter only as b-min targets (lead 17:53): ``--targets DIR`` is what ``halo_env.bmin_select --out`` writes,
``selection.json`` and ``targets.jsonl``. :func:`targets_input` refuses, before Halo is loaded, unless

1. the selection's verdict is COMPLETE (PASS and KILL are the yield screen's outcomes, never training input);
2. targets.jsonl's sha256 is the selection's ``targets_sha256`` and each reply's sha256 its ``reply_sha256``;
3. every target row passes ``r4bank_guard.refuse`` as written (``family_id`` and ``procedure`` live only there);
4. its one source, ``bmin-self`` (the parent as its own teacher), is registered in recipe/r4dose-sources.json, the
   only place it is: judge_sft's rows, sft-sources.json and its teachers don't admit it. The gate records that
   file's sha256;
5. the selection's ``serving.weights`` is the parent this build trains, ``model_name_or_path@model_revision`` of the
   ``--config`` yaml (R4BASE): targets another parent wrote are refused.

The all-pass cap (rung-2 round 20 item 5; lead's ruling on team C's finding): bmin_select keeps 4A <= N over the
targets it writes (A all-pass prompts among N). The all-pass set is ``all_pass_prompts`` minus ``all_pass_cap.dropped``;
a selection without those fields, or whose cap facts disagree with its targets, is refused. choose_k's prefix ignores
all-pass status, so after the dose cut :func:`dose_pick` rechecks 4A <= N over the dosed prompts: surplus all-pass
prompts are dropped in bmin_select's order (highest ``sha256("bmin-allpass-v1|<prompt id>")`` first), then
non-all-pass prompts refill in choose_k's order while the whole-file share stays within the dose (the first that
doesn't fit ends the refill, as in choose_k). A script the measured packed share then removes triggers the same
recheck on what is left. r4dose.json records A and N before and after, and every prompt placed then removed under the
reason that removed it: ``dropped`` (the cap, at the dose), ``cut_after_measure`` (the measured packed share) and
``dropped_after_measure`` (the cap again, after a cut); with ``refilled``, the prefix and the refills are exactly the
kept rows plus those three lists.

``next_script`` is what the next larger dose changes, found by picking, not predicted (lead 12-02, team A's property):
dose_pick's kept set depends on the dose only through the largest whole-file script total it admits, so
:func:`next_dose` reruns dose_pick at the smallest total the current pick rejected, then the next, until the kept set
changes, and records that dose and the rows it adds and removes. A larger dose can readmit a capped all-pass prompt or
newly trigger the cap, so the change need not be "the next row in order". It compares dose_pick's sets on whole-file
counts, before any measured cut.

A dose over MAX_SHARE must contain the MAX_SHARE build (lead 12-02): ``--superset-of`` names that build's r4dose.json,
and the build refuses, writing nothing, unless the base has the same seed, replay and targets, its kept rows are these
targets' rows byte for byte, and every one of them is kept here. The order nests, but the dosed sets need not when the
all-pass cap binds (team A's counterexample), so the check compares sets and names any displaced row id.

GATE (BT-GATE, lead 09:47Z and 09:58Z): a selection whose ``source`` is ``bmin-self-gated`` (recipe/gate_select.py's)
is admitted only with ``--gate-base DIR``, the bmin_select selection it was gated from. :func:`gated_check` refuses
unless the base is COMPLETE and is the selection's base (selection and targets sha256); the gate is T 0.5 under the
pinned editor, route check and parser (recipe/gate_edit.py); serving is the base's; every target is a base target (same
prompt, subseed, family, procedure, messages; no rescued attempt, no other draw), its pre-edit hashes are the base's,
and its reply is byte for byte what the editor makes of the base reply when run again now (node and the vendored acorn);
the all-pass prompts are the base's retained ones among the targets. No mixing: every target of a gated selection is
``bmin-self-gated`` and every target of an ungated one is not, so a dose is all one source and its refills (choose_k's
order, the all-pass refill) come only from the same selection. Rows keep the selection's source.

Each target becomes one row: its prompt messages (a system then a user message, text only) and its first reply as the
assistant turn, the strings byte for byte, in judge_rows.message shape, id ``bmin/<prompt_id>#<subseed>``. Nothing is
re-rendered or re-verified. A prompt with two targets is refused.

R4BANK (lead R4GUARD-B): both inputs, every row and each file's path, go through ``halo_env.r4bank_guard.refuse``, the
one procedure rule, before anything is measured or Halo is loaded. A row naming a held-out procedure (bare or any
variant), anything team G's training_conflicts refuses, or a guard that can't read R4BANK's manifest refuses the run.
R5BANK (lead 12-03, after R5GUARD-WIRE): the same inputs, rows and paths, and the built file, also go through
``halo_env.r5bank_guard`` (the committed R5 bank, blob and canon pinned): a seed of blocks 440 to 443 or their unseen
pools, r4bank's rule, or judged text shared with a bank world at the gate's rule refuses the run, and so does a bank
that cannot be read as committed. Its refusals are ``r4bank_guard.Refused`` here, so the command prints them as it
prints R4BANK's. The gate records ``r5bank_guard`` (all zeros, or nothing is written).
The gate's ``inputs.scripts`` is targets.jsonl as selected (its sha256 is the selection's ``targets_sha256``); the
converted rows are in ``built``.

    HALO_ROOT=<halo> python3 recipe/r4dose.py measure --replay R.jsonl --targets DIR [--config SFT.yaml]
    HALO_ROOT=<halo> python3 recipe/r4dose.py build --replay R.jsonl --targets DIR --seed N --out DIR \\
        [--max-share 0.25] [--config SFT.yaml] [--superset-of QUARTER/r4dose.json] [--gate-base BMIN_SELECT_DIR]

Each prints one JSON line last; exit 1 on a refusal or a failed consistency check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

RECIPE = Path(__file__).resolve().parent
sys.path[:0] = [str(RECIPE), str(RECIPE / "verify")]
import judge_rows as jr  # noqa: E402
import token_mix as tm  # noqa: E402

sys.path.insert(0, str(RECIPE.parent / "halo_env"))
from halo_env import r4bank_guard, r5bank_guard, train_fence  # noqa: E402  (no guard, no run: an import failure stops the module)

CONFIG = RECIPE / "qwen3.8-27b" / "r4_sft.yaml"  # rung 4's yaml (lead 12-02); its counts are judge_sft's
SOURCES_PATH = RECIPE / "r4dose-sources.json"  # r4dose's own registry (team C: sft-sources.json is pinned by replay320)
SOURCE = "bmin-self"  # the parent P's own verified first replies: P as its own teacher, on this path only
GATED_SOURCE = "bmin-self-gated"  # BT-GATE: bmin-self targets through recipe/gate_edit.py, re-verified (gate_select)
GATE_SELECT_NAME = "gate-select"
TARGET_FIELDS = ("prompt_id", "family_id", "procedure", "app", "opportunity", "prompt_seed", "subseed", "priority",
                 "messages")
PROMPT_ROLES = ["system", "user"]
ALL_PASS_SEED = "bmin-allpass-v1"  # halo_env.bmin_select CAP_SEED
ALL_PASS_RULE = ("4A <= N over the dosed prompts (A all-pass among N); surplus all-pass prompts dropped, highest "
                 f"sha256('{ALL_PASS_SEED}|<prompt id>') first; non-all-pass prompts refill in choose_k's order while the "
                 "whole-file share stays within the dose")
MAX_SHARE = 0.25  # R12 DECISION (rung-2.md, lead 14:33 UTC 2026-12-02)
PRIORITY_RULE = "int.from_bytes(sha256(f'{id}#{seed}').digest()[:8], 'big'), ascending; id breaks ties"
KINDS = ("replay", "script")
NEXT_RULE = ("the smallest dose above max_share at which dose_pick's kept set (whole-file counts, before any measured "
             "cut) differs: the rows it adds and removes, in pick order; id the first added")
ORDER_RULE = ("family round-robin: repeatedly the remaining row minimizing (rows already taken from its family_id, "
              "priority), priority = " + PRIORITY_RULE + "; choose_k takes a prefix of it, the all-pass refill follows it")


class DoseRefused(ValueError):
    """The dose can't be met: nothing is written."""


class TargetsRefused(DoseRefused):
    """The targets directory breaks the input spec: nothing is measured or written."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_rows(path: Path) -> list[dict]:
    return tm.rows_of(Path(path).read_bytes())


def parent_weights(config: Path) -> str:
    """``model_name_or_path@model_revision`` of the SFT yaml: the weights the build trains."""
    import yaml

    cfg = yaml.safe_load(Path(config).read_text())
    return f"{cfg['model_name_or_path']}@{cfg['model_revision']}"


def _prompt_ok(messages) -> bool:
    return (isinstance(messages, list) and [m.get("role") if isinstance(m, dict) else None for m in messages] == PROMPT_ROLES
            and all(isinstance(m["content"], str) and all(v is None for k, v in m.items() if k not in ("role", "content"))
                    for m in messages))


def source_of(selection: dict, targets: list[dict], gate_base: Path | None) -> str:
    """The one source of a selection's rows: bmin-self (a bmin_select selection, no ``source``) or bmin-self-gated
    (gate_select's). Refuses an unknown source, a target of another source than its selection's (no mixing), and
    ``--gate-base`` given or missing against the source."""
    named = selection.get("source")
    if named is None:
        source = SOURCE
    elif named == GATED_SOURCE:
        source = GATED_SOURCE
    else:
        raise TargetsRefused(f"selection.json source {named!r} is neither {SOURCE!r} (no source) nor {GATED_SOURCE!r}")
    mixed = [f"{t.get('prompt_id')} is {t.get('source', SOURCE)!r}" for t in targets if t.get("source", SOURCE) != source]
    if mixed:
        raise TargetsRefused(f"a {source} selection holds rows of another source (no mixing): {'; '.join(mixed[:3])}")
    if source == GATED_SOURCE and gate_base is None:
        raise TargetsRefused(f"a {GATED_SOURCE} selection needs --gate-base: the bmin_select selection it was gated from")
    if source == SOURCE and gate_base is not None:
        raise TargetsRefused(f"--gate-base is for a {GATED_SOURCE} selection; this one is {SOURCE}")
    return source


def reverify_check(selection: dict, projection: bool = False) -> dict | None:
    """Open item (b), Peer 1105a: the gated selection was made from the re-verify job's own non-dry output. Its
    ``reverify`` names the job's receipt (repo-relative path and sha256); the receipt file must still hash to it, say
    dry false, no failure and every shard rc 0, and name the selection's attempts (gated-verify.jsonl) by sha256.
    ``projection`` (recipe/gate_project.py only, no CLI flag) admits a selection with no receipt, recorded as such:
    bake_train refuses any gate dose without a non-dry receipt."""
    rv = selection.get("reverify")
    if rv is None and projection:
        return None
    if not isinstance(rv, dict) or rv.get("dry") is not False:
        raise TargetsRefused("gated selection: no non-dry re-verify receipt: only the real re-verify's output builds a dose")
    path = Path(rv.get("receipt") or "")
    path = path if path.is_absolute() else RECIPE.parent / path
    raw = path.read_bytes() if path.is_file() else None
    if raw is None or sha256_bytes(raw) != rv.get("receipt_sha256"):
        raise TargetsRefused(f"gated selection: the re-verify receipt {rv.get('receipt')} is missing or not its sha256")
    rec = json.loads(raw)
    rc = rec.get("verify_rc") or {}
    if (rec.get("dry") is not False or rec.get("failure") != "" or not rc or sorted(rc) != sorted(rec.get("shards") or [])
            or any(v != 0 for v in rc.values())):
        raise TargetsRefused("gated selection: the re-verify receipt is dry, failed or has a failed shard")
    if not ((rec.get("files_sha256") or {}).get("gated-verify.jsonl") == rv.get("gated_verify_sha256")
            == selection.get("attempts_sha256")):
        raise TargetsRefused("gated selection: its attempts are not the receipt's gated-verify.jsonl")
    return {k: rv.get(k) for k in ("receipt", "receipt_sha256", "dry", "input_sha256", "base", "draws",
                                   "gated_verify_sha256", "shards", "targets_sha256")}


def _bound_file(rel: str | None, want: str | None, what: str) -> bytes:
    path = Path(rel or "")
    path = path if path.is_absolute() else RECIPE.parent / path
    raw = path.read_bytes() if rel and path.is_file() else None
    if raw is None or not want or sha256_bytes(raw) != want:
        raise TargetsRefused(f"gated selection: the {what} {rel} is missing or not the one the named re-verify job read "
                             "(sha256)")
    return raw


def reconcile(selection: dict, body: bytes, base_dir: Path) -> dict:
    """5a (Peer 1220a (b), 1320a): the targets are the named re-verify job's own admissions. Every input of that job is
    read back by the hash its receipt records (gated-verify.jsonl, gate-input.json, the manifest; the base verify
    records by the base selection's attempts_sha256), each target must be a passing record of that job with the same
    record digest, and recipe/gate_select.py's ``select`` rerun on those records must give targets.jsonl byte for byte
    and the selection's log facts (counts, all-pass, disposition, ledger). A target set from one job never binds to
    another job's receipt."""
    import gate_select as gs

    rv = selection["reverify"]
    rec = json.loads(_bound_file(rv.get("receipt"), rv.get("receipt_sha256"), "re-verify receipt"))
    paths = rv.get("paths") or {}
    attempts = _bound_file(paths.get("attempts"), (rec.get("files_sha256") or {}).get("gated-verify.jsonl"),
                           "re-verify records (gated-verify.jsonl)")
    inp_raw = _bound_file(paths.get("input"), (rec.get("input") or {}).get("sha256"), "re-verify input")
    manifest = json.loads(_bound_file(paths.get("manifest"), (rec.get("manifest") or {}).get("sha256"), "manifest"))
    p = Path(paths.get("base_attempts") or "")
    p = p if p.is_absolute() else RECIPE.parent / p
    if not paths.get("base_attempts") or not p.is_file():
        raise TargetsRefused(f"gated selection: the base verify records {paths.get('base_attempts')} are missing")
    base_records = p.read_bytes()
    inp = json.loads(inp_raw)
    want_base = {k: (selection.get("base") or {}).get(k) for k in ("selection_sha256", "targets_sha256")}
    if inp.get("base") != want_base:
        raise TargetsRefused("gated selection: the named re-verify job was not gated from this selection's base")
    try:
        base = gs.load_base(base_dir, base_records, manifest)
    except gs.BaseRefused as e:
        raise TargetsRefused(f"gated selection: {e}") from None
    want = gs.expected(base)
    edited = {k for k, v in want.items() if "refused" not in v}
    if sorted(inp.get("keys") or []) != sorted(edited) or (rec.get("input") or {}).get("draws") != len(edited):
        raise TargetsRefused("gated selection: the named re-verify job's draws are not exactly the edited base targets")
    records = gs.rows(attempts)
    by_key = {gs.key(r.get("prompt_id"), r.get("subseed", -1)): r for r in records}
    items = {i["id"]: i for i in manifest["items"]}
    for t in tm.rows_of(body):
        k = gs.key(t.get("prompt_id"), t.get("subseed", -1))
        r = by_key.get(k)
        if r is None or t.get("prompt_id") not in items:
            raise TargetsRefused(f"{k}: no record of it in the named re-verify job")
        why = gs.bs.reasons(items[t["prompt_id"]], r)
        if why:
            raise TargetsRefused(f"{k}: the named re-verify job records {','.join(why)}: it is not admitted there")
        if gs.bs.record_sha(r) != t.get("record_sha256"):
            raise TargetsRefused(f"{k}: its record_sha256 {t.get('record_sha256')} is not the named re-verify job's "
                                 f"record of it, {gs.bs.record_sha(r)}")
    got = gs.select(manifest, base, records, want=want)
    if got["verdict"] != "COMPLETE":
        raise TargetsRefused(f"gated selection: the named re-verify job's records select {got['verdict']}: "
                             f"{got['problems'][:3]}")
    text = "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in got["targets"]).encode()
    if text != body:
        raise TargetsRefused("gated selection: its admitted membership is not the named re-verify job's (targets.jsonl "
                             "is not gate_select's selection from that job's records, byte for byte)")
    try:
        disp, ledger = gs.disposition(got, base, got["log"])
    except gs.BaseRefused as e:
        raise TargetsRefused(f"gated selection: {e}") from None
    facts = {"counts": got["counts"], "all_pass_prompts": got["all_pass_prompts"], "all_pass_cap": got["all_pass_cap"],
             "disposition": disp, "ledger": ledger, "attempts_sha256": sha256_bytes(attempts)}
    differ = sorted(k for k, v in facts.items() if selection.get(k) != v)
    if rv.get("targets_sha256") != sha256_bytes(body):
        differ.append("reverify.targets_sha256")
    if differ:
        raise TargetsRefused(f"gated selection: its {', '.join(differ)} are not the named re-verify job's")
    return {"attempts_sha256": sha256_bytes(attempts), "input_sha256": sha256_bytes(inp_raw),
            "manifest_sha256": (rec.get("manifest") or {}).get("sha256"), "targets_sha256": sha256_bytes(body),
            "admitted": len(got["targets"]), "records": len(records)}


def gated_check(selection: dict, targets: list[dict], base_dir: Path, projection: bool = False,
                targets_body: bytes | None = None) -> dict:
    """The gated selection is its base's targets, edited by the pinned editor now (see the module doc), made from the
    re-verify job's non-dry output (:func:`reverify_check`); the record's ``targets.gate``. TargetsRefused naming the
    first problem otherwise."""
    import gate_edit as ge

    reverify = reverify_check(selection, projection)

    base_dir = Path(base_dir)
    base_bytes = (base_dir / "selection.json").read_bytes()
    base = json.loads(base_bytes)
    body = (base_dir / "targets.jsonl").read_bytes()
    want = selection.get("base") or {}
    problems = []
    if base.get("verdict") != "COMPLETE":
        problems.append(f"the base verdict is {base.get('verdict')!r}")
    if sha256_bytes(base_bytes) != want.get("selection_sha256"):
        problems.append("the base selection.json is not the one this selection names")
    if not (sha256_bytes(body) == base.get("targets_sha256") == want.get("targets_sha256")):
        problems.append("the base targets.jsonl is not the one this selection names")
    if selection.get("name") != GATE_SELECT_NAME:
        problems.append(f"selection name {selection.get('name')!r} is not {GATE_SELECT_NAME!r}")
    gate = selection.get("gate") or {}
    pins = {"t": ge.T, "version": ge.VERSION, "mjs_sha256": ge.MJS_SHA256, "route_sha256": ge.ROUTE_SHA256,
            "parser": ge.PARSER}
    problems += [f"gate {k} {gate.get(k)!r} is not {v!r}" for k, v in pins.items() if gate.get(k) != v]
    problems += ge.pins_problems()
    if selection.get("serving") != base.get("serving"):
        problems.append("its serving is not the base's")
    if problems:
        raise TargetsRefused("gated selection: " + "; ".join(problems))
    base_by = {f"{t['prompt_id']}#{t['subseed']}": t for t in tm.rows_of(body)}
    keys = []
    for t in targets:
        k = f"{t.get('prompt_id')}#{t.get('subseed')}"
        b = base_by.get(k)
        if b is None:
            raise TargetsRefused(f"{k} is not a base target: no rescued attempt and no other draw")
        differ = [f for f in TARGET_FIELDS if t.get(f) != b.get(f)]
        g = t.get("gate") or {}
        if g.get("reply_sha256_before") != b["reply_sha256"] or g.get("script_sha256_before") != b["script_sha256"]:
            differ.append("gate.*_before")
        if g.get("t") != ge.T:
            differ.append("gate.t")
        if differ:
            raise TargetsRefused(f"{k}: {', '.join(differ)} not the base target's")
        keys.append(k)
    fresh = ge.gate_replies({k: base_by[k]["reply"] for k in keys}, ge.T)
    for t, k in zip(targets, keys):
        got = fresh[k]
        if "refused" in got:
            raise TargetsRefused(f"{k}: the editor refuses the base reply now ({got['refused']})")
        if got["reply"] != t.get("reply"):
            raise TargetsRefused(f"{k}: the reply is not the editor's edit of the base reply, byte for byte")
    retained = set(base.get("all_pass_prompts") or []) - set((base.get("all_pass_cap") or {}).get("dropped") or [])
    pids = {t["prompt_id"] for t in targets}
    listed = set(selection.get("all_pass_prompts") or [])
    if not listed <= retained or (retained & pids) - listed:
        raise TargetsRefused("the all-pass prompts are not the base's retained all-pass prompts among the targets")
    reconciled = None if reverify is None else reconcile(selection, targets_body if targets_body is not None else
                                                         "".join(json.dumps(t, ensure_ascii=False) + "\n"
                                                                 for t in targets).encode(), base_dir)
    return {"base": {"selection_sha256": want["selection_sha256"], "targets_sha256": want["targets_sha256"],
                     "targets": len(base_by)}, **pins, "edited_again": len(keys), "reverify": reverify,
            "reconciled": reconciled,
            "projection": reverify is None, "disposition": selection.get("disposition"), "ledger": selection.get("ledger")}


def targets_input(target_dir: Path, config: Path, gate_base: Path | None = None,
                  projection: bool = False) -> tuple[bytes, bytes, dict]:
    """(targets.jsonl as selected, the script rows it becomes, the selection facts the record keeps) for a bmin_select
    or gate_select --out directory, or TargetsRefused (r4bank_guard.Refused for the guard) naming the first rule it
    breaks."""
    target_dir = Path(target_dir)
    sel_bytes = (target_dir / "selection.json").read_bytes()
    selection = json.loads(sel_bytes)
    if selection.get("verdict") != "COMPLETE":
        raise TargetsRefused(f"selection.json verdict {selection.get('verdict')!r}: only COMPLETE targets train")
    path = target_dir / "targets.jsonl"
    body = path.read_bytes()
    if sha256_bytes(body) != selection.get("targets_sha256"):
        raise TargetsRefused(f"targets.jsonl sha256 {sha256_bytes(body)} is not selection.json targets_sha256 "
                             f"{selection.get('targets_sha256')}")
    parent = parent_weights(config)
    serving = selection.get("serving")
    weights = serving.get("weights") if isinstance(serving, dict) else None
    if weights != parent:
        raise TargetsRefused(f"selection.json serving.weights {weights!r} is not the parent this build trains, {parent} "
                             f"({Path(config).name})")
    targets = tm.rows_of(body)
    source = source_of(selection, targets, gate_base)
    registered = json.loads(Path(SOURCES_PATH).read_text())
    if source not in registered:
        raise TargetsRefused(f"{source} is not registered in r4dose-sources.json: the parent as its own teacher is "
                             "admitted only there")
    gate = gated_check(selection, targets, gate_base, projection, body) if source == GATED_SOURCE else None
    r4bank_guard.refuse(targets, path)
    r5_refuse(targets, path)
    train_fence.refuse(targets, path)  # the FRESH-BLOCK fence (fenced training block 8): a r4bank_guard.Refused too
    all_pass = all_pass_of(selection, targets)
    rows, seen = [], set()
    for t in targets:
        pid = t.get("prompt_id")
        if pid in seen:
            raise TargetsRefused(f"prompt {pid} has 2 targets: one target per prompt")
        seen.add(pid)
        if not isinstance(t.get("family_id"), str) or not t["family_id"]:
            raise TargetsRefused(f"{pid}: no family_id: the script order interleaves families")
        reply = t.get("reply")
        if not isinstance(reply, str) or sha256_bytes(reply.encode()) != t.get("reply_sha256"):
            got = sha256_bytes(reply.encode()) if isinstance(reply, str) else None
            raise TargetsRefused(f"{pid}: sha256 of reply {got} is not its reply_sha256 {t.get('reply_sha256')}")
        if not _prompt_ok(t.get("messages")):
            raise TargetsRefused(f"{pid}: messages {json.dumps(t.get('messages'))[:200]} are not a system then a user "
                                 "message, text only")
        rows.append({"id": f"bmin/{pid}#{t['subseed']}", "source": source, "tools": "null",
                     "messages": [jr.message(m["role"], m["content"]) for m in t["messages"]]
                     + [jr.message("assistant", reply)]})
    for row in rows:  # judge_sft's row shape (one column type for Halo's loader), the source aside
        bad = jr.row_problems({**row, "source": jr.REPLAY_SOURCE})
        if bad:
            raise TargetsRefused(f"{row['id']}: " + "; ".join(bad))
    facts = {"selection_sha256": sha256_bytes(sel_bytes), "targets_sha256": selection["targets_sha256"],
             "verdict": selection["verdict"], "rows": len(rows), "parent": parent, "serving": serving,
             "manifest": selection.get("manifest"), "source": source, "all_pass": sorted(all_pass),
             **({"gate": gate} if gate is not None else {})}
    return body, jr.dumps(rows), facts


def priority(row_id: str, seed: int) -> tuple[int, str]:
    return int.from_bytes(hashlib.sha256(f"{row_id}#{seed}".encode()).digest()[:8], "big"), row_id


def script_order(rows: list[dict], seed: int, family: dict[str, str]) -> list[dict]:
    """``rows`` in the family round-robin order (:data:`ORDER_RULE`). Taking the minimum of (taken from the family,
    priority) each step is the same as sorting by (the row's rank within its family by priority, priority): a family's
    next row always has the lowest key it holds, and its key only grows."""
    rank: dict[str, int] = {}
    seen: dict[str, int] = {}
    for r in sorted(rows, key=lambda r: priority(r["id"], seed)):
        f = family[r["id"]]
        rank[r["id"]] = seen.get(f, 0)
        seen[f] = rank[r["id"]] + 1
    return sorted(rows, key=lambda r: (rank[r["id"]], priority(r["id"], seed)))


def choose_k(script_trained: list[int], replay_trained: int, max_share: float) -> int:
    """The longest prefix of ``script_trained`` (counts in priority order) whose share of all trained tokens stays at or
    under ``max_share``. Refuses when the replay trains nothing (no share is defined at zero scripts)."""
    if replay_trained <= 0:
        raise DoseRefused("the replay rows train no tokens, so no script share is defined, even at zero scripts")
    k = total = 0
    for n in script_trained:
        if (total + n) / (total + n + replay_trained) > max_share:
            break
        total += n
        k += 1
    return k


def _cap_rank(pid: str) -> str:
    return hashlib.sha256(f"{ALL_PASS_SEED}|{pid}".encode()).hexdigest()


def _a_n(kept: list[str], prompt: dict[str, str], all_pass: set[str]) -> dict:
    return {"A": sum(prompt[i] in all_pass for i in kept), "N": len(kept)}


def trim_all_pass(kept: list[str], prompt: dict[str, str], all_pass: set[str]) -> tuple[list[str], list[str]]:
    """``kept`` (row ids) with surplus all-pass rows removed, highest cap rank first, until 4A <= N; and the prompt ids
    removed, in that order."""
    kept, dropped = list(kept), []
    while 4 * _a_n(kept, prompt, all_pass)["A"] > len(kept):
        victim = max((i for i in kept if prompt[i] in all_pass), key=lambda i: _cap_rank(prompt[i]))
        kept.remove(victim)
        dropped.append(prompt[victim])
    return kept, dropped


def dose_pick(order: list[str], counts: dict[str, int], replay_trained: int, max_share: float, prompt: dict[str, str],
              all_pass: set[str]) -> tuple[list[str], dict]:
    """choose_k's prefix of ``order`` (row ids), then the all-pass recheck: the kept row ids (the prefix's survivors,
    then the refills) and what the recheck did."""
    kept, info, _ = _pick(order, counts, replay_trained, max_share, prompt, all_pass)
    return kept, info


def _pick(order: list[str], counts: dict[str, int], replay_trained: int, max_share: float, prompt: dict[str, str],
          all_pass: set[str]) -> tuple[list[str], dict, int | None]:
    """dose_pick, and the smallest script total it compared against the dose and rejected (None: it rejected none)."""
    k = choose_k([counts[i] for i in order], replay_trained, max_share)
    rejected = [sum(counts[i] for i in order[:k + 1])] if k < len(order) else []  # where choose_k stopped
    before = _a_n(order[:k], prompt, all_pass)
    kept, dropped = trim_all_pass(order[:k], prompt, all_pass)
    refilled = []
    if dropped:
        total = sum(counts[i] for i in kept)
        for i in order[k:]:
            if prompt[i] in all_pass:
                continue
            if (total + counts[i]) / (total + counts[i] + replay_trained) > max_share:
                rejected.append(total + counts[i])
                break
            kept.append(i)
            refilled.append(prompt[i])
            total += counts[i]
    return kept, {"rule": ALL_PASS_RULE, "all_pass_in_selection": len(all_pass), "before": before,
                  "after": _a_n(kept, prompt, all_pass), "dropped": dropped, "refilled": refilled}, min(rejected, default=None)


def next_dose(order: list[str], counts: dict[str, int], replay_trained: int, max_share: float, prompt: dict[str, str],
              all_pass: set[str]) -> dict | None:
    """The smallest dose above ``max_share`` whose dose_pick differs, by picking there: each comparison in dose_pick is
    a script total against the budget, so the pick can only change at a total the current pick rejected. None when no
    larger dose changes it."""
    kept, _, t = _pick(order, counts, replay_trained, max_share, prompt, all_pass)
    was, top = set(kept), sum(counts[i] for i in order)
    while t is not None and t <= top:  # past every script's total no comparison rejects
        share = t / (t + replay_trained)
        kept2, _, rejected = _pick(order, counts, replay_trained, share, prompt, all_pass)
        if set(kept2) != was:
            now = set(kept2)
            return {"dose": share, "added": [i for i in kept2 if i not in was], "removed": [i for i in kept if i not in now],
                    "scripts": len(kept2), "trained": sum(counts[i] for i in kept2)}
        t = None if rejected is None else max(rejected, t + 1)  # strictly up (a stubbed choose_k can repeat a total)
    return None


def displaced(lower: list[str], higher: list[str]) -> list[str]:
    """The row ids of a lower dose's build that a higher dose's build leaves out, in the lower build's order. The two
    sets nest by construction only when no all-pass prompt is capped (team A's counterexample), so this compares sets."""
    kept = set(higher)
    return [i for i in lower if i not in kept]


def superset_base(path: Path | None, max_share: float) -> dict | None:
    """The R12 dose build (``max_share`` == MAX_SHARE) a build above that dose must contain, read from its r4dose.json;
    None for a build at or under it. Refuses a missing or non-comparable base before anything is measured."""
    if max_share <= MAX_SHARE:
        if path is not None:
            raise DoseRefused(f"--superset-of names a base for a dose of {max_share}: a superset base is the {MAX_SHARE} "
                              f"build, for a dose above it")
        return None
    if path is None:
        raise DoseRefused(f"a dose of {max_share} is over {MAX_SHARE}: name the {MAX_SHARE} build it must contain "
                          f"(--superset-of its r4dose.json)")
    try:
        data = Path(path).read_bytes()
        base = json.loads(data)
    except (OSError, ValueError) as e:
        raise DoseRefused(f"the superset base can't be read: {e}") from e
    if not isinstance(base, dict):
        raise DoseRefused("the superset base is not an r4dose.json record")
    if base.get("max_share") != MAX_SHARE:
        raise DoseRefused(f"the superset base's max_share is {base.get('max_share')}, not {MAX_SHARE}")
    base["_sha256"] = sha256_bytes(data)
    return base


def refuse_unless_superset(base: dict | None, ids: list[str], by_id: dict[str, dict], seed: int, replay: bytes,
                           targets: bytes) -> dict | None:
    """The base's kept rows must be this build's rows (same seed, replay and targets; its kept ids name rows of these
    targets, byte for byte by their sha256) and all of them must be kept here. The record's ``contains`` section."""
    if base is None:
        return None
    problems = []
    if base.get("seed") != seed:
        problems.append(f"seed {base.get('seed')} != {seed}")
    if (base.get("replay") or {}).get("sha256") != sha256_bytes(replay):
        problems.append("its replay is not this build's")
    if (base.get("scripts_in") or {}).get("sha256") != sha256_bytes(targets):
        problems.append("its targets are not this build's")
    kept = base.get("scripts_kept") or {}
    base_ids = [i for i in kept.get("ids") or [] if isinstance(i, str)]
    unknown = [i for i in base_ids if i not in by_id]
    if unknown:
        problems.append(f"it keeps rows these targets don't hold: {unknown[:5]}")
    elif sha256_bytes(jr.dumps(by_id[i] for i in base_ids)) != kept.get("sha256"):
        problems.append("its kept rows' sha256 is not these targets' rows'")
    if problems:
        raise DoseRefused("the superset base is not comparable: " + "; ".join(problems))
    gone = displaced(base_ids, ids)
    if gone:
        raise DoseRefused(f"a dose of {len(ids)} scripts displaces {len(gone)} of the {MAX_SHARE} build's: {gone}")
    return {"max_share": base["max_share"], "rows": len(base_ids), "r4dose_sha256": base["_sha256"],
            "scripts_kept_sha256": kept["sha256"], "displaced": gone}


def all_pass_of(selection: dict, targets: list[dict]) -> set[str]:
    """The retained all-pass prompts (``all_pass_prompts`` minus ``all_pass_cap.dropped``), once the selection's cap
    facts are shown to agree with its targets; TargetsRefused otherwise."""
    listed, cap = selection.get("all_pass_prompts"), selection.get("all_pass_cap")
    if not isinstance(listed, list) or not isinstance(cap, dict) or not isinstance(cap.get("dropped"), list):
        raise TargetsRefused("selection.json has no all-pass facts (all_pass_prompts, all_pass_cap.dropped): the all-pass "
                             "cap can't be rechecked after the dose cut")
    if cap.get("seed") != ALL_PASS_SEED:
        raise TargetsRefused(f"selection.json all-pass cap seed {cap.get('seed')!r} is not {ALL_PASS_SEED!r}")
    pids = {t.get("prompt_id") for t in targets}
    dropped, listed = set(cap["dropped"]), set(listed)
    retained = listed - dropped
    problems = []
    if not dropped <= listed:
        problems.append(f"all-pass cap dropped {sorted(dropped - listed)[:3]} that all_pass_prompts doesn't list")
    if dropped & pids:
        problems.append(f"all-pass cap dropped {sorted(dropped & pids)[:3]}, still targets")
    if not retained <= pids:
        problems.append(f"all-pass prompts {sorted(retained - pids)[:3]} have no target")
    n = len(targets)
    if (selection.get("counts") or {}).get("targets_retained") != n or (cap.get("after") or {}).get("targets") != n \
            or (cap.get("after") or {}).get("all_pass") != len(retained):
        problems.append(f"all-pass cap counts {cap.get('after')}, targets_retained "
                        f"{(selection.get('counts') or {}).get('targets_retained')} disagree with {n} targets, "
                        f"{len(retained)} all-pass")
    if 4 * len(retained) > n:
        problems.append(f"the selection breaks its own all-pass cap: 4*{len(retained)} > {n}")
    if problems:
        raise TargetsRefused("selection.json: " + "; ".join(problems))
    return retained


def r5_guard() -> r5bank_guard.Guard:
    """R5BANK's guard on the committed bank; a bank that cannot be read as committed is r4bank_guard.Refused."""
    try:
        return r5bank_guard.Guard()
    except SystemExit as e:
        raise r4bank_guard.Refused(str(e)) from None


def r5_refuse(rows: list[dict], path: Path | None = None) -> None:
    """r5bank_guard's refusal on ``rows`` (and their path), as r4bank_guard.Refused."""
    try:
        r5bank_guard.refuse(r5_guard().conflicts(rows, path))
    except SystemExit as e:
        raise r4bank_guard.Refused(str(e)) from None


def share(counts: dict) -> float | None:
    trained = counts["replay"]["trained"] + counts["script"]["trained"]
    return counts["script"]["trained"] / trained if trained else None


def guard(data: bytes, path: Path | None = None) -> None:
    """r4bank_guard.refuse, then r5bank_guard's, then the FRESH-BLOCK fence (train_fence), on every row of one input
    (and its path): raises r4bank_guard.Refused."""
    r4bank_guard.refuse(tm.rows_of(data), path)
    r5_refuse(tm.rows_of(data), path)
    train_fence.refuse(tm.rows_of(data), path)


GATE_VERSION = 1


def gate_section(inputs: dict[str, tuple[bytes, Path | None]], built: bytes) -> dict:
    """r4dose.json's ``gate`` (team G's R4READ guard 15 binds to it): ``r4bank_guard`` in refuse mode on each input
    (``{name: (bytes, path)}``) and on the built file, team G's ``training_conflicts`` counted on its own, and the
    built file's sha256. Raises r4bank_guard.Refused, naming where, when any count is not 0: a written gate is all
    zeros."""
    from halo_env import r4bank_worlds

    procs = r4bank_guard.procedures()  # fails closed on a missing or short manifest
    parts = {**inputs, "built": (built, None)}
    found = {name: r4bank_guard.conflicts(tm.rows_of(data), path) for name, (data, path) in parts.items()}
    lane_g = {name: len(r4bank_worlds.training_conflicts(tm.rows_of(data), path)) for name, (data, path) in parts.items()}
    r5 = r5_guard()  # fails closed: no bank, no gate
    found5 = {name: r5.conflicts(tm.rows_of(data), path) for name, (data, path) in parts.items()}
    bad = [f"{name}: {line}" for lines_by in (found, found5) for name, lines in lines_by.items() for line in lines]
    if bad or any(lane_g.values()):
        more = f" (and {len(bad) - 5} more)" if len(bad) > 5 else ""
        raise r4bank_guard.Refused("r4dose gate: " + "; ".join(bad[:5]) + more)
    return {
        "kind": "r4dose", "version": GATE_VERSION,
        "r4bank_guard": {"mode": "refuse", "manifest_sha256": sha256_bytes(Path(r4bank_guard.MANIFEST).read_bytes()),
                         "procedures": len(procs),
                         "inputs": {name: {"sha256": sha256_bytes(data), "rows": len(tm.rows_of(data)),
                                           "conflicts": len(found[name])} for name, (data, _) in inputs.items()}},
        "training_conflicts": {"inputs": {name: lane_g[name] for name in inputs}, "built": lane_g["built"]},
        "r5bank_guard": {**r5.record(), "mode": "refuse",
                         "inputs": {name: {"sha256": sha256_bytes(data), "rows": len(tm.rows_of(data)),
                                           "conflicts": len(found5[name])} for name, (data, _) in inputs.items()},
                         "built": {"sha256": sha256_bytes(built), "conflicts": len(found5["built"])}},
        "built": {"path": "messages.jsonl", "sha256": sha256_bytes(built), "rows": len(tm.rows_of(built)),
                  "conflicts": len(found["built"])},
        "sources": {"path": "recipe/r4dose-sources.json", "sha256": sha256_bytes(Path(SOURCES_PATH).read_bytes())},
    }


def measure(halo, replay: bytes, scripts: bytes) -> dict:
    """The built file's trained tokens per source, packed train split and whole file (token_mix.measure_groups).
    ``problems`` lists any row whose packed count differs from its count alone, or that the packs hold other than
    once. Both inputs pass :func:`guard` first."""
    guard(replay)
    guard(scripts)
    kind = {r["id"]: "replay" for r in tm.rows_of(replay)}
    for r in tm.rows_of(scripts):
        if r["id"] in kind:
            raise DoseRefused(f"row id {r['id']!r} is in both files")
        kind[r["id"]] = "script"
    got = tm.measure_groups(halo, jr.combine(replay, scripts), kind, KINDS)
    return got | {"share": {"train_packed": share(got["train_packed"]), "whole_file": share(got["whole_file"])}}


def per_row_whole(halo, replay: bytes, scripts: bytes) -> dict[str, int]:
    """Each row's trained tokens counted alone (0 for a row over max_length), split-independent."""
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "messages.jsonl"
        path.write_bytes(jr.combine(replay, scripts))
        ds = halo.load([path])
        halo.prepare(ds)  # the collator the counts go through
        for split in ("train", "test"):
            for row in ds[split]:
                tok = halo.tokenize_row(row)
                out[row["id"]] = halo.trained(tok["input_ids"]) if halo.kept(tok) else 0
    return out


def prefer_order(order: list[dict], opportunity: dict[str, str], prefer: str | None) -> list[dict]:
    """``order`` with the rows whose target opportunity is ``prefer`` moved to the front (DOSE3 v3: hand-over cases
    up-weighted), each group keeping the family round-robin order. ``prefer`` None: ``order`` unchanged."""
    if prefer is None:
        return order
    return [r for r in order if opportunity[r["id"]] == prefer] + [r for r in order if opportunity[r["id"]] != prefer]


def lint_drop(order: list[dict]) -> tuple[list[dict], dict[str, list[str]]]:
    """``order`` without the rows whose script holds a dead filter loop (recipe/script_lint.py), and those rows."""
    import script_lint
    dropped = {r["id"]: script_lint.dead_filter_loops(script_lint.script_of(r)) for r in order}
    dropped = {i: d for i, d in dropped.items() if d}
    return [r for r in order if r["id"] not in dropped], dropped


def build(halo, replay_path: Path, targets_dir: Path, seed: int, max_share: float, out: Path, *,
          config: Path = CONFIG, superset_of: Path | None = None, gate_base: Path | None = None,
          projection: bool = False, prefer: str | None = None, lint: bool = False) -> dict:
    base = superset_base(superset_of, max_share)
    replay = Path(replay_path).read_bytes()
    guard(replay, replay_path)
    targets, scripts, facts = targets_input(targets_dir, config, gate_base, projection)
    guard(scripts)
    script_rows = tm.rows_of(scripts)
    by_id = {r["id"]: r for r in script_rows}
    prompt = {t_id: t_id[len("bmin/"):].rsplit("#", 1)[0] for t_id in by_id}
    all_pass = set(facts["all_pass"])
    raw = {f"bmin/{t['prompt_id']}#{t['subseed']}": t for t in tm.rows_of(targets)}
    order = script_order(script_rows, seed, {i: raw[i]["family_id"] for i in by_id})
    lint_dropped: dict[str, list[str]] = {}
    if lint:
        order, lint_dropped = lint_drop(order)
    order = prefer_order(order, {i: raw[i].get("opportunity") for i in by_id}, prefer)
    counts = per_row_whole(halo, replay, jr.dumps(order))
    replay_trained = sum(counts[r["id"]] for r in read_rows(replay_path))
    ids, check = dose_pick([r["id"] for r in order], counts, replay_trained, max_share, prompt, all_pass)
    check["dropped_after_measure"], check["cut_after_measure"] = [], []
    tried = []
    while True:
        result = measure(halo, replay, jr.dumps(by_id[i] for i in ids))
        if result["problems"]:
            raise DoseRefused("the packed and per-row counts disagree: " + "; ".join(result["problems"][:10]))
        over = {name: s for name, s in result["share"].items() if s is not None and s > max_share}
        tried.append({"scripts": len(ids), "share": result["share"]})
        if not over:
            break
        if not ids:
            raise DoseRefused(f"the script share is over {max_share} even with zero scripts: {over}")
        check["cut_after_measure"].append(prompt[ids[-1]])
        ids, more = trim_all_pass(ids[:-1], prompt, all_pass)  # the last kept script out, then the cap again
        check["dropped_after_measure"] += more
    check["after"] = _a_n(ids, prompt, all_pass)
    k = len(ids)
    kept_rows = [by_id[i] for i in ids]
    kept = jr.dumps(kept_rows)
    built = jr.combine(replay, kept)
    contains = refuse_unless_superset(base, ids, by_id, seed, replay, targets)
    gate = gate_section({"replay": (replay, Path(replay_path)), "scripts": (targets, Path(targets_dir) / "targets.jsonl")},
                        built)  # before any file is written
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scripts.jsonl").write_bytes(kept)
    (out / "messages.jsonl").write_bytes(built)
    nxt = next_dose([r["id"] for r in order], counts, replay_trained, max_share, prompt, all_pass)
    s_k = sum(counts[i] for i in ids)
    record = {
        "rule": f"script share of unmasked assistant tokens after packing <= {max_share} (R12 DECISION)",
        "max_share": max_share, "seed": seed, "priority": PRIORITY_RULE, "config": Path(config).name,
        "config_sha256": sha256_bytes(Path(config).read_bytes()), "yaml": None if halo is None else halo.shape,
        "replay": {"sha256": sha256_bytes(replay), "rows": len(read_rows(replay_path)), "trained": replay_trained},
        "targets": facts, "scripts_in": {"sha256": sha256_bytes(targets), "rows": len(script_rows)},
        "order": ORDER_RULE + (f"; then the rows whose opportunity is {prefer!r} moved first, each group in that "
                               "order" if prefer else ""),
        **({"prefer_opportunity": prefer} if prefer else {}),
        **({"lint": {"rule": "recipe/script_lint.py dead filter loops", "dropped": lint_dropped}} if lint else {}),
        "scripts_kept": {"rows": k, "ids": ids, "sha256": sha256_bytes(kept), "trained": s_k},
        "dosed": {"scripts": k, "families": len({raw[i]["family_id"] for i in ids}),
                  **{f"by_{key}": dict(sorted(Counter(str(raw[i].get(field)) for i in ids).items()))
                     for key, field in (("family", "family_id"), ("opportunity", "opportunity"), ("app", "app"))}},
        "all_pass": check, "contains": contains,
        "next_script": None if nxt is None else {
            "rule": NEXT_RULE, **nxt, "id": (nxt["added"] or [None])[0],
            "whole_file_share": nxt["trained"] / (nxt["trained"] + replay_trained)},
        "built": {"path": "messages.jsonl", "sha256": sha256_bytes(built), "order": "replay rows, then script rows"},
        "measured": {key: result[key] for key in ("collator", "train_packed", "whole_file", "share", "packs") if key in result},
        "tried": tried, "cpu_differences": None if halo is None else halo.cpu_differences, "gate": gate,
    }
    if facts.get("gate"):  # BT-GATE's ledger: the original base targets through re-verify to the dose (open item (b))
        g = facts["gate"]
        by_proc = {p: dict(v) for p, v in (g.get("ledger") or {}).items()}
        dosed = Counter(str(raw[i].get("procedure") or raw[i]["family_id"]) for i in ids)
        for p in by_proc:
            by_proc[p]["dosed"] = dosed.get(p, 0)
        if set(dosed) - set(by_proc) and g.get("ledger") is not None:
            raise DoseRefused(f"dosed procedures outside the selection's ledger: {sorted(set(dosed) - set(by_proc))}")
        record["gate_ledger"] = {
            "by_procedure": by_proc,
            "totals": {k: sum(v.get(k, 0) for v in by_proc.values()) for k in ("before", "queued", "passed", "selected", "dosed")},
            "disposition": dict(Counter(v.split(":", 1)[0] for v in (g.get("disposition") or {}).values())),
            "dosed_ids": ids, "built_sha256": sha256_bytes(built), "reverify": g.get("reverify"),
            "tokens": {"script_trained": s_k, "replay_trained": replay_trained, "packed": result.get("train_packed"),
                       "share": result.get("share")}}
    (out / "r4dose.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("measure", "build"):
        s = sub.add_parser(name)
        s.add_argument("--replay", type=Path, required=True)
        s.add_argument("--targets", type=Path, required=True, help="a halo_env.bmin_select --out directory")
        s.add_argument("--config", type=Path, default=CONFIG)
        if name == "build":
            s.add_argument("--seed", type=int, required=True)
            s.add_argument("--max-share", type=float, default=MAX_SHARE)
            s.add_argument("--out", type=Path, required=True)
            s.add_argument("--prefer-opportunity", default=None, choices=("hand_over", "act", "no_action"),
                           help="DOSE3 v3: rows with this target opportunity first in the order (default: none)")
            s.add_argument("--lint", action="store_true", help="leave out scripts with a dead filter loop (script_lint)")
            s.add_argument("--superset-of", type=Path, default=None,
                           help=f"a dose over {MAX_SHARE}: the {MAX_SHARE} build's r4dose.json, whose rows it must keep")
        s.add_argument("--gate-base", type=Path, default=None,
                       help=f"a {GATED_SOURCE} selection's base: the bmin_select --out directory it was gated from")
    a = p.parse_args(argv)
    try:
        guard(a.replay.read_bytes(), a.replay)
        _, scripts, _ = targets_input(a.targets, a.config, a.gate_base)
        if a.cmd == "build":
            superset_base(a.superset_of, a.max_share)
    except (DoseRefused, r4bank_guard.Refused) as e:
        print(json.dumps({"refused": str(e), "problems": [str(e)]}))
        return 1
    from halo_text import HaloText

    halo = HaloText(a.config)
    try:
        if halo.problems:
            raise DoseRefused("; ".join(halo.problems))
        if a.cmd == "measure":
            result = measure(halo, a.replay.read_bytes(), scripts)
            result.pop("per_row_trained")
            result["cpu_differences"] = halo.cpu_differences
            print(json.dumps(result))
            return 1 if result["problems"] else 0
        record = build(halo, a.replay, a.targets, a.seed, a.max_share, a.out, config=a.config,
                       superset_of=a.superset_of, gate_base=a.gate_base, prefer=a.prefer_opportunity, lint=a.lint)
        print(json.dumps({k: record[k] for k in ("max_share", "seed", "scripts_kept", "contains", "next_script",
                                                 "built", "measured")} | {"problems": []}))
        return 0
    except (DoseRefused, r4bank_guard.Refused) as e:
        print(json.dumps({"refused": str(e), "problems": [str(e)]}))
        return 1


if __name__ == "__main__":
    sys.exit(main())
