#!/usr/bin/env python3
"""Did every row of a workflow-mode eval come out of the compiler and the AgentRun interpreter? A read-time check of
one eval's two files (the summary ``<stem>.json`` and ``<stem>.trajectories.jsonl``), row by row. evalspec.py's
check_eval reads the summary's meta, the item set, the prompts and the cell sizes; it does not read the trajectory
header or what executed each row, so it accepts a row another executor produced. This does not replace it: run both.

It requires, and names every row that fails:

- the summary's meta and the trajectory header are the same object;
- ids are unique in both files, the same in both, and the item set of one workflow-mode eval in spec.json (count, ids
  hash, and per item the family, prompt seed, unseen seeds and user prompt);
- the meta says mode emit, format js, and the pinned compiler (host sha256 and commit, as spec.json records them), and
  every summary row says mode emit;
- compiler evidence on every checked reply: each attempt that carries a script carries the compiler's facts for it,
  and the episode carries the final script's;
- the final stage and the runs agree: an accepted final has one run per unseen seed (distinct, the item's own), each
  with the interpreter's counters and none of QuickJS's, and at most one target run; a refusal has no run and says why
  (the compiler's or validator's errors, or, for an episode that ended on an empty or cut-off reply after its nudge,
  the nudge in its messages and the nudge count);
- each accepted episode's unseen grades are the ones its summary row reports (pass rate, stage, first reply, repair
  turns, reward, target).

An item bank's eval (spec.json ``banks``, v3_wf: the items an items manifest lists) also needs:

- both files' rows in the manifest's order, each item once;
- the gold file spec.json pins (its sha256), and every graded run's expected values (each ``output.<key>`` test, each
  ``state.update`` and ``state.insert`` test) equal to the oracle's for that (id, seed) in it, no more and no fewer.

A failure on a bank's eval prints INCOMPLETE, as rung 3's pin names it (freeze-pins/rung3-v3-calibration-pin.md):
missing, duplicate, extra, mismatched or unparseable rows, and host faults (an errored or invalid episode, a run that
ended infra_error) the way every workflow-mode eval treats them here.

    python3 halo_env/cards/eval-q3b/verify_rows.py <stem> [<stem> ...] [--eval curated_wf]

Prints the sha256 of both files, the row counts and the failures. Never a pass or solved total, and by default no
count that shows how many scripts were accepted, so it can run on a sealed eval; ``--counts`` adds the attempt,
accepted, refused and run-record counts (for an eval that is already read).
Exit 0 when every stem verifies, 1 otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[2]
SPEC = HERE / "spec.json"

HOST_SHA256 = "a7af9f3e75a5f0f88b9f2a5830477c62b9a2e3fed2902176c1d2a630a058d281"
COMPILER_COMMIT = "fd651a1507ab2638d5476723e85756014855f080"
FACT_KEYS = {"tools", "writes", "handovers", "modelCalls", "loops", "effectSites"}  # what the compiler reports per script
INTERPRETER_COUNTERS = {"model_calls", "judge_calls", "effects", "code_calls", "wall_ms"}
QUICKJS_COUNTERS = {"judge_ms", "node_ms"}  # the code-mode host's own wait times; the bridge reports none
REFUSED_STAGES = ("invalid", "unparseable")
RUN_STATUSES = ("complete", "failed", "escalated")  # infra_error is a host fault: reported, never verified
MAX_LISTED = 40


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ids_sha256(ids) -> str:
    """As evalspec.ids_sha256: the item ids, sorted, joined by newlines."""
    return sha256("\n".join(sorted(ids)).encode())


def workflow_evals(spec: dict) -> dict:
    """The workflow-mode evals: spec.json's ``evals`` and its item banks (``banks``)."""
    evals = {**spec["evals"], **(spec.get("banks") or {})}
    return {name: ev for name, ev in evals.items() if ev.get("executor") == "workflow" and ev.get("items")}


def expected_of_tests(tests) -> dict:
    """``{test name: expected value}`` for a run's graded expectations, read from the checker's own test details
    (halo_worlds.core.check_run): ``output.<key>``, ``state.update.<table>.<id>`` and ``state.insert.<table>[i]``.
    ValueError when a detail does not parse."""
    out = {}
    decoder = json.JSONDecoder()
    for t in tests or []:
        name, detail = t.get("name") or "", t.get("detail") or ""
        if name.startswith("output."):
            lead = "expected "
        elif name.startswith("state.update."):
            lead = " to have "
        elif name.startswith("state.insert."):
            lead = " row with "
        else:
            continue
        at = detail.find(lead)
        if at < 0 or (lead == "expected " and at != 0):
            raise ValueError(f"test {name}: no expected value in its detail")
        out[name] = decoder.raw_decode(detail, at + len(lead))[0]
    return out


def expected_of_gold(expected: dict) -> dict:
    """The same ``{test name: expected value}`` from the oracle's ``Instance.expected()``, as the checker names them."""
    out = {f"output.{k}": v for k, v in (expected.get("output") or {}).items()}
    inserts: dict = {}
    for w in expected.get("writes") or []:
        if w["op"] == "update":
            out[f"state.update.{w['table']}.{w['id']}"] = w["set"]
        elif w["op"] == "insert":
            i = inserts[w["table"]] = inserts.get(w["table"], -1) + 1
            out[f"state.insert.{w['table']}[{i}]"] = {**w.get("match", {}), **{f"{k}~": v for k, v in w.get("contains", {}).items()}}
    return out


def read_gold(ev: dict) -> tuple[dict | None, str | None]:
    """``({(id, seed): expected}, None)`` from a bank's pinned gold file, or ``(None, why not)``."""
    pin = ev.get("gold") or {}
    path = Path(pin.get("path") or "")
    path = path if path.is_absolute() else WORK / path
    try:
        data = path.read_bytes()
    except OSError as error:
        return None, f"the gold file is unreadable: {error}"
    if sha256(data) != pin.get("sha256"):
        return None, f"the gold file's sha256 is {sha256(data)[:12]}, spec.json pins {str(pin.get('sha256'))[:12]}"
    runs = json.loads(data)["runs"]
    gold = {(g["id"], g["seed"]): g["expected"] for g in runs}
    if len(gold) != len(runs) or len(runs) != pin.get("runs"):
        return None, f"the gold file has {len(runs)} runs ({len(gold)} distinct), spec.json pins {pin.get('runs')}"
    return gold, None


def gold_failures(row_id: str, record: dict, gold: dict) -> list[str]:
    """Each graded run of one record whose expected values are not the gold's for its (id, seed)."""
    why = []
    for r in record.get("runs") or []:
        if r.get("status") not in RUN_STATUSES:
            continue  # a host fault, failed above
        want = gold.get((row_id, r.get("seed")))
        if want is None:
            why.append(f"run {r.get('seed')} has no gold (not one of the item's seeds)")
            continue
        try:
            got = expected_of_tests(r.get("tests"))
        except ValueError as error:
            why.append(f"run {r.get('seed')}: unparseable: {error}")
            continue
        want = json.loads(json.dumps(expected_of_gold(want)))
        if got != want:
            names = sorted(k for k in set(got) | set(want) if got.get(k) != want.get(k))
            why.append(f"run {r.get('seed')}: expected values differ from the gold in {', '.join(names[:4])}")
    return why


def spec_eval(spec: dict, ids, name: str | None) -> tuple[str | None, str | None]:
    """``(the spec eval this item set is, None)`` or ``(None, why not)``."""
    evals = workflow_evals(spec)
    if name is not None and name not in evals:
        return None, f"spec.json has no workflow-mode eval named {name} (it has {', '.join(sorted(evals))})"
    n, got = len(set(ids)), ids_sha256(set(ids))
    names = [k for k, ev in evals.items() if (name is None or k == name) and ev["n_items"] == n and ev["ids_sha256"] == got]
    if len(names) == 1:
        return names[0], None
    have = ", ".join(f"{k} {ev['n_items']} ({ev['ids_sha256'][:12]})" for k, ev in evals.items() if name is None or k == name)
    return None, f"the item set ({n} ids, {got[:12]}) is not a workflow-mode spec eval's: {have}"


def _facts_ok(facts) -> bool:
    return isinstance(facts, dict) and FACT_KEYS <= set(facts)


def verify_episode(row: dict, ep: dict, item: dict | None, k_unseen: int) -> list[str]:
    """Why one trajectory row and its summary row are not a workflow-mode episode of ``item``; empty when they are."""
    why: list[str] = []
    if ep.get("mode") != "emit":
        why.append(f"summary row mode is {ep.get('mode')!r}, not 'emit'")
    record = row.get("record")
    if not isinstance(record, dict):
        return why + ["no record (the episode errored before it was graded)"]
    if ep.get("invalid") or ep.get("solved") is None or ep.get("error"):
        why.append("the summary row is invalid or errored (a host fault: nothing to verify)")
    for side, got in (("summary", ep.get("family_id")), ("trajectory", row.get("family_id")), ("record", record.get("family_id"))):
        if item is not None and got != item["family_id"]:
            why.append(f"{side} family_id {got!r} is not the item's {item['family_id']!r}")
    if item is not None:
        if record.get("prompt_seed") != item["prompt_seed"] or list(record.get("unseen_seeds") or []) != list(item["unseen_seeds"]):
            why.append("prompt seed or unseen seeds are not the spec item's")
        users = [m.get("content") for m in row.get("messages") or [] if m.get("role") == "user"]
        if not users or sha256(str(users[0]).encode()) != item["user_prompt_sha256"]:
            why.append("the user prompt is not the spec item's")

    # compiler evidence, attempt by attempt
    attempts = record.get("attempts") or []
    for i, attempt in enumerate(attempts):
        if attempt.get("script"):
            if not _facts_ok(attempt.get("facts")):
                why.append(f"attempt {i + 1} has a script and no compiler facts")
            if "dry_run" not in attempt:
                why.append(f"attempt {i + 1} has no dry-run field (the interpreter path writes one)")
        elif attempt.get("stage") != "unparseable" or not attempt.get("errors"):
            why.append(f"attempt {i + 1} has no script and no stated reason")
        if attempt.get("stage") in REFUSED_STAGES and not attempt.get("errors"):
            why.append(f"attempt {i + 1} was refused ({attempt.get('stage')}) with no reason")
        if attempt.get("stage") not in ("ran", *REFUSED_STAGES):
            why.append(f"attempt {i + 1} ended in stage {attempt.get('stage')!r} (a host fault)")
    final = record.get("final_stage")
    if final is not None and ("compile_facts" not in record or (record.get("script") and not _facts_ok(record.get("compile_facts")))):
        why.append("the record has no compiler facts for its final script")

    # final stage against the runs
    runs = record.get("runs") or []
    if final is not None and not attempts:
        why.append("no attempt recorded")
    if final is not None and attempts and final != attempts[-1].get("stage"):
        why.append(f"final stage {final!r} is not the last attempt's {attempts[-1].get('stage')!r}")
    unseen = [r for r in runs if r.get("role") == "unseen"]
    target = [r for r in runs if r.get("role") == "target"]
    if final == "ran":
        seeds = [r.get("seed") for r in unseen]
        if len(unseen) != k_unseen or len(set(seeds)) != k_unseen or seeds != list(record.get("unseen_seeds") or []):
            why.append(f"an accepted final needs {k_unseen} distinct unseen runs on the record's unseen seeds; got seeds {seeds}")
        if len(target) > 1 or len(target) + len(unseen) != len(runs) or any(r.get("seed") != record.get("prompt_seed") for r in target):
            why.append("runs other than the unseen ones and one target run on the prompt seed")
        if not record.get("script"):
            why.append("an accepted final with no script")
        for r in runs:
            counters = set(r.get("counters") or {})
            if not INTERPRETER_COUNTERS <= counters:
                why.append(f"run {r.get('seed')} lacks the interpreter's counters")
            if QUICKJS_COUNTERS & counters:
                why.append(f"run {r.get('seed')} carries QuickJS counters ({', '.join(sorted(QUICKJS_COUNTERS & counters))})")
            if r.get("status") not in RUN_STATUSES:
                why.append(f"run {r.get('seed')} ended {r.get('status')!r} (a host fault)")
            if not isinstance(r.get("passed"), bool):
                why.append(f"run {r.get('seed')} has no grade")
    elif final in REFUSED_STAGES:
        if runs:
            why.append(f"a refused final ({final}) with {len(runs)} run records")
        if not attempts or not attempts[-1].get("errors"):
            why.append(f"a refused final ({final}) with no refusal reason")
    elif final is None:
        why.extend(_ended_unchecked(row, record, attempts, runs))
    else:
        why.append(f"final stage {final!r} is neither accepted nor a stated refusal")

    # the grades against the episode's own summary row
    compile_row = ep.get("compile") or {}
    passed = sum(1 for r in unseen if r.get("passed") is True)
    want_rate = passed / k_unseen if final == "ran" else 0.0
    ladder_stage = final if final is not None else "unparseable"  # an episode that ended unchecked is priced as no script
    if compile_row.get("stage") != final:
        why.append(f"summary stage {compile_row.get('stage')!r} is not the record's {final!r}")
    if compile_row.get("pass_rate") != want_rate:
        why.append("the summary's pass rate is not the record's unseen grades")
    if ep.get("first_reply") != record.get("first_reply"):
        why.append("the summary's first reply is not the record's")
    if ep.get("repair_turns") != record.get("repair_turns") or ep.get("nudges") != record.get("nudges"):
        why.append("the summary's repair turns or nudges are not the record's")
    ladder = record.get("ladder") or {}
    if ladder.get("pass_rate") != want_rate or ladder.get("stage") != ladder_stage:
        why.append("the record's ladder is not its own runs'")
    if ep.get("reward") != ladder.get("objective"):
        why.append("the summary's reward is not the record's ladder")
    metrics = ep.get("metrics") or {}
    if target:
        if metrics.get("outcome/target_passed") != (1.0 if target[0].get("passed") else 0.0) or ep.get("solved") != bool(target[0].get("passed")):
            why.append("the summary's target grade is not the record's target run")
    elif metrics.get("outcome/target_passed") is not None:
        why.append("the summary reports a target grade the record has no run for")
    return why


def _ended_unchecked(row: dict, record: dict, attempts: list, runs: list) -> list[str]:
    """An episode with no final stage: its last reply was empty or cut off after the nudge was spent, so nothing was
    checked. The stated reason is in the row itself: a nudge count above zero, every earlier attempt refused and
    answered, and the conversation ending on the reply that followed the last request."""
    why = []
    nudges = record.get("nudges") or 0
    messages = row.get("messages") or []
    assistants = sum(1 for m in messages if m.get("role") == "assistant")
    follow_ups = sum(1 for m in messages if m.get("role") == "user") - 1
    if runs:
        why.append(f"no final stage with {len(runs)} run records")
    if any(a.get("stage") not in REFUSED_STAGES for a in attempts):
        why.append("no final stage after an attempt that was not refused")
    if nudges < 1:
        why.append("no final stage and no nudge: the episode gives no reason for ending unchecked")
    elif not messages or messages[-1].get("role") != "assistant" or assistants != len(attempts) + nudges + 1 or follow_ups != len(attempts) + nudges:
        why.append("no final stage, and the messages are not attempts and nudges followed by one unchecked reply")
    return why


def verify(summary: dict, lines: list[dict], spec: dict, name: str | None = None) -> tuple[dict, list[str]]:
    """``(counts, failures)`` for one eval: ``summary`` is the parsed .json, ``lines`` the parsed JSONL lines in order."""
    failures: list[str] = []
    counts: Counter = Counter()
    headers = [x for x in lines if "id" not in x]
    rows = [x for x in lines if "id" in x]
    meta = summary.get("meta") or {}
    if len(headers) != 1 or lines[:1] != headers or set(headers[0]) != {"meta"}:
        failures.append(f"the trajectory file needs one header line, first, holding only meta; it has {len(headers)}")
    elif headers[0]["meta"] != meta:
        keys = sorted(k for k in set(meta) | set(headers[0]["meta"]) if meta.get(k) != headers[0]["meta"].get(k))
        failures.append(f"the summary's meta and the trajectory header differ in: {', '.join(keys)}")
    compiler = meta.get("compiler") or {}
    for label, got, want in (("mode", meta.get("mode"), "emit"), ("format", meta.get("format"), "js"),
                             ("compiler host sha256", compiler.get("sha256"), HOST_SHA256),
                             ("compiler commit", compiler.get("commit"), COMPILER_COMMIT)):  # fmt: skip
        if got != want:
            failures.append(f"meta {label} is {got!r}, not {want!r}")

    episodes = summary.get("episodes") or []
    ep_ids, row_ids = [e.get("id") for e in episodes], [r["id"] for r in rows]
    for label, ids in (("summary", ep_ids), ("trajectory", row_ids)):
        twice = sorted(i for i, n in Counter(ids).items() if n > 1)
        if twice:
            failures.append(f"{label} ids repeat: {', '.join(map(str, twice[:5]))}")
    if set(ep_ids) != set(row_ids):
        only = sorted(set(ep_ids) ^ set(row_ids))
        failures.append(f"{len(only)} ids are in one file only: {', '.join(map(str, only[:5]))}")
    which, problem = spec_eval(spec, ep_ids, name)
    if problem:
        failures.append(problem)
    evals = workflow_evals(spec)
    items = {it["id"]: it for it in evals[which]["items"]} if which else {}
    gold = None
    if which and evals[which].get("item_order") == "manifest":
        order = [it["id"] for it in evals[which]["items"]]
        for label, ids in (("summary", ep_ids), ("trajectory", row_ids)):
            if ids != order:
                at = next((n for n, (a, b) in enumerate(zip(ids, order)) if a != b), min(len(ids), len(order)))
                failures.append(f"{label} rows are not in {which}'s manifest order ({len(ids)} rows for {len(order)} "
                                f"items; first difference at row {at + 1})")  # fmt: skip
        gold, problem = read_gold(evals[which])
        if problem:
            failures.append(f"{which}: {problem}")
    if which:
        fixed = evals[which]["meta_fixed"]
        if (fixed.get("compiler") or {}).get("sha256") != HOST_SHA256 or (fixed.get("compiler") or {}).get("commit") != COMPILER_COMMIT:
            failures.append(f"spec.json's {which} pins another compiler than this verifier")
    k_unseen = int(meta.get("k_unseen") or 0)
    by_id = {e.get("id"): e for e in episodes}
    counts.update(episodes=len(episodes), trajectory_rows=len(rows), episodes_failed=0)
    for row in rows:
        ep = by_id.get(row["id"])
        if ep is None:
            continue
        why = verify_episode(row, ep, items.get(row["id"]) if which else None, k_unseen)
        record = row.get("record") or {}
        if gold is not None:
            why += gold_failures(row["id"], record, gold)
        counts["attempts"] += len(record.get("attempts") or [])
        counts["attempts_with_compiler_facts"] += sum(1 for a in record.get("attempts") or [] if _facts_ok(a.get("facts")))
        counts["final_accepted"] += record.get("final_stage") == "ran"
        counts["final_refused"] += record.get("final_stage") in REFUSED_STAGES
        counts["final_unchecked"] += record.get("final_stage") is None
        counts["run_records"] += len(record.get("runs") or [])
        counts["unseen_run_records"] += sum(1 for r in record.get("runs") or [] if r.get("role") == "unseen")
        if why:
            counts["episodes_failed"] += 1
            failures.extend(f"{row['id']}: {w}" for w in why)
    banks = spec.get("banks") or {}
    bank = (which or name) in banks or bool(meta.get("items_manifest"))  # a bank's run, matched or not: INCOMPLETE
    return {"spec_eval": which, "bank": bank, **counts}, failures


def read(stem: str) -> tuple[dict, list[dict], dict]:
    path = Path(stem) if Path(stem).is_absolute() else WORK / stem
    summary_bytes = Path(f"{path}.json").read_bytes()
    traj_bytes = Path(f"{path}.trajectories.jsonl").read_bytes()
    lines = [json.loads(line) for line in traj_bytes.decode().splitlines() if line.strip()]
    return json.loads(summary_bytes), lines, {"summary_sha256": sha256(summary_bytes), "trajectories_sha256": sha256(traj_bytes)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stems", nargs="+", help="eval stems (the path without .json), relative to the work tree or absolute")
    parser.add_argument("--eval", dest="name", help="the spec eval the stems must be (default: the one their item set names)")
    parser.add_argument("--counts", action="store_true", help="also print attempt, accepted, refused and run-record counts (not on a sealed eval)")
    args = parser.parse_args(argv)
    spec = json.loads(SPEC.read_text())
    bad = 0
    for stem in args.stems:
        try:
            summary, lines, shas = read(stem)
        except (OSError, ValueError) as error:
            print(f"{stem}: UNREADABLE: {error}")
            bad += 1
            continue
        counts, failures = verify(summary, lines, spec, args.name)
        print(f"{stem}")
        print(f"  summary      sha256 {shas['summary_sha256']}")
        print(f"  trajectories sha256 {shas['trajectories_sha256']}")
        shown = ("spec_eval", "episodes", "trajectory_rows", "episodes_failed")
        if args.counts:
            shown += ("attempts", "attempts_with_compiler_facts", "final_accepted", "final_refused", "final_unchecked",
                      "run_records", "unseen_run_records")  # fmt: skip
        print("  " + ", ".join(f"{k} {counts.get(k, 0)}" for k in shown))
        print(f"  {'VERIFIED' if not failures else 'INCOMPLETE' if counts.get('bank') else 'FAILED'}: {len(failures)} failures")
        for line in failures[:MAX_LISTED]:
            print(f"    {line}")
        if len(failures) > MAX_LISTED:
            print(f"    ... and {len(failures) - MAX_LISTED} more")
        bad += bool(failures)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
