"""The same scripts through both executors: code mode (Pi's QuickJS, ``--mode codemode``) and workflow mode (compiled
by ``Runner.compile``, ``--format js``). WORKFLOW-MODE.md's headline comparison, with no model in the loop.

    python -m halo_env.replay <trajectory files or dirs> --base_url URL --model M --node_adapters text-match \\
        [--arms codemode js] [--runner agentrun_bridge:Runner] --out results/replay --tag NAME

reads every episode with a script from codemode or ``--format js`` trajectories (``record["script"]``, the final
reply's script), and replays each script through every arm on the episode's own seeds: the unseen instances and the
target. A replay is the compile episode with a client that answers with the stored script, so the stages, runs,
reward and the eval columns (a) what failed episodes left in the world, (b) whether they were caught before any tool
call, and (c) ambiguous items are computed exactly as in the eval. ``--base_url`` and ``--model`` serve the scripts'
judge and extract calls only (``--node_adapters``, as in the eval); no policy model is called.

Writes, per arm, ``<tag>.<arm>.json/.md/.trajectories.jsonl`` (the eval's report shape, ``meta.mode`` ``replay``),
and ``<tag>.paired.md/.json``: per script, code mode's outcome against workflow mode's (solved, failed after writes,
caught before any tool call, host failure). Episodes whose reply had no script are not replayed: both arms see the
same empty reply.

``--oracle`` answers the scripts' judge and extract calls from each instance's labels instead of a model (the script
verifier's oracle, :mod:`halo_env.equivalence`), so a judged script's outcome is the executor's alone. A script names
its own question ids, so a pre-pass pairs them with the procedure's questions first: the verifier's pairing loop on
the code-mode arm (:func:`halo_env.script_verify.verify_script`), with ``--node_adapters``/``--base_url``/``--model``
as the equivalence judge. Both arms then use that one question map. A script with an extra question that has no
neutral answer (``unpaired-question``), or whose pairing failed at the judge, is dropped from both arms and counted
in ``<tag>.oracle.json`` and the paired report.

``--recorded`` (workflow mode, ``--arms js``) answers each seed's judge calls from that seed's own recorded
``judge_calls``, looked up by ``judged_sha256`` (what the judge was shown: state and questions), never by position or
question id, so no model is called. ``--tau`` (in (0, 1)) then applies an abstain threshold to every served choice
answer that offers exactly one ``--abstain_keys`` option: that option is chosen iff its recorded probability is at
least tau (probabilities unchanged, confidence recomputed as the bridge's). A question offering two or more is never
flipped (outside the single-abstain items tau is calibrated on) and is counted (``two_abstain_questions``). A call with no recording leaves its run ``unresolved``
(``first_unrecorded_after_flip``, ``unrecorded_no_flip``, or ``node_call``: node answers are never recorded, so rows
whose compile facts name a non-classify model call are skipped and counted). A tau-off pass always runs first
(``<tag>.js.tau-off``) and is the gate: every recorded call served, every run resolved, every run's (status, passed)
as recorded, the script unchanged. Any miss is INCOMPLETE (exit 2) and no tau pass (``<tag>.js.tau-<tau>``) runs.
``--off_scripts FILE`` (with ``--recorded``, not with ``--tau``; BT-GATE, review 1105a finding 1) adds, after a
COMPLETE tau-off gate, a pass (``<tag>.js.gate-off``) that replays each row's OFF script, ``FILE``'s
``{"off_scripts": {<script sha256>: <off script>}}`` entry for the row's script, on the SAME recorded answers, served
unchanged (choice, probabilities, confidence and the call's flags as recorded). The caller makes the OFF script (for
BT-GATE, recipe/gate_edit.py's ``unedit``: the gate's own conditional reverted, nothing else), so the two passes differ
in the script alone; a row whose OFF script is its script replays identically. A row with no entry stops the pass
(exit 2) before any run. ``meta.decode.off_scripts_sha256`` is FILE's sha256 and each episode's
``recorded.off_script_sha256`` the script it replayed.
The (status, passed) equality goes beyond the scope note's §4.2 "structural" gate on purpose (lead ruling N3): it is a
reproduction check, and nothing is selected on it.
An unresolved run is never a failure: each pass's ``summary`` covers only episodes with every run resolved, and
``meta.recorded`` counts the rest, resolved runs and passes by role, and unresolved runs by reason.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import threading
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from halo_env import aggregate, backends, lite
from halo_env.census import _lines, trajectory_files
from halo_env.js_surface import JS_SURFACE_VERSION

ARMS = ("codemode", "js")


def is_script_run(meta: Mapping[str, Any]) -> bool:
    return meta.get("mode") == "codemode" or meta.get("format") == "js"


def stored_script(record: Mapping[str, Any]) -> str | None:
    """The episode's final script: ``record["script"]``, else the last attempt's (a js episode that ended in a host
    failure, such as a compiler fault, keeps it there)."""
    if record.get("script"):
        return record["script"]
    attempts = record.get("attempts") or []
    return attempts[-1].get("script") if attempts else None


def load_rows(paths: Iterable[str | Path], recorded: bool = False) -> tuple[list[dict[str, Any]], list[str]]:
    """``(rows, sources)``: one row per episode with a script, carrying the script and the episode's seeds. The same
    episode id from two files is kept once per file (``id`` gets the file's stem). ``recorded``: each row also carries
    its file's sha256, its runs' judge calls and (status, passed) by seed, and whether it makes a node call."""
    rows: list[dict[str, Any]] = []
    sources: list[str] = []
    for path in trajectory_files(paths):
        lines = _lines(path)
        meta = (next(lines, None) or {}).get("meta") or {}
        if not is_script_run(meta):
            continue
        sources.append(path.name)
        source_sha256 = hashlib.sha256(path.read_bytes()).hexdigest() if recorded else None
        stem = path.name.removesuffix(".trajectories.jsonl")
        report = path.with_name(stem + ".json")
        slices = {}
        if report.exists():
            slices = {e["id"]: e["slice"] for e in json.loads(report.read_text()).get("episodes", []) if e.get("slice")}
        for line in lines:
            record = line.get("record") or {}
            script = stored_script(record)
            if not script or not record.get("unseen_seeds"):
                continue
            row = {
                "id": f"{stem}/{line['id']}", "source_id": line["id"], "source": path.name, "source_model": meta.get("model"),
                "family_id": line.get("family_id") or record["family_id"], "split": line.get("split"),
                "prompt_seed": int(record["prompt_seed"]), "unseen_seeds": [int(s) for s in record["unseen_seeds"]],
                "script": script, **({"slice": slices[line["id"]]} if line["id"] in slices else {}),
            }  # fmt: skip
            if recorded:
                runs = record.get("runs") or []
                kinds = {m.get("kind") for m in (record.get("compile_facts") or {}).get("modelCalls") or []}
                row.update(source_sha256=source_sha256, node_calls=bool(kinds - {"classify"}),
                           recorded={int(r["seed"]): r.get("judge_calls") or [] for r in runs},
                           recorded_outcomes={int(r["seed"]): [r.get("status"), bool(r.get("passed"))] for r in runs})  # fmt: skip
            rows.append(row)
    return rows, sources


# --- the oracle (--oracle) -------------------------------------------------------------------------------------------

_episode = threading.local()  # the row being replayed on this thread, and what its oracle was asked, by seed


def oracle_for(family: Any, seed: int) -> tuple[Any, Any]:
    """The cores' per-seed ``adapters_for``: the oracle over ``family.sample(seed)``, with the current row's question map
    and option maps (a crossing pair answered in the script's own labels) and its own ``asked`` list for this seed (the
    oracle appends to it; seeds never share one)."""
    from halo_env import equivalence

    row = _episode.row
    asked = _episode.asked.setdefault(seed, [])
    faults = _episode.faults
    run_node, run_judge = equivalence.oracle_adapters(family.sample(seed), family, asked, row.get("question_map"), row.get("option_maps"))

    def judge(request: dict) -> dict:
        # The oracle stands in for a judge only where it can answer the question as asked. When it raises, or picks a
        # choice the question does not offer, each executor would see a different failure (Pi a provider error or an
        # off-list choice, the interpreter a refused answer), so the script is left out of the paired table
        # (oracle_faults). With the pairing's option maps this should not happen; it is counted, never repaired.
        try:
            out = run_judge(request)
        except Exception as exc:
            faults.add(f"oracle-error: {type(exc).__name__}")
            raise
        for qid, question in (request.get("questions") or {}).items():
            answer = (out.get("answers") or {}).get(qid) or {}
            offered = question.get("criteria") or {}
            if answer.get("type") == "choice" and isinstance(offered, Mapping) and answer.get("choice") not in offered:
                faults.add(f"oracle-off-option: {qid}")
        return out

    return run_node, judge


def offered_abstain(answer: Any, abstain_keys: Sequence[str]) -> list[str]:
    """The abstain keys a choice answer's probabilities offer (none for any other answer)."""
    p = answer.get("probabilities") if isinstance(answer, dict) and answer.get("type") == "choice" else None
    return [k for k in abstain_keys if k in p] if isinstance(p, dict) else []


def apply_tau(answer: Any, tau: float, abstain_keys: Sequence[str]) -> bool:
    """A choice answer that offers exactly one abstain key: its choice becomes that key iff the key's probability is at
    least ``tau``; the probabilities stay, and the confidence is recomputed as the bridge's
    (``openai._choice_confidence``). Two or more offered: never flipped. True when the choice changed."""
    offered = offered_abstain(answer, abstain_keys)
    if len(offered) != 1:
        return False
    key, p = offered[0], answer["probabilities"]
    if p[key] < tau or answer.get("choice") == key:
        return False
    from agentrun_bridge.openai import _choice_confidence

    answer.update(choice=key, confidence=_choice_confidence(p, key))
    return True


def recorded_for(family: Any, seed: int) -> tuple[Any, Any]:
    """``--recorded``'s per-seed ``adapters_for``: this seed's recorded judge calls by ``judged_sha256``. A hash two
    recorded calls answered differently is no recording. Each seed's book: hashes served, flips, the first miss."""
    from halo_env import judge_capture

    tau, keys = _episode.decode["tau"], _episode.decode["abstain_keys"]
    book = _episode.decode["seeds"].setdefault(seed, {"used": set(), "flips": 0, "two_abstain": 0, "unresolved": None})
    by_hash: dict[str, Any] = {}
    for call in _episode.row["recorded"].get(seed) or []:
        if "answers" in call and not call.get("error"):
            h = call.get("judged_sha256")
            by_hash[h] = None if h in by_hash and (by_hash[h] or {}).get("answers") != call["answers"] else call

    def miss(why: str) -> RuntimeError:
        book["unresolved"] = book["unresolved"] or why
        return RuntimeError(f"replay --recorded: no recorded answer ({why})")

    def run_node(_request: dict) -> Any:
        raise miss("node_call")

    def run_judge(request: dict) -> dict:
        call = by_hash.get(judge_capture.sha256_of({"state": request.get("state"), "questions": request.get("questions")}))
        if call is None:
            raise miss("first_unrecorded_after_flip" if book["flips"] else "unrecorded_no_flip")
        book["used"].add(call["judged_sha256"])
        answers = copy.deepcopy(call["answers"])
        book["two_abstain"] += sum(len(offered_abstain(a, keys)) > 1 for a in answers.values())
        if tau is not None:
            book["flips"] += sum(apply_tau(a, tau, keys) for a in answers.values())
        return {"answers": answers, **{k: copy.deepcopy(call[k]) for k in ("calibrated", "confidence_source", "model", "usage") if k in call}}

    return run_node, run_judge


def recorded_summary(row: Mapping[str, Any], seeds: Mapping[int, Any], record: Mapping[str, Any]) -> dict[str, Any]:
    """One episode under ``--recorded``: unresolved seeds and why, flips, recorded hashes served and left unused, and the
    seeds whose replayed (status, passed) is not the recorded one."""
    runs = {int(r["seed"]): [r.get("status"), bool(r.get("passed"))] for r in record.get("runs") or []}
    want = row["recorded_outcomes"]
    unused = sum(len({c.get("judged_sha256") for c in calls} - (seeds.get(s) or {}).get("used", set())) for s, calls in row["recorded"].items())
    return {"unresolved": {str(s): b["unresolved"] for s, b in sorted(seeds.items()) if b["unresolved"]},
            "flips": sum(b["flips"] for b in seeds.values()), "two_abstain_questions": sum(b["two_abstain"] for b in seeds.values()), "served": sum(len(b["used"]) for b in seeds.values()), "unused": unused,
            "outcome_differs": sorted(str(s) for s in set(runs) | set(want) if runs.get(s) != want.get(s))}  # fmt: skip


def oracle_prepass(rows: Sequence[dict[str, Any]], args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """``(kept rows, report)``: each script that calls ``models.classify`` is paired once on the code-mode arm, on its
    own seeds, and keeps the question map and option maps; scripts with an unverifiable question (an unpaired extra, a
    crossing pair 1017 could not map) or a failed pairing are dropped."""
    from concurrent.futures import ThreadPoolExecutor

    from halo_env import equivalence, script_verify
    from halo_env.eval import node_adapter_kwargs

    if getattr(args, "pairing", None):
        return pinned_prepass(rows, args)
    judge = equivalence.memo_judge(backends.load_node_adapters(args.node_adapters, base_url=args.base_url, model=args.model,
                                                               **(node_adapter_kwargs(args) or {}))[1])  # fmt: skip
    lock = threading.Lock()

    def ask(request: dict) -> dict:  # memo_judge's cache is a plain dict: one question at a time across threads
        with lock:
            return judge(request)

    worlds = backends.load_worlds(args.worlds)

    def one(row: dict[str, Any]) -> dict[str, Any]:
        if "models.classify" not in row["script"]:
            return {"id": row["id"], "paired": False, "script_sha256": script_sha256(row["script"])}
        family = worlds.get(row["family_id"])
        res = script_verify.verify_script(row["script"], family, [*row["unseen_seeds"], row["prompt_seed"]], equivalence_judge=ask,
                                          equivalence_model=args.model, timeout_s=args.codemode_timeout, command=args.codemode_command)  # fmt: skip
        pairing = res.get("question_map") or {}
        entry = {"id": row["id"], "script_sha256": script_sha256(row["script"]), "paired": True, "question_map": pairing.get("map") or {}, "option_maps": pairing.get("options") or {},
                 "equivalence_passed": bool((res.get("equivalence") or {}).get("passed")), "pass_rate": res.get("pass_rate"),
                 "extra_rules": res.get("extra_rules") or {}, "crossed": res.get("crossed") or [], "off_labels": res.get("off_labels") or []}  # fmt: skip
        if res.get("drop_reason"):
            entry.update(drop=res["drop_reason"], unpaired=res.get("unpaired"))
        elif res.get("infra") and not res.get("runs"):
            entry.update(drop="pairing-infra", error=(res.get("equivalence") or {}).get("error"))
        return entry

    with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as pool:
        entries = list(pool.map(one, rows))
    return prepass_report(rows, entries, {"node_adapters": args.node_adapters, "model": args.model})


def script_sha256(script: str) -> str:
    return hashlib.sha256(script.encode()).hexdigest()


PAIRING_NOT_PINNED = "pairing-not-pinned"


def pinned_prepass(rows: Sequence[dict[str, Any]], args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """``oracle_prepass`` from a pinned pairing: ``--pairing`` names an earlier run's ``<tag>.oracle.json``, and each
    script reuses that run's entry (its question and option maps, or its drop) by row id and script sha256, with no
    judge call. A drop the maps carry stays a drop; a script the maps don't hold is dropped as ``pairing-not-pinned``.
    Both are logged. The report records the maps file's sha256, so two runs on one file keep the same scripts."""
    raw = Path(args.pairing).read_bytes()
    pinned = {(e["id"], e["script_sha256"]): e for e in json.loads(raw)["scripts_detail"] if e.get("script_sha256")}
    entries = []
    for row in rows:
        sha = script_sha256(row["script"])
        entry = pinned.get((row["id"], sha))
        if entry is None:
            entry = {"id": row["id"], "script_sha256": sha, "paired": "models.classify" in row["script"], "drop": PAIRING_NOT_PINNED}
            if not entry["paired"]:  # a script that asks no question needs no pairing
                entry.pop("drop")
        if entry.get("drop"):
            print(f"pinned pairing drops {row['id']}: {entry['drop']}", file=sys.stderr)
        entries.append(entry)
    return prepass_report(rows, entries, {"pinned": Path(args.pairing).name, "sha256": hashlib.sha256(raw).hexdigest()})


def prepass_report(rows: Sequence[dict[str, Any]], entries: list[dict[str, Any]], judge: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    kept = []
    for row, entry in zip(rows, entries, strict=True):
        if entry.get("drop"):
            continue
        kept.append({**row, "question_map": entry["question_map"], "option_maps": entry["option_maps"]} if entry["paired"] else row)
    drops = Counter(e["drop"] for e in entries if e.get("drop"))
    report = {"scripts": len(rows), "paired": sum(e["paired"] for e in entries), "kept": len(kept), "dropped": dict(drops),
              "crossed": sum(bool(e.get("crossed")) for e in entries if not e.get("drop")),
              "off_labels": sum(bool(e.get("off_labels")) for e in entries if not e.get("drop")),
              "judge": judge, "scripts_detail": entries}  # fmt: skip
    return kept, report


class ScriptClient:
    """A chat client that answers every request with one script (the replayed reply)."""

    def __init__(self, script: str):
        self.script = script

    def create(self, **body: Any) -> dict[str, Any]:
        return {"choices": [{"message": {"content": self.script}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 0, "completion_tokens": 0}}


def build_arm(arm: str, args: argparse.Namespace, k_unseen: int) -> Any:
    """The episode core for one arm: :class:`CodemodeCore`, or :class:`CompileCore` with the js format."""
    from halo_env.eval import node_adapter_kwargs

    if arm == "codemode":
        from halo_env import codemode_mode

        if getattr(args, "oracle", False):
            return codemode_mode.CodemodeCore(args.worlds, run_judge=_no_adapter, run_node=_no_adapter, k_unseen=k_unseen, run_target=True,
                                              timeout_s=args.codemode_timeout, command=args.codemode_command, adapters_for=oracle_for)  # fmt: skip
        run_node, run_judge = codemode_mode.adapters_for(args)
        return codemode_mode.CodemodeCore(args.worlds, run_judge=run_judge, run_node=run_node, k_unseen=k_unseen, run_target=True,
                                          timeout_s=args.codemode_timeout, command=args.codemode_command)  # fmt: skip
    if arm == "js":
        from halo_env.compile_core import CompileCore

        per_seed = oracle_for if getattr(args, "oracle", False) else recorded_for if getattr(args, "recorded", False) else None
        core = CompileCore(worlds=args.worlds, runner=args.runner, node_adapters=args.node_adapters, node_base_url=args.base_url,
                           node_model=args.model, node_adapter_kwargs=node_adapter_kwargs(args), k_unseen=k_unseen, run_target=True,
                           format="js", adapters_for=per_seed)  # fmt: skip
        core.require_compiler()
        return core
    raise ValueError(f"unknown arm {arm!r} (arms: {', '.join(ARMS)})")


def _no_adapter(_request: dict) -> Any:
    raise RuntimeError("replay --oracle: the per-seed oracle answers every judge and model call")


SCRIPT_DIFFERS = "replay: the replayed script differs from the stored one"


def replay_arm(arm: str, rows: Sequence[Mapping[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    """Every row's script through one arm; the eval's report shape."""
    started = time.monotonic()
    cores = {k: build_arm(arm, args, k) for k in sorted({len(r["unseen_seeds"]) for r in rows})}  # one per K, before any row
    samp = lite.Sampling(model="replay", temperature=0.0, top_p=1.0, max_tokens=1, extra_body={})

    def episode(row: dict[str, Any]) -> tuple[dict, dict]:
        core = cores[len(row["unseen_seeds"])]
        prompted = {**row, "prompt": ""}  # no model reads it
        _episode.row, _episode.asked, _episode.faults = row, {}, set()
        _episode.decode = {"tau": args.tau, "abstain_keys": list(args.abstain_keys), "seeds": {}} if getattr(args, "recorded", False) else None
        try:
            if arm == "codemode":
                from halo_env import codemode_mode

                rec, traj = codemode_mode.codemode_episode(core, ScriptClient(row["script"]), samp, prompted)
            else:
                rec, traj = lite.compile_episode(core, ScriptClient(row["script"]), samp, prompted)
            if getattr(args, "oracle", False):
                asked = [a for seed in sorted(_episode.asked) for a in _episode.asked[seed]]
                rec["oracle"] = {"asked": len(asked), "extra": sum(bool(a.get("extra")) for a in asked),
                                 "unverifiable": sorted({a["qid"] for a in asked if a.get("unverifiable")}),
                                 "faults": sorted(_episode.faults)}  # fmt: skip
            if _episode.decode is not None:
                rec["recorded"] = recorded_summary(row, _episode.decode["seeds"], traj.get("record") or {})
                if "on_script_sha256" in row:
                    rec["recorded"].update(on_script_sha256=row["on_script_sha256"], off_script_sha256=script_sha256(row["script"]))
            return rec, traj
        finally:
            _episode.row = _episode.asked = _episode.faults = _episode.decode = None

    records, trajectories = lite.run_rows(list(rows), episode, max_workers=args.max_workers, progress=args.progress)
    for row, rec, traj in zip(rows, records, trajectories, strict=True):
        rec["mode"] = f"replay-{arm}"
        rec["source"] = row["source"]
        if row.get("slice"):
            rec["slice"] = row["slice"]
        record = traj.get("record") or {}
        rec["model_in_loop"] = model_in_loop(record)
        replayed = stored_script(record)
        if replayed is not None and replayed != row["script"]:  # the reply extraction changed it: not the same script
            rec.update(invalid=True, solved=False, error=SCRIPT_DIFFERS)
    meta = {
        "engine": "lite", "mode": "replay", "arm": arm, "model": "replay", "sources": sorted({r["source"] for r in rows}),
        "source_models": sorted({str(r.get("source_model")) for r in rows}), "seed": None, "n_per_family": None,
        "worlds": args.worlds, "node_adapters": args.node_adapters, "node_model": args.model,
        "judge_adapter": backends.judge_adapter_name(args.node_adapters), "format": "js" if arm == "js" else None,
        "runner": args.runner if arm == "js" else None, "prompt_version": JS_SURFACE_VERSION, "wall_s": time.monotonic() - started,
        "oracle": bool(getattr(args, "oracle", False)),
    }  # fmt: skip
    if getattr(args, "recorded", False):
        off = getattr(args, "off_pass", None)
        meta.update(decode={"mode": "recorded", "tau": args.tau, "abstain_keys": list(args.abstain_keys),
                            **({"gate_off": True, "off_scripts_sha256": off} if off else {})},
                    sources_sha256={r["source"]: r["source_sha256"] for r in rows})  # fmt: skip
    return {"meta": meta, "summary": aggregate.group_summaries(records), "episodes": records, "_trajectories": trajectories}


def off_scripts(rows: Sequence[dict[str, Any]], path: str) -> tuple[list[dict[str, Any]], str]:
    """``(rows with each one's OFF script, FILE's sha256)`` for ``--off_scripts``; exit 2 when a row has no entry."""
    raw = Path(path).read_bytes()
    table = json.loads(raw)["off_scripts"]
    missing = sorted(r["id"] for r in rows if script_sha256(r["script"]) not in table)
    if missing:
        print(f"replay --off_scripts: {len(missing)} row(s) have no OFF script, e.g. {missing[0]}: no gate-off pass", file=sys.stderr)
        raise SystemExit(2)
    return [{**r, "script": table[script_sha256(r["script"])], "on_script_sha256": script_sha256(r["script"])} for r in rows], hashlib.sha256(raw).hexdigest()


def replay_recorded(rows: list[dict[str, Any]], args: argparse.Namespace, out: Path, write_outputs: Any) -> None:
    """The tau-off gate pass, then the ``--tau`` pass if the gate is COMPLETE. Rows with a node call are skipped."""
    skipped = sum(bool(r["node_calls"]) for r in rows)
    if skipped:
        print(f"replay --recorded skips {skipped} row(s) with a node (non-classify) model call: no recorded answers", file=sys.stderr)
    rows = [r for r in rows if not r["node_calls"]]
    if not rows:
        raise SystemExit("replay --recorded: every row makes a node call")
    off_rows, off_sha = off_scripts(rows, args.off_scripts) if getattr(args, "off_scripts", None) else (None, None)
    passes = [(None, False), *([(args.tau, False)] if args.tau is not None else []), *([(None, True)] if off_rows else [])]
    for tau, gate_off in passes:
        report = replay_arm("js", off_rows if gate_off else rows,
                            argparse.Namespace(**{**vars(args), "tau": tau, "off_pass": off_sha if gate_off else None}))
        eps = [e["recorded"] for e in report["episodes"]]
        bad = sum(bool(e["unresolved"] or e["unused"] or e["outcome_differs"]) for e in eps)
        bad += sum(e.get("error") == SCRIPT_DIFFERS for e in report["episodes"])
        resolved: Counter[str] = Counter()  # runs by role, resolved only: the summary's pass counts include unresolved runs
        for e, traj in zip(eps, report["_trajectories"], strict=True):
            for r in (traj.get("record") or {}).get("runs") or []:
                if str(r["seed"]) not in e["unresolved"]:
                    resolved[r["role"]] += 1
                    resolved[f"{r['role']}_passed"] += bool(r.get("passed"))
        whole = [e for e in report["episodes"] if not e["recorded"]["unresolved"]]
        report["summary"] = aggregate.group_summaries(whole)  # an unresolved run is never a failure: its episode is left out
        meta = report["meta"]
        meta.update(seed="-", n_per_family="-", mode="replay-js", recorded={
            "summary_episodes": len(whole), "summary_left_out_unresolved": len(report["episodes"]) - len(whole),
            "unresolved_by_reason": dict(Counter(why for e in eps for why in e["unresolved"].values())),
            "skipped_node_rows": skipped, "unresolved_runs": sum(len(e["unresolved"]) for e in eps), "flips": sum(e["flips"] for e in eps),
            "two_abstain_questions": sum(e["two_abstain_questions"] for e in eps), "resolved": dict(resolved),
            **({"gate": "INCOMPLETE" if bad else "COMPLETE", "gate_misses": bad} if tau is None and not gate_off else {})})  # fmt: skip
        write_outputs(report, str(out), f"{args.tag}.js.gate-off" if gate_off else f"{args.tag}.js.tau-{'off' if tau is None else tau}")
        if tau is None and not gate_off and bad:
            print(f"replay --recorded: tau-off gate INCOMPLETE ({bad} episode(s) not reproduced); no tau pass", file=sys.stderr)
            raise SystemExit(2)


# --- the paired table ----------------------------------------------------------------------------------------------


def model_in_loop(record: Mapping[str, Any]) -> bool:
    """Whether any run of the episode called the judge or a model (classify, extract_fields, judge or extract nodes).
    Each arm calls them on its own, so a disagreement on such a script can be the judge's noise, not the executor."""
    return any(int((r.get("counters") or {}).get(k) or 0) > 0 for r in record.get("runs") or [] for k in ("judge_calls", "model_calls"))


def outcome(rec: Mapping[str, Any]) -> str:
    """One episode's outcome on its target world: solved, host_failure, refused_before_run (the reply never ran: no
    script, a syntax error, a compile or validation refusal), failed_after_writes, failed_no_writes or failed_unknown."""
    if rec.get("invalid") or rec.get("error"):
        return "host_failure"
    if rec.get("solved"):
        return "solved"
    effects = rec.get("effects") or {}
    if effects.get("stage") not in (None, "ran"):
        return "refused_before_run"
    if effects.get("changed"):
        return "failed_after_writes"
    if effects.get("changed") is False:
        return "failed_no_writes"
    return "failed_unknown"


OUTCOMES = ("solved", "failed_after_writes", "failed_no_writes", "refused_before_run", "host_failure", "failed_unknown")


def paired(reports: Mapping[str, Mapping[str, Any]], arms: Sequence[str] = ARMS) -> dict[str, Any]:
    """Per script, the first arm's outcome against the second's: ``{pairs: {a: {b: n}}, scripts, by_arm}``, and the same
    table split by whether either arm had a model in the loop (``pairs_by_model``: ``with_model`` / ``code_only``).
    With ``--oracle``, a script whose oracle faulted in either arm is left out and counted (``oracle_faults``)."""
    first, second = arms
    eps = {arm: {r["id"]: r for r in reports[arm]["episodes"] if not r.get("slice")} for arm in arms}
    ids = sorted(set(eps[first]) & set(eps[second]))
    faults: Counter[str] = Counter()
    for i in list(ids):
        kinds = sorted({f.split(":")[0] for arm in arms for f in (eps[arm][i].get("oracle") or {}).get("faults") or []})
        if kinds:
            faults.update(kinds)
            ids.remove(i)

    def table(chosen: Sequence[str]) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for i in chosen:
            a, b = outcome(eps[first][i]), outcome(eps[second][i])
            out.setdefault(a, {}).setdefault(b, 0)
            out[a][b] += 1
        return out

    with_model = [i for i in ids if eps[first][i].get("model_in_loop") or eps[second][i].get("model_in_loop")]
    code_only = [i for i in ids if i not in set(with_model)]
    return {"arms": list(arms), "scripts": len(ids), "pairs": table(ids),
            "pairs_by_model": {"with_model": {"scripts": len(with_model), "pairs": table(with_model)},
                               "code_only": {"scripts": len(code_only), "pairs": table(code_only)}},
            "by_arm": {arm: dict(Counter(outcome(eps[arm][i]) for i in ids)) for arm in arms},
            **({"oracle_faults": dict(faults)} if faults else {})}  # fmt: skip


def _matrix(first: str, second: str, pairs: Mapping[str, Mapping[str, int]], scripts: int) -> list[str]:
    used = [o for o in OUTCOMES if any(o in row for row in pairs.values()) or o in pairs]
    lines = [f"| {first} \\ {second} | " + " | ".join(used) + " | total |", "|---|" + "---:|" * (len(used) + 1)]
    for o in used:
        row = pairs.get(o, {})
        if row:
            lines.append(f"| {o} | " + " | ".join(str(row.get(x, 0)) for x in used) + f" | {sum(row.values())} |")
    totals = [sum(r.get(x, 0) for r in pairs.values()) for x in used]
    lines.append("| total | " + " | ".join(map(str, totals)) + f" | {scripts} |")
    return lines


def render_paired(pair: Mapping[str, Any]) -> str:
    first, second = pair["arms"]
    lines = [
        f"# Same scripts, two executors: {first} vs {second}",
        "",
        f"{pair['scripts']} scripts, each replayed through both arms on its episode's own seeds (main rows; the ambiguous "
        "slice is in each arm's report only). Outcome on the target world: `failed_after_writes` ran and left changes in "
        "the world; `refused_before_run` never ran (code mode: a syntax error; workflow mode: a compile or validation "
        "refusal, before any tool call). Each arm's own (a), (b) and (c) are in its report.",
        "",
        *_matrix(first, second, pair["pairs"], pair["scripts"]),
    ]
    if pair.get("oracle"):
        o = pair["oracle"]
        lines[4:4] = [f"Judge and extract calls answered by the instance's oracle. Of {o['scripts']} scripts, {o['paired']} asked "
                      f"questions and were paired on the code-mode arm; {o['scripts'] - o['kept']} dropped ({o['dropped'] or 'none'}). "
                      f"{o.get('crossed', 0)} kept scripts asked a question whose type or labels cross the procedure's, answered "
                      f"in the script's own labels through 1017's option map."
                      + (f" Left out where the oracle could not answer as asked: {pair['oracle_faults']}." if pair.get("oracle_faults") else ""), ""]  # fmt: skip
    for key, caption in (("code_only", "Scripts with no model in the loop in either arm (the executors alone decide):"),
                         ("with_model", "Scripts that called the judge or a model, answered by the instance's oracle in both arms:"
                                        if pair.get("oracle") else "Scripts that called the judge or a model: each arm called it "
                                        "separately, so a disagreement here can be the model's own variation.")):  # fmt: skip
        part = pair.get("pairs_by_model", {}).get(key)
        if part and part["scripts"]:
            lines += ["", caption, "", *_matrix(first, second, part["pairs"], part["scripts"])]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    from halo_env.lite_eval import write_outputs

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="+", help="codemode or --format js trajectory files, or directories of them")
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS,
                    help="both (paired) or one arm alone (no paired table), e.g. --arms js to replay workflow mode only")
    ap.add_argument("--worlds", default="halo_worlds")
    ap.add_argument("--runner", default="agentrun_bridge:Runner")
    ap.add_argument("--base_url", help="serves the scripts' judge and extract calls (--node_adapters)")
    ap.add_argument("--model")
    ap.add_argument("--node_adapters", default="text-match")
    ap.add_argument("--node_extra_body", default=None)
    ap.add_argument("--chat_template_kwargs", default="{}")
    ap.add_argument("--codemode_timeout", type=float, default=30.0)
    ap.add_argument("--codemode_command", nargs="+", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--max_workers", type=int, default=8)
    ap.add_argument("--families", nargs="+", default=None)
    ap.add_argument("--out", default="results/replay")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--quiet", dest="progress", action="store_false")
    ap.add_argument("--oracle", action="store_true", help="answer judge and extract calls from the instance's labels; "
                    "--node_adapters/--base_url/--model then serve only the question pairing")  # fmt: skip
    ap.add_argument("--pairing", help="with --oracle: an earlier run's <tag>.oracle.json; reuse its question and option maps "
                    "(and its drops) by row id and script sha256 instead of pairing again")  # fmt: skip
    ap.add_argument("--recorded", action="store_true", help="answer judge calls from each seed's recorded judge_calls by "
                    "judged_sha256 (no model); --arms js; a tau-off gate pass first")  # fmt: skip
    ap.add_argument("--tau", type=float, default=None, help="with --recorded, in (0, 1): choose the one offered abstain key iff its probability >= tau")
    ap.add_argument("--abstain_keys", nargs="+", default=["unclear", "ambiguous"])
    ap.add_argument("--off_scripts", help="with --recorded, without --tau: after the tau-off gate, a pass replaying each "
                    "row's OFF script from this file on the same recorded answers (<tag>.js.gate-off)")  # fmt: skip
    args = ap.parse_args(argv)
    if args.recorded and (args.oracle or args.arms != ["js"]):
        ap.error("--recorded replays workflow mode only: --arms js, without --oracle")
    if args.tau is not None and not args.recorded:
        ap.error("--tau thresholds recorded answers: pass --recorded")
    if args.off_scripts and (not args.recorded or args.tau is not None):
        ap.error("--off_scripts pairs with the tau-off pass: pass --recorded, without --tau")
    if args.tau is not None and not 0 < args.tau < 1:
        ap.error("--tau is a probability threshold in (0, 1): at 0 every one-hot answer would flip")
    if args.pairing and not args.oracle:
        ap.error("--pairing reuses an --oracle run's question maps: pass --oracle")
    if len(args.arms) > 2 or len(set(args.arms)) != len(args.arms):
        raise SystemExit(f"--arms takes one arm or two different ones, not {args.arms}")
    rows, sources = load_rows(args.paths, recorded=args.recorded)
    if args.families:
        rows = [r for r in rows if r["family_id"] in set(args.families)]
    if not rows:
        raise SystemExit(f"no scripts to replay in {sources or args.paths}")
    for arm in args.arms:  # fail before any run: no Node for codemode, no compiler for js
        build_arm(arm, args, len(rows[0]["unseen_seeds"]))
    out = Path(args.out)
    if args.recorded:
        return replay_recorded(rows, args, out, write_outputs)
    oracle = None
    if args.oracle:
        rows, oracle = oracle_prepass(rows, args)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{args.tag}.oracle.json").write_text(json.dumps(oracle, indent=1) + "\n")
    reports = {arm: replay_arm(arm, rows, args) for arm in args.arms}
    for arm, report in reports.items():
        meta = report["meta"]
        meta["seed"], meta["n_per_family"] = "-", "-"
        write_outputs({**report, "meta": {**meta, "mode": f"replay-{arm}"}}, str(out), f"{args.tag}.{arm}")
    if len(args.arms) == 1:
        return
    pair = paired(reports, args.arms)
    if oracle is not None:
        pair["oracle"] = {k: v for k, v in oracle.items() if k != "scripts_detail"}
    (out / f"{args.tag}.paired.json").write_text(json.dumps(pair, indent=1) + "\n")
    (out / f"{args.tag}.paired.md").write_text(render_paired(pair))
    print(render_paired(pair))


if __name__ == "__main__":
    main()
