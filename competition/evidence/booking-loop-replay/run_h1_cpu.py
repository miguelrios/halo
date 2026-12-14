"""H1-CPU Falsifier (PREREG 582bea8b): Counterfactual replay of bookings nested-loop continue bug + train-family audit."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

os.environ["HALO_NODE"] = "<node 24.22.3>"
os.environ["AGENTRUN_NODE"] = os.environ["HALO_NODE"]

WT = Path("<worktree>")
for rel in ("bridge", "halo_env", "worlds"):
    sys.path.insert(0, str(WT / rel))

from agentrun_bridge.runner import Runner  # noqa: E402
from halo_env import backends, compile_core, equivalence, judge_capture  # noqa: E402
import halo_worlds  # noqa: E402

REPO = "<work checkout>"
PREREG_PATH = Path("H1-H2-OFFROC-PREREG.md")
PREREG_SHA = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()

# Match any inner loop inside a room loop that tests features.includes(...) and runs bare `continue;`
INNER_CONTINUE_RE = re.compile(
    r"for\s*\(\s*(?:const|let|var)\s+(?P<var>\w+)\s+of\s+(?P<arr>[\w.]+)\s*\)\s*\{\s*"
    r"if\s*\(\s*!\s*\(?(?P<room>\w+)\.features(?:\s*\|\|\s*\[\])?\)?\.includes\(\s*(?P=var)\s*\)\s*\)\s*(?:\{\s*)?continue\s*;(?:\s*\})?\s*\}",
    re.S,
)
# Fallback: inner loop over feature list with bare `continue;`
INNER_CONTINUE_ALT_RE = re.compile(
    r"for\s*\(\s*(?:const|let|var)\s+(?P<var>\w+)\s+of\s+(?P<arr>[\w.]+)\s*\)\s*\{\s*"
    r"(?:if\s*\([^{}]*features[^{}]*\)\s*(?:\{\s*)?continue\s*;(?:\s*\})?\s*)\}",
    re.S,
)


def patch_inner_continue(script: str) -> tuple[str, bool]:
    """Replace dead inner-loop `continue` feature filter with `.every(...)` outer-loop `continue`."""
    m = INNER_CONTINUE_RE.search(script)
    if m:
        var, arr, room = m.group("var"), m.group("arr"), m.group("room")
        repl = f"if (!({arr}).every({var} => ({room}.features || []).includes({var}))) continue;"
        return script[: m.start()] + repl + script[m.end() :], True
    m2 = INNER_CONTINUE_ALT_RE.search(script)
    if m2:
        var, arr = m2.group("var"), m2.group("arr")
        # Fallback safe flag+break rewrite for arbitrary condition inside loop
        body = m2.group(0)
        fixed = re.sub(r"\bcontinue\s*;", "{ __feat_ok = false; break; }", body)
        repl = f"let __feat_ok = true; {fixed} if (!__feat_ok) continue;"
        return script[: m2.start()] + repl + script[m2.end() :], True
    return script, False


def git_jsonl(sha: str, path: str) -> list[dict]:
    out = subprocess.check_output(["git", "-C", REPO, "show", f"{sha}:{path}"], text=True)
    return [json.loads(l) for l in out.splitlines() if l.strip()]


def _extract_labels_dict(item_obj) -> dict:
    """Convert item.labels (list of {question, text, answer}) to a clean dict."""
    out = {}
    for entry in item_obj.labels or []:
        if not isinstance(entry, dict):
            continue
        q = str(entry.get("question") or "").lower()
        ans = entry.get("answer")
        if "how many people" in q or "attend" in q:
            out["attendees"] = ans
        elif "start" in q and "hour" in q:
            out["start_hour"] = ans
        elif "how many hours" in q or "long" in q:
            out["length_hours"] = ans
        elif "video" in q:
            out["video"] = ans
    if "start_hour" in out and "length_hours" in out and isinstance(out["start_hour"], int) and isinstance(out["length_hours"], int):
        out["end_hour"] = out["start_hour"] + out["length_hours"]
    return out


def make_adapters_for(item_obj, jmap, rout, jlist, seed):
    labels = _extract_labels_dict(item_obj)

    def run_node(req: dict):
        props = (req.get("schema") or {}).get("properties") or {}
        ans = {}
        for k, spec in props.items():
            raw_t = (spec or {}).get("type", "string")
            typ = next((t for t in raw_t if t != "null"), "string") if isinstance(raw_t, list) else raw_t
            kl = k.lower()
            if kl in ("attendees", "people", "guests", "count", "headcount", "party_size", "num_attendees"):
                val = rout.get("attendees", labels.get("attendees"))
            elif kl in ("start_hour", "start", "from_hour", "start_time"):
                val = rout.get("start_hour", labels.get("start_hour"))
            elif kl in ("end_hour", "end", "to_hour", "end_time"):
                val = rout.get("end_hour", labels.get("end_hour"))
            elif kl in ("length_hours", "duration_hours", "duration", "hours", "length"):
                if isinstance(rout.get("start_hour"), int) and isinstance(rout.get("end_hour"), int) and rout["end_hour"] > rout["start_hour"]:
                    val = rout["end_hour"] - rout["start_hour"]
                else:
                    val = labels.get("length_hours", 1)
            elif "ambig" in kl or "unclear" in kl or "unsure" in kl:
                v = labels.get("video")
                is_amb = (v in (None, "unclear", "ambiguous", "unsure"))
                if not jlist and rout.get("decision") in ("booked", "none_available"):
                    is_amb = False
                val = is_amb if typ == "boolean" else ("unclear" if is_amb else "clear")
            elif "video" in kl:
                v = labels.get("video")
                is_amb = (v in (None, "unclear", "ambiguous", "unsure"))
                if not jlist and rout.get("decision") in ("booked", "none_available"):
                    is_amb = False
                if typ == "boolean":
                    val = None if is_amb else bool(v)
                else:
                    val = "unclear" if is_amb else ("yes" if v is True else "no")
            else:
                val = labels.get(k, 0 if typ in ("integer", "number") else (False if typ == "boolean" else ""))
            if val is not None:
                if typ == "integer":
                    val = int(val)
                elif typ == "number":
                    val = float(val)
                elif typ == "boolean":
                    val = bool(val)
                elif typ == "string":
                    val = str(val)
            ans[k] = val
        return ans

    def run_judge(req: dict):
        h = judge_capture.sha256_of({"state": req.get("state"), "questions": req.get("questions")})
        call = jmap.get(h)
        if call is None and len(jlist) == 1:
            call = jlist[0]
        if call is None:
            raise RuntimeError(f"Unrecorded judge call for seed {seed}")
        out = {"answers": call["answers"]}
        for k in ("calibrated", "confidence_source"):
            if k in call:
                out[k] = call[k]
        return out

    return run_node, run_judge


def find_sha(path: str) -> str:
    return subprocess.check_output(
        ["git", "-C", REPO, "log", "--all", "-n", "1", "--format=%H", "--", path], text=True
    ).strip()


def replay_bookings_suite(core_comp: compile_core.CompileCore, label: str, path: str, *, fixed_sha: str | None = None) -> dict:
    sha = fixed_sha or find_sha(path)
    rows = [r for r in git_jsonl(sha, path) if "id" in r and r["record"]["family_id"] == "bookings.request_from_email"]
    fam = halo_worlds.get("bookings.request_from_email")
    runner = core_comp.runner

    unpatched_mismatches = 0
    total_unseen = 0
    orig_pass = 0
    patched_pass = 0
    gained = 0
    lost = 0
    patched_scripts = 0
    unmatched_bug_scripts = 0
    prompt_better = 0
    prompt_worse = 0
    prompt_tied = 0

    for row in rows:
        rec = row["record"]
        orig_script = rec.get("script") or ""
        new_script, was_patched = patch_inner_continue(orig_script)
        if was_patched:
            patched_scripts += 1
        elif re.search(r"for\s*\([^)]*(?:requiredFeatures|\bf\b|\bfeat\b)[^)]*\)\s*\{[^{}]*\bcontinue\s*;[^{}]*\}", orig_script, re.S):
            unmatched_bug_scripts += 1

        unseen_runs = [r for r in rec.get("runs") or [] if r.get("role") == "unseen"]
        p_orig = 0
        p_new = 0

        # Compile orig and (if patched) new workflow ONCE per prompt
        dummy_rec = {"prompt_seed": int(rec["prompt_seed"]), "family_id": fam.id, "unseen_seeds": [int(r["seed"]) for r in unseen_runs]}
        att_orig = core_comp.check(f"```js\n{orig_script}\n```", dummy_rec)
        wf_orig = att_orig.get("workflow")
        wf_new = None
        if was_patched:
            att_new = core_comp.check(f"```js\n{new_script}\n```", dummy_rec)
            wf_new = att_new.get("workflow")

        for run in unseen_runs:
            total_unseen += 1
            seed = int(run["seed"])
            committed_passed = bool(run["passed"])
            if committed_passed:
                orig_pass += 1
                p_orig += 1

            # Build recorded judge + recorded-output-consistent extract adapter for this exact seed
            item = fam.sample(seed)
            rec_jcs = run.get("judge_calls") or []
            by_hash = {c["judged_sha256"]: c for c in rec_jcs if c.get("judged_sha256")}
            rec_out = run.get("output") if isinstance(run.get("output"), dict) else {}

            def exec_wf(wf) -> bool:
                if wf is None:
                    return False
                run_node, run_judge = make_adapters_for(item, by_hash, rec_out, rec_jcs, seed)
                ir = backends.run_on_instance(runner, wf, fam, seed, role="unseen", run_node=run_node, run_judge=run_judge)
                return bool(ir.passed)

            repro_ok = exec_wf(wf_orig)
            if repro_ok != committed_passed:
                unpatched_mismatches += 1
            new_ok = exec_wf(wf_new) if was_patched else repro_ok

            if new_ok:
                patched_pass += 1
                p_new += 1
            if new_ok and not repro_ok:
                gained += 1
            elif repro_ok and not new_ok:
                lost += 1

        if p_new > p_orig:
            prompt_better += 1
        elif p_new < p_orig:
            prompt_worse += 1
        else:
            prompt_tied += 1

    return {
        "suite": label,
        "commit": sha[:12],
        "prompts": len(rows),
        "patched_scripts": patched_scripts,
        "unmatched_bug_scripts": unmatched_bug_scripts,
        "total_unseen": total_unseen,
        "unpatched_repro_mismatches": unpatched_mismatches,
        "orig_unseen_pass": orig_pass,
        "patched_unseen_pass": patched_pass,
        "net_runs": gained - lost,
        "runs_gained": gained,
        "runs_lost": lost,
        "prompts_better": prompt_better,
        "prompts_worse": prompt_worse,
        "prompts_tied": prompt_tied,
    }


def audit_legal_train_families() -> dict:
    """Audit ONLY the 20 legal split=='train' hand-crafted families in halo_worlds."""
    train_fams = [f for f in halo_worlds.families() if getattr(f, "split", None) == "train" and not f.id.startswith("gen.")]
    wrapped_envelope_fams = []
    multi_filter_fams = []
    details = []
    for f in sorted(train_fams, key=lambda x: x.id):
        env_tools = []
        for t in f.tools:
            ret = getattr(t, "returns", None) or {}
            props = ret.get("properties") or {}
            if len(props) == 1:
                env_tools.append((t.name, next(iter(props.keys()))))
        if env_tools:
            wrapped_envelope_fams.append(f.id)
        list_tools = [t.name for t in f.tools if t.name.startswith("list_")]
        task_l = (getattr(f, "task", "") or "").lower()
        has_filter = bool(list_tools) and any(
            kw in task_l
            for kw in ("features", "capacity", "qualifying", "every ", "each ", "all ", "overdue", "stale", "breach", "pending", "eligible", "matching")
        )
        if has_filter:
            multi_filter_fams.append(f.id)
        details.append({"id": f.id, "envelope_tools": len(env_tools), "list_tools": len(list_tools), "has_multi_filter": has_filter, "judged": bool(getattr(f, "questions", None))})
    return {
        "n_train_handcrafted": len(train_fams),
        "n_wrapped_envelope_fams": len(wrapped_envelope_fams),
        "n_multi_filter_fams": len(multi_filter_fams),
        "multi_filter_fams": multi_filter_fams,
        "details": details,
    }


def main() -> None:
    core_comp = compile_core.CompileCore("halo_worlds", "agentrun_bridge:Runner", format="js", k_unseen=4, run_target=False)
    try:
        ba4_v3 = replay_bookings_suite(
            core_comp,
            "BA4 v3 bookings.request_from_email",
            "results/bakeoff/Qwen-Qwen3.8-27B/brier-anchor-4-read-child/v3/ss0/v3__Qwen-Qwen3.8-27B__seed0.trajectories.jsonl",
            fixed_sha="001f8ead",
        )
        ba4_dev = replay_bookings_suite(
            core_comp,
            "BA4 dev400 bookings.request_from_email",
            "results/bakeoff/Qwen-Qwen3.8-27B/brier-anchor-4-read-child/dev-ss0/emit-js_dev400_ss0__Qwen-Qwen3.8-27B__seed0.trajectories.jsonl",
            fixed_sha="001f8ead",
        )
        e3_v3 = replay_bookings_suite(
            core_comp,
            "E3 v3 bookings.request_from_email",
            "results/bakeoff/Qwen-Qwen3.8-27B/brier-anchor-4-e3-read-child/v3/ss0/v3__Qwen-Qwen3.8-27B__seed0.trajectories.jsonl",
        )
    finally:
        core_comp.runner.close()

    train_audit = audit_legal_train_families()

    bar_repro = (
        ba4_v3["unpatched_repro_mismatches"] == 0
        and ba4_dev["unpatched_repro_mismatches"] == 0
        and e3_v3["unpatched_repro_mismatches"] == 0
    )
    bar_gains = (
        ba4_v3["net_runs"] >= 20
        and ba4_v3["runs_lost"] == 0
        and ba4_dev["net_runs"] >= 5
        and ba4_dev["runs_lost"] == 0
        and e3_v3["net_runs"] >= 30
        and e3_v3["runs_lost"] == 0
    )
    bar_train = train_audit["n_wrapped_envelope_fams"] >= 15 and train_audit["n_multi_filter_fams"] >= 2
    verdict = "GO" if (bar_repro and bar_gains and bar_train) else "NO-GO"

    out = {
        "falsifier": "H1-CPU",
        "prereg_path": str(PREREG_PATH),
        "prereg_sha256": PREREG_SHA,
        "verdict": verdict,
        "bars": {"repro_100pct": bar_repro, "counterfactual_gains": bar_gains, "legal_train_coverage": bar_train},
        "replays": {"ba4_v3": ba4_v3, "ba4_dev400": ba4_dev, "e3_v3": e3_v3},
        "train_family_audit": train_audit,
    }
    out_path = Path("H1-CPU-RESULT.json")
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
