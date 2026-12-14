"""cards/eval-q3b/verify_rows.py: the read-time check that every row of a workflow-mode eval came out of the compiler
and the interpreter. The planted cases are the two substitutions of research round r5: one genuine code-mode row put in
place of the workflow-mode row of the same item, in a copy of a committed base eval. Both items score the same in the
two modes, so no total moves. evalspec.py's check_eval accepts each copy; the verifier must not."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

from test_evalspec import WORK, _card

VERIFY = Path(__file__).resolve().parents[1] / "cards" / "eval-q3b" / "verify_rows.py"
ROOT = "results/bakeoff/Qwen-Qwen3.8-27B"
SUFFIX = "__Qwen-Qwen3.8-27B__seed0"
BASES = {
    **{f"curated_ss{s}": (f"{ROOT}/wf-seeded-base/emit-js_ss{s}{SUFFIX}", f"{ROOT}/seeded-base/codemode_ss{s}{SUFFIX}", "curated_wf") for s in (0, 1, 2)},
    **{f"dev_ss{s}": (f"{ROOT}/wf-dev400-base/emit-js_dev400_ss{s}{SUFFIX}", f"{ROOT}/dev400-base/codemode_dev400_ss{s}{SUFFIX}", "dev400_wf") for s in (0, 1, 2)},
}
PLANTED = {"curated_ss0": "support.update_contact/1000004", "dev_ss2": "support.churn_risk/1400019"}

pytestmark = pytest.mark.skipif(not (WORK / f"{BASES['curated_ss0'][0]}.json").exists(), reason="the workflow-mode base evals are not in this tree")


def _verifier():
    spec = importlib.util.spec_from_file_location("verify_rows", VERIFY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def verifier():
    return _verifier()


@pytest.fixture(scope="module")
def spec(verifier):
    return json.loads(verifier.SPEC.read_text())


def substituted(verifier, base: str, *, summary_row: bool):
    """A base eval, in memory, with the planted item's trajectory row (and, with ``summary_row``, its summary row)
    replaced by the code-mode eval's row for the same item at the same sampling seed."""
    wf_stem, code_stem, _name = BASES[base]
    rid = PLANTED[base]
    summary, lines, _ = verifier.read(wf_stem)
    code_summary, code_lines, _ = verifier.read(code_stem)
    summary, lines = copy.deepcopy(summary), copy.deepcopy(lines)
    code_row = next(x for x in code_lines if x.get("id") == rid)
    lines = [code_row if x.get("id") == rid else x for x in lines]
    if summary_row:
        code_ep = next(e for e in code_summary["episodes"] if e["id"] == rid)
        summary["episodes"] = [code_ep if e["id"] == rid else e for e in summary["episodes"]]
    return summary, lines


@pytest.mark.parametrize("base", sorted(BASES))
def test_the_six_committed_workflow_mode_base_evals_verify(verifier, spec, base, capsys):
    stem, _code, name = BASES[base]
    summary, lines, _ = verifier.read(stem)
    counts, failures = verifier.verify(summary, lines, spec)
    assert failures == [] and counts["spec_eval"] == name and counts["episodes_failed"] == 0
    assert counts["attempts"] == counts["attempts_with_compiler_facts"] > 0
    assert counts["unseen_run_records"] == 4 * counts["final_accepted"] and counts["final_accepted"] + counts["final_refused"] == counts["episodes"]
    assert verifier.main([stem]) == 0
    out = capsys.readouterr().out
    assert "VERIFIED: 0 failures" in out and out.count("sha256 ") == 2
    assert "solved" not in out and "pass" not in out  # counts and failures only: safe on a sealed eval


@pytest.mark.parametrize("base", sorted(PLANTED))
@pytest.mark.parametrize("summary_row", [False, True], ids=["trajectory_row", "both_rows"])
def test_a_code_mode_row_in_place_of_the_workflow_row_is_caught(verifier, spec, base, summary_row):
    rid = PLANTED[base]
    summary, lines = substituted(verifier, base, summary_row=summary_row)
    counts, failures = verifier.verify(summary, lines, spec)
    assert counts["episodes_failed"] == 1 and failures and all(f.startswith(f"{rid}: ") for f in failures), failures
    text = "\n".join(failures)
    assert "has a script and no compiler facts" in text or "no script and no stated reason" in text
    assert "carries QuickJS counters (judge_ms, node_ms)" in text
    assert ("summary row mode is 'codemode'" in text) == summary_row


@pytest.mark.parametrize("base", sorted(PLANTED))
@pytest.mark.parametrize("summary_row", [False, True], ids=["trajectory_row", "both_rows"])
def test_todays_check_eval_accepts_the_same_substitution(verifier, spec, base, summary_row, tmp_path):
    """Why the verifier exists: the card's own validator reads the summary meta, the item set, the prompts and the
    cell sizes, and passes the copy."""
    from halo_env import backends

    card = _card()
    summary, lines = substituted(verifier, base, summary_row=summary_row)
    stem = tmp_path / "planted"
    Path(f"{stem}.json").write_text(json.dumps(summary))
    Path(f"{stem}.trajectories.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    ok, line, _ = card.check_eval(json.loads(card.SPEC.read_text()), BASES[base][2], str(stem), backends.load_worlds("halo_worlds"))
    assert ok, line
    assert verifier.main([str(stem)]) == 1


def _one(verifier, base="dev_ss0"):
    summary, lines, _ = verifier.read(BASES[base][0])
    return copy.deepcopy(summary), copy.deepcopy(lines)


def _accepted(lines):
    return next(x for x in lines if "id" in x and x["record"]["final_stage"] == "ran")


def _refused(lines):
    return next(x for x in lines if "id" in x and x["record"]["final_stage"] != "ran")


def test_the_header_and_the_summary_meta_must_agree(verifier, spec):
    summary, lines = _one(verifier)
    lines[0]["meta"]["mode"] = "codemode"
    _, failures = verifier.verify(summary, lines, spec)
    assert failures == ["the summary's meta and the trajectory header differ in: mode"]
    summary, lines = _one(verifier)
    _, failures = verifier.verify(summary, lines[1:], spec)
    assert any("one header line" in f for f in failures)


@pytest.mark.parametrize(("path", "value", "want"), [
    (("mode",), "codemode", "meta mode is 'codemode'"),
    (("format",), "json", "meta format is 'json'"),
    (("compiler", "sha256"), "0" * 64, "meta compiler host sha256"),
    (("compiler", "commit"), "deadbeef", "meta compiler commit"),
])  # fmt: skip
def test_the_meta_must_name_workflow_mode_and_the_pinned_compiler(verifier, spec, path, value, want):
    summary, lines = _one(verifier)
    for meta in (summary["meta"], lines[0]["meta"]):
        target = meta
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
    _, failures = verifier.verify(summary, lines, spec)
    assert len(failures) == 1 and failures[0].startswith(want)


def test_ids_must_be_unique_the_same_in_both_files_and_the_specs(verifier, spec):
    summary, lines = _one(verifier)
    _, failures = verifier.verify(summary, lines + [lines[1]], spec)
    assert any(f.startswith("trajectory ids repeat") for f in failures)
    summary, lines = _one(verifier)
    _, failures = verifier.verify(summary, lines[:-1], spec)
    assert any("ids are in one file only" in f for f in failures)
    summary, lines = _one(verifier)
    gone = lines[-1]["id"]
    summary["episodes"] = [e for e in summary["episodes"] if e["id"] != gone]
    counts, failures = verifier.verify(summary, lines[:-1], spec)
    assert counts["spec_eval"] is None and any("is not a workflow-mode spec eval's" in f for f in failures)
    summary, lines = _one(verifier)
    _, failures = verifier.verify(summary, lines, spec, "curated_wf")  # the dev eval read as the curated one
    assert any("is not a workflow-mode spec eval's" in f for f in failures)


def test_an_accepted_final_needs_its_four_distinct_unseen_runs(verifier, spec):
    summary, lines = _one(verifier)
    row = _accepted(lines)
    row["record"]["runs"] = [r for r in row["record"]["runs"] if r["role"] != "unseen"][:1] + [r for r in row["record"]["runs"] if r["role"] == "unseen"][:3]
    _, failures = verifier.verify(summary, lines, spec)
    assert any("needs 4 distinct unseen runs" in f for f in failures) and all(f.startswith(row["id"]) for f in failures)
    summary, lines = _one(verifier)
    row = _accepted(lines)
    unseen = [r for r in row["record"]["runs"] if r["role"] == "unseen"]
    unseen[1]["seed"] = unseen[0]["seed"]
    _, failures = verifier.verify(summary, lines, spec)
    assert any("needs 4 distinct unseen runs" in f for f in failures)


def test_a_refusal_has_no_run_and_says_why(verifier, spec):
    summary, lines = _one(verifier)
    row, donor = _refused(lines), _accepted(lines)
    row["record"]["runs"] = donor["record"]["runs"]
    _, failures = verifier.verify(summary, lines, spec)
    assert any("a refused final (invalid) with 5 run records" in f for f in failures)
    summary, lines = _one(verifier)
    row = _refused(lines)
    row["record"]["attempts"][-1]["errors"] = []
    _, failures = verifier.verify(summary, lines, spec)
    assert any("with no refusal reason" in f for f in failures)


def test_the_unseen_grades_must_be_the_summary_rows(verifier, spec):
    summary, lines = _one(verifier)
    row = _accepted(lines)
    unseen = next(r for r in row["record"]["runs"] if r["role"] == "unseen")
    unseen["passed"] = not unseen["passed"]
    _, failures = verifier.verify(summary, lines, spec)
    assert f"{row['id']}: the summary's pass rate is not the record's unseen grades" in failures


def test_an_unreadable_stem_fails(verifier, tmp_path, capsys):
    assert verifier.main([str(tmp_path / "nothing")]) == 1
    assert "UNREADABLE" in capsys.readouterr().out


# --- replies with no script, as the lite engine records them ------------------------------------------------------------

BAD = "```js\nconst x = ;```"
SHAPES = {  # name: (scripted replies as (text, completion tokens, finish reason), the final stage the record must hold)
    "empty_then_gold": ([("", 1, "stop"), ("GOLD", 9, "stop")], "ran"),
    "cut_off_then_gold": ([("CUT", 9, "length"), ("GOLD", 9, "stop")], "ran"),
    "empty_twice": ([("", 1, "stop"), ("", 1, "stop")], None),
    "cut_off_twice": ([("CUT", 9, "length"), ("CUT", 9, "length")], None),
    "refused_then_empty_twice": ([(BAD, 5, "stop"), ("", 1, "stop"), ("", 1, "stop")], None),
    "refused_then_cut_off_then_gold": ([(BAD, 5, "stop"), ("CUT", 1, "length"), ("GOLD", 9, "stop")], "ran"),
    "empty_then_refused_twice": ([("", 1, "stop"), (BAD, 5, "stop"), (BAD, 5, "stop")], "invalid"),
}


@pytest.fixture(scope="module")
def lite_rows(verifier, spec):
    """Each shape as ``halo_env.lite.compile_episode`` writes it, on the real js compile core and bridge, for one dev
    item, with a scripted student and scripted model answers."""
    import halo_worlds
    from test_codemode_env import CHURN, PAIRS, oracle
    from test_first_reply import SAMPLING, Scripted

    from halo_env import backends, js_surface, lite
    from halo_env.compile_core import CompileCore

    item = next(i for i in spec["evals"]["dev400_wf"]["items"] if i["family_id"] == CHURN and not i["slice"])
    family = halo_worlds.get(CHURN)
    row = {**item, "prompt": js_surface.render_js_user_prompt(backends.task_spec(family, family.sample(item["prompt_seed"])))}
    gold = f"```js\n{(PAIRS / CHURN / 'script.js').read_text()}```"
    text = {"GOLD": gold, "CUT": gold[:80]}
    core = CompileCore(format="js", k_unseen=4, run_target=True, adapters_for=oracle)
    out = {}
    try:
        for name, (replies, _final) in SHAPES.items():
            scripted = [(text.get(t, t), n, finish) for t, n, finish in replies]
            ep, traj = lite.compile_episode(core, Scripted(*scripted), SAMPLING, row, max_turns=2)
            out[name] = ({**ep, "mode": "emit"}, {"id": row["id"], "family_id": row["family_id"], "split": row["split"], **traj}, item)
    finally:
        core.runner.close()
    return out


@pytest.mark.parametrize("name", sorted(SHAPES))
def test_a_reply_with_no_script_is_verified_in_the_shape_the_eval_writes(verifier, lite_rows, name):
    ep, row, item = lite_rows[name]
    assert row["record"].get("final_stage") == SHAPES[name][1] and row["record"]["nudges"] == 1
    assert verifier.verify_episode(copy.deepcopy(row), ep, item, 4) == []


def test_an_episode_with_no_final_stage_must_show_why_it_ended(verifier, lite_rows):
    ep, row, item = lite_rows["empty_twice"]
    no_nudge = copy.deepcopy(row)
    no_nudge["record"]["nudges"] = 0
    assert any("no nudge" in w for w in verifier.verify_episode(no_nudge, {**ep, "nudges": 0}, item, 4))
    short = copy.deepcopy(row)
    short["messages"] = short["messages"][:-1]
    assert any("not attempts and nudges followed by one unchecked reply" in w for w in verifier.verify_episode(short, ep, item, 4))
    donor = lite_rows["empty_then_gold"][1]
    with_runs = copy.deepcopy(row)
    with_runs["record"]["runs"] = donor["record"]["runs"]
    assert any("no final stage with 5 run records" in w for w in verifier.verify_episode(with_runs, ep, item, 4))


def test_the_default_output_shows_no_acceptance_count(verifier, capsys):
    stem = BASES["dev_ss0"][0]
    assert verifier.main([stem]) == 0
    plain = capsys.readouterr().out
    assert "final_accepted" not in plain and "run_records" not in plain and "attempts" not in plain
    assert verifier.main([stem, "--counts"]) == 0
    assert "final_accepted 72" in capsys.readouterr().out
