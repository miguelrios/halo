"""Null-passable items: a do-nothing script passes them, so eval reports show unseen pass with them left out too.
Expected values are worked out by hand from the definition (no expected writes, expected output the output schema's
zero value), not read back from the implementation."""

from __future__ import annotations

import pytest

from halo_env import backends
from halo_env.aggregate import group_summaries, markdown_table, summarize
from halo_env.compile_core import eval_fields, unseen_excl_null
from halo_env.reward import InstanceRun

SCHEMA = {
    "type": "object",
    "properties": {
        "credited": {"type": "array"},
        "total_cents": {"type": ["null", "integer"]},
        "note": {"type": "string"},
        "done": {"type": "boolean"},
        "detail": {"type": "object"},
    },
}
ZERO = {"credited": [], "total_cents": 0, "note": "", "done": False, "detail": {}}


class Item:
    def __init__(self, writes, output):
        self._expected = {"writes": writes, "output": output}

    def expected(self):
        return self._expected


class Family:
    output_schema = SCHEMA
    questions: dict = {}
    id = None

    def __init__(self, items):
        self.items = items

    def sample(self, seed):
        return self.items[seed]


def test_zero_output_takes_each_propertys_first_non_null_type():
    assert backends.zero_output(SCHEMA) == ZERO


def test_null_passable_needs_no_writes_and_the_zero_output():
    fam = Family({})
    assert backends.null_passable(fam, Item([], dict(ZERO))) is True
    assert backends.null_passable(fam, Item([{"tool": "credit", "args": {}}], dict(ZERO))) is False
    assert backends.null_passable(fam, Item([], {**ZERO, "total_cents": 150})) is False
    assert backends.null_passable(fam, Item([], {**ZERO, "credited": ["o1"]})) is False


def test_null_passable_is_unknown_without_a_schema_or_expected_result():
    class Bare:
        pass

    assert backends.null_passable(Bare(), Item([], {})) is None
    assert backends.null_passable(Family({}), Bare()) is None


def test_null_fields_flag_the_prompt_item_and_unseen_seeds():
    nothing, something = Item([], dict(ZERO)), Item([{"tool": "credit"}], {**ZERO, "total_cents": 5})
    fam = Family({0: nothing, 1: something, 2: nothing, 3: something})
    for seed in range(4, 20):  # seeds 0-19 make the constant: 14 of them expect the zero output
        fam.items[seed] = nothing if seed < 16 else something
    assert backends.null_fields(fam, 0, [1, 2, 3]) == {
        "null_passable": True, "noop": True, "constant_passable": True,
        "null_passable_seeds": [2], "constant_passable_seeds": [2], "judged": False,
    }  # fmt: skip
    fam.questions = {"late": {"question": "q", "type": "boolean"}}
    assert backends.null_fields(fam, 1, [1, 3])["judged"] is True


def test_constant_passable_is_a_noop_item_whose_output_is_the_familys_commonest():
    # Seeds 0-19: 12 expect {flag: "skip"} with no writes, 8 expect a write and {flag: "credit"}. The constant is "skip".
    skip, credit = Item([], {"flag": "skip"}), Item([{"tool": "credit"}], {"flag": "credit"})
    hold = Item([], {"flag": "hold"})  # writes nothing, but its output is not the constant
    fam = Family({seed: skip if seed % 5 else credit for seed in range(20)})
    fam.id = "test.constant"
    fam.items.update({100: hold, 101: Item([{"tool": "credit"}], {"flag": "skip"})})
    assert backends.constant_output(fam) == {"flag": "skip"}
    assert backends.noop(skip) is True and backends.noop(credit) is False and backends.noop(hold) is True
    assert backends.constant_passable(fam, skip) is True
    assert backends.constant_passable(fam, hold) is False
    assert backends.constant_passable(fam, credit) is False
    assert backends.constant_passable(fam, fam.items[101]) is False  # the constant output, but a write is expected
    assert backends.null_passable(fam, skip) is False  # "skip" is not the zero value ""


def _run(seed, role, passed):
    return InstanceRun(seed=seed, role=role, status="complete" if passed else "failed", passed=passed).to_record()


def _record(stage, *, null, passed=(), seeds=(11, 12, 13, 14)):
    record = {"unseen_seeds": list(seeds), "final_stage": stage, "ladder": {"pass_rate": 0.0}, "null_passable_seeds": null}
    if stage == "ran":
        record["runs"] = [_run(s, "unseen", s in passed) for s in seeds] + [_run(99, "target", True)]  # target: never graded
    return record


def test_mixed_episode_leaves_the_null_items_out():
    # 12 is null-passable and passed; of 11, 13, 14 only 11 and 14 passed.
    record = _record("ran", null=[12], passed={11, 12, 14})
    assert unseen_excl_null(record) == {"items": 3, "passed": 2, "excluded": 1}


def test_an_episode_that_never_ran_fails_its_non_null_items():
    assert unseen_excl_null(_record("invalid", null=[11])) == {"items": 3, "passed": 0, "excluded": 1}


def test_all_null_episode_has_no_items():
    record = _record("ran", null=[11, 12, 13, 14], passed={11, 12, 13, 14})
    assert unseen_excl_null(record) == {"items": 0, "passed": 0, "excluded": 4}


def test_a_record_without_the_flag_or_a_grade_says_nothing():
    old = _record("ran", null=None, passed={11})
    assert unseen_excl_null(old) is None
    assert unseen_excl_null({**_record("ran", null=[11]), "ladder": None}) is None
    assert eval_fields(old)["compile"]["excl_null"] is None


def test_eval_fields_carry_the_flags():
    out = eval_fields({**_record("ran", null=[12], passed={11}), "null_passable": True, "judged": False})
    assert out["null_passable"] is True and out["judged"] is False
    assert out["compile"]["excl_null"] == {"items": 3, "passed": 1, "excluded": 1}


def rec(*, judged, excl, pass_rate, family="f", null_item=False):
    return {
        "family_id": family, "split": "dev", "solved": False, "invalid": False, "judged": judged, "null_passable": null_item,
        "compile": {"objective": 0.1, "pass_rate": pass_rate, "parse": 1, "valid": 1, "dry_run": None, "excl_null": excl},
    }  # fmt: skip


def test_summary_pools_items_across_episodes():
    rows = [
        rec(judged=False, excl={"items": 3, "passed": 2, "excluded": 1}, pass_rate=0.75, null_item=True),
        rec(judged=False, excl={"items": 0, "passed": 0, "excluded": 4}, pass_rate=1.0),  # adds nothing to either count
        rec(judged=False, excl={"items": 4, "passed": 1, "excluded": 0}, pass_rate=0.25),
    ]
    s = summarize(rows)
    assert s["compile"]["pass_rate"] == pytest.approx((0.75 + 1.0 + 0.25) / 3)  # the existing column is unchanged
    assert s["compile"]["pass_rate_excl_null"] == pytest.approx(3 / 7)
    assert s["compile"]["excl_null"] == {"items": 7, "passed": 3, "excluded": 5, "episodes": 3}
    assert s["null_passable_items"] == 1


def test_success_on_writes_leaves_noop_items_out():
    rows = [
        {**rec(judged=False, excl=None, pass_rate=1.0), "solved": True, "noop": True},
        {**rec(judged=False, excl=None, pass_rate=1.0), "solved": True, "noop": False},
        {**rec(judged=False, excl=None, pass_rate=0.0), "solved": False, "noop": False},
        {**rec(judged=False, excl=None, pass_rate=0.0), "solved": None, "noop": False},  # a generation error: unscored
    ]
    s = summarize(rows)
    assert s["success_rate"] == pytest.approx(2 / 3)
    assert s["success_rate_writes"] == pytest.approx(1 / 2) and s["noop_items"] == 1
    assert "success_rate_writes" not in summarize([rec(judged=False, excl=None, pass_rate=0.0)])  # a record without the flag


def test_plain_and_judged_never_share_a_number():
    rows = [
        rec(judged=False, excl={"items": 4, "passed": 4, "excluded": 0}, pass_rate=1.0, family="p"),
        rec(judged=True, excl={"items": 2, "passed": 0, "excluded": 2}, pass_rate=0.5, family="j"),
        rec(judged=None, excl=None, pass_rate=0.0, family="old"),  # predates the flags: in "all" only
    ]
    g = group_summaries(rows)["dev"]
    assert set(g["kinds"]) == {"plain", "judged"}
    assert g["kinds"]["plain"]["compile"]["pass_rate_excl_null"] == 1.0
    assert g["kinds"]["judged"]["compile"]["pass_rate_excl_null"] == 0.0
    assert g["kinds"]["plain"]["scored"] == 1 and g["kinds"]["judged"]["scored"] == 1 and g["all"]["scored"] == 3
    assert g["all"]["compile"]["pass_rate_excl_null"] == pytest.approx(4 / 6)


def test_markdown_shows_the_column_next_to_unseen_pass_with_kind_rows():
    rows = [
        rec(judged=False, excl={"items": 3, "passed": 2, "excluded": 1}, pass_rate=0.75, family="p"),
        rec(judged=True, excl={"items": 4, "passed": 1, "excluded": 0}, pass_rate=0.25, family="j"),
        rec(judged=None, excl=None, pass_rate=0.5, family="old"),
    ]
    lines = markdown_table(group_summaries(rows), title="t").splitlines()
    header, separator = lines[2], lines[3]
    cells = [c.strip() for c in header.strip("|").split("|")]
    assert cells[-2:] == ["unseen pass", "unseen pass excl. null"]
    assert len(separator.strip("|").split("|")) == len(cells)
    body = {line.split("|")[2].strip(): [c.strip() for c in line.strip("|").split("|")] for line in lines[4:] if line.startswith("| dev")}
    assert list(body) == ["**all**", "**plain**", "**judged**", "j", "old", "p"]
    assert all(len(row) == len(cells) for row in body.values())
    assert body["**plain**"][-2:] == ["75.0%", "66.7% (1 null)"]
    assert body["**judged**"][-2:] == ["25.0%", "25.0% (0 null)"]
    assert body["old"][-1] == "-"
    assert body["**all**"][-1] == "42.9% (1 null)"  # 3 of 7 pooled; the old record has no items
    assert cells[3:5] == ["success", "success, writes > 0"]
    assert body["**all**"][4] == "-"  # no record says whether its item is noop
