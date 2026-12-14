"""An eval episode keeps the first reply's own grade (parse, valid, unseen pass, solved) and its output tokens, apart
from the final grade after any repair or nudge turn, plus the repair and nudge counts (C-EVALSPEC (d))."""
from __future__ import annotations

import pytest

from halo_env import lite
from halo_env.python_mode import PythonCore
from halo_env.reward import STAGE_INVALID, STAGE_RAN, STAGE_UNPARSEABLE, InstanceRun, RewardConfig

UNSEEN = [101, 102, 103, 104]
PASSES = {"good": 4, "half": 2, "none": 0}  # reply text -> unseen seeds its script passes (the target passes when >= 2)


class ToyCore(PythonCore):
    """PythonCore's episode and grading over scripted replies: "bad" is invalid, "" is empty, anything in PASSES runs."""

    def __init__(self):
        self.k_unseen, self.run_target, self.max_feedback_errors = 4, True, 8
        self.reward_config = RewardConfig.from_mapping(None)

    def new_record(self, family_id, prompt_seed, unseen_seeds=None):
        return {"family_id": family_id, "prompt_seed": prompt_seed, "unseen_seeds": list(UNSEEN), "attempts": []}, []

    def system_prompt(self, examples=()):
        return "system"

    def check(self, action, record):
        if action.strip() == "bad":
            return {"stage": STAGE_INVALID, "errors": ["SyntaxError at line 1"], "workflow": action}
        if action.strip() not in PASSES:
            return {"stage": STAGE_UNPARSEABLE, "errors": ["no script"], "workflow": None}
        return {"stage": STAGE_RAN, "errors": [], "workflow": action.strip()}

    def run_all(self, code, record):
        n = PASSES[code]
        runs = [InstanceRun(seed=s, role="unseen", status="complete", passed=i < n) for i, s in enumerate(UNSEEN)]
        return runs + [InstanceRun(seed=record["prompt_seed"], role="target", status="complete", passed=n >= 2)]


class Scripted:
    """Replies in order; each with its own completion token count and finish reason."""

    def __init__(self, *replies):
        self.replies = list(replies)

    def create(self, **body):
        text, tokens, finish = self.replies.pop(0)
        return {"choices": [{"message": {"content": text}, "finish_reason": finish}],
                "usage": {"prompt_tokens": 7, "completion_tokens": tokens}}  # fmt: skip


SAMPLING = lite.Sampling(model="m")
ROW = {"id": "fam/1000000", "family_id": "fam", "split": "dev", "prompt_seed": 1_000_000, "prompt": "do it"}


def episode(*replies, max_turns=2):
    return lite.compile_episode(ToyCore(), Scripted(*replies), SAMPLING, ROW, max_turns=max_turns)


def test_an_invalid_first_reply_fixed_by_the_repair_turn_has_first_reply_pass_zero():
    rec, traj = episode(("bad", 30, "stop"), ("good", 50, "stop"))
    assert rec["solved"] is True and rec["compile"]["pass_rate"] == 1.0  # the final grade, after the repair
    first = rec["first_reply"]
    assert first["stage"] == STAGE_INVALID
    assert (first["parse"], first["valid"], first["pass_rate"], first["unseen_passed"], first["solved"]) == (1.0, 0.0, 0.0, 0, False)
    assert first["completion_tokens"] == 30 and rec["policy"]["completion_tokens"] == 80
    assert (rec["repair_turns"], rec["nudges"]) == (1, 0)
    assert traj["record"]["first_reply"] == first


def test_a_first_reply_that_runs_is_graded_on_its_own_runs():
    rec, _ = episode(("half", 40, "stop"))
    first = rec["first_reply"]
    assert first["stage"] == STAGE_RAN and first["pass_rate"] == 0.5 and first["unseen_passed"] == 2 and first["solved"] is True
    assert first["completion_tokens"] == 40 and (rec["repair_turns"], rec["nudges"]) == (0, 0)
    assert first["pass_rate"] == rec["compile"]["pass_rate"]


def test_a_cut_off_first_reply_is_unparseable_even_when_the_nudged_reply_passes():
    rec, _ = episode(("partial scr", 4096, "length"), ("good", 60, "stop"))
    assert rec["solved"] is True
    first = rec["first_reply"]
    assert first["stage"] == STAGE_UNPARSEABLE and first["cut_off"] is True
    assert (first["parse"], first["pass_rate"], first["solved"]) == (0.0, 0.0, False)
    assert first["completion_tokens"] == 4096 and rec["policy"]["completion_tokens"] == 4156
    assert (rec["repair_turns"], rec["nudges"]) == (0, 1)


def test_an_empty_first_reply_is_unparseable():
    rec, _ = episode(("", 3, "stop"), ("none", 20, "stop"))
    assert rec["first_reply"]["stage"] == STAGE_UNPARSEABLE and rec["first_reply"]["cut_off"] is False
    assert rec["first_reply"]["completion_tokens"] == 3 and rec["nudges"] == 1


@pytest.mark.parametrize("replies", [[("bad", 5, "stop"), ("bad", 6, "stop")], [("bad", 5, "stop"), ("half", 6, "stop")]])
def test_the_first_reply_grade_never_comes_from_the_final_script(replies):
    rec, _ = episode(*replies)
    assert rec["first_reply"]["pass_rate"] == 0.0 and rec["first_reply"]["valid"] == 0.0


def test_a_real_codemode_episode_keeps_the_invalid_first_reply_apart():
    """The same on CodemodeCore and the QuickJS host: a syntax error first, then a passing pair script."""
    from pathlib import Path

    from halo_env import codemode_mode as cm

    try:
        cm.resolve_node()
        import halo_worlds  # noqa: F401
    except (cm.CodemodeUnavailable, ImportError):
        pytest.skip("Node 22.19+ and halo_worlds are needed")
    family_id = "orders.late_delivery_credit"
    script = Path(__file__).resolve().parents[2] / "compiler" / "pairs" / family_id / "script.js"
    if not script.exists():
        pytest.skip("no pair script")
    core = cm.CodemodeCore("halo_worlds", run_judge=lambda r: pytest.fail("no judge"), k_unseen=2)
    client = Scripted(("```js\nfunction ( {\n```", 12, "stop"), (f"```js\n{script.read_text()}```", 345, "stop"))
    rec, traj = cm.codemode_episode(core, client, SAMPLING, {"id": "r0", "family_id": family_id, "split": "train", "prompt_seed": 3},
                                    max_turns=2)  # fmt: skip
    assert rec["solved"] is True and rec["repair_turns"] == 1
    assert rec["first_reply"]["stage"] == STAGE_INVALID and rec["first_reply"]["pass_rate"] == 0.0
    assert rec["first_reply"]["completion_tokens"] == 12 and rec["policy"]["completion_tokens"] == 357


def test_the_eval_summary_carries_first_reply_pass_output_tokens_and_repair_turns():
    from halo_env import aggregate

    a, _ = episode(("bad", 30, "stop"), ("good", 50, "stop"))  # first reply 0, final 1.0; 80 tokens; 1 repair
    b, _ = episode(("half", 40, "stop"))  # first reply 0.5 and solved; 40 tokens
    turns = aggregate.summarize([a, b])["turns"]
    assert turns["episodes"] == 2
    assert turns["first_reply"] == {"parse": 1.0, "valid": 0.5, "pass_rate": 0.25, "solve_rate": 0.5}
    assert turns["completion_tokens"] == 60.0 and turns["first_reply_completion_tokens"] == 35.0
    assert (turns["repair_turns"], turns["repair_turns_total"], turns["nudges"]) == (0.5, 1, 0.0)
    old = {k: v for k, v in b.items() if k not in ("first_reply", "repair_turns", "nudges")}
    assert "turns" not in aggregate.summarize([old])  # an older eval file summarizes as before


class FeedbackCore(ToyCore):
    """A core that also repairs a script that ran (formats/eval_format.py's dry-run and runtime feedback)."""

    def wants_repair(self, attempt):
        return super().wants_repair(attempt) or attempt["stage"] == STAGE_RAN and attempt["workflow"] == "none"


def test_a_script_that_ran_and_then_got_feedback_has_no_pass_of_its_own():
    """Its own runs were never made (only the final script runs), so the first reply's pass is None, not a guess."""
    from halo_env import aggregate

    rec, _ = lite.compile_episode(FeedbackCore(), Scripted(("none", 9, "stop"), ("good", 11, "stop")), SAMPLING, ROW, max_turns=2)
    assert rec["solved"] is True and rec["repair_turns"] == 1
    first = rec["first_reply"]
    assert (first["stage"], first["parse"], first["valid"]) == (STAGE_RAN, 1.0, 1.0)
    assert (first["pass_rate"], first["unseen_passed"], first["solved"]) == (None, None, None) and first["ungraded"]
    assert first["completion_tokens"] == 9
    b, _ = episode(("half", 40, "stop"))
    turns = aggregate.summarize([rec, b])["turns"]
    assert turns["first_reply"]["pass_rate"] == 0.5 and turns["first_reply"]["valid"] == 1.0 and turns["first_reply_ungraded"] == 1
