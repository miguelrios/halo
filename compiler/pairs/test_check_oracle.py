"""The pair checker's oracle answers a question the way halo_env's script verifier does (equivalence.oracle_adapters),
on both sides: the workflow's runJudge and the script's models.classify.

    python3.12 compiler/pairs/test_check_oracle.py      (or under pytest)

Expected answers are the convention, stated before the code: an offered "unclear" is taken on an unsure text and
never on a settled one; a yes / no (/ unclear) choice over a boolean family question carries the truth under those
labels; a bool question carries it as a probability, 0.5 when unsure.
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import check  # noqa: E402
from check import halo_worlds  # noqa: E402

CATEGORIES = {"travel": "t", "meals": "m", "software": "s", "office": "o", "other": "x"}


def _both(item, questions: dict) -> list[dict]:
    """The answers to the same questions from the workflow side and the codemode side."""
    state = {"text": "\n".join(row["text"] for row in item.labels)}
    workflow = check.adapters(item, item.fresh_world())["run_judge"]({"state": state, "questions": questions})["answers"]
    codemode = check.classify(item, {"state": state, "questions": questions})["answers"]
    return [workflow, codemode]


def test_choice_with_unclear_option():
    fam = halo_worlds.get("billing.expense_categorize")
    question = {"category": {"type": "choice", "instructions": "Which category?", "criteria": {**CATEGORIES, "unclear": "u"}}}
    unsure = fam.sample_case("unclear", 0)
    for answers in _both(unsure, question):
        assert answers["category"]["choice"] == "unclear", answers
        assert set(answers["category"]["probabilities"]) == set(CATEGORIES) | {"unclear"}
    settled = fam.sample_case("meals_under", 0)
    for answers in _both(settled, question):
        assert answers["category"]["choice"] == "meals", answers


def test_choice_without_unclear_option_keeps_the_gold_answer():
    fam = halo_worlds.get("billing.expense_categorize")
    question = {"category": {"type": "choice", "instructions": "Which category?", "criteria": CATEGORIES}}
    unsure = fam.sample_case("unclear", 0)
    first, second = unsure.labels[0]["between"]
    for answers in _both(unsure, question):
        assert answers["category"]["choice"] == first and answers["category"]["confidence"] < 0.6, answers
        assert answers["category"]["probabilities"][second] == answers["category"]["probabilities"][first]


def test_boolean_question_as_labeled_choice_and_as_bool():
    fam = halo_worlds.get("support.churn_risk")
    labeled = {"churn": {"type": "choice", "instructions": "Leaving?", "criteria": {"yes": "y", "no": "n", "unclear": "u"}}}
    two_way = {"churn": {"type": "choice", "instructions": "Leaving?", "criteria": {"yes": "y", "no": "n"}}}
    as_bool = {"churn": {"type": "bool", "instructions": "Leaving?", "criteria": {"true": "y", "false": "n"}}}
    for case, choice, p in [("unclear", "unclear", 0.5), ("threat_low", "yes", 0.97), ("no_threat", "no", 0.03)]:
        item = fam.sample_case(case, 0)
        for answers in _both(item, labeled):
            assert answers["churn"]["choice"] == choice, (case, answers)
        workflow, codemode = _both(item, as_bool)
        assert codemode["churn"] == {"type": "bool", "probability": p}, (case, codemode)
        assert workflow["churn"] == {"type": "bool", "probability": p}, (case, workflow)
    unsure = fam.sample_case("unclear", 0)
    for answers in _both(unsure, two_way):  # no "unclear" offered: an even yes / no split, below any 0.6 gate
        assert answers["churn"]["confidence"] == 0.5, answers


def test_boolean_question_with_other_labels_fails_loudly():
    fam = halo_worlds.get("support.churn_risk")
    question = {"churn": {"type": "choice", "instructions": "Leaving?", "criteria": {"leaves": "l", "stays": "s"}}}
    item = fam.sample_case("threat_low", 0)
    for side in (lambda q: check.adapters(item, item.fresh_world())["run_judge"]({"state": {}, "questions": q}),
                 lambda q: check.classify(item, {"state": {}, "questions": q})):
        try:
            side(question)
        except ValueError as error:
            assert "yes / no" in str(error)
        else:
            raise AssertionError("a boolean question asked under other labels must not get an answer")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print("ok", test.__name__)
    print(f"{len(tests)} passed")
