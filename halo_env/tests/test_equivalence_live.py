"""eq-v2 controls (lead 12-01), against 1017. Live: runs only with HALO_LIVE_1017=1 and the local proxy up; it is
never part of the offline suite. The controls are checked through equivalence.check directly, so each verdict is the
equivalence judge's, whatever the script would do in a run."""

from __future__ import annotations

import os

import pytest

from conftest import has_module

from halo_env import equivalence as eq

LIVE = os.environ.get("HALO_LIVE_1017") == "1"
BASE_URL = os.environ.get("HALO_1017_BASE_URL", "http://127.0.0.1:9421/v1")
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
pytestmark = pytest.mark.skipif(not LIVE or not has_module("halo_worlds"), reason="live 1017 controls: HALO_LIVE_1017=1")

CHURN_Q = "Is the customer saying they will or may end their subscription or move to another vendor?"
YES = "They say they will or may cancel, not renew, or move to another vendor."
NO = "They do not: ordinary complaints, cancelled meetings or ending a trial of an add-on do not count."
UNCLEAR = "The text hints at leaving without saying so, and a careful reader could go either way."


def _choice(instructions, criteria):
    return {"type": "choice", "instructions": instructions, "criteria": criteria}


CONTROLS = {
    # name: (question A, expected verdict)
    "churn_script_unclear": (_choice(CHURN_Q, {"yes": YES, "no": NO, "unclear": UNCLEAR}), True),
    "churn_bool": ({"type": "noul", "instructions": CHURN_Q, "criteria": {"true": YES, "false": NO}}, True),
    "extra_substantive_option": (_choice(CHURN_Q, {"yes": YES, "no": NO, "partly_angry": "They are partly angry about the service."}), False),
    "unclear_renamed_substantive": (_choice(CHURN_Q, {"yes": YES, "no": NO, "angry_about_shipping": "They are angry about shipping."}), False),
    "swapped_question_with_unclear": (_choice("Is the customer angry about a late delivery?",
                                              {"yes": "They are angry about a late delivery.", "no": "They are not.",
                                               "unclear": "The text does not settle it."}), False),  # fmt: skip
}


@pytest.fixture(scope="module")
def judge():
    from halo_env import backends

    return backends.load_node_adapters("text-match", base_url=BASE_URL, model=MODEL)[1]


@pytest.mark.parametrize("name", list(CONTROLS))
def test_eq_v2_control(name, judge):
    import halo_worlds

    family = halo_worlds.get("support.churn_risk")
    question, expected = CONTROLS[name]
    asked = [{"path": "classify/churn", "kind": None, "label": None, "qid": "churn", "key": "churn", "question": question}]
    result = eq.check(family, asked, None, judge, model=MODEL)
    assert result["wording"] == "eq-v2" and result["calibrated"] is False
    assert result["passed"] is expected, (name, result["checks"][0]["p_yes"])
