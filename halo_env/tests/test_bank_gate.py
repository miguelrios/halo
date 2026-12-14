"""The v2 bank-text gate (halo_env.bank_gate). Calibrated 12-01 on the v1 builds: 87 of 1,645 rows (sft-v1) and 51
of 1,525 (sft-v1-verify-all), all composed, the counts the lead had."""

from __future__ import annotations

import json

import pytest

from conftest import has_module

from halo_env import bank_gate

pytestmark = pytest.mark.skipif(not has_module("halo_worlds"), reason="needs halo_worlds")


@pytest.fixture(scope="module")
def gate():
    return bank_gate.Gate()


def test_the_texts_come_from_the_specs_and_the_curated_tuples(gate):
    where = set(gate.keys.values())
    assert any(w.startswith("bank:") for w in where)
    assert "halo_worlds.apps.support:_CHURN_YES" in where and "halo_worlds.apps.bookings:_VIDEO_YES" in where
    assert not any(":DECL" in w or w.split(":")[-1].isupper() and not w.split(":")[-1].startswith("_") for w in where if not w.startswith("bank:"))


def test_keys_are_literal_prefixes():
    assert bank_gate.key("x" * 80) == "x" * 50
    assert bank_gate.key("The {item} arrived broken") is None  # literal part too short
    assert bank_gate.key("We ordered the replacement part last week and {item} still has not arrived") == \
        "We ordered the replacement part last week and"
    assert bank_gate.key("Too short.") is None


def test_a_text_is_found_raw_and_json_escaped(gate):
    text, _ = next((t, w) for t, w in bank_gate.bank_texts().items() if w == "halo_worlds.apps.support:_CHURN_YES")
    assert gate.hits(f"before {text} after")
    assert gate.row_hits({"messages": [{"role": "user", "content": json.dumps({"body": 'say "' + text + '"\n'})}]})
    assert not gate.hits("A message nobody wrote into any bank, long enough to be prose.")


def test_eval_seeds_carry_bank_texts_and_train_seeds_do_not(gate):
    """Composed prompts show the judged text in the run's input: from a hand-written bank at an eval seed, from the
    1017 train file at a training seed. The gate must see the first and never the second."""
    from halo_worlds import compose

    from halo_env import backends, js_surface

    def prompt(family, seed):
        return js_surface.render_js_user_prompt(backends.task_spec(family, family.sample(seed)))

    checked = 0
    for family in compose.composed():
        if not any(gate.hits(prompt(family, 1_000_000 + s)) for s in range(3)):
            continue
        assert not any(gate.hits(prompt(family, 9_000 + s)) for s in range(20)), family.id
        checked += 1
        if checked == 5:
            break
    assert checked == 5


def test_no_banks_fails_closed():
    with pytest.raises(bank_gate.BankUnavailable):
        bank_gate.Gate({"short": "x"})
