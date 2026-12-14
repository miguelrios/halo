"""C-CAP (lead, 12-02): the training reward's unseen seeds hold at most one noop item ("do nothing" world) per row,
a read-only family (no writing item in its pool) keeps the base picks, and every other caller keeps the base picks."""

from __future__ import annotations

import pytest

from halo_env import backends, dataset
from halo_env.reward import InstanceRun, RewardConfig, ladder

SCHEMA = {"type": "object", "properties": {"done": {"type": "boolean"}, "note": {"type": "string"}}}
ZERO = {"done": False, "note": ""}
WRITE = [{"op": "update", "table": "invoices"}]


class Item:
    def __init__(self, writes, output, case=None):
        self._expected = {"writes": writes, "output": output}
        self.case = case

    def expected(self):
        return self._expected


class Family:
    """Seeds whose last digit is below ``noop_digits`` expect nothing (no writes, the zero output, which is also the
    commonest output over seeds 0-19, so the zero and the constant script both pass them); the rest write."""

    output_schema = SCHEMA
    questions: dict = {}

    def __init__(self, fid, noop_digits):
        self.id, self.noop_digits = fid, noop_digits

    def sample(self, seed):
        if seed % 10 < self.noop_digits:
            return Item([], dict(ZERO), case=seed % 3)
        return Item(WRITE, {"done": True, "note": "paid"}, case=seed % 3)


def _reward(family, seeds, script):
    runs = []
    for s in seeds:
        inst = family.sample(s)
        passes = backends.null_passable(family, inst) if script == "zero" else backends.constant_passable(family, inst)
        runs.append(InstanceRun(seed=s, role="unseen", status="complete", passed=bool(passes)))
    return ladder("ran", runs, RewardConfig()).objective


def test_capped_row_holds_the_do_nothing_scripts_at_one_item():
    """Mostly-noop family (70%): base picks give the zero and constant scripts 2 of 4 (0.55); under the cap, 1 of 4
    (0.1 + 0.9 * 0.25 = 0.325)."""
    family = Family("billing.mostly_noop", 7)
    base_max = rule_max = 0.0
    for prompt_seed in range(8):
        base = backends.derive_unseen_seeds(prompt_seed, 4, family=family)
        capped = backends.derive_unseen_seeds(prompt_seed, 4, family=family, max_noop=dataset.TRAIN_MAX_NOOP)
        assert len(capped) == 4 and len(set(capped)) == 4 and prompt_seed not in capped
        assert sum(bool(backends.noop(family.sample(s))) for s in capped) == 1
        for script in ("zero", "constant"):
            base_max = max(base_max, _reward(family, base, script))
            rule_max = max(rule_max, _reward(family, capped, script))
    assert base_max == pytest.approx(0.55)
    assert rule_max <= 0.325 + 1e-9


def test_a_family_that_cannot_fill_k_under_the_cap_raises():
    """Two writing items in a pool of 89 and K=4: one noop seed plus two writing seeds is three, so the row fails
    loud instead of coming back short or quietly holding more noop seeds."""
    pool = backends.unseen_seed_pool(0)
    writers = set(pool[:2])

    class FewWriters(Family):
        def sample(self, seed):
            return Item(WRITE if seed in writers else [], {"done": seed in writers, "note": ""}, case=None)

    with pytest.raises(ValueError, match="noop"):
        backends.derive_unseen_seeds(0, 4, family=FewWriters("orders.few_writers", 0), max_noop=1)


def test_a_read_only_family_keeps_the_base_picks():
    family = Family("orders.read_only", 10)  # every item expects no writes
    for prompt_seed in range(4):
        base = backends.derive_unseen_seeds(prompt_seed, 4, family=family)
        assert backends.derive_unseen_seeds(prompt_seed, 4, family=family, max_noop=1) == base


def test_only_the_grpo_train_split_uses_the_cap(monkeypatch):
    """Eval rows, the in-run test split and every non-GRPO row keep the base picks (the frozen banks never move)."""
    calls = []
    real = backends.derive_unseen_seeds

    def spy(prompt_seed, k, *, family=None, max_noop=None):
        calls.append((family.id, max_noop))
        return real(prompt_seed, k, family=family, max_noop=max_noop)

    from halo_env import fakes

    monkeypatch.setattr(backends, "derive_unseen_seeds", spy)
    splits = dataset.build_grpo_splits(fakes, 1, 1, k_unseen=3)
    train_ids = {r["family_id"] for r in splits["train"]}
    test_ids = {r["family_id"] for r in splits["test"]}
    assert train_ids and test_ids and not train_ids & test_ids
    assert {cap for fid, cap in calls if fid in train_ids} == {dataset.TRAIN_MAX_NOOP}
    assert {cap for fid, cap in calls if fid in test_ids} == {None}
    calls.clear()
    dataset.build_rows(fakes, "train", 1, k_unseen=3, purpose="eval")
    dataset.build_rows(fakes, "train", 1, k_unseen=3, purpose="train")
    assert calls and {cap for _, cap in calls} == {None}
