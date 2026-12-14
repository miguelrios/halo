"""Dataset rows: seed ranges, splits, and the GRPO DatasetDict."""

from __future__ import annotations

import pytest

from conftest import has_module
from halo_env import backends, fakes
from halo_env.dataset import build_grpo_splits, prompt_seeds


def test_training_and_eval_seeds_never_meet():
    train = prompt_seeds(9, 1_000, purpose="train")
    assert max(train) < backends.TRAIN_PROMPT_SEED_LIMIT
    assert min(prompt_seeds(0, 10, purpose="eval")) >= backends.TRAIN_SEED_LIMIT
    with pytest.raises(ValueError):
        prompt_seeds(10, 1, purpose="train")


def test_grpo_splits_train_on_train_families_and_test_on_dev():
    splits = build_grpo_splits(fakes, 3, 2, k_unseen=4)
    assert {r["split"] for r in splits["train"]} == {"train"} and {r["split"] for r in splits["test"]} == {"dev"}
    assert len(splits["test"]) == 2 * len(fakes.families("dev"))
    for row in splits["train"]:
        assert len(row["unseen_seeds"]) == 4 and all(s < backends.TRAIN_SEED_LIMIT for s in row["unseen_seeds"])
    for row in splits["test"]:
        assert row["prompt_seed"] >= backends.TRAIN_SEED_LIMIT and row["prompt_seed"] not in row["unseen_seeds"]


@pytest.mark.skipif(not has_module("datasets"), reason="datasets not importable")
def test_grpo_dataset_round_trips_through_save_to_disk(tmp_path):
    from datasets import load_from_disk

    from halo_env.dataset import save_grpo_dataset

    splits = build_grpo_splits(fakes, 2, 1)
    save_grpo_dataset(splits, tmp_path / "ds")
    ds = load_from_disk(str(tmp_path / "ds"))
    assert set(ds) == {"train", "test"} and ds["train"][0]["prompt"] == splits["train"][0]["prompt"]


# --- graded seeds --------------------------------------------------------------------------------------------------


def test_candidate_pools_never_meet_a_prompt_seed_or_each_other():
    train_pools = [backends.unseen_seed_pool(p) for p in (0, 1, 4_321, backends.TRAIN_PROMPT_SEED_LIMIT - 1)]
    for pool in train_pools:
        assert backends.TRAIN_PROMPT_SEED_LIMIT <= min(pool) and max(pool) < backends.TRAIN_SEED_LIMIT
    assert backends.unseen_seed_pool(0)[-1] < backends.unseen_seed_pool(1)[0]
    eval_pool = backends.unseen_seed_pool(backends.TRAIN_SEED_LIMIT)
    assert min(eval_pool) > 10**9 and max(eval_pool) < backends.unseen_seed_pool(backends.TRAIN_SEED_LIMIT + 1)[0]
    with pytest.raises(ValueError):
        backends.unseen_seed_pool(backends.TRAIN_PROMPT_SEED_LIMIT)


def _copy_shown_pass_rate(strata, picked_idx, shown):
    return sum(1 for i in picked_idx if strata[i][0] == shown) / len(picked_idx)


@pytest.mark.parametrize("k", [2, 3, 4, 6])
@pytest.mark.parametrize("n_outcomes", [1, 2, 3, 5])
def test_stratified_pick_bounds_a_copied_outcome(k, n_outcomes):
    """Balanced over outcomes with the shown one drawn least: a workflow that always reports the shown run's outcome
    passes at most ceil(K / outcomes) of K, and exactly one of K when there are at least K outcomes (picked by hand:
    an outcome-skewed pool, mostly the shown outcome)."""
    import math

    pool = list(range(100, 160))
    # 70% of the pool is outcome 0, the shown one; the rest spread over the others, two cases each.
    strata = [(0 if i % 10 < 7 or n_outcomes == 1 else 1 + i % (n_outcomes - 1), i % 2) for i in range(len(pool))]
    picked = backends.stratified_pick(pool, strata, k, avoid=0)
    assert len(set(picked)) == k and set(picked) <= set(pool)
    idx = [pool.index(s) for s in picked]
    bound = 1.0 if n_outcomes == 1 else math.ceil(k / n_outcomes) / k
    assert _copy_shown_pass_rate(strata, idx, 0) <= bound + 1e-9
    if n_outcomes > 1:
        assert any(strata[i][0] != 0 for i in idx)  # always a branch the shown run did not take
    seen = {strata[i][0] for i in idx}
    assert len(seen) == min(k, n_outcomes)  # every outcome while there are draws for them


def test_stratified_pick_spreads_cases_within_an_outcome():
    pool = list(range(10))
    strata = [(None, "a")] * 6 + [(None, "b")] * 3 + [(None, "c")]
    picked = backends.stratified_pick(pool, strata, 3)
    assert sorted(strata[pool.index(s)][1] for s in picked) == ["a", "b", "c"]
