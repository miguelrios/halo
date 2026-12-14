"""``--train_block B``: a teacher harvest on training seeds (lead G-RESOURCE, 12-02). The run takes the train split
at prompt seeds ``B * 1,000 + i`` (below 10,000), its ambiguous slice in the same block's top half, unseen seeds in the
training pool, and never touches an eval seed, so sft_build's provenance allowlist passes its scripts."""

from __future__ import annotations

import json

import pytest

from halo_env import backends, dataset, fakes
from halo_env import eval as halo_eval, lite_eval
from halo_env.fake_openai import FakeChatClient

from test_ambiguous_slice import _judged

ARGS = [
    "--base_url", "http://fake.invalid/v1", "--model", "scripted", "--engine", "lite", "--mode", "emit",
    "--splits", "train", "--n", "3", "--worlds", "halo_env.fakes",
    "--runner", "halo_env.fakes:FakeRunner", "--node_adapters", "halo_env.fakes:scripted_adapters",
]  # fmt: skip


@pytest.fixture
def judged_train(monkeypatch):
    family_id = "shop.refund_if_eligible"
    monkeypatch.setitem(fakes.FAMILIES, family_id, _judged(fakes.FAMILIES[family_id]))
    return family_id


def test_train_rows_and_slice_sit_in_the_training_block(judged_train):
    rows, found = dataset.eval_rows(fakes, ["train"], 3, seed=6, ambiguous_n=2, purpose="train")
    assert found == {"train": {judged_train: 2}}
    main = [r for r in rows if not r.get("slice")]
    assert [r["prompt_seed"] for r in main if r["family_id"] == judged_train] == [6000, 6001, 6002]
    for row in rows:
        assert 6000 <= row["prompt_seed"] < 7000 and row["prompt_seed"] < backends.TRAIN_PROMPT_SEED_LIMIT
        assert all(s < backends.TRAIN_SEED_LIMIT for s in row["unseen_seeds"])
        assert dataset.eval_block_of(row["prompt_seed"]) is None
        assert not any(dataset.eval_block_of(s) for s in row["unseen_seeds"])
    sliced = [r for r in rows if r.get("slice")]
    assert len(sliced) == 2 and all(r["prompt_seed"] >= 6000 + dataset.AMBIGUOUS_SEARCH_START for r in sliced)
    with pytest.raises(ValueError):
        dataset.eval_rows(fakes, ["train"], 3, seed=10, purpose="train")  # 10,000 and up is not a training prompt seed


def test_eval_purpose_is_unchanged():
    rows, _ = dataset.eval_rows(fakes, ["dev"], 2, seed=0)
    assert [r["prompt_seed"] for r in rows][:2] == [dataset.EVAL_SEED_BASE, dataset.EVAL_SEED_BASE + 1]


def test_the_train_block_flag_runs_the_harvest_and_records_it(tmp_path):
    args = halo_eval.parse_args([*ARGS, "--train_block", "6", "--out", str(tmp_path)])
    report = lite_eval.run(args, client=FakeChatClient(None))
    assert report["meta"]["purpose"] == "train" and report["meta"]["train_block"] == 6
    seeds = {t["record"]["prompt_seed"] for t in report["_trajectories"]}
    assert seeds and all(6000 <= s < 7000 for s in seeds)
    assert halo_eval.default_tag(args).endswith("__train6")


@pytest.mark.parametrize("extra", [["--splits", "dev"], ["--splits", "train", "dev"], ["--final_number_set"], ["--seed", "3"]])
def test_the_train_block_refuses_eval_splits_and_eval_seeds(tmp_path, extra):
    args = halo_eval.parse_args([*ARGS, "--train_block", "6", "--out", str(tmp_path), *extra])
    with pytest.raises((SystemExit, ValueError)):
        lite_eval.run(args, client=FakeChatClient(None))
