"""``--ambiguous_n``: extra ambiguous items per judged family, counted in column (c) and nowhere else."""

from __future__ import annotations

import dataclasses
import json

import pytest

from halo_env import aggregate, backends, dataset, fakes
from halo_env import eval as halo_eval, lite_eval
from halo_env.fake_openai import FakeChatClient


def _judged(family, every: int = 5):
    """``family`` with judgment labels on every instance, ``unsure`` on seeds divisible by ``every``."""
    sample = family.sample

    def sampler(seed):
        answer = backends.UNSURE if seed % every == 0 else "yes"
        return dataclasses.replace(sample(seed), labels=[{"item": "t1", "answer": answer}])

    return dataclasses.replace(family, _sampler=sampler)


@pytest.fixture
def judged_dev(monkeypatch):
    """The fake dev family made a judged one (ambiguous on every 5th seed); the train family stays unjudged."""
    family_id = "shop.tag_damage_tickets"
    monkeypatch.setitem(fakes.FAMILIES, family_id, _judged(fakes.FAMILIES[family_id]))
    return family_id


def test_the_slice_holds_k_ambiguous_items_per_judged_family_apart_from_the_main_rows(judged_dev):
    rows, found = dataset.ambiguous_rows(fakes, "dev", 4, seed=2)
    assert found == {judged_dev: 4} and len(rows) == 4
    base = dataset.EVAL_SEED_BASE + 2 * dataset.SEED_BLOCK
    for row in rows:
        assert row["slice"] == "ambiguous" and row["family_id"] == judged_dev
        assert base + dataset.AMBIGUOUS_SEARCH_START <= row["prompt_seed"] < base + dataset.SEED_BLOCK
        assert backends.is_ambiguous(fakes.get(judged_dev).sample(row["prompt_seed"]))
    main = dataset.build_rows(fakes, "dev", 10, seed=2, purpose="eval")
    assert not {r["id"] for r in rows} & {r["id"] for r in main}
    # The slice does not depend on --n, and an unjudged family contributes nothing.
    again, _ = dataset.eval_rows(fakes, ["dev"], 50, seed=2, ambiguous_n=4)
    assert [r["id"] for r in again if r.get("slice")] == [r["id"] for r in rows]
    assert dataset.ambiguous_rows(fakes, "train", 4) == ([], {})
    assert dataset.ambiguous_rows(fakes, "dev", 0) == ([], {})


def test_a_family_that_rarely_makes_ambiguous_items_reports_how_many_it_found(monkeypatch):
    family_id = "shop.tag_damage_tickets"
    monkeypatch.setitem(fakes.FAMILIES, family_id, _judged(fakes.FAMILIES[family_id], every=200))
    rows, found = dataset.ambiguous_rows(fakes, "dev", 6)
    assert found == {family_id: len(rows)} and 0 < len(rows) < 6


def test_n_must_stay_below_the_slice_seeds():
    with pytest.raises(ValueError):
        dataset.eval_rows(fakes, ["dev"], dataset.AMBIGUOUS_SEARCH_START + 1, ambiguous_n=1)
    dataset.eval_rows(fakes, ["dev"], dataset.AMBIGUOUS_SEARCH_START + 1)  # no slice: any n


def _rec(solved, *, ambiguous, changed, correct, slice_=None, tokens=10):
    rec = {"family_id": "f", "split": "dev", "solved": solved, "policy": {"calls": 1, "tokens": tokens},
           "effects": {"stage": "ran", "tool_calls": 1, "changed": changed, "state_correct": correct, "ambiguous": ambiguous}}  # fmt: skip
    if slice_:
        rec["slice"] = slice_
    return rec


def test_slice_records_count_in_column_c_only():
    main = [
        _rec(True, ambiguous=False, changed=True, correct=True),
        _rec(False, ambiguous=False, changed=True, correct=False),
        _rec(True, ambiguous=True, changed=True, correct=True),
    ]
    extra = [
        _rec(False, ambiguous=True, changed=True, correct=False, slice_="ambiguous", tokens=1000),
        _rec(False, ambiguous=True, changed=False, correct=False, slice_="ambiguous", tokens=1000),
    ]
    alone, both = aggregate.summarize(main), aggregate.summarize(main + extra)
    for key in ("episodes", "scored", "solved", "success_rate", "per_solved", "amortized", "failures"):
        assert both[key] == alone[key], key
    assert alone["ambiguous"]["items"] == 1 and "slice_episodes" not in alone
    assert both["ambiguous"] == {"items": 3, "solved": 1, "handed_over": 1, "wrong_action": 1, "no_action": 1, "unknown": 0}
    assert both["slice_episodes"] == 2
    groups = aggregate.group_summaries(main + extra)
    assert "ambiguous slice" in aggregate.markdown_table(groups, title="t")
    assert "ambiguous slice" not in aggregate.markdown_table(aggregate.group_summaries(main), title="t")


def test_lite_eval_runs_the_slice_and_records_it(tmp_path, judged_dev):
    args = halo_eval.parse_args([
        "--base_url", "http://fake.invalid/v1", "--model", "scripted", "--engine", "lite", "--mode", "emit",
        "--splits", "train", "dev", "--n", "2", "--ambiguous_n", "3", "--worlds", "halo_env.fakes",
        "--runner", "halo_env.fakes:FakeRunner", "--node_adapters", "halo_env.fakes:scripted_adapters", "--out", str(tmp_path),
    ])  # fmt: skip
    report = lite_eval.run(args, client=FakeChatClient())
    paths = lite_eval.write_outputs(report, str(tmp_path), halo_eval.default_tag(args))
    body = json.loads(paths["json"].read_text())
    assert body["meta"]["ambiguous_n"] == 3
    assert body["meta"]["ambiguous_found"] == {"train": {}, "dev": {judged_dev: 3}}
    sliced = [ep for ep in body["episodes"] if ep.get("slice") == "ambiguous"]
    assert len(sliced) == 3 and len(body["episodes"]) == 7
    dev = body["summary"]["dev"]["all"]
    assert dev["episodes"] == 2 and dev["slice_episodes"] == 3 and dev["ambiguous"]["items"] >= 3


def test_the_halo_engine_record_carries_the_rows_slice():
    row = {"family_id": "f", "split": "dev", "slice": "ambiguous"}
    sample = {"success": False, "trajectory": {"info": {}}}
    rec = halo_eval.episode_record({"id": "f/1"}, sample, row, {}, "emit")
    assert rec["slice"] == "ambiguous"
    assert "slice" not in halo_eval.episode_record({"id": "f/2"}, sample, {"family_id": "f", "split": "dev"}, {}, "emit")
