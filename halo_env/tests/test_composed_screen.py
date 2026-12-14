"""The composed families in halo_env (lead COMPOSE, 12-02): a base workflow-mode screen on the 108 judged families of
``halo_worlds.compose.paraphrased``, on training seeds only. ``halo_env.composed_worlds:judged`` serves them,
``dataset.eval_rows`` refuses any ``gen.*`` family on eval seeds, and the compiler is told each composed family's
hand-over tool (``plan.topic["unclear_call"]``) while the hand-written families keep exactly the two they had."""

from __future__ import annotations

import pytest

from halo_env import backends, dataset, js_format
from halo_env import eval as halo_eval, lite_eval

from test_react_executor import _Prose

pytest.importorskip("halo_worlds.compose.paraphrased")

JUDGED = "halo_env.composed_worlds:judged"


def _screen_argv(tmp_path, family_id, *extra, worlds=JUDGED):
    return ["--base_url", "http://fake.invalid/v1", "--model", "scripted", "--engine", "lite", "--mode", "emit",
            "--format", "js", "--max_turns", "2", "--worlds", worlds, "--splits", "train", "--families", family_id,
            "--n", "1", "--ambiguous_n", "2", "--runner", "halo_env.fakes:FakeCompilingRunner",
            "--node_adapters", "halo_env.fakes:scripted_adapters", "--out", str(tmp_path), *extra]  # fmt: skip


def test_the_judged_view_serves_the_108_judged_paraphrased_families():
    from halo_worlds.compose import composed, paraphrased

    worlds = backends.load_worlds(JUDGED)
    fams = worlds.families()
    everything = paraphrased.families()
    reworded = {f.id: f.task_paraphrase for f in composed()}
    assert len(everything) == 288 and len(fams) == 108
    assert {f.id for f in fams} == {f.id for f in everything if f.questions}
    for f in fams:
        assert f.id.startswith("gen.") and f.split == "train" and backends.is_judged(f)
        assert f.task == reworded[f.id] and f.task  # the paraphrased task text, as compose.paraphrased serves it
    assert worlds.families("train") == fams and worlds.families("dev") == [] and worlds.families("heldout_family") == []
    assert worlds.get(fams[0].id) is fams[0]
    plain = next(f.id for f in everything if not f.questions)
    with pytest.raises(KeyError, match="not a judged composed family"):
        worlds.get(plain)


def test_a_composed_family_is_refused_on_eval_seeds_and_runs_on_training_seeds(tmp_path):
    paraphrased = "halo_worlds.compose.paraphrased"  # all 288, so the refusal is checked apart from the judged view
    worlds = backends.load_worlds(paraphrased)
    family_id = worlds.families()[0].id
    with pytest.raises(ValueError, match="training seeds only"):
        dataset.eval_rows(worlds, ["train"], 1, seed=0, family_ids=[family_id])
    with pytest.raises(ValueError, match="training seeds only"):
        lite_eval.run(halo_eval.parse_args(_screen_argv(tmp_path, family_id, worlds=paraphrased)), client=_Prose())
    rows, _ = dataset.eval_rows(worlds, ["train"], 1, seed=0, family_ids=[family_id], purpose="train")
    assert rows and all(dataset.eval_block_of(r["prompt_seed"]) is None for r in rows)


def test_the_screen_runs_a_judged_family_on_training_seeds_with_its_slice(tmp_path):
    worlds = backends.load_worlds(JUDGED)
    family_id = worlds.families()[0].id
    args = halo_eval.parse_args(_screen_argv(tmp_path, family_id, "--train_block", "0"))
    report = lite_eval.run(args, client=_Prose())
    meta = report["meta"]
    assert meta["purpose"] == "train" and meta["train_block"] == 0 and meta["worlds"] == JUDGED
    assert meta["ambiguous_found"] == {"train": {family_id: 2}}
    assert len(report["episodes"]) == 3 and sum(1 for e in report["episodes"] if e.get("slice")) == 2
    records = [t["record"] for t in report["_trajectories"]]
    assert len(records) == 3
    for r in records:
        assert r["family_id"] == family_id and r["judged"] is True
        assert r["prompt_seed"] < backends.TRAIN_PROMPT_SEED_LIMIT and dataset.eval_block_of(r["prompt_seed"]) is None
        assert r["unseen_seeds"] and all(s < backends.TRAIN_SEED_LIMIT and dataset.eval_block_of(s) is None
                                         for s in r["unseen_seeds"])  # fmt: skip


def test_the_compiler_is_told_each_composed_familys_handover_tool():
    from halo_worlds.compose import paraphrased

    for f in paraphrased.families():
        flagged = {t["name"] for t in js_format.compile_tools(f) if t["handover"]}
        unclear = f.plan.topic["unclear_call"][0] if f.plan.topic else None
        assert flagged == ({unclear} if unclear else set()) | ({"escalate", "escalate_ticket"} & {t.name for t in f.tools})


def test_the_hand_written_families_keep_their_two_handover_tools():
    import halo_worlds

    for f in halo_worlds.families():
        tools = js_format.compile_tools(f)
        assert [t["handover"] for t in tools] == [t["name"] in ("escalate", "escalate_ticket") for t in tools], f.id
