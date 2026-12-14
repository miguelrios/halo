"""The final-number set: eval prompt seeds [1,900,000, 2,000,000) (eval --seed 900..999) and their unseen pool are
held back. Every row builder refuses them unless the caller opens backends.final_number_set() (C-EVALSPEC (b))."""
from __future__ import annotations

import pytest

from halo_env import backends, dataset


def test_one_definition_with_the_worlds():
    """halo_worlds defines the set and guards its own sample(): halo_env takes its ranges, and opening halo_env's set
    opens the worlds' too."""
    core = pytest.importorskip("halo_worlds.core")
    if not hasattr(core, "final_number_set"):
        pytest.skip("these worlds hold no final-number guard")
    assert (backends.FINAL_PROMPT_SEEDS, backends.FINAL_UNSEEN_SEEDS) == (core.FINAL_PROMPT_SEEDS, core.FINAL_UNSEEN_SEEDS)
    assert backends.FINAL_UNSEEN_SEEDS == range(10**9 + 1_900_000 * 64 + 1, 10**9 + 2_000_000 * 64)  # the pool's stride
    with backends.final_number_set():
        core.refuse_final(1_900_000)
    with pytest.raises(ValueError):
        core.refuse_final(1_900_000)


def test_the_reserved_ranges():
    assert (backends.FINAL_PROMPT_SEEDS.start, backends.FINAL_PROMPT_SEEDS.stop) == (1_900_000, 2_000_000)
    pool = backends.unseen_seed_pool
    with backends.final_number_set():
        assert pool(1_900_000)[0] == backends.FINAL_UNSEEN_SEEDS.start and pool(1_999_999)[-1] < backends.FINAL_UNSEEN_SEEDS.stop
    assert pool(1_899_999)[-1] < backends.FINAL_UNSEEN_SEEDS.start  # the block below stays usable


@pytest.mark.parametrize("seed", [1_900_000, 1_950_123, 1_999_999, backends.FINAL_UNSEEN_SEEDS.start, backends.FINAL_UNSEEN_SEEDS.stop - 1])
def test_a_reserved_seed_is_refused(seed):
    with pytest.raises(ValueError, match="final-number set"):
        backends.refuse_final(seed)


def test_the_eval_seed_blocks_900_to_999_are_refused():
    with pytest.raises(ValueError, match="final-number set"):
        dataset.prompt_seeds(900, 5, purpose="eval")
    with pytest.raises(ValueError, match="final-number set"):
        dataset.prompt_seeds(999, 1, purpose="eval")
    assert dataset.prompt_seeds(899, 2, purpose="eval") == [1_899_000, 1_899_001]
    with pytest.raises(ValueError, match="final-number set"):
        backends.unseen_seed_pool(1_900_000)


def test_rows_from_the_reserved_block_need_the_final_set_opened():
    worlds = pytest.importorskip("halo_worlds")
    with pytest.raises(ValueError, match="final-number set"):
        dataset.eval_rows(worlds, ["dev"], 1, seed=900, k_unseen=4)
    with pytest.raises(ValueError, match="final-number set"):
        dataset.build_rows(worlds, "dev", 1, seed=900, k_unseen=4, purpose="eval")
    with backends.final_number_set():
        rows, _ = dataset.eval_rows(worlds, ["dev"], 1, seed=900, k_unseen=4)
    assert rows and all(r["prompt_seed"] in backends.FINAL_PROMPT_SEEDS for r in rows)
    assert all(s in backends.FINAL_UNSEEN_SEEDS for r in rows for s in r["unseen_seeds"])
    with pytest.raises(ValueError, match="final-number set"):  # closed again on exit
        dataset.eval_rows(worlds, ["dev"], 1, seed=900, k_unseen=4)


@pytest.mark.parametrize("core_class", ["python_mode.PythonCore", "compile_core.CompileCore"])
def test_a_seeded_row_with_reserved_unseen_seeds_is_refused(core_class):
    """A row's unseen seeds may come from the caller (the GRPO row, an eval row): those are checked too."""
    import importlib

    worlds = pytest.importorskip("halo_worlds")
    module, name = core_class.split(".")
    cls = getattr(importlib.import_module(f"halo_env.{module}"), name)
    core = cls.__new__(cls)
    core._worlds = worlds  # CompileCore's lazy worlds
    if not isinstance(getattr(cls, "worlds", None), property):
        core.worlds = worlds
    core.k_unseen = 4
    family = worlds.families("dev")[0]
    with pytest.raises(ValueError, match="final-number set"):
        core.new_record(family.id, 1_000_000, [backends.FINAL_UNSEEN_SEEDS.start + 1, 1_064_000_001])


def test_every_run_site_refuses_a_reserved_seed():
    """Script runs: the bridge (run_on_instance), codemode's and python's run_all, react, script verification."""
    worlds = pytest.importorskip("halo_worlds")
    from halo_env import codemode_mode, lite, python_mode, react_env, script_verify

    family = worlds.families("dev")[0]
    seed = backends.FINAL_PROMPT_SEEDS.start + 7
    record = {"family_id": family.id, "prompt_seed": 1_000_000, "unseen_seeds": [backends.FINAL_UNSEEN_SEEDS.start + 3]}
    calls = [
        lambda: backends.run_on_instance(None, {}, family, seed, role="target", run_node=None, run_judge=None),
        lambda: python_mode.PythonCore.run_all(_core(python_mode.PythonCore, worlds), "x", record),
        lambda: codemode_mode.CodemodeCore.run_all(_core(codemode_mode.CodemodeCore, worlds), "x", record),
        lambda: lite.react_episode(worlds, None, None, {"id": "r", "family_id": family.id, "split": "dev", "prompt_seed": seed}),
        lambda: react_env.AgentRunReactEnv._reset_single(_react(family), "p", {"family_id": family.id, "prompt_seed": seed}),
        lambda: script_verify.verify_script("x", family, [seed], equivalence_judge=None),
    ]
    for call in calls:
        with pytest.raises(ValueError, match="final-number set"):
            call()


def _core(cls, worlds):
    core = cls.__new__(cls)
    core.__dict__.update(worlds=worlds, k_unseen=4, run_target=True)
    return core


def _react(family):
    from halo_env import react_env

    env = react_env.AgentRunReactEnv.__new__(react_env.AgentRunReactEnv)
    env.family = family
    return env


FAKE_ARGS = ["--base_url", "http://fake.invalid/v1", "--model", "scripted", "--engine", "lite", "--mode", "emit", "--splits", "dev",
             "--n", "2", "--worlds", "halo_env.fakes", "--runner", "halo_env.fakes:FakeRunner",
             "--node_adapters", "halo_env.fakes:scripted_adapters"]  # fmt: skip


def _lite_run(*extra):
    from halo_env import eval as halo_eval
    from halo_env import lite_eval
    from halo_env.fake_openai import FakeChatClient

    return lite_eval.run(halo_eval.parse_args([*FAKE_ARGS, *extra]), client=FakeChatClient(None))


def test_the_final_number_runs_only_with_its_flag_and_its_seeds():
    with pytest.raises(ValueError, match="final-number set"):
        _lite_run("--seed", "900")
    report = _lite_run("--seed", "900", "--final_number_set")
    assert report["meta"]["final_number_set"] is True
    seeds = {int(e["id"].rsplit("/", 1)[1]) for e in report["episodes"]}
    assert seeds and seeds <= set(backends.FINAL_PROMPT_SEEDS)
    with pytest.raises(ValueError, match="900..999"):
        _lite_run("--seed", "0", "--final_number_set")
    assert "final_number_set" not in _lite_run("--seed", "0")["meta"]  # an ordinary eval's meta is unchanged
    with pytest.raises(ValueError, match="final-number set"):  # the flag opened the set for its own run only
        dataset.prompt_seeds(900, 1, purpose="eval")


def test_the_halo_engine_refuses_the_final_flag():
    from halo_env import eval as halo_eval

    with pytest.raises(SystemExit, match="final_number_set"):
        halo_eval.main(["--base_url", "http://x.invalid/v1", "--model", "m", "--engine", "halo", "--final_number_set", "--seed", "900"])
