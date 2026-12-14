"""PROPOSED (review 1810a): the BRIER-ANCHOR-4 rebuild order, its DOSE3 config and its zero-GPU verifier.

    python -m pytest -q recipe/tests/test_ba4_order.py

Expected values are the original runs' records, written out here as literals (SFT-DOSE3's bake record, BRIER-ANCHOR-4's
fit record), never read from the module under test. No GPU, no network; the split check needs Halo on PYTHONPATH and is
skipped without HALO_ROOT (with it set, a missing module fails).
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import os

import pytest
import yaml

RECIPE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import recipe_load  # noqa: E402

WORK = RECIPE.parent
OUT = RECIPE / "qwen3.8-27b"
SCRATCH = Path("/scratch/qwen3.8-27b")


def need(module: str):
    """The module, or a skip when HALO_ROOT is unset (the repo's own suite has no Halo); with HALO_ROOT set (an exported
    fork, AT-6) a missing module is an error, since a skipped check reads as a pass."""
    if os.environ.get("HALO_ROOT"):
        import importlib

        return importlib.import_module(module)
    return pytest.importorskip(module)


@pytest.fixture()
def stage(monkeypatch):
    mod = recipe_load.load("run_stage_ba4", RECIPE / "run_stage.py")
    monkeypatch.setattr(mod, "scratch", lambda: SCRATCH)
    return mod


@pytest.fixture()
def ba4():
    return recipe_load.load("ba4_under_test", RECIPE / "ba4.py")


def test_the_ba4_order_is_dose3_then_its_merge_then_the_fit_then_its_merge(stage):
    assert stage.order_commands("ba4") == [
        "dc run --rm --no-deps training python3 recipe/run_stage.py dose3_sft",
        "dc run --rm --no-deps training python3 recipe/run_stage.py merge --of dose3_sft",
        "dc run --rm --no-deps training python3 recipe/run_stage.py brier_fit",
        "dc run --rm --no-deps training python3 recipe/run_stage.py merge --of brier_fit",
    ]


def test_dose3_sft_is_halos_trainer_on_the_dose3_config(stage):
    check, trainer = stage.plan("dose3_sft")
    assert check[1:] == ["recipe/gated_backward_check.py"]
    assert trainer == ["halo", "launch", "sft", "recipe/qwen3.8-27b/dose3_sft.yaml", "-n", "2"]


def test_the_brier_fit_takes_dose3s_local_merge_and_the_pinned_rows_and_nothing_else(stage):
    # The fit runs in a fresh stock container. Its backward pass reaches the gated-delta kernel fla refuses on Hopper, so
    # its first command confirms the overlay's torch gated backward is in place (it installs nothing; brier_local
    # registers the backend before the parent loads).
    check, cmd = stage.plan("brier_fit")
    assert check[1:] == ["recipe/gated_backward_check.py"]
    assert cmd[1:7] == ["modal_launch/brier_local.py", "fit", "--parent", "/scratch/qwen3.8-27b/merged-dose3", "--rows",
                        "recipe/qwen3.8-27b/brier/v1.rows.jsonl"]
    assert cmd[7] == "--out" and cmd[8].endswith("checkpoints/qwen3.8-27b/brier-ba4") and len(cmd) == 9


def test_each_merge_folds_onto_its_previous_stages_local_output(stage):
    first = stage.plan("merge", of="dose3_sft")
    second = stage.plan("merge", of="brier_fit")
    # DOSE3's adapter folds onto the hub base; the Brier adapter folds onto DOSE3's local merge
    assert "--adapter_dir" in first[1] and first[1][first[1].index("--adapter_dir") + 1] == "/scratch/qwen3.8-27b/adapter-dose3"
    assert first[1][first[1].index("--output_dir") + 1] == "/scratch/qwen3.8-27b/merged-dose3"
    identity = second[2]
    assert identity[identity.index("--base") + 1] == "/scratch/qwen3.8-27b/merged-dose3"
    assert second[1][second[1].index("--output_dir") + 1] == "/scratch/qwen3.8-27b/merged-ba4"
    logits = second[4]
    assert logits[logits.index("--base-id") + 1] == "/scratch/qwen3.8-27b/merged-dose3"
    for cmds in (first, second):  # both probe with DOSE3's own rows
        assert "recipe/qwen3.8-27b/data/dose3/messages.jsonl" in cmds[2]


def test_no_ba4_command_or_config_names_a_modal_volume_or_a_receipt(stage):
    text = json.dumps([stage.plan(s) for s in ("dose3_sft", "brier_fit")] +
                      [stage.plan("merge", of=o) for o in ("dose3_sft", "brier_fit")])
    cfg = (OUT / "dose3_sft.yaml").read_text()
    for token in ("/mnt/", "bake/", "results/", "volume", ".claim", "receipt"):
        assert token not in text and token not in cfg, token


def test_dose3_adapter_is_update_36_of_exactly_ten_twenty_thirty_thirty_six(stage, tmp_path, monkeypatch):
    # the clean DOSE3 v2 run (277 rows, 3 epochs) saved every 10 updates and at its last, 36, and kept 36
    out = tmp_path / "qwen3.8-27b"
    monkeypatch.setattr(stage, "ckpt", lambda name: out / name)
    for step in (10, 20, 30, 36):
        d = out / "dose3-sft" / f"checkpoint-{step}"
        d.mkdir(parents=True)
        (d / "adapter_config.json").write_text("{}")
    assert stage.last_adapter(source="dose3_sft") == out / "dose3-sft" / "checkpoint-36"
    shutil.rmtree(out / "dose3-sft" / "checkpoint-30")
    with pytest.raises(stage.StageError, match="expected DOSE3's checkpoints"):
        stage.last_adapter(source="dose3_sft")


def test_the_brier_adapter_is_the_fits_own_and_a_missing_one_refuses(stage, tmp_path, monkeypatch):
    out = tmp_path / "qwen3.8-27b"
    monkeypatch.setattr(stage, "ckpt", lambda name: out / name)
    with pytest.raises(stage.StageError, match="run the brier_fit stage first"):
        stage.last_adapter(source="brier_fit")
    (out / "brier-ba4" / "adapter").mkdir(parents=True)
    (out / "brier-ba4" / "adapter" / "adapter_config.json").write_text("{}")
    assert stage.last_adapter(source="brier_fit") == out / "brier-ba4" / "adapter"


def test_the_dose3_config_is_the_bake_records_with_dropout_written_out():
    cfg = yaml.safe_load((OUT / "dose3_sft.yaml").read_text())
    # SFT-DOSE3's bake record (label rung4-gate-dose3): sft_config and train_args
    assert {k: cfg[k] for k in ("learning_rate", "num_train_epochs", "gradient_accumulation_steps", "warmup_steps", "seed",
                                "data_seed", "lora_r", "lora_alpha", "save_steps", "lr_scheduler_type", "max_length",
                                "test_size")} == {
        "learning_rate": 3e-05, "num_train_epochs": 3, "gradient_accumulation_steps": 2, "warmup_steps": 2, "seed": 42,
        "data_seed": 42, "lora_r": 64, "lora_alpha": 128, "save_steps": 10, "lr_scheduler_type": "cosine",
        "max_length": 8192, "test_size": 0.01}
    assert cfg["lora_dropout"] == 0.05  # the run inherited TRL's default; the file no longer depends on it
    assert cfg["dataset"] == ["recipe/qwen3.8-27b/data/dose3/messages.jsonl"]
    assert cfg["model_revision"] == "37561816e66b5b9153b1b64c10968c18c1e6f4a0"


def test_trl_default_dropout_is_the_value_the_dose3_run_inherited():
    trl = need("trl")
    assert trl.ModelConfig.__dataclass_fields__["lora_dropout"].default == 0.05


def test_the_verifier_passes_the_shipped_inputs_with_the_clean_rows_numbers(ba4):
    got = ba4.verify(WORK, with_split=False)
    assert got["ok"] is True, got
    assert (got["row_files"]["row_files_matched"], got["row_files"]["of"]) == (2, 2)
    sched = got["calibration_schedule"]
    assert sched["schedule"] == {"sha256": "acd1e590b78cd7ddb6ceb0af4fd8d530e700e1ff97b63d6ad857423fa9e7be85",
                                 "total_steps": 72, "steps_per_epoch": 36, "trained_items": 562, "holdout_items": 32}
    assert (sched["steps_matched"], sched["of"]) == (72, 72)
    assert got["split"] == {"ok": True, "ran": False, "skipped": "--no-split"}  # recorded, not silent


def test_the_split_is_three_of_three_in_order_when_halos_loader_is_there(ba4):
    need("halo.data.sources.loading")
    got = ba4.split_ids(WORK)
    assert got["ok"] and (got["matched_in_order"], got["of"]) == (3, 3), got
    assert got["ids"][1] == "replay320/instruction_following/072"


def mini_root(tmp_path: Path) -> Path:
    root = tmp_path / "root"
    for rel in ("recipe/qwen3.8-27b/data/dose3/messages.jsonl", "recipe/qwen3.8-27b/data/dose3/r4dose.json",
                "recipe/qwen3.8-27b/brier/v1.rows.jsonl", "recipe/qwen3.8-27b/dose3_sft.yaml"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(WORK / rel, root / rel)
    return root


def test_one_changed_byte_in_a_row_file_fails_the_verifier(ba4, tmp_path):
    root = mini_root(tmp_path)
    p = root / "recipe/qwen3.8-27b/data/dose3/messages.jsonl"
    p.write_bytes(p.read_bytes().replace(b"a", b"b", 1))
    got = ba4.verify(root, with_split=False)
    assert got["ok"] is False and got["row_files"]["row_files_matched"] == 1


def test_a_changed_dose3_learning_rate_fails_the_config_check(ba4, tmp_path):
    root = mini_root(tmp_path)
    p = root / "recipe/qwen3.8-27b/dose3_sft.yaml"
    p.write_text(p.read_text().replace("learning_rate: 3.0e-05", "learning_rate: 2.0e-05"))
    got = ba4.verify(root, with_split=False)
    assert got["ok"] is False and "learning_rate" in got["dose3_config"]["differs"]


def test_a_changed_loss_weight_moves_the_schedule_check_to_the_config_difference(ba4, tmp_path, monkeypatch):
    root = mini_root(tmp_path)
    monkeypatch.setitem(ba4.FIT_CFG["loss"], "w_kl", 1.0)  # BRIER-CAL-1's weight, not BA4's
    got = ba4.calibration_schedule(root)
    assert got["ok"] is False and got["fit_cfg_ok"] is False


def test_every_ba4_stage_checks_the_torch_gated_backward_first_and_installs_nothing(stage):
    # The competition's rerun installs nothing (Halo's submission.yaml, section 2), so no BA4 stage runs the patch that
    # installs tilelang; the CW stages keep it.
    for name, of in (("dose3_sft", "sft"), ("brier_fit", "sft"), ("merge", "dose3_sft"), ("merge", "brier_fit")):
        plan = stage.plan(name, of=of)
        assert plan[0][1:] == ["recipe/gated_backward_check.py"], (name, of)
        assert not any("runtime_patch.py" in " ".join(c) for c in plan), (name, of)
    assert stage.plan("r4_sft")[0][1:] == ["recipe/runtime_patch.py"]
    assert stage.plan("merge", of="r4_sft")[0][1:] == ["recipe/runtime_patch.py"]


def test_stage_env_carries_the_allocator_setting_both_original_runs_had(stage):
    # Both original runs' image env set it: modal_launch/grpo_modal.py:75-76 at d981ec17 (the DOSE3 bake) and at f75788d2
    # (the BA4 fit), halo_modal.py:67-68 at d981ec17; the stock Dockerfile does not (2ffbfc1 has no PYTORCH_CUDA_ALLOC_CONF).
    # CUDA_DEVICE_MAX_CONNECTIONS=1 beside it is ENV in that Dockerfile (line 59), so it is not repeated here.
    env = stage.stage_env()
    assert env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert "CUDA_DEVICE_MAX_CONNECTIONS" not in env


def test_main_runs_every_planned_brier_fit_command_in_order(stage, monkeypatch):
    ran = []
    monkeypatch.setattr(stage, "run", lambda cmd, env, gate=True: ran.append(cmd) or 0)
    monkeypatch.setattr(stage, "require", lambda problems: None)
    monkeypatch.setattr(stage, "require_parent", lambda name: None)
    monkeypatch.setattr(stage, "check_code", lambda roots: [])
    assert stage.main(["brier_fit"]) == 0
    assert [Path(c[1]).name for c in ran if c[0] == sys.executable] == ["gated_backward_check.py", "brier_local.py"]


def test_a_failed_check_stops_the_brier_fit_before_the_fit_runs(stage, monkeypatch):
    ran = []

    def run(cmd, env, gate=True):
        ran.append(cmd)
        raise stage.StageError("exited 1: gated_backward_check")

    monkeypatch.setattr(stage, "run", run)
    monkeypatch.setattr(stage, "require", lambda problems: None)
    monkeypatch.setattr(stage, "require_parent", lambda name: None)
    monkeypatch.setattr(stage, "check_code", lambda roots: [])
    with pytest.raises(stage.StageError):
        stage.main(["brier_fit"])
    assert [Path(c[1]).name for c in ran] == ["gated_backward_check.py"]


def test_the_ba4_record_citation_is_the_build_record_not_the_claim(ba4):
    # 8bc64bb9 is the BA4 build record (the brier__ result file); 4d6e92b1 is the claim that launched it
    assert "8bc64bb9" in ba4.BA4_1017_RUNS["ba4"]["record"]
    assert "4d6e92b1" not in ba4.BA4_1017_RUNS["ba4"]["record"]


def test_the_comparison_values_are_the_clean_v2_runs_own(ba4):
    # BA4-clean v2: the stage-1 run on DOSE3 v2 (acef93df) and the seed-42 Brier fit on rows 4cceb4a0, from their receipts
    assert ba4.COMPARISON["label"] == "BA4-clean v2"
    assert ba4.COMPARISON["dose3"] == {
        "merge_serving_digest": "1713b15c5e49b8455c7ca616b55bf550f1b989b48d8712ef3af3e273cd08a4f5",
        "adapter_sha256": "cccd70214cd936f0f3f6cfe4ec60bf90a69f1603d72fdb1346e7cf780035307a",
        "final_step": 36, "record": ba4.COMPARISON["dose3"]["record"]}
    assert ba4.COMPARISON["ba4"]["merge_serving_digest"] == "aed4080292864a6e48a6defba279090f8151be04ac62c631f2890b30e47f7a1a"
    assert ba4.COMPARISON["ba4"]["adapter_sha256"] == "c70a813edfdffd4b05e069014e0e987c8dbf877e2f3ee7a2585131f26dfe8607"
    assert ba4.COMPARISON["ba4"]["schedule_sha256"] == ba4.SCHEDULE["sha256"]
    assert ba4.DOSE3_KEEP_STEP == 36 and ba4.BA4_1017_RUNS["dose3"]["final_step"] == 51


def test_the_ba4_comparison_lists_the_archival_adapter_config_apart_and_claims_no_digest_match(stage, tmp_path):
    # Halo's merge archives the adapter config it folded under original_adapter_config/; that file names the local
    # parent path, so a digest over the whole directory can never equal the original's (ab529299). The comparison
    # therefore lists the other files together and the archival file by itself, and leaves "same" for the digest unset.
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"w")
    merged = tmp_path / "merged"
    (merged / "original_adapter_config").mkdir(parents=True)
    (merged / "config.json").write_text("{}")
    (merged / "model-00001.safetensors").write_bytes(b"s")
    (merged / "original_adapter_config" / "adapter_config.json").write_text('{"base": "/scratch/qwen3.8-27b/merged-dose3"}')
    out = tmp_path / "compare.json"
    stage.compare_ba4("brier_fit", adapter, merged, out)
    rec = json.loads(out.read_text())
    assert sorted(rec["rebuild"]["merged_files"]) == ["config.json", "model-00001.safetensors"]
    assert list(rec["rebuild"]["archival_files"]) == ["original_adapter_config/adapter_config.json"]
    assert rec["same"]["merge_serving_digest"] is None
    assert rec["same"]["adapter_sha256"] is False  # one stand-in byte against the original's adapter
    assert rec["gates"] is False


def _adapter(path, base, revision=None):
    path.mkdir()
    (path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": str(base), "revision": revision}))
    (path / "adapter_model.safetensors").write_bytes(b"w")
    return path


def test_an_adapter_that_records_a_revision_of_a_local_parent_is_refused(stage, tmp_path):
    # bake_train._chain: a local base takes no Hub revision, and an adapter that records one is refused
    parent = tmp_path / "merged-dose3"
    parent.mkdir()
    ok = _adapter(tmp_path / "ok", parent)
    assert stage.pinned_adapter(ok, tmp_path / "dest-ok", parent) == tmp_path / "dest-ok"
    bad = _adapter(tmp_path / "bad", parent, revision="a" * 40)
    with pytest.raises(stage.StageError, match="revision"):
        stage.pinned_adapter(bad, tmp_path / "dest-bad", parent)
