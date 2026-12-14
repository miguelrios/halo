"""PROPOSED (review 1810a): modal_launch/brier_local.py's refusals and its pins against brier_modal (the original fit).

    python -B -m pytest -q modal_launch/test_brier_local.py

The end-to-end fit on fixture tensors is recipe/tests/test_ba4_chain.py. Nothing here needs a GPU or Modal.
"""
from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
torch = pytest.importorskip("torch")
import brier_local as bl  # noqa: E402


def literal(path: Path, name: str):
    """A module-level literal assignment's value, read without importing the module (brier_modal needs Modal)."""
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} is not a literal in {path.name}")


def ba4_launcher_values(path: Path) -> dict:
    """ROWS_SHA, LOSS_OVER and MARKER as BA4's launcher had them. brier_modal.py was BA4's launcher; since 68a3a14d it
    is the HARD-CLEAR arm, a declared variant of BA4 (VARIANT_OF) whose EXPECTED_DIFF names BA4's value of every field
    it changes. So BA4's values are the arm's with each changed field set back (a None "from" value: BA4 had no such
    key). A field the diff does not name is BA4's as written; a diff naming any other field fails here."""
    tree = ast.parse(path.read_text())
    names = {t.id: n.value for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}

    def value(name):
        if name not in names:
            raise AssertionError(f"{name} is not assigned in {path.name}")
        node = names[name]
        if isinstance(node, ast.Dict):  # EXPECTED_DIFF's "to" side names ROWS_SHA: only the "from" sides are read
            return {ast.literal_eval(k): [ast.literal_eval(v.elts[0]), None] if isinstance(v, ast.List) else ast.literal_eval(v)
                    for k, v in zip(node.keys, node.values)}
        return ast.literal_eval(node)

    if "VARIANT_OF" not in names:
        return {k: value(k) for k in ("ROWS_SHA", "LOSS_OVER", "MARKER")}
    assert value("VARIANT_OF")["arm"] == "BRIER-ANCHOR-4"
    diff = value("EXPECTED_DIFF")
    assert set(diff) <= {"rows"} | {f"loss.{k}" for k in value("LOSS_OVER")}, diff
    loss = dict(value("LOSS_OVER"))
    for key, (was, _now) in diff.items():
        if key.startswith("loss."):
            loss.pop(key[5:]) if was is None else loss.__setitem__(key[5:], was)
    return {"ROWS_SHA": diff["rows"][0] if "rows" in diff else value("ROWS_SHA"), "LOSS_OVER": loss,
            "MARKER": value("MARKER")}


def test_the_pins_are_the_clean_rows_and_the_original_fits_loss():
    # the rows are the clean recipe's (recipe/ba4.py BRIER_ROWS); the loss override and marker are BA4's launcher's
    import importlib.util

    spec = importlib.util.spec_from_file_location("ba4_pins", HERE.parent / "recipe" / "ba4.py")
    recipe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(recipe)
    ba4 = ba4_launcher_values(HERE / "brier_modal.py")
    assert bl.ROWS_SHA == recipe.BRIER_ROWS["sha256"] == "4cceb4a07082ef81aa0b0822cc60c3961cf5d2a49a9ff7be2af749a162c19622"
    assert ba4["ROWS_SHA"] == "702de78b293c50b6a93d9e80d8fcbf8758aac2397acff8373b1539e4b2832e14"  # BA4's own fit
    assert bl.LOSS_OVER == ba4["LOSS_OVER"] == {"w_kl": 4.0}
    assert bl.MARKER == ba4["MARKER"]


def test_the_variant_reading_sets_back_each_changed_field(tmp_path):
    arm = tmp_path / "arm.py"
    arm.write_text('ROWS_SHA = None\nMARKER = "m"\nLOSS_OVER = {"w_kl": 4.0, "anchor_mask": "x", "w_rot": 0.5}\n'
                   'VARIANT_OF = {"arm": "BRIER-ANCHOR-4"}\n'
                   'EXPECTED_DIFF = {"loss.anchor_mask": [None, "x"], "loss.w_rot": [0.25, 0.5], "rows": ["r0", ROWS_SHA]}\n')
    assert ba4_launcher_values(arm) == {"ROWS_SHA": "r0", "LOSS_OVER": {"w_kl": 4.0, "w_rot": 0.25}, "MARKER": "m"}
    arm.write_text(arm.read_text().replace('"rows": ["r0", ROWS_SHA]', '"rows": ["r0", ROWS_SHA], "gpu": ["H100", "H200"]'))
    with pytest.raises(AssertionError):
        ba4_launcher_values(arm)


def test_the_template_pins_are_inputs_json_s():
    pins = json.loads((HERE.parent / "recipe/qwen3.8-27b/inputs.json").read_text())["templates"]
    assert pins["modal_launch/templates/qwen3.8-sft-thinking-off.jinja"] == bl.SFT_TEMPLATE_SHA
    assert pins["jinja-templates/qwen3/qwen3.8-reasoning-effort.jinja"] == bl.SERVED_TEMPLATE_SHA
    assert hashlib.sha256(bl.SFT_TEMPLATE_PATH.read_bytes()).hexdigest() == bl.SFT_TEMPLATE_SHA


def test_a_template_off_its_pin_is_refused(tmp_path):
    p = tmp_path / "t.jinja"
    p.write_text("not the template")
    with pytest.raises(bl.Refused, match="is not sha256"):
        bl.template(p, bl.SERVED_TEMPLATE_SHA, "the served template")


def test_rows_off_their_pin_are_refused_before_anything_loads(tmp_path):
    (tmp_path / "parent").mkdir()
    (tmp_path / "parent" / "config.json").write_text("{}")
    with pytest.raises(bl.Refused, match="the rows are not"):
        bl.fit_local(str(tmp_path / "parent"), b"{}\n", tmp_path / "out", served="", sft="")
    assert not (tmp_path / "out").exists()


def test_a_parent_that_is_not_a_model_directory_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(bl, "ROWS_SHA", hashlib.sha256(b"{}\n").hexdigest())
    with pytest.raises(bl.Refused, match="not a model directory"):
        bl.fit_local(str(tmp_path / "nope"), b"{}\n", tmp_path / "out", served="", sft="")


def test_one_attempt_per_output_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(bl, "ROWS_SHA", hashlib.sha256(b"{}\n").hexdigest())
    (tmp_path / "parent").mkdir()
    (tmp_path / "parent" / "config.json").write_text("{}")
    (tmp_path / "out" / "adapter").mkdir(parents=True)
    with pytest.raises(bl.Refused, match="one attempt per directory"):
        bl.fit_local(str(tmp_path / "parent"), b"{}\n", tmp_path / "out", served="", sft="")


def test_the_cli_exits_two_on_a_refusal(tmp_path, capsys):
    rows = tmp_path / "rows.jsonl"
    rows.write_bytes(b"{}\n")
    served = tmp_path / "served.jinja"
    served.write_text("x")
    rc = bl.main(["fit", "--parent", str(tmp_path), "--rows", str(rows), "--out", str(tmp_path / "o"),
                  "--served-template", str(served)])
    assert rc == 2 and "REFUSED" in capsys.readouterr().err


SMI = "0, NVIDIA H100 80GB HBM3, 81559, 570.86.15\n1, NVIDIA H200, 143771, 570.86.15\n"


def test_gpu_facts_name_the_device_that_ran_the_fit_with_its_memory_and_driver():
    got = bl.gpu_facts("cuda:1", smi=lambda: SMI, env={"CUDA_VISIBLE_DEVICES": "2,3"})
    assert got["ok"] is True and got["device"] == "cuda:1"
    assert got["used"] == {"index": 1, "name": "NVIDIA H200", "memory_total_mib": 143771, "driver_version": "570.86.15"}
    assert [g["name"] for g in got["visible"]] == ["NVIDIA H100 80GB HBM3", "NVIDIA H200"]
    assert got["cuda_visible_devices"] == "2,3"


def test_gpu_facts_say_so_when_there_is_no_gpu_or_no_nvidia_smi():
    assert bl.gpu_facts("cpu", smi=lambda: SMI, env={})["ok"] is None  # a CPU run records that it had no device
    def broken():
        raise FileNotFoundError("nvidia-smi")
    got = bl.gpu_facts("cuda:0", smi=broken, env={})
    assert got["ok"] is False and "nvidia-smi" in got["error"]
    assert bl.gpu_facts("cuda:5", smi=lambda: SMI, env={})["ok"] is False  # the index is not among the visible devices


# BA4's objective as 4d6e92b1's brier_loss.py (blob f263ce90, the code the fit ran) computed it on the batch below,
# recorded from that code. b1's brier_loss gained anchor_mask for the HARD-CLEAR arm (3545e1fc); the lead's ruling
# (12-08) keeps b1's file and binds BA4 to it with anchor_mask "clear".
BA4_PARTS_4D6E92B1 = {"brier": 0.004459992982447147, "rot": 0.0005706020747311413, "kl": 0.011442240327596664,
                      "retention": 0.00814103614538908}
BA4_LOSS = {"w_brier": 1.0, "w_kl": 4.0, "w_rot": 0.25, "w_ret": 0.5, "n_items": 573, "n_clear": 383, "n_ret": 383}


def _ba4_batch():
    g = torch.Generator().manual_seed(20261208)
    i, r, v = 4, 3, 8
    perm = torch.tensor([[[(s + k) % r for s in range(r)] for k in range(r)]] * i)  # every option in every slot once
    b = {"logits": torch.randn(i, r, v, generator=g), "letter_ids": torch.tensor([[[1, 2, 3]] * r] * i),
         "letter_mask": torch.ones(i, r, r, dtype=torch.bool), "perm": perm,
         "y": torch.tensor([[1.0, 0, 0], [0, 1.0, 0], [0.5, 0.3, 0.2], [0, 0, 1.0]]),
         "ref_p": torch.softmax(torch.randn(i, r, r, generator=g), -1), "clear": torch.tensor([True, True, False, True])}
    ret_logits = torch.randn(2, 5, v, generator=g)
    ret_labels = torch.tensor([[-100, 2, 3, 4, -100], [-100, -100, 1, 5, 6]])
    return b, ret_logits, ret_labels


def _old_brier_loss():
    """4d6e92b1's brier_loss.py from git, or None where the history is absent (a fork checkout)."""
    import importlib.util
    import subprocess

    got = subprocess.run(["git", "-C", str(HERE), "show", "4d6e92b1:modal_launch/brier_loss.py"], capture_output=True)
    if got.returncode != 0:
        return None
    assert hashlib.sha1(b"blob %d\0" % len(got.stdout) + got.stdout).hexdigest().startswith("f263ce90")
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "brier_loss_4d6e92b1.py"
        path.write_bytes(got.stdout)
        spec = importlib.util.spec_from_file_location("brier_loss_4d6e92b1", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod  # dataclasses reads the module by name
        spec.loader.exec_module(mod)
    return mod


def test_ba4s_config_through_b1s_brier_loss_is_the_objective_the_fit_ran():
    import importlib.util

    ba4 = importlib.util.spec_from_file_location("ba4_cfg", HERE.parent / "recipe" / "ba4.py")
    mod = importlib.util.module_from_spec(ba4)
    ba4.loader.exec_module(mod)
    # the clean recipe keeps every BA4 weight; its item and retention counts are the clean rows' (ba4.py derives them)
    assert mod.FIT_CFG["loss"] == {**BA4_LOSS, "n_items": 562, "n_clear": 374, "n_ret": 277, "anchor_mask": "clear",
                                   "allow_fixed_labels": False}  # every BA4 item rotated (the field came later)
    import brier_loss

    b, ret_logits, ret_labels = _ba4_batch()
    cfg = brier_loss.BrierCfg(**BA4_LOSS, anchor_mask="clear")  # BA4's own counts: the numbers its fit ran
    unmasked = dict(b)  # BA4's rows carry no anchor field
    masked = dict(b, anchor=torch.tensor([True, False, True, False]))  # rows that do, as HARD-CLEAR's
    got = {name: brier_loss.brier_objective(batch, cfg, ret_logits, ret_labels) for name, batch in
           (("unmasked", unmasked), ("masked", masked))}
    for total, parts in got.values():
        assert {k: float(v) for k, v in parts.items()} == pytest.approx(BA4_PARTS_4D6E92B1, rel=1e-6)
        assert float(total) == pytest.approx(sum(BA4_PARTS_4D6E92B1.values()), rel=1e-6)
    hard_clear, _ = brier_loss.brier_objective(masked, brier_loss.BrierCfg(**{**BA4_LOSS,
                                                                              "anchor_mask": "clear & anchor"}),
                                               ret_logits, ret_labels)
    assert float(hard_clear) != pytest.approx(sum(BA4_PARTS_4D6E92B1.values()), rel=1e-6)  # the batch reaches the mask
    old = _old_brier_loss()
    if old is not None:  # the work repo: the same numbers through the old code itself, bit for bit
        want_total, want_parts = old.brier_objective(b, old.BrierCfg(**BA4_LOSS), ret_logits, ret_labels)
        for total, parts in got.values():
            assert torch.equal(total, want_total) and all(torch.equal(parts[k], want_parts[k]) for k in want_parts)


def test_the_fit_refuses_when_flas_dispatch_would_skip_the_torch_gated_backward(monkeypatch):
    fla_backends = pytest.importorskip("fla.backends")
    monkeypatch.setattr(fla_backends, "_DISPATCH_DISABLED", True)
    with pytest.raises(bl.Refused, match="FLA_DISABLE_BACKEND_DISPATCH=1"):
        bl.register_gated_backward()


def test_the_fit_registers_the_torch_gated_backward_before_the_parent_loads():
    pytest.importorskip("fla")
    pytest.importorskip("halo.kernels.gated_delta_backward")  # a fork checkout: Halo's tree with the overlay
    from fla import backends as fla_backends

    got = bl.register_gated_backward()
    assert got["registered"] is True and isinstance(got["torch_kernel_used"], bool)
    order = [b.backend_type for b in fla_backends._get_operation_registry("common")._get_sorted_backends()]
    assert "halo_torch" in order
