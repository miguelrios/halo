"""PROPOSED (review 1810a): the BA4 rebuild's four stages end to end on small fixture tensors, on CPU, from the stock
base to the BA4 merge: ``run_stage.py dose3_sft``, ``merge --of dose3_sft``, ``brier_fit``, ``merge --of brier_fit``.

    HALO_ROOT=<Halo checkout at 2ffbfc1> python -m pytest -q recipe/tests/test_ba4_chain.py

What is real: run_stage's stage glue; the Brier fit (``modal_launch/brier_local.py``) on the shipped Brier rows (all 594
items, 277 retention rows, 72 steps) on a tiny random Qwen3.5 parent; Halo's streaming merge as both CPU folds; and
``recipe/fold_check.py``. What is a stand-in: the stock base (a tiny random Qwen3.5 on disk), Halo's SFT trainer (a
LoRA adapter with random weights written as checkpoints 10..36; the 27B trainer needs GPUs), the tokenizer and prompt
renderers (a word-level toy), and ``chain_check.py`` (it loads the real 27B tokenizer and templates). Nothing here
measures model quality.

The fit's record must carry the original BA4 fit's schedule digest and loss weights: the tiny model changes the
numbers, not the schedule. No process in this test may open a path outside the checkout, Halo, the interpreter and the
test's own directory; the Python-level opens of this process are audited (native readers such as safetensors are not seen by the hook),
and the two subprocesses (the merge and fold_check) are given only paths under the test's directory as arguments.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

RECIPE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import recipe_load  # noqa: E402

WORK = RECIPE.parent
HALO_ROOT = os.environ.get("HALO_ROOT")
# Without HALO_ROOT this file is not run (the repo's own suite has no Halo checkout). With it set, a missing dependency
# is an error, never a skip: a skipped chain test reads as a pass, and AT-6 requires zero skips.
pytestmark = pytest.mark.skipif(not HALO_ROOT, reason="set HALO_ROOT to a Halo checkout at the pinned commit")
if HALO_ROOT:
    import peft  # noqa: F401
    import torch
    import transformers  # noqa: F401
else:
    torch = pytest.importorskip("torch")
sys.path.insert(0, str(WORK / "modal_launch"))

LETTERS = {"A": 41, "B": 42, "C": 43, "D": 44, "E": 45}
MODEL = "Qwen/Qwen3.8-27B"
REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
SFT_TEMPLATE = (WORK / "modal_launch" / "templates" / "qwen3.8-sft-thinking-off.jinja").read_text()
# BRIER-ANCHOR-4's fit record: the schedule digest and loss weights the original fit ran
BA4_SCHEDULE = "acd1e590b78cd7ddb6ceb0af4fd8d530e700e1ff97b63d6ad857423fa9e7be85"  # the clean v2 rows' (ba4.SCHEDULE)


def tiny_vlm(seed: int = 0):
    import transformers as T

    text = dict(vocab_size=48, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
                num_key_value_heads=2, head_dim=8, linear_num_value_heads=4, linear_num_key_heads=2,
                linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4, max_position_embeddings=512,
                layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"])
    vision = dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=32, patch_size=2,
                  temporal_patch_size=2, spatial_merge_size=1, in_channels=3, num_position_embeddings=16)
    torch.manual_seed(seed)
    c = T.Qwen3_5Config(text_config=text, vision_config=vision, tie_word_embeddings=False)
    return T.Qwen3_5ForConditionalGeneration(c).to(torch.float64)


def word_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"[UNK]": 0, "<|im_start|>": 1, "<|im_end|>": 2, "assistant": 3, "user": 4, "system": 5}
    t = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, unk_token="[UNK]", eos_token="<|im_end|>", pad_token="[UNK]",
                                  additional_special_tokens=["<|im_start|>", "<|im_end|>"])
    tok.chat_template = SFT_TEMPLATE
    return tok


def render_prompt(prompt: list[dict]) -> list[int]:
    return [5 + (ord(c) * 7) % 40 for c in "".join(str(m["content"]) for m in prompt)[-60:]] or [5]


def render_retention(row: dict) -> tuple[list[int], list[int]]:
    import brier_loss as bl

    ms = row["messages"]
    p = [5 + (ord(c) * 7) % 40 for c in json.dumps(ms[:-1])[-60:]] or [5]
    a = [5 + (ord(c) * 3) % 40 for c in json.dumps(ms[-1])[-20:]]
    return p + a, [bl.IGNORE] * len(p) + a


def load_float64(path: str, device_map=None):
    import transformers as T

    return T.Qwen3_5ForConditionalGeneration.from_pretrained(path).to(torch.float64)


def write_stand_in_sft_checkpoints(out: Path, stock: Path) -> None:
    """Halo's SFT trainer's output for DOSE3 as the merge reads it: adapters at updates 10 20 30 36 (the clean v2 run) that record the
    hub base. The weights are random, not trained."""
    import brier_train as btr
    import twin_train as tt

    model = tt.attach_lora(load_float64(str(stock)), btr.FitCfg(lora_r=4, lora_alpha=8, gradient_checkpointing=False))
    torch.manual_seed(1)
    for n, p in model.named_parameters():
        if "lora_B" in n:
            p.data.normal_(0, 0.05)
    pc = model.peft_config["default"]
    pc.base_model_name_or_path, pc.revision = MODEL, REVISION
    for step in (10, 20, 30, 36):
        model.save_pretrained(out / f"checkpoint-{step}")


class _NoModal:
    """Modal is the paid launcher; the rebuild's CPU path must never import it (the graders' image has no such package
    in the fork, and AT-6 blocks it)."""

    def find_spec(self, fullname, path, target=None):
        if fullname == "modal" or fullname.startswith("modal."):
            raise ModuleNotFoundError("modal is blocked in the BA4 chain test")
        return None


@pytest.fixture(autouse=True, scope="module")
def _no_modal():
    blocker = _NoModal()
    held = {k: sys.modules.pop(k) for k in [k for k in sys.modules if k == "modal" or k.startswith("modal.")]}
    sys.meta_path.insert(0, blocker)
    try:
        yield
    finally:
        sys.meta_path.remove(blocker)
        sys.modules.update(held)


@pytest.fixture(autouse=True, scope="module")
def _cpu_kernels():
    """The torch gated-delta path, not fla's triton kernels, for this file only (as modal_launch/test_brier_train.py):
    transformers binds the kernels when it first imports the Qwen3.5 modeling module, so the stubs go in before it."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "fla", None)
        mp.setitem(sys.modules, "causal_conv1d", None)
        yield


@pytest.fixture()
def box(tmp_path, monkeypatch):
    stage = recipe_load.load("run_stage_ba4_chain", RECIPE / "run_stage.py")
    scratch = tmp_path / "scratch" / "qwen3.8-27b"
    ckpt = tmp_path / "ckpt"
    stock = tmp_path / "stock"
    tiny_vlm(0).save_pretrained(stock)
    monkeypatch.setattr(stage, "scratch", lambda: scratch)
    monkeypatch.setattr(stage, "ckpt", lambda name: ckpt / name)
    monkeypatch.setattr(stage, "base_snapshot", lambda env: str(stock))
    monkeypatch.setattr(stage, "check_code", lambda roots: [])  # the templates and AgentRun host are not this test's
    ran = []
    opened: list[str] = []
    live = [True]

    def audit(event, args):  # an audit hook cannot be removed; this one stops recording when the test ends
        if live[0] and event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            opened.append(os.fsdecode(args[0]))

    def fake_run(cmd, env, gate=True):
        ran.append(cmd)
        name = Path(cmd[1]).name if cmd[0] == sys.executable else cmd[0]
        if name in ("runtime_patch.py", "gated_backward_check.py"):  # gated_backward_check.py: its own test file
            return 0
        if name == "halo":  # the SFT trainer: a stand-in writes DOSE3's checkpoints where the config says
            cfg = yaml.safe_load((WORK / cmd[3]).read_text())
            assert cfg["output_dir"] == "checkpoints/qwen3.8-27b/dose3-sft"
            write_stand_in_sft_checkpoints(ckpt / "dose3-sft", stock)
            return 0
        if name == "chain_check.py":  # loads the real 27B tokenizer and templates: not run on a toy
            return 0
        if name == "merge_peft_adapters.py":  # Halo's own streaming merge, the CPU fold, with the hub base a local dir
            adapter = Path(cmd[cmd.index("--adapter_dir") + 1])
            acfg = json.loads((adapter / "adapter_config.json").read_text())
            if acfg["base_model_name_or_path"] == MODEL:
                acfg.update(base_model_name_or_path=str(stock), revision=None)
                (adapter / "adapter_config.json").write_text(json.dumps(acfg))
            real = [sys.executable, str(Path(HALO_ROOT) / cmd[1]), *cmd[2:]]
            p = subprocess.run(real, cwd=HALO_ROOT, env={**os.environ, "PYTHONPATH": HALO_ROOT}, capture_output=True, text=True)
            assert p.returncode == 0, p.stderr[-3000:]
            return 0
        if name == "fold_check.py":
            p = subprocess.run(cmd, cwd=WORK, capture_output=True, text=True)
            ran[-1] = [*cmd, p.stdout.split("FOLD_DIAG ", 1)[-1].strip()]
            return p.returncode
        if name == "brier_local.py":  # brier_local.main in-process (its template sha checks run), so the audit sees every open
            import brier_local as bl

            real_fit = bl.fit_local

            def toy_fit(parent, rows, out, *, served, sft, device):  # main's arguments; the toy tokenizer and renderers fill the seams
                assert served and sft, "main read both templates after their sha checks"
                return real_fit(parent, rows, out, served="", sft="", device="cpu", tok=word_tokenizer(),
                                render=(render_prompt, render_retention), letters=LETTERS, load=load_float64,
                                log=lambda s: None)

            torch.set_default_dtype(torch.float64)
            try:
                with pytest.MonkeyPatch.context() as mp:
                    mp.setattr(bl, "fit_local", toy_fit)
                    rc = bl.main(cmd[2:])
            finally:
                torch.set_default_dtype(torch.float32)
            assert rc == 0, rc
            return 0
        raise AssertionError(f"unexpected command {cmd}")

    monkeypatch.setattr(stage, "run", fake_run)
    sys.addaudithook(audit)
    yield stage, scratch, ckpt, stock, ran, opened, tmp_path
    live[0] = False


def test_stock_to_dose3_to_ba4_on_fixture_tensors_reads_only_declared_inputs(box):
    stage, scratch, ckpt, stock, ran, opened, tmp = box
    for argv in (["dose3_sft"], ["merge", "--of", "dose3_sft"], ["brier_fit"], ["merge", "--of", "brier_fit"]):
        assert stage.main(argv) == 0, argv
    # each stage's output is the next stage's parent: DOSE3's merge is the fit's parent and the second fold's base
    assert (scratch / "merged-dose3" / "config.json").is_file() and (scratch / "merged-ba4" / "config.json").is_file()
    fit_cmd = next(c for c in ran if Path(c[1]).name == "brier_local.py")
    assert fit_cmd[fit_cmd.index("--parent") + 1] == str(scratch / "merged-dose3")
    rec = json.loads((ckpt / "brier-ba4" / "fit-record.json").read_text())
    assert rec["status"] == "COMPLETE" and rec["parent"]["dir"] == str(scratch / "merged-dose3")
    f = rec["fit"]
    assert (f["schedule_sha256"], f["total_steps"], f["steps_per_epoch"]) == (BA4_SCHEDULE, 72, 36)
    assert f["cfg"]["loss"]["w_kl"] == 4.0 and f["cfg"]["seed"] == 42
    assert rec["adapter"]["base_model_name_or_path"] == str(scratch / "merged-dose3") and rec["adapter"]["revision"] is None
    assert rec["adapter"]["lora_dropout"] == 0.0
    assert rec["gpu_facts"]["device"] == "cpu" and rec["gpu_facts"]["ok"] is None  # the record says what device ran
    # both folds changed weights and left no target out
    diags = [json.loads(c[-1]) for c in ran if c[:2] == [sys.executable, "recipe/fold_check.py"]]
    assert len(diags) == 2 and all(d["missing"] == [] and d["n_checked"] == d["n_targets"] > 0 for d in diags)
    assert all(d["n_equal_to_base"] < d["n_checked"] for d in diags)
    # the comparison records report beside the original run and gate nothing
    for name in ("merged-dose3", "merged-ba4"):
        cmp = json.loads((scratch / f"{name}.compare.json").read_text())
        assert cmp["gates"] is False and set(cmp["same"]) == {"adapter_sha256", "merge_serving_digest"}
    # zero reads outside the declared inputs: nothing under results/, no volume path, nothing in the home directory
    # beyond the checkout, Halo, the interpreter and this test's directory
    # the hook saw the declared inputs being read (so an empty list cannot pass the check below)
    assert any(p.endswith("brier/v1.rows.jsonl") for p in opened) and any(p.endswith("merged-dose3/config.json") for p in opened)
    home = str(Path.home())
    roots = [str(tmp), str(WORK), str(HALO_ROOT), sys.prefix, sys.base_prefix, sys.exec_prefix]
    stray = sorted({p for p in opened if p.startswith(home) and not any(p.startswith(r) for r in roots)})
    assert stray == [], stray[:10]
    assert [p for p in opened if p.startswith(str(WORK / "results")) or "/mnt/halo" in p or "/bake/" in p] == []


def test_the_fit_entrypoint_refuses_a_template_that_is_not_the_pinned_one(box, tmp_path):
    import brier_local as bl

    served = tmp_path / "served.jinja"
    served.write_text("not the pinned template")
    rc = bl.main(["fit", "--parent", str(tmp_path), "--rows", str(WORK / "recipe/qwen3.8-27b/brier/v1.rows.jsonl"),
                  "--out", str(tmp_path / "out"), "--served-template", str(served), "--device", "cpu"])
    assert rc == 2 and not (tmp_path / "out").exists()


def test_the_chain_never_imported_modal():
    assert not [k for k in sys.modules if k == "modal" or k.startswith("modal.")]
