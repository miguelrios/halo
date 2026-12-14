"""The fold fix for the rollout weight push (lead, 2026-12-02, A4): fold_round's kernel, and fold_push driving Halo's
real ``gather_and_send_weights`` on a tiny bf16 PEFT model with a recording sender. CPU only, no network.

What a caller depends on:
- a delta under half a bf16 step survives in expectation under stochastic rounding and vanishes under RNE;
- the pushed tensor is always one of the two bf16 neighbours of the fp32 fold, and the same (step, name) gives the same
  bits on any rank;
- with no flag nothing in Halo is rebound, and the save paths keep Halo's own fold with a flag set.
"""

from __future__ import annotations

import copy
import math
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

HALO_ROOT = os.environ.get("HALO_ROOT")
if HALO_ROOT and HALO_ROOT not in sys.path:
    sys.path.insert(0, HALO_ROOT)
pytest.importorskip("halo.trainers.grpo.rollout.weight_push")

from halo.distributed import lora_fold  # noqa: E402
from halo.trainers.grpo.rollout import weight_push  # noqa: E402

from halo_env import fold_push, fold_round  # noqa: E402

BF16 = torch.bfloat16
STOCK = {name: getattr(weight_push, name) for name in ("_send_dense_weights", "lora_folded_data", "sync_trainer_weights")}


def ulp(x):
    """The bf16 step at fp32 ``x`` (the gap between the two bf16 neighbours of a value of that magnitude)."""
    return torch.ldexp(torch.ones_like(x), torch.frexp(x.abs())[1] - 8)


def half_step(w, delta):
    """How far ``delta`` may move bf16 value ``w`` and still round back to it: half a step, or a quarter of the upper
    step when ``w`` is a power of two and the delta points toward zero (the steps below it are half as wide)."""
    narrow = (torch.frexp(w)[0].abs() == 0.5) & (torch.sign(delta) == -torch.sign(w))
    return torch.where(narrow, ulp(w) / 4, ulp(w) / 2)


def neighbours(x):
    """The bf16 values at or next below and above fp32 ``x`` in magnitude, as fp32."""
    lo = (x.view(torch.int32) & -65536).view(torch.float32)
    hi = ((x.view(torch.int32) & -65536) + 65536).view(torch.float32)
    return lo, torch.where(lo == x, lo, hi)


# ----------------------------------------------------------------------------------------------------------- kernel


def test_draws_equal_the_plain_integer_reference_at_any_offset():
    seed = fold_round.seed_for(7, "model.layers.0.q_proj.weight")
    for start in (0, 65_535, (1 << 31) - 3, (1 << 40) + 11):
        got = fold_round.draws(torch, 200, seed, "cpu", start=start).tolist()
        assert got == [fold_round.draw_reference(seed, start + i) for i in range(200)]
    assert all(0 <= d < 65_536 for d in got)


def test_seed_is_a_fixed_function_of_step_and_name():
    # sha256("halo_env.fold_round/v1\0<step>\0<name>")[:8], computed here without fold_round
    import hashlib

    want = int.from_bytes(hashlib.sha256(b"halo_env.fold_round/v1\x0012\x00a.weight").digest()[:8], "big")
    assert fold_round.seed_for(12, "a.weight") == want
    assert len({fold_round.seed_for(s, n) for s in (0, 1, 12) for n in ("a.weight", "b.weight")}) == 6
    with pytest.raises(ValueError):
        fold_round.seed_for(-1, "a.weight")
    with pytest.raises(ValueError):
        fold_round.seed_for(1.0, "a.weight")


def test_draws_are_uniform_enough_to_round_without_bias():
    d = fold_round.draws(torch, 1 << 20, fold_round.seed_for(1, "u"), "cpu").double()
    n = d.numel()
    assert abs(d.mean().item() - 32767.5) < 5 * (65536 / math.sqrt(12)) / math.sqrt(n)
    for threshold in (655, 6554, 32768, 58982):  # P(draw >= 65536 - low_bits) for 1%, 10%, 50%, 90%
        p = threshold / 65536
        assert abs((d >= 65536 - threshold).double().mean().item() - p) < 5 * math.sqrt(p * (1 - p) / n)


def test_a_value_bf16_holds_exactly_never_moves():
    g = torch.Generator().manual_seed(0)
    exact = (torch.randn(50_000, generator=g) * 3).to(BF16).float()
    exact = torch.cat([exact, torch.tensor([0.0, -0.0, 1.0, -2.0, 2.0**-130, -(2.0**100)])])
    for step in range(4):
        out = fold_round.to_bf16(torch, exact, "sr", fold_round.seed_for(step, "w"))
        assert out.dtype == BF16
        assert torch.equal(out.float().view(torch.int32), exact.view(torch.int32))


def test_the_result_is_always_one_of_the_two_bf16_neighbours():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(200_000, generator=g) * torch.tensor(10.0) ** torch.randint(-6, 6, (200_000,), generator=g)
    out = fold_round.to_bf16(torch, x, "sr", fold_round.seed_for(0, "w")).float()
    lo, hi = neighbours(x)
    assert bool(((out == lo) | (out == hi)).all())
    assert bool((out == lo).any()) and bool((out == hi).any())
    assert bool((out.abs() >= lo.abs()).all()) and bool((out.abs() <= hi.abs()).all())


@pytest.mark.parametrize("base", [1.0, -1.0, 0.0371, -517.25])
@pytest.mark.parametrize("fraction", [0.03, 0.2, 0.5, 0.9])
def test_stochastic_rounding_is_unbiased_and_rne_is_not(base, fraction):
    n = 400_000
    w = torch.full((n,), base).to(BF16).float()
    step = ulp(w)[0].item()
    x = w + fraction * step * (1 if base > 0 else -1)  # away from zero, between w and its next neighbour
    assert bool((x != w).all())
    sr = fold_round.to_bf16(torch, x, "sr", fold_round.seed_for(3, f"{base}/{fraction}")).float()
    moved = (sr != w).double().mean().item()
    assert abs(moved - fraction) < 5 * math.sqrt(fraction * (1 - fraction) / n)
    assert abs((sr - w).double().mean().item() - (x - w).double().mean().item()) < 5 * step * math.sqrt(0.25 / n)
    rne = fold_round.to_bf16(torch, x, "rne").float()
    if fraction < 0.5:
        assert torch.equal(rne, w)  # the whole delta is gone
    elif fraction > 0.5:
        assert bool((rne != w).all())


def test_rounding_across_a_power_of_two_lands_on_the_next_binade():
    below_two = torch.full((100_000,), 2.0 - 2.0**-9)  # between 2 - 2**-7 (bf16) and 2.0
    out = fold_round.to_bf16(torch, below_two, "sr", fold_round.seed_for(0, "p")).float()
    assert set(out.unique().tolist()) == {2.0 - 2.0**-7, 2.0}
    assert abs((out == 2.0).double().mean().item() - 0.75) < 0.01


def test_non_finite_passes_through_and_the_largest_values_stay_finite():
    big = torch.tensor([3.4028235e38, -3.4028235e38, 3.39e38])
    x = torch.cat([big.repeat(2000), torch.tensor([float("inf"), float("-inf"), float("nan")])])
    out = fold_round.to_bf16(torch, x, "sr", fold_round.seed_for(0, "big")).float()
    assert bool(torch.isfinite(out[:-3]).all())
    assert out[-3].item() == float("inf") and out[-2].item() == float("-inf") and math.isnan(out[-1].item())
    assert bool(torch.isinf(fold_round.to_bf16(torch, big[:1], "rne").float()).all())  # what plain rounding does there


def test_the_same_seed_gives_the_same_bits_in_any_chunking_and_another_step_differs(monkeypatch):
    g = torch.Generator().manual_seed(2)
    x = torch.randn(3, 5000, generator=g)
    seed = fold_round.seed_for(5, "w")
    whole = fold_round.to_bf16(torch, x, "sr", seed)
    monkeypatch.setattr(fold_round, "_CHUNK", 997)
    assert torch.equal(fold_round.to_bf16(torch, x, "sr", seed).float(), whole.float())
    assert torch.equal(fold_round.to_bf16(torch, x.t().contiguous().t(), "sr", seed).float(), whole.float())
    other = fold_round.to_bf16(torch, x, "sr", fold_round.seed_for(6, "w"))
    assert 0.2 < (other.float() != whole.float()).double().mean().item() < 0.8


def test_the_kernel_refuses_what_it_was_not_given():
    x = torch.ones(4)
    with pytest.raises(ValueError):
        fold_round.to_bf16(torch, x, "nearest")
    with pytest.raises(ValueError):
        fold_round.to_bf16(torch, x, "sr")
    with pytest.raises(TypeError):
        fold_round.to_bf16(torch, x.to(BF16), "rne")


def test_a_delta_under_half_a_step_survives_in_expectation_and_vanishes_under_rne():
    """The lead's unit test: W + delta with every |delta| < ulp/2."""
    g = torch.Generator().manual_seed(3)
    w = (torch.randn(512, 512, generator=g) * 0.05).to(BF16).float()
    delta = (torch.rand(512, 512, generator=g) * 1.6 - 0.8)  # as a share of half a step, in (-0.8, 0.8)
    delta = delta * half_step(w, delta)
    assert bool((delta.abs() < half_step(w, delta)).all()) and bool((delta != 0).any())
    joint = w + delta
    assert torch.equal(fold_round.to_bf16(torch, joint, "rne").float(), w)
    kept = torch.stack([fold_round.to_bf16(torch, joint, "sr", fold_round.seed_for(s, "w")).float() - w
                        for s in range(64)])
    one = kept[0]
    assert bool((one != 0).any())
    # one draw: the projection of what survived onto the delta is near 1 (the mean is right), with rounding noise
    assert 0.9 < (one * delta).sum().item() / (delta * delta).sum().item() < 1.1
    # the mean over steps converges on the delta entry by entry
    err = (kept.mean(0) - delta).norm().item() / delta.norm().item()
    assert err < 0.35, err
    assert err < 0.6 * (one - delta).norm().item() / delta.norm().item()


# ------------------------------------------------------------------------------------------------------------- push


class RecordingSender:
    def __init__(self):
        self.sent: dict[str, "torch.Tensor"] = {}
        self.finished = self.aborted = 0

    def scope_co_load_groups(self, module_names) -> None:
        list(module_names)

    def update_named_param(self, name, data, *, owned: bool = False) -> None:
        assert name not in self.sent, name
        self.sent[name] = data.detach().clone()

    def finish_weight_update(self) -> None:
        self.finished += 1

    def abort_weight_update(self) -> None:
        self.aborted += 1


def tiny_model(hidden: int = 64, seed: int = 0, layers: int = 2):
    torch.manual_seed(seed)
    config = transformers.Qwen2Config(
        vocab_size=97, hidden_size=hidden, intermediate_size=hidden * 2, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64, tie_word_embeddings=False)
    return transformers.Qwen2ForCausalLM(config).to(BF16).eval()


def with_lora(model, b_scale: float, r: int = 2, seed: int = 0, **extra):
    """LoRA on q_proj and v_proj with lora_B = b_scale * randn (PEFT starts it at zero, i.e. no delta)."""
    cfg = peft.LoraConfig(r=r, lora_alpha=2 * r, target_modules=["q_proj", "v_proj"], lora_dropout=0.0, **extra)
    wrapped = peft.get_peft_model(model, cfg)
    g = torch.Generator().manual_seed(seed)
    for name, p in wrapped.named_parameters():
        if "lora_B" in name:
            p.data.copy_((torch.randn(p.shape, generator=g) * b_scale).to(p.dtype))
    return wrapped.eval()


def push(model, step: int | None = None) -> dict:
    sender = RecordingSender()
    with fold_push.push_step(step) if step is not None else nullcontext():
        weight_push.gather_and_send_weights(model, sender)
    return sender.sent


def fp32_folds(model) -> dict:
    """name (as pushed) -> (W fp32, delta fp32) for every LoRA target, computed here from the adapter tensors."""
    out = {}
    for path, mod in model.named_modules():
        if isinstance(mod, peft.tuners.lora.LoraLayer):
            a, b = mod.lora_A["default"].weight.data.float(), mod.lora_B["default"].weight.data.float()
            name = path.removeprefix("base_model.model.") + ".weight"
            out[name] = (mod.base_layer.weight.data.float().clone(), float(mod.scaling["default"]) * (b @ a))
    return out


@pytest.fixture
def installed():
    def _install(mode):
        fold_push.install(mode)
        return fold_push

    yield _install
    fold_push.uninstall()
    for name, obj in STOCK.items():
        assert getattr(weight_push, name) is obj


def test_no_flag_rebinds_nothing():
    assert fold_push.mode_from_env({}) is None
    assert fold_push.mode_from_env({fold_push.FLAG_SR: "0", fold_push.FLAG_RNE: ""}) is None
    assert fold_push.install_from_env({}) is None
    for name, obj in STOCK.items():
        assert getattr(weight_push, name) is obj
    assert weight_push.lora_folded_data is lora_fold.lora_folded_data


def test_flags_pick_one_rounding_or_refuse():
    assert fold_push.mode_from_env({fold_push.FLAG_SR: "1"}) == "sr"
    assert fold_push.mode_from_env({fold_push.FLAG_RNE: "1"}) == "rne"
    with pytest.raises(fold_push.FoldPushRefusal, match="both set"):
        fold_push.mode_from_env({fold_push.FLAG_SR: "1", fold_push.FLAG_RNE: "1"})
    with pytest.raises(fold_push.FoldPushRefusal, match="HALO_ENV_FOLD_SR='true'"):
        fold_push.mode_from_env({fold_push.FLAG_SR: "true"})


def test_install_from_env_installs_the_flagged_mode_once(installed):
    try:
        assert fold_push.install_from_env({fold_push.FLAG_SR: "1"}) == "sr"
        assert weight_push.lora_folded_data is fold_push.folded_data
        assert weight_push.sync_trainer_weights is not STOCK["sync_trainer_weights"]
        fold_push.install("sr")  # same mode again: no change
        with pytest.raises(fold_push.FoldPushRefusal, match="already installed"):
            fold_push.install("rne")
        # the save paths bind Halo's fold from its own module, which is untouched
        assert lora_fold.lora_folded_data is STOCK["lora_folded_data"]
    finally:
        fold_push.uninstall()


def test_a_changed_halo_source_refuses_the_install(monkeypatch):
    key = "halo.models.peft_adapters:lora_folded"
    monkeypatch.setitem(fold_push.PINS, key, "0" * 64)
    with pytest.raises(fold_push.FoldPushRefusal, match="lora_folded"):
        fold_push.install("sr")
    assert weight_push.lora_folded_data is STOCK["lora_folded_data"]


def test_the_pins_are_this_checkouts_source():
    assert fold_push.source_pins() == fold_push.PINS


def test_rne_control_pushes_the_fp32_fold_rounded_once_and_loses_a_small_delta(installed):
    model = with_lora(tiny_model(), b_scale=2e-4)
    folds = fp32_folds(model)
    stock = push(model)
    installed("rne")
    sent = push(model, step=1)
    assert set(sent) == set(stock) and len(folds) == 4
    for name, tensor in sent.items():
        assert tensor.dtype == BF16
        if name not in folds:
            assert torch.equal(tensor, stock[name])
            continue
        w, delta = folds[name]
        assert torch.equal(tensor.float(), (w + delta).to(BF16).float())
        small = (delta.abs() < 0.98 * half_step(w, delta)) & (w != 0)
        assert small.double().mean().item() > 0.5  # the premise: most of this delta is under half a step
        assert torch.equal(tensor.float()[small], w[small])
        # Halo's own push rounds the delta to bf16 before adding it; it can differ from the control by one step at most
        assert bool(((stock[name].float() - tensor.float()).abs() <= ulp(w))[w != 0].all())


def test_sr_push_keeps_a_small_delta_in_expectation_on_the_two_neighbours(installed):
    model = with_lora(tiny_model(), b_scale=2e-4)
    folds = fp32_folds(model)
    base_before = {n: p.detach().clone() for n, p in model.named_parameters()}
    installed("sr")
    pushes = [push(model, step=s) for s in range(24)]
    for name, (w, delta) in folds.items():
        joint = w + delta
        lo, hi = neighbours(joint)
        for sent in pushes[:3]:
            out = sent[name].float()
            assert bool(((out == lo) | (out == hi)).all())
        kept = torch.stack([sent[name].float() - w for sent in pushes])
        assert 0.8 < (kept[0] * delta).sum().item() / (delta * delta).sum().item() < 1.2
        mean_err = (kept.mean(0) - delta).norm().item() / delta.norm().item()
        one_err = (kept[0] - delta).norm().item() / delta.norm().item()
        assert mean_err < one_err / 3, (mean_err, one_err)  # 24 draws: noise down by about sqrt(24)
        rne_kept = (joint.to(BF16).float() - w)
        assert (rne_kept - delta).norm().item() / delta.norm().item() > 0.5  # what the control loses here
    # the model itself is untouched: the fold is out of place
    for n, p in model.named_parameters():
        assert torch.equal(p, base_before[n])


def test_sr_push_is_a_function_of_step_and_name_only(installed):
    model = with_lora(tiny_model(), b_scale=2e-4)
    twin = copy.deepcopy(model)  # another rank's copy of the same weights
    installed("sr")
    a, again, on_twin, later = push(model, step=4), push(model, step=4), push(twin, step=4), push(model, step=5)
    folded = set(fp32_folds(model))
    for name in a:
        assert torch.equal(a[name], again[name]) and torch.equal(a[name], on_twin[name])
        if name in folded:
            assert not torch.equal(a[name], later[name])
    q = "model.layers.0.self_attn.q_proj.weight"
    w_q, d_q = fp32_folds(model)[q]
    # seeded by the trainer's own parameter name: "<LoRA layer path>.base_layer.weight"
    trainer_name = "base_model.model.model.layers.0.self_attn.q_proj.base_layer.weight"
    assert trainer_name in dict(model.named_parameters())
    assert torch.equal(a[q], fold_round.to_bf16(torch, w_q + d_q, "sr", fold_round.seed_for(4, trainer_name)))
    assert [r["tensors"] for r in fold_push._state["pushes"]] == [4, 4, 4, 4]


def test_a_fold_with_no_step_refuses(installed):
    model = with_lora(tiny_model(), b_scale=2e-4)
    installed("sr")
    with pytest.raises(Exception, match="outside sync_trainer_weights"):
        push(model, step=None)


@pytest.mark.parametrize("extra, why", [({"use_dora": True}, "DoRA"), ({"lora_bias": True}, "bias")])
def test_a_fold_that_is_not_a_plain_linear_lora_refuses(installed, extra, why):
    model = with_lora(tiny_model(), b_scale=2e-4, **extra)
    installed("sr")
    with pytest.raises(Exception, match=why):
        push(model, step=1)


def fake_trainer(model, step: int):
    return SimpleNamespace(model=model, state=SimpleNamespace(global_step=step),
                           accelerator=SimpleNamespace(is_main_process=True),
                           parallelism_config=SimpleNamespace(is_tp_mode=False, has_ep_group=False,
                                                              is_expert_tp_mode=False))


def test_the_wrapped_sync_seeds_with_the_trainer_step_and_refuses_other_precisions(installed, monkeypatch, capsys):
    monkeypatch.setattr(weight_push, "barrier_on_exit", lambda _msg: nullcontext())
    model = with_lora(tiny_model(), b_scale=2e-4)
    installed("sr")
    by_hand = push(model, step=9)
    sender = RecordingSender()
    weight_push.sync_trainer_weights(fake_trainer(model, 9), sender)
    assert sender.finished == 1 and sender.aborted == 0
    assert all(torch.equal(sender.sent[n], by_hand[n]) for n in by_hand)
    assert "fold_push: step 9 mode sr folded_tensors 4 adapters 4" in capsys.readouterr().out
    with pytest.raises(fold_push.FoldPushRefusal, match="fp8_block"):
        weight_push.sync_trainer_weights(fake_trainer(model, 9), RecordingSender(), precision="fp8_block")
    # the base-only push (adapters served apart) folds nothing and goes straight through
    base_only = RecordingSender()
    weight_push.sync_trainer_weights(fake_trainer(model, 9), base_only, fold_adapters=False)
    w, _ = fp32_folds(model)["model.layers.0.self_attn.q_proj.weight"]
    assert torch.equal(base_only.sent["model.layers.0.self_attn.q_proj.weight"].float(), w)


# ----------------------------------------------------------------------------------------------------------- effect


def target_logps(model, ids, start: int):
    with torch.no_grad():
        logits = model(input_ids=ids[None]).logits[0].float()
    lp = torch.log_softmax(logits[start - 1 : -1], -1)
    return lp.gather(-1, ids[start:, None])[:, 0]


def effect_kept(lp0, lpu, lpm) -> float:
    """drift.py's effect_rows: 1 - mean|lpm - lpu| / mean|lpu - lp0|."""
    return 1.0 - (lpm - lpu).abs().mean().item() / (lpu - lp0).abs().mean().item()


def effect_setup(b_scale: float):
    base = tiny_model(hidden=512, seed=1)
    reference = copy.deepcopy(base)
    model = with_lora(base, b_scale=b_scale, r=2, seed=1)
    g = torch.Generator().manual_seed(4)
    rows = [torch.randint(0, 97, (48,), generator=g) for _ in range(6)]

    def logps(m):
        return torch.cat([target_logps(m, ids, 8) for ids in rows])

    def pushed_logps(sent):
        cand = copy.deepcopy(reference)
        assert set(sent) == set(cand.state_dict())
        cand.load_state_dict(sent)
        return logps(cand.float())

    lp0 = logps(copy.deepcopy(reference).float())
    lpu = logps(model.float())  # the trainer's view of the adapter, without bf16 activations in the way
    model.to(BF16)
    return reference, model, lp0, lpu, pushed_logps


def test_effect_on_a_tiny_model_rne_pushes_the_base_when_the_delta_is_small():
    """A delta mostly under half a step: what the control pushes is the base in nearly every entry, and the pushed model
    keeps almost none of the adapter's effect on target logprobs. This is the fold-blind sampler."""
    reference, model, lp0, lpu, pushed_logps = effect_setup(b_scale=3e-5)
    fold_push.install("rne")
    try:
        sent = push(model, step=1)
    finally:
        fold_push.uninstall()
    state = reference.state_dict()
    for name in fp32_folds(model):
        assert (sent[name] == state[name]).double().mean().item() > 0.95, name
    assert (lpu - lp0).abs().mean().item() > 0
    assert effect_kept(lp0, lpu, pushed_logps(sent)) < 0.1


def test_effect_on_a_tiny_model_sr_is_unbiased_through_the_model_and_noisy_in_one_push():
    """With about half the delta's entries rounded away by the control: the mean target logprob over stochastic pushes
    keeps more of the adapter's effect than the control does (the rounding is unbiased through the forward pass), and
    a single push keeps less than that mean (each push carries whole-step rounding noise). Whether one push beats the
    control is a property of the model and the adapter, measured by the drift readout, and is not asserted here: on
    this random model it does not."""
    _, model, lp0, lpu, pushed_logps = effect_setup(b_scale=1e-3)
    fold_push.install("rne")
    try:
        rne = effect_kept(lp0, lpu, pushed_logps(push(model, step=0)))
    finally:
        fold_push.uninstall()
    fold_push.install("sr")
    try:
        per_push = [pushed_logps(push(model, step=s)) for s in range(16)]
    finally:
        fold_push.uninstall()
    of_mean = effect_kept(lp0, lpu, torch.stack(per_push).mean(0))
    one = [effect_kept(lp0, lpu, lp) for lp in per_push]
    assert 0.3 < rne < 0.85, rne  # the control loses a real share here
    assert of_mean > rne + 0.1, (of_mean, rne)
    assert max(one) < of_mean, (one, of_mean)


# ------------------------------------------------------------------------------------------------ wiring and default

WORK = Path(__file__).resolve().parents[2]
TRAIN_SCRIPT = WORK / "halo_env" / "scripts" / "train_compile_grpo.py"
PROBE = """
import runpy, sys
runpy.run_path(sys.argv[1], run_name="not_main")
from halo.distributed import lora_fold
from halo.trainers.grpo.rollout import weight_push
from halo_env import fold_push
print("MODE", fold_push._state["mode"], weight_push.lora_folded_data is lora_fold.lora_folded_data,
      weight_push.lora_folded_data is fold_push.folded_data)
"""


def run_train_script(flags: dict) -> "subprocess.CompletedProcess":
    import subprocess

    env = {k: v for k, v in os.environ.items() if k not in (fold_push.FLAG_SR, fold_push.FLAG_RNE)}
    env["PYTHONPATH"] = os.pathsep.join([str(WORK / "halo_env"), HALO_ROOT or "", env.get("PYTHONPATH", "")])
    return subprocess.run([sys.executable, "-c", PROBE, str(TRAIN_SCRIPT)], env={**env, **flags}, capture_output=True,
                          text=True, timeout=300)


@pytest.mark.parametrize("flags, want", [({}, "MODE None True False"),
                                         ({"HALO_ENV_FOLD_SR": "1"}, "MODE sr False True"),
                                         ({"HALO_ENV_FOLD_RNE": "1"}, "MODE rne False True")])
def test_the_train_script_installs_what_the_flags_say_and_nothing_without_them(flags, want):
    done = run_train_script(flags)
    assert done.returncode == 0, done.stderr[-2000:]
    assert want in done.stdout, done.stdout[-500:]


def test_the_train_script_refuses_both_flags():
    done = run_train_script({"HALO_ENV_FOLD_SR": "1", "HALO_ENV_FOLD_RNE": "1"})
    assert done.returncode != 0
    assert "fold_push: REFUSED" in done.stderr and "both set" in done.stderr


def test_the_submission_recipe_sets_neither_flag():
    """The recipe's default push stays Halo's own until a rung reads the fix."""
    recipe = [p for p in (WORK / "recipe").rglob("*") if p.is_file() and p.suffix in (".py", ".json", ".yaml", ".yml", ".sh")]
    assert any(p.name == "run_stage.py" for p in recipe)
    for path in recipe:
        text = path.read_text(errors="replace")
        assert "HALO_ENV_FOLD" not in text and "fold_push" not in text, path.name
