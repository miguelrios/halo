"""The rollout weight push with a joint fp32 fold and one rounding to bf16, behind two flags.

Halo's push folds the LoRA delta into a copy of the frozen bf16 base in bf16 (``weight_push.gather_and_send_weights``
-> ``lora_fold.lora_folded_data`` -> ``peft_adapters.lora_folded``). A delta under half a bf16 step of the base
weight is rounded away there, so the rollout engine samples from weights the trainer is not scoring.

With a flag set, this module replaces that fold for the push only:

    folded = round_to_bf16(W.float() + scaling * B.float() @ A.float())

- ``HALO_ENV_FOLD_SR=1``: stochastic rounding, seeded per tensor by (trainer step, parameter name). The fix.
- ``HALO_ENV_FOLD_RNE=1``: round to nearest even. The control: the same fold code path with the stock rounding.

With neither flag nothing is rebound. Checkpoint saves and the merged save are untouched either way: only the name
``lora_folded_data`` inside Halo's ``weight_push`` module is rebound, and the callers' ``sync_trainer_weights`` (the
one place that knows the trainer step).

It refuses, saying why, rather than fold something else than it was asked to:
- both flags set, or a flag value other than 0/1;
- Halo source that differs from the functions this was written against (``PINS``);
- a push precision other than bf16, a base weight that is not bf16;
- a fold target that is not a plain ``Linear`` LoRA layer (DoRA, embedding, conv, LoRA bias, ``fan_in_fan_out``);
- a fold reached with no step set (a push that did not come through ``sync_trainer_weights``).

Install it in every trainer rank before the trainer is built: ``halo_env.fold_push.install_from_env()``.
"""

from __future__ import annotations

import hashlib
import inspect
import os
import sys
from contextlib import contextmanager

from halo_env import fold_round

FLAG_SR = "HALO_ENV_FOLD_SR"
FLAG_RNE = "HALO_ENV_FOLD_RNE"

# sha256 of inspect.getsource for each Halo function this module wraps or relies on (Halo 1.3.0, competition branch).
PINS = {
    "halo.trainers.grpo.rollout.weight_push:_send_dense_weights":
        "fbc3dbe140892c942b3f8ce8df723eecc6c1e9e4a84a6dde8b17167d4d917b2d",
    "halo.trainers.grpo.rollout.weight_push:gather_and_send_weights":
        "ac668d40a624175932c522fef2262ffa8447aee0e9a1ed6e4648c0cb56bdcb8f",
    "halo.trainers.grpo.rollout.weight_push:sync_trainer_weights":
        "a9e26c37cbcd66e484ebd54e3d6412780db83b538ca8b2cfc067051e86a99fe7",
    "halo.trainers.grpo.rollout.weight_push:_dense_params":
        "58ebddfdd6009b4f6124afecb1e07afb2d894a9a1e9e2b20bf608aa82585dffc",
    "halo.distributed.lora_fold:lora_folded_data":
        "ab3b8b5c90dd5e066e4463d9fb4a3b7e34f89316025c2cf820fa1f19ca160a69",
    "halo.models.peft_adapters:lora_folded":
        "eda6141370169e3eabc167a19f2c1a97c7cc64df7b72f1b038d33451c3ba372b",
    "halo.models.peft_adapters:_adapters_to_fold":
        "bc6da0471ce0fac3e615f8111cda2047dd079338d7c9cdab9df1f0f38c78e2d0",
    "halo.models.peft_adapters:_lora_weight":
        "fea9f9ce7dd23460159616227a4cda15fa9996ac8fa101fb13b45f1ca8775bca",
}
# Modules that bind sync_trainer_weights by from-import and push with the adapters folded.
CALLERS = ("halo.trainers.grpo.environmental.async_rollouts", "halo.trainers.grpo.online")

_state: dict = {"mode": None, "step": None, "names": None, "pushes": []}


class FoldPushRefusal(RuntimeError):
    def __init__(self, why: str) -> None:
        super().__init__(f"fold_push: REFUSED: {why}")


def mode_from_env(env=None) -> str | None:
    """``"sr"``, ``"rne"`` or None (nothing installed) from the two flags."""
    env = os.environ if env is None else env
    vals = {}
    for flag in (FLAG_SR, FLAG_RNE):
        raw = env.get(flag, "")
        if raw not in ("", "0", "1"):
            raise FoldPushRefusal(f"{flag}={raw!r}: set it to 1, or leave it unset")
        vals[flag] = raw == "1"
    if vals[FLAG_SR] and vals[FLAG_RNE]:
        raise FoldPushRefusal(f"{FLAG_SR} and {FLAG_RNE} are both set: one push has one rounding")
    return fold_round.SR if vals[FLAG_SR] else fold_round.RNE if vals[FLAG_RNE] else None


def _resolve(key: str):
    import importlib

    module, attr = key.split(":")
    return getattr(importlib.import_module(module), attr)


def source_pins() -> dict[str, str]:
    """The pins as this interpreter's Halo has them."""
    return {key: hashlib.sha256(inspect.getsource(inspect.unwrap(_resolve(key))).encode()).hexdigest() for key in PINS}


def check_pins() -> None:
    have = source_pins()
    moved = sorted(key for key, want in PINS.items() if have[key] != want)
    if moved:
        raise FoldPushRefusal(
            f"Halo's source differs from what this patch was written against for {moved}. Read the new source, "
            f"re-check the fold against it, then update PINS (halo_env.fold_push.source_pins() prints the new ones)."
        )


def _plain_linear(layer, adapter: str) -> str | None:
    """Why this layer's fold is not ``W + scaling * B @ A``, or None."""
    from peft.tuners.lora.layer import Linear

    if type(layer) is not Linear:
        return f"layer type {type(layer).__name__} (only a plain Linear LoRA layer is folded here)"
    if adapter in layer.lora_variant:
        return f"adapter {adapter!r} has a LoRA variant (DoRA)"
    if layer.lora_bias.get(adapter):
        return f"adapter {adapter!r} has lora_bias"
    if getattr(layer, "fan_in_fan_out", False):
        return "fan_in_fan_out"
    if adapter not in layer.lora_A:
        return f"adapter {adapter!r} has no lora_A on this layer"
    return None


def folded_data(param, folds):
    """Stands in for ``lora_folded_data`` in the push: the stock tensor for a parameter with no fold, else the whole
    folded tensor after one rounding. COLLECTIVE for DTensors (base, A and B are each gathered, in the same order on
    every rank)."""
    import torch
    from halo.models import peft_adapters
    from halo.runtime.dtensor import materialize_dtensor

    layers = folds.get(id(param)) if folds else None
    if not layers:
        return param.data
    mode, step, names = _state["mode"], _state["step"], _state["names"]
    if mode is None:
        raise FoldPushRefusal("the fold ran with no mode installed")
    if step is None or names is None:
        raise FoldPushRefusal(
            "a fold was reached outside sync_trainer_weights, so there is no trainer step to seed it with"
        )
    name = names.get(id(param))
    if name is None:
        raise FoldPushRefusal("a folded parameter is not among the push's dense parameters")
    if param.dtype != torch.bfloat16:
        raise FoldPushRefusal(f"{name}: base weight is {param.dtype}, and this fold rounds to bf16 only")
    joint = materialize_dtensor(param.data).float()
    adapters_folded = 0
    for layer in layers:
        if param is not peft_adapters._lora_weight(layer):
            raise FoldPushRefusal(f"{name}: a fold onto a parameter that is not the layer's weight (LoRA bias)")
        for adapter in peft_adapters._adapters_to_fold(layer):
            why = _plain_linear(layer, adapter)
            if why:
                raise FoldPushRefusal(f"{name}: {why}")
            a = materialize_dtensor(layer.lora_A[adapter].weight.data).float()
            b = materialize_dtensor(layer.lora_B[adapter].weight.data).float()
            joint.addmm_(b.to(joint.device), a.to(joint.device), alpha=float(layer.scaling[adapter]))
            adapters_folded += 1
    seed = fold_round.seed_for(step, name) if mode == fold_round.SR else None
    out = fold_round.to_bf16(torch, joint, mode, seed)
    record = _state["pushes"][-1]
    record["tensors"] += 1
    record["adapters"] += adapters_folded
    return out


@contextmanager
def push_step(step: int, names: dict[int, str] | None = None):
    """One push: the trainer step (and, once known, the parameter names) the folds inside are seeded with. Yields the
    push's record (step, mode, how many tensors and adapters were folded)."""
    before = (_state["step"], _state["names"])
    record = {"step": step, "mode": _state["mode"], "tensors": 0, "adapters": 0}
    _state["pushes"].append(record)
    _state["step"], _state["names"] = step, names
    try:
        yield record
    finally:
        _state["step"], _state["names"] = before


def install(mode: str) -> None:
    """Rebind the push's fold to ``folded_data`` with rounding ``mode``. Idempotent for the same mode."""
    import torch
    from halo.trainers.grpo.rollout import weight_push

    if mode not in fold_round.MODES:
        raise FoldPushRefusal(f"mode must be one of {fold_round.MODES}, got {mode!r}")
    if _state["mode"] is not None:
        if _state["mode"] != mode:
            raise FoldPushRefusal(f"already installed with mode {_state['mode']!r}; asked for {mode!r}")
        return
    check_pins()
    fold_round.self_check(torch, "cpu")
    stock_send, stock_sync = weight_push._send_dense_weights, weight_push.sync_trainer_weights

    def send_dense_weights(model, ep_layers, forwarder, folds):
        names = {id(param): name for name, param in weight_push._dense_params(model, ep_layers)}
        _state["names"] = names
        try:
            return stock_send(model, ep_layers, forwarder, folds)
        finally:
            _state["names"] = None

    def sync_trainer_weights(trainer, client, *, fold_adapters: bool = True, precision="bf16"):
        if not fold_adapters:  # the base alone goes out: nothing is folded, nothing to round
            return stock_sync(trainer, client, fold_adapters=fold_adapters, precision=precision)
        if precision != "bf16":
            raise FoldPushRefusal(f"rollout_weight_precision={precision!r}: this fold rounds to bf16 only")
        step = int(trainer.state.global_step)
        device = next(trainer.model.parameters()).device
        fold_round.self_check(torch, device)
        with push_step(step) as done:
            stock_sync(trainer, client, fold_adapters=fold_adapters, precision=precision)
        if getattr(trainer.accelerator, "is_main_process", True):
            print(f"fold_push: step {step} mode {mode} folded_tensors {done['tensors']} adapters {done['adapters']}",
                  flush=True)

    sync_trainer_weights.__wrapped__ = stock_sync
    send_dense_weights.__wrapped__ = stock_send
    weight_push._send_dense_weights = send_dense_weights
    weight_push.lora_folded_data = folded_data
    weight_push.sync_trainer_weights = sync_trainer_weights
    # A caller imported later from-imports the wrapper from weight_push; one imported already is rebound here.
    for module in CALLERS:
        caller = sys.modules.get(module)
        if caller is None:
            continue
        if getattr(caller, "sync_trainer_weights", None) is not stock_sync:
            raise FoldPushRefusal(f"{module} does not bind Halo's sync_trainer_weights; the push would skip the fold")
        caller.sync_trainer_weights = sync_trainer_weights
    _state["mode"] = mode
    _state["stock"] = (stock_send, stock_sync)
    print(f"fold_push: installed mode {mode} (joint fp32 fold, one rounding to bf16)", flush=True)


def install_from_env(env=None) -> str | None:
    """Install what the flags ask for; None and no change when neither is set."""
    mode = mode_from_env(env)
    if mode is not None:
        install(mode)
    return mode


def uninstall() -> None:
    """Put Halo's own functions back (tests)."""
    from halo.distributed.lora_fold import lora_folded_data
    from halo.trainers.grpo.rollout import weight_push

    if _state["mode"] is None:
        return
    stock_send, stock_sync = _state.pop("stock")
    weight_push._send_dense_weights = stock_send
    weight_push.lora_folded_data = lora_folded_data
    weight_push.sync_trainer_weights = stock_sync
    for module in CALLERS:
        if module in sys.modules:
            sys.modules[module].sync_trainer_weights = stock_sync
    _state.update(mode=None, step=None, names=None, pushes=[])
