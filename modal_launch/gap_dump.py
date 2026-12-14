#!/usr/bin/env python
"""Per-step dump of the tokens where the trainer's and vLLM's log-probs disagree most (lead E-BAKE9).

    torchrun --nproc_per_node=2 gap_dump.py <training script> <its args...>

Installs two read-only hooks, then runs the script as ``__main__``. Each train step, each rank prints one line,
``GAPDUMP {json}``, with its top-K tokens by |trainer - vLLM| log-prob over the loss-mask tokens: token id and text,
row, position in the completion, both log-probs, the row's advantage, and three tokens of left context. Halo only
reduces the gap to a mean and max, so the token behind a max is otherwise lost.

- Online GRPO (TRL's path): wraps ``trl.GRPOTrainer._generate_and_score_completions`` and reads its output, which
  holds ``old_per_token_logps`` and ``sampling_per_token_logps`` when the vLLM IS correction is on. The advantage is
  TRL's group-relative one, before Halo's post-processing (std floor, degenerate drop, token mass).
- Environmental GRPO: ``StepBatchMixin._score_step`` keeps the step's rows; ``_apply_breaker_and_record_metrics``
  supplies the recompute log-probs, the loss mask and the final per-row advantages, all in the same row order.

The hooks never change a tensor the trainer uses, and a hook that fails logs ``GAPDUMP_ERROR`` and returns the
original result.
"""

from __future__ import annotations

import json
import os
import runpy
import sys
from pathlib import Path

TOP_K = int(os.environ.get("GAPDUMP_TOP_K", "5"))


def _emit(line: str) -> None:
    """One record, one write(2): ranks share stdout, and print() can split a line across writes, which interleaved
    two ranks' step records in the Qwen smoke 012126. Records stay well under PIPE_BUF (4096 bytes)."""
    os.write(1, (line + "\n").encode("utf-8", "replace"))


def _rank() -> int:
    return int(os.environ.get("RANK", "0"))


def _decode(trainer, ids) -> list[str]:
    tok = getattr(trainer, "processing_class", None)
    tok = getattr(tok, "tokenizer", tok)
    if tok is None:
        return ["?"] * len(ids)
    return [tok.decode([int(i)]) for i in ids]


_IS_KNOBS = ("importance_sampling_level", "vllm_importance_sampling_correction", "vllm_importance_sampling_mode",
             "vllm_importance_sampling_clip_min", "vllm_importance_sampling_clip_max", "loss_type", "epsilon",
             "epsilon_high", "train_on_sampled_tokens", "isr_geo_band_min", "isr_geo_band_max", "isr_veto_min",
             "isr_opsm_delta", "loss_forward_importance_weights")
_echoed = False


def _echo_is_args(trainer, path: str) -> None:
    """Once per rank-0 process: the importance-sampling knobs the trainer actually holds."""
    global _echoed
    if _echoed or _rank() != 0:
        return
    _echoed = True
    args = getattr(trainer, "args", None)
    found = {k: getattr(args, k) for k in _IS_KNOBS if hasattr(args, k)}
    found["trainer_class"] = type(trainer).__name__
    found["is_correction_active"] = getattr(trainer, "_is_correction", None)
    _emit("GAPDUMP_ARGS " + json.dumps({"path": path, **found}, default=str))


def _dump(trainer, path: str, completion_ids, trainer_logps, engine_logps, mask, advantages) -> None:
    import torch

    _echo_is_args(trainer, path)

    step = int(getattr(getattr(trainer, "state", None), "global_step", -1))
    if trainer_logps is None or engine_logps is None:
        _emit("GAPDUMP " + json.dumps({"path": path, "step": step, "rank": _rank(), "skipped": "no recompute or engine log-probs"}))
        return
    gap = (trainer_logps.float() - engine_logps.float()).abs()
    valid = mask.bool() & ~gap.isnan()
    flat = torch.where(valid, gap, torch.full_like(gap, -1.0)).flatten()
    k = min(TOP_K, int(valid.sum().item()))
    top = []
    if k > 0:
        vals, idx = flat.topk(k)
        width = gap.size(1)
        for v, i in zip(vals.tolist(), idx.tolist(), strict=True):
            r, t = divmod(i, width)
            adv = advantages[r] if advantages.dim() == 1 else advantages[r, min(t, advantages.size(1) - 1)]
            ctx = completion_ids[r, max(0, t - 3):t].tolist()
            tid = int(completion_ids[r, t])
            top.append({
                "row": r, "pos": t, "token_id": tid, "token": _decode(trainer, [tid])[0],
                "left_context": "".join(_decode(trainer, ctx)),
                "trainer_logp": round(float(trainer_logps[r, t]), 4), "vllm_logp": round(float(engine_logps[r, t]), 4),
                "gap": round(v, 4), "advantage": round(float(adv), 4),
            })
    rec = {"path": path, "step": step, "rank": _rank(), "tokens": int(valid.sum().item()),
           "gap_mean": round(float(gap[valid].mean()), 5) if valid.any() else None, "top": top}
    _emit("GAPDUMP " + json.dumps(rec, ensure_ascii=False))


def _guarded(fn):
    def run(*args, **kwargs):
        try:
            fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001 - a dump must never stop training
            _emit("GAPDUMP_ERROR " + json.dumps({"rank": _rank(), "error": repr(e)[:400]}))
    return run


def install() -> None:
    from trl.trainer.grpo_trainer import GRPOTrainer

    original = GRPOTrainer._generate_and_score_completions

    def online(self, inputs):
        out = original(self, inputs)
        if getattr(self.model, "training", False):
            _guarded(lambda: _dump(self, "online", out["completion_ids"], out.get("old_per_token_logps"),
                                   out.get("sampling_per_token_logps"), out["completion_mask"], out["advantages"]))()
        return out

    GRPOTrainer._generate_and_score_completions = online

    try:
        from halo.trainers.grpo.environmental.step_batch import StepBatchMixin
    except ImportError:
        return
    score_step, breaker = StepBatchMixin._score_step, StepBatchMixin._apply_breaker_and_record_metrics

    def kept_score_step(self, step, *args, **kwargs):
        scores = score_step(self, step, *args, **kwargs)
        self._gapdump_rows = (step, scores)
        return scores

    def dumped_breaker(self, *args, **kwargs):
        advantages = breaker(self, *args, **kwargs)
        mode = kwargs.get("mode", args[-1] if args else None)
        kept = getattr(self, "_gapdump_rows", None)
        if mode == "train" and kept is not None:
            step, scores = kept
            loss_mask = kwargs.get("loss_mask", args[5] if len(args) > 5 else step.tool_mask)
            _guarded(_dump)(self, "environmental", step.completion_ids, scores.recompute_logps, step.sampling_logps,
                            loss_mask, advantages)
        self._gapdump_rows = None
        return advantages

    StepBatchMixin._score_step = kept_score_step
    StepBatchMixin._apply_breaker_and_record_metrics = dumped_breaker


if __name__ == "__main__":
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    sys.path[0] = str(Path(script).resolve().parent)
    install()
    runpy.run_path(script, run_name="__main__")
