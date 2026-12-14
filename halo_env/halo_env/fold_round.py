"""One rounding of an fp32 tensor to bf16, for the rollout weight push: round to nearest even (the control), or
stochastic rounding that keeps a delta smaller than half a bf16 step in expectation.

A LoRA fold pushed to the rollout engine is ``bf16(W + delta)``. Under round-to-nearest every entry whose delta is
under half a step of ``W`` comes back as ``W``: the engine then samples from the base. Stochastic rounding picks one of
the two bf16 neighbours of ``x`` with probability proportional to closeness, so ``E[round(x)] = x`` and a small delta
reaches the engine as a rate of one-step moves.

The draws are a pure function of (seed, flat element index): a splitmix64 counter hash in int64 arithmetic. They do not
depend on the device, the rank, the sharding or how many tensors were rounded before, so every rank and every re-run of
a step rounds the same way. ``seed_for(step, name)`` gives one independent stream per pushed tensor per step.

bf16 is the top 16 bits of fp32, so rounding works on the bit pattern: add a uniform 16-bit draw to the fp32 bits and
drop the low 16. Floats are sign-magnitude, so this rounds the magnitude up with probability (low bits / 65536); the
carry crosses mantissa and exponent correctly at a power of two, and the scheme is symmetric in sign. A value bf16
holds exactly has zero low bits and never moves.

What it costs. Stochastic rounding is unbiased, but each push moves a share of the entries by a whole bf16 step: weight
noise of about 1/sqrt(p) times the delta's norm when the delta is a fraction p of a step. Round to nearest errs less
per entry, all in the direction that cancels the delta. Measured on a random tiny model (2 layers, hidden 512, LoRA r=2
on q/v, bf16, 288 probe tokens; "kept" is drift.py's effect_kept, 1 - mean|folded - unmerged| / mean|unmerged - base|
on target logprobs):

    delta zeroed by RNE | adapter effect | RNE kept | SR kept, one push | SR kept, mean logprob of 32 pushes
    0.975               | 6.6e-5 nats    | 0.03     | -4.1 to -4.9      | 0.18
    0.46                | 2.2e-3 nats    | 0.67     | 0.41 to 0.46      | 0.90
    0.16                | 8.8e-3 nats    | 0.90     | 0.83 to 0.86      | 0.98

So on that model one stochastic push is further from the trainer's policy than the control at every delta size, and
only the mean over pushes is closer. A trained adapter on a large model may sit well above this noise floor or not;
that is for a drift readout on real checkpoints to say (drift.py --fold-each --fold-round sr), not for this table.
"""

from __future__ import annotations

import hashlib

RNE = "rne"
SR = "sr"
MODES = (RNE, SR)

_MASK64 = (1 << 64) - 1
_GAMMA, _M1, _M2 = 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB
_CHUNK = 1 << 22


def _signed(u: int) -> int:
    """A 64-bit pattern as the int64 torch holds."""
    u &= _MASK64
    return u - (1 << 64) if u >> 63 else u


def seed_for(step: int, name: str) -> int:
    """The stream for tensor ``name`` at trainer step ``step``: 64 bits of sha256, the same in every process."""
    if type(step) is not int or step < 0:
        raise ValueError(f"fold_round.seed_for: step must be a non-negative int, got {step!r}")
    digest = hashlib.sha256(f"halo_env.fold_round/v1\0{step}\0{name}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def draw_reference(seed: int, index: int) -> int:
    """The 16-bit draw for one element, in plain Python integers: what ``draws`` must equal on any device."""
    z = (index * _GAMMA + seed) & _MASK64
    z = ((z ^ (z >> 30)) * _M1) & _MASK64
    z = ((z ^ (z >> 27)) * _M2) & _MASK64
    z ^= z >> 31
    return z >> 48


def draws(torch, n: int, seed: int, device, start: int = 0):
    """``n`` draws in [0, 65536) for flat indices ``start .. start+n-1``, as int32 on ``device``."""

    def lsr(z, k: int):  # int64 >> is arithmetic; mask the sign extension away
        return (z >> k) & ((1 << (64 - k)) - 1)

    z = torch.arange(start, start + n, dtype=torch.int64, device=device) * _signed(_GAMMA) + _signed(seed)
    z = (z ^ lsr(z, 30)) * _signed(_M1)
    z = (z ^ lsr(z, 27)) * _signed(_M2)
    z = z ^ lsr(z, 31)
    return lsr(z, 48).to(torch.int32)


def self_check(torch, device) -> None:
    """Refuse a device whose int64 arithmetic does not reproduce the reference draws (wrapping multiply, shifts)."""
    seed = seed_for(3, "fold_round.self_check")
    start = (1 << 33) - 8  # crosses an index above 2**32
    got = draws(torch, 64, seed, device, start=start).tolist()
    want = [draw_reference(seed, start + i) for i in range(64)]
    if got != want:
        raise RuntimeError(f"fold_round: draws on {device} differ from the reference; refusing to round with them")


def to_bf16(torch, x, mode: str, seed: int | None = None):
    """``x`` (fp32) rounded once to bf16. ``mode`` is ``"rne"`` (torch's cast, round to nearest even) or ``"sr"``
    (stochastic, needs ``seed``). Non-finite entries pass through; a finite entry never becomes infinite under ``sr``.
    """
    if mode not in MODES:
        raise ValueError(f"fold_round.to_bf16: mode must be one of {MODES}, got {mode!r}")
    if x.dtype != torch.float32:
        raise TypeError(f"fold_round.to_bf16: needs an fp32 tensor (the joint fold), got {x.dtype}")
    if mode == RNE:
        return x.to(torch.bfloat16)
    if seed is None:
        raise ValueError("fold_round.to_bf16: stochastic rounding needs a seed (seed_for(step, name))")
    out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    flat_in, flat_out = x.reshape(-1), out.view(-1)
    for s in range(0, flat_in.numel(), _CHUNK):
        chunk = flat_in[s : s + _CHUNK]
        bits = chunk.contiguous().view(torch.int32)
        down = bits & -65536  # the bf16 neighbour toward zero
        up = (bits + draws(torch, chunk.numel(), seed, x.device, start=s)) & -65536
        up_f = up.view(torch.float32)
        # Not past the largest finite bf16, and nothing for inf or nan (their bits must not move).
        keep = torch.isfinite(chunk) & torch.isfinite(up_f)
        picked = torch.where(keep, up_f, torch.where(torch.isfinite(chunk), down.view(torch.float32), chunk))
        flat_out[s : s + _CHUNK] = picked.to(torch.bfloat16)  # exact: the low 16 bits are zero
    return out
