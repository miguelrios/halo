"""The EXACT-BRIER-CAL objective (neon-push-0125n.md §2.4, lead 12-06): an exact proper scoring rule on the judge's
one-token answer, the only new training code of the shot. Everything else is the twin trainer's.

The judge (bridge/agentrun_bridge/openai.py) asks with ``max_tokens`` 1 at temperature 0 and reads each label's mass
from the first token, renormalized over the labels. So the decision is the softmax over the legal letters at the one
answer position, and a loss on that softmax is the decision's loss, with no sampling.

An *item* is one train-world judge question, asked under every rotation of its options (``rot`` 0..R-1): row ``(i, r)``
shows option ``perm[i, r, s]`` in letter slot ``s``. Its target ``y`` is over options (gold option one-hot for a clear
item, the ``unclear`` option one-hot for an ambiguous one), the same in every rotation; the row's letter-space target
is ``y`` read through ``perm``. Terms, each over an item's rotations:

- (i) Brier: ``sum_s (p[s] - y_letter[s])^2`` with ``p`` the legal-letter softmax, mean over the item's rotations;
- (ii) definite anchor, clear items only: ``KL(p_ref || p_theta)`` over the legal letters, ``p_ref`` the parent (DOSE3)
  at the same rendering, read once from the same model with the adapter off;
- (iii) rotation consistency: each rotation's distribution mapped back to option space, ``mean_r KL(q_r || q_{r+1})``
  cyclically (for two rotations, the mean of both directions);
- (iv) retention CE over replay and script rows, each row's mean over its completion tokens.

``objective = w_brier * mean(i) + w_kl * mean(ii over clear items) + w_rot * mean(iii) + w_ret * mean(iv)``, the
weights §2.4's (1, 1.0, 0.25, 0.5), and every mean with a global denominator (the epoch's item and row counts), so the
sum over any partition of whole items into steps is the epoch objective.

Why every rotation: with the item asked under all R cyclic rotations, a pure letter offset (a bias ``b[s]`` added to
slot ``s``'s logit whatever the content) has zero gradient in (i) at ``b = 0`` for any content model: each slot shows
each option once, so the offset's gradient is the sum of the option-space gradient's components, and a softmax's
logit gradients sum to zero. With fewer rotations the sum is not zero, and the fit can lower the loss by preferring a
letter. ``test_brier_loss.py`` checks both.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from twin_loss import IGNORE, retention_ce  # noqa: F401 - the twin trainer's retention CE, unchanged


@dataclass(frozen=True)
class BrierCfg:
    w_brier: float = 1.0
    w_kl: float = 1.0
    w_rot: float = 0.25
    w_ret: float = 0.5
    n_items: int = 800
    n_clear: int = 400
    n_ret: int = 310
    # Which clear items the KL anchor (term ii) covers. "clear" is BA4's: every clear item. "clear & anchor" (HARD-CLEAR)
    # leaves out the clear items whose row says ``anchor: false``; their Brier and rotation terms and every denominator
    # stay as they are. A row without the field is anchored.
    anchor_mask: str = "clear"
    # When True (Jev multi-primitive calibration), allow fixed-label items (noul yes/no, ordinal score 0..K-1) with
    # R=1 and identity perm=[0..arity-1] alongside rotated choice/pick items (R==arity). Default False preserves
    # BA4's strict R==arity invariant verbatim.
    allow_fixed_labels: bool = False


def legal_softmax(logits: torch.Tensor, letter_ids: torch.Tensor, letter_mask: torch.Tensor) -> torch.Tensor:
    """[N, V] answer-position logits -> [N, S] probabilities over each row's legal letter tokens (the judge's
    renormalized label mass); a slot beyond the row's arity is 0."""
    z = logits.gather(-1, letter_ids).masked_fill(~letter_mask, float("-inf"))
    return torch.softmax(z, dim=-1).masked_fill(~letter_mask, 0.0)


def to_letters(y_opt: torch.Tensor, perm: torch.Tensor, letter_mask: torch.Tensor) -> torch.Tensor:
    """Option-space [N, S] targets read through each row's slot -> option map ``perm`` [N, S]."""
    return y_opt.gather(-1, perm.clamp(min=0)).masked_fill(~letter_mask, 0.0)


def to_options(p: torch.Tensor, perm: torch.Tensor, letter_mask: torch.Tensor) -> torch.Tensor:
    """Letter-space [N, S] probabilities -> option space (slot s's mass to option perm[s])."""
    out = torch.zeros_like(p)
    return out.scatter_add(-1, perm.clamp(min=0), p.masked_fill(~letter_mask, 0.0))


def check_items(b: dict, *, allow_fixed_labels: bool = False) -> tuple[int, int]:
    """Rows come as whole items: [I, R, ...] tensors, every rotation of an item in the same step, each row's perm a
    permutation of its arity, and the item's R rotations putting every option in every slot exactly once
    (``R == arity``, cyclic) — or, when ``allow_fixed_labels=True``, fixed-label items (noul/score) with ``R == 1``
    and identity ``perm == [0, ..., arity-1]``."""
    i, r = b["perm"].shape[:2]
    for k in ("logits", "letter_ids", "letter_mask", "perm"):
        if b[k].shape[:2] != (i, r):
            raise ValueError(f"brier batch: {k} has leading shape {tuple(b[k].shape[:2])}, not ({i}, {r})")
    if b["y"].shape != b["perm"].shape[:1] + b["perm"].shape[2:]:
        raise ValueError(f"brier batch: y has shape {tuple(b['y'].shape)}, not [I, S]")
    arity = b["letter_mask"].sum(dim=-1)
    if bool((arity != arity[:, :1]).any()):
        raise ValueError("brier batch: an item's rotations differ in arity")
    fixed = allow_fixed_labels and r == 1
    if fixed:
        if bool((arity[:, 0] < 2).any()):
            raise ValueError("brier batch: fixed-label item must have arity >= 2")
    elif bool((arity[:, 0] != r).any()):
        raise ValueError(f"brier batch: an item has arity other than its {r} rotations (every option in every slot once)")
    s = b["perm"].shape[-1]
    slots = torch.arange(s, device=b["perm"].device)  # the batch's device (a CPU arange killed launch 031159)
    legal = slots[None, None, :] < arity[..., None]
    if bool(((b["perm"] < 0) & legal).any() or ((b["perm"] >= arity[..., None]) & legal).any()):
        raise ValueError("brier batch: a perm entry is outside the row's arity")
    for x in range(i):
        a = int(arity[x, 0])
        seen = b["perm"][x, :, :a]
        if fixed:
            if seen[0].tolist() != list(range(a)):
                raise ValueError(f"brier batch: fixed-label item {x} perm must be identity 0..{a - 1}")
        else:
            if any(sorted(row.tolist()) != list(range(a)) for row in seen):
                raise ValueError(f"brier batch: item {x} has a perm that is not a permutation of its {a} options")
            if any(sorted(col.tolist()) != list(range(a)) for col in seen.T):
                raise ValueError(f"brier batch: item {x}'s rotations do not put every option in every slot once")
    y = b["y"].masked_fill(~legal[:, 0], 0.0)
    if bool(((y.sum(-1) - 1).abs() > 1e-5).any()) or bool((b["y"] < 0).any()):
        raise ValueError("brier batch: an item's target is not a distribution over its options")
    if "clear" in b and b["clear"].shape != (i,):
        raise ValueError(f"brier batch: clear has shape {tuple(b['clear'].shape)}, not ({i},)")
    return i, r


ANCHOR_MASKS = ("clear", "clear & anchor")


def brier_terms(b: dict, anchor_mask: str = "clear", *, allow_fixed_labels: bool = False) -> dict[str, torch.Tensor]:
    """Per-item terms (unweighted): brier [I], kl [I] (0 for an ambiguous item, and for an unanchored one under the
    "clear & anchor" mask), rot [I]."""
    if anchor_mask not in ANCHOR_MASKS:
        raise ValueError(f"anchor_mask {anchor_mask!r} is not one of {ANCHOR_MASKS}")
    i, r = check_items(b, allow_fixed_labels=allow_fixed_labels)
    if "anchor" in b and b["anchor"].shape != (i,):
        raise ValueError(f"brier batch: anchor has shape {tuple(b['anchor'].shape)}, not ({i},)")
    n, s = i * r, b["perm"].shape[-1]
    mask = b["letter_mask"].reshape(n, s)
    perm = b["perm"].reshape(n, s)
    p = legal_softmax(b["logits"].reshape(n, -1), b["letter_ids"].reshape(n, s), mask)
    y_opt = b["y"][:, None, :].expand(i, r, s).reshape(n, s)
    y = to_letters(y_opt, perm, mask)
    brier = ((p - y) ** 2).sum(-1).reshape(i, r).mean(-1)
    out = {"brier": brier}
    eps = 1e-12
    if "ref_p" in b:
        ref = b["ref_p"].reshape(n, s)
        kl = (ref * ((ref + eps).log() - (p + eps).log())).masked_fill(~mask, 0.0).sum(-1).reshape(i, r).mean(-1)
        keep = b["clear"] & b["anchor"] if anchor_mask == "clear & anchor" and "anchor" in b else b["clear"]
        out["kl"] = kl * keep.to(kl.dtype)
    q = to_options(p, perm, mask).reshape(i, r, s)
    q_next = q.roll(-1, dims=1)
    rot = (q * ((q + eps).log() - (q_next + eps).log())).sum(-1).mean(-1) if r > 1 else q.new_zeros(i)
    out["rot"] = rot
    return out


def brier_objective(b: dict, cfg: BrierCfg, ret_logits: torch.Tensor | None = None,
                    ret_labels: torch.Tensor | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """This step's share of the epoch objective, and each term's share (already weighted)."""
    t = brier_terms(b, cfg.anchor_mask, allow_fixed_labels=cfg.allow_fixed_labels)
    parts = {"brier": cfg.w_brier / cfg.n_items * t["brier"].sum(),
             "rot": cfg.w_rot / cfg.n_items * t["rot"].sum(),
             "kl": cfg.w_kl / cfg.n_clear * t["kl"].sum() if "kl" in t else t["brier"].new_zeros(())}
    if ret_logits is not None and ret_logits.shape[0]:
        parts["retention"] = cfg.w_ret / cfg.n_ret * retention_ce(ret_logits, ret_labels).sum()
    else:
        parts["retention"] = t["brier"].new_zeros(())
    return sum(parts.values()), parts
