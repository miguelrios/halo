"""The twin-margin-cpo objective (design note 0515 §2.1): the only new training code of the twin pilot.

A *twin* is one open half and its matched definite half at the same rotation: the same options in the same slots,
the same app, cue words and length, differing only in the decisive clause. Both halves of a twin are always in the
same step; the objective takes twins as units and refuses a batch whose halves disagree.

For a twin with letter slots ``u`` ("unclear", the open half's target) and ``d*`` (the definite half's target), and
``lp`` the model's full-vocabulary log-probability of each answer letter at the answer position:

- (i) margin, per half: ``softplus(gamma - beta * (lp[g] - max_{r != g} lp[r]))`` with g the half's target;
- (ii) twin: ``softplus(gamma_t - beta_t * delta)``, where
  ``delta = (lp_open[u] - lp_open[d*]) - (lp_def[u] - lp_def[d*])``;
- (iii) anchor, definite halves only: ``KL(p_ref || p_theta)`` over the K legal letters renormalized, ``p_ref`` the
  parent (CW) at the same rendering, which the trainer reads once from the same model with the adapter off.

The epoch objective is ``w_row * mean(i over the 2T rows) + w_twin * mean(ii) + w_kl * mean(iii over the T definite
halves) + w_ret * mean(retention row CE)``, each retention row's CE the mean over its completion tokens. Weights and
margins are review 0525a §4.1's: .40 / .30 / .10 / .20, beta = beta_t = 1, gamma = gamma_t = 1.5. Every mean
has a global denominator (the epoch's counts, not the step's), so the objective summed over any partition of the
twins and retention rows into steps is the epoch objective, and every twin weighs the same.

What each term does to the four nuisance directions is measured in ``test_twin_loss.py`` on a toy letter model,
not assumed.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

IGNORE = -100


@dataclass(frozen=True)
class LossCfg:
    beta: float = 1.0
    gamma: float = 1.5
    beta_t: float = 1.0
    gamma_t: float = 1.5
    w_row: float = 0.40
    w_twin: float = 0.30
    w_kl: float = 0.10
    w_ret: float = 0.20
    n_twins: int = 504
    n_ret: int = 30


def letter_logprobs(logits: torch.Tensor, letter_ids: torch.Tensor, letter_mask: torch.Tensor) -> torch.Tensor:
    """[N, V] answer-position logits -> [N, 4] full-vocabulary log-probabilities of each slot's letter token; a slot
    beyond the row's arity is -inf (never a competitor)."""
    lp = torch.log_softmax(logits, dim=-1).gather(-1, letter_ids)
    return lp.masked_fill(~letter_mask, float("-inf"))


def margin_term(lp: torch.Tensor, gold: torch.Tensor, beta: float, gamma: float) -> torch.Tensor:
    g = lp.gather(-1, gold[:, None])[:, 0]
    others = lp.scatter(-1, gold[:, None], float("-inf"))
    return F.softplus(gamma - beta * (g - others.max(dim=-1).values))


def twin_delta(lp_open: torch.Tensor, lp_def: torch.Tensor, u: torch.Tensor, dstar: torch.Tensor) -> torch.Tensor:
    def gap(lp):
        return lp.gather(-1, u[:, None])[:, 0] - lp.gather(-1, dstar[:, None])[:, 0]
    return gap(lp_open) - gap(lp_def)


def twin_term(lp_open, lp_def, u, dstar, beta_t: float, gamma_t: float, sign: torch.Tensor | None = None) -> torch.Tensor:
    """softplus(gamma_t - beta_t * sign * Delta); ``sign`` is the arm's supplied direction per twin (S: +1)."""
    d = twin_delta(lp_open, lp_def, u, dstar)
    return F.softplus(gamma_t - beta_t * (d if sign is None else sign.to(d.dtype) * d))


def kl_letters(ref_lp: torch.Tensor, lp: torch.Tensor, letter_mask: torch.Tensor) -> torch.Tensor:
    """KL(p_ref || p_theta) per row over the legal letters, each side renormalized over them."""
    lr = torch.log_softmax(ref_lp.masked_fill(~letter_mask, float("-inf")), dim=-1)
    lc = torch.log_softmax(lp.masked_fill(~letter_mask, float("-inf")), dim=-1)
    return (lr.exp() * (lr - lc)).masked_fill(~letter_mask, 0.0).sum(dim=-1)


def retention_ce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """[B, L, V] logits already aligned with [B, L] labels (IGNORE masks a position) -> each row's mean token CE."""
    tok = F.cross_entropy(logits.transpose(1, 2), labels, ignore_index=IGNORE, reduction="none")
    n = (labels != IGNORE).sum(dim=-1)
    if bool((n == 0).any()):
        raise ValueError("a retention row has no labelled token")
    return tok.sum(dim=-1) / n


def check_twins(b: dict) -> int:
    t = b["open_logits"].shape[0]
    for k in ("def_logits", "ref_def_lp", "letter_ids", "letter_mask", "u", "dstar"):
        if b[k].shape[0] != t:
            raise ValueError(f"twin batch: {k} has {b[k].shape[0]} rows, open halves {t}")
    arity = b["letter_mask"].sum(dim=-1)
    if bool((b["u"] == b["dstar"]).any()):
        raise ValueError("twin batch: a twin's open and definite targets are the same slot")
    if bool(((b["u"] >= arity) | (b["dstar"] >= arity) | (b["u"] < 0) | (b["dstar"] < 0)).any()):
        raise ValueError("twin batch: a target slot is outside the twin's arity")
    for k in ("sign", "row_open", "row_def"):  # an arm's own inputs (review 0525a §4.2), optional
        if k in b and b[k].shape != (t,):
            raise ValueError(f"twin batch: {k} has shape {tuple(b[k].shape)}, not ({t},)")
    if "sign" in b and not bool(((b["sign"] == 1) | (b["sign"] == -1)).all()):
        raise ValueError("twin batch: a sign is not +1 or -1")
    for k in ("row_open", "row_def"):
        if k in b and bool(((b[k] >= arity) | (b[k] < 0)).any()):
            raise ValueError(f"twin batch: a {k} target is outside the twin's arity")
    return t


def twin_objective(b: dict, cfg: LossCfg, ret_logits: torch.Tensor | None = None,
                   ret_labels: torch.Tensor | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """This step's share of the epoch objective, and each term's share (already weighted)."""
    check_twins(b)
    lp_o = letter_logprobs(b["open_logits"], b["letter_ids"], b["letter_mask"])
    lp_d = letter_logprobs(b["def_logits"], b["letter_ids"], b["letter_mask"])
    row_o, row_d = b.get("row_open", b["u"]), b.get("row_def", b["dstar"])
    rows = torch.cat([margin_term(lp_o, row_o, cfg.beta, cfg.gamma), margin_term(lp_d, row_d, cfg.beta, cfg.gamma)])
    tw = twin_term(lp_o, lp_d, b["u"], b["dstar"], cfg.beta_t, cfg.gamma_t, b.get("sign"))
    parts = {
        "margin": cfg.w_row / (2 * cfg.n_twins) * rows.sum(),
        "twin": cfg.w_twin / cfg.n_twins * tw.sum(),
        "kl": cfg.w_kl / cfg.n_twins * kl_letters(b["ref_def_lp"], lp_d, b["letter_mask"]).sum(),
    }
    if ret_logits is not None and ret_logits.shape[0]:
        parts["retention"] = cfg.w_ret / cfg.n_ret * retention_ce(ret_logits, ret_labels).sum()
    else:
        parts["retention"] = lp_o.new_zeros(())
    return sum(parts.values()), parts
