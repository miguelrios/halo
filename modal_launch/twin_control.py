"""The matched control C's training targets, review 0525a §4 item 2 (rule ``recipe/qwen3.8-27b/twin/v1.rule.md``):

- **Row labels** are drawn from frozen CW: each half's legal-letter masses, renormalized over its K legal letters,
  sampled with the half's own pinned uniform (witness's ``draw_letter``, letter order).
- **Direction**, once per base pair: the two halves are put in an order fixed by their IDs' hashes (never by which
  is open); CW's contrast at rotation r is ``[l_u - l_d*](first) - [l_u - l_d*](second)``; the pair's direction is
  +1 with probability sigmoid(mean over rotations of the contrast), from the pair's pinned uniform, and the same
  direction is used at every rotation.
- The twin loss multiplies Delta = [l_u - l_d*](open) - [l_u - l_d*](def) by the arm's sign. In the open/definite
  frame C's sign is the pair direction times +1 if the open half is first, else -1; S's sign is +1.

Inputs are the twins (``twin_train.build_twins``) and CW's per-half letter log-probabilities (full-vocabulary
log-softmax at the letter ids, as the trainer reads them; -inf past the arity). The draw never reads which half is
open or either half's gold. ``check_control`` recomputes the draw from the bound masses and refuses anything else,
including a C built with the true orientation or gold labels. Stdlib only.
"""
from __future__ import annotations

import hashlib
import json
import math

import witness_pilot as wp

VERSION = "twin-v1"
LETTERS = "ABCD"


class ControlRefused(ValueError):
    pass


def uniform(seed: int, *parts: str) -> float:
    h = hashlib.sha256("|".join((VERSION, str(seed)) + parts).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2.0 ** 64


def base_id(half_id: str) -> str:
    return half_id.rsplit("/", 1)[0]


def id_order(x: str, y: str) -> tuple[str, str]:
    """The two halves of a twin in the order of their base IDs' sha256 (rotation dropped, so one order per pair)."""
    kx, ky = (hashlib.sha256(f"{VERSION}|order|{base_id(h)}".encode()).hexdigest() for h in (x, y))
    if kx == ky:
        raise ControlRefused(f"halves {x} and {y} share a base id")
    return (x, y) if kx < ky else (y, x)


def lp_digest(cw_lp: dict[str, list[float]]) -> str:
    body = {k: [None if math.isinf(v) else v for v in xs] for k, xs in sorted(cw_lp.items())}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _legal(cw_lp: dict, half: str, arity: int) -> list[float]:
    if half not in cw_lp:
        raise ControlRefused(f"no CW masses for {half}")
    x = cw_lp[half][:arity]
    if len(x) != arity or not all(math.isfinite(v) for v in x):
        raise ControlRefused(f"CW masses for {half} are not {arity} finite log-probabilities: {cw_lp[half]!r}")
    return x


def _gap(x: list[float], u: int, d: int) -> float:
    return x[u] - x[d]


def control_targets(twins: list[dict], cw_lp: dict[str, list[float]], seed: int) -> dict:
    by_pair: dict[str, list[dict]] = {}
    for t in twins:
        by_pair.setdefault(t["pair"], []).append(t)
    row_label, sign, direction, contrast, prob, first = {}, {}, {}, {}, {}, {}
    for pair, ts in sorted(by_pair.items()):
        ts = sorted(ts, key=lambda t: t["rotation"])
        cs = []
        for t in ts:
            a, b = id_order(t["open"], t["def"])
            cs.append(_gap(_legal(cw_lp, a, t["arity"]), t["u"], t["d"]) - _gap(_legal(cw_lp, b, t["arity"]), t["u"], t["d"]))
        firsts = {base_id(id_order(t["open"], t["def"])[0]) for t in ts}
        if len(firsts) != 1:
            raise ControlRefused(f"{pair}: the id order differs across rotations")
        first[pair] = firsts.pop()
        contrast[pair] = sum(cs) / len(cs)
        prob[pair] = 1.0 / (1.0 + math.exp(-contrast[pair]))
        direction[pair] = 1 if uniform(seed, "direction", pair) < prob[pair] else -1
        for t in ts:
            sign[t["id"]] = direction[pair] * (1 if base_id(t["open"]) == first[pair] else -1)
            for half in ("open", "def"):
                x = _legal(cw_lp, t[half], t["arity"])
                m = max(x)
                z = sum(math.exp(v - m) for v in x)
                p = {LETTERS[j]: math.exp(v - m) / z for j, v in enumerate(x)}
                row_label[t[half]] = LETTERS.index(wp.draw_letter(p, list(LETTERS[:t["arity"]]),
                                                                  uniform(seed, "label", t[half])))
    out = {"version": VERSION, "seed": seed, "cw_lp_sha256": lp_digest(cw_lp), "pair_first": first,
           "pair_contrast": contrast, "pair_p": prob, "pair_direction": direction, "sign": sign, "row_label": row_label}
    out["sha256"] = hashlib.sha256(json.dumps({k: out[k] for k in ("seed", "cw_lp_sha256", "pair_direction", "sign",
                                                                   "row_label")}, sort_keys=True).encode()).hexdigest()
    return out


def control_problems(twins: list[dict], cw_lp: dict[str, list[float]], seed: int, supplied: dict) -> list[str]:
    """Everything in ``supplied`` that is not the pinned draw from these masses under this seed."""
    want = control_targets(twins, cw_lp, seed)
    p = []
    for k in ("seed", "cw_lp_sha256", "pair_direction", "sign", "row_label"):
        got = supplied.get(k)
        if got != want[k]:
            if isinstance(want[k], dict) and isinstance(got, dict):
                bad = sorted(x for x in set(want[k]) | set(got) if want[k].get(x) != got.get(x))
                p.append(f"{k}: {len(bad)} of {len(want[k])} differ from the pinned draw, e.g. {bad[0]}")
            else:
                p.append(f"{k}: {got!r} is not the pinned draw's {want[k]!r}")
    return p


def check_control(twins: list[dict], cw_lp: dict[str, list[float]], seed: int, supplied: dict) -> dict:
    p = control_problems(twins, cw_lp, seed, supplied)
    if p:
        raise ControlRefused("; ".join(p))
    return supplied
