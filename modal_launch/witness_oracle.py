"""The rule's bias-invariant counts and its evidence-free comparators (CPU, numpy), on complete letter masses.

A *half* is one check row scored under every cyclic rotation of its options. For each rotation the scorer gives the
log-probability of every displayed letter (complete: read from the full vocabulary at the answer position under the
pinned token convention). Renormalizing over the displayed letters subtracts one constant per rotation, which changes
no comparison and no margin, so the raw letter log-probabilities are used as they are.

- **All-rotations count** (clauses 1-3): a half is solved when, in every rotation, the gold option's mass is strictly
  greater than every rival's (a tie is not solved).
- **Margin count** (conjunct 8): for each rival, gold minus rival within each rotation, averaged over the rotations; a
  half is margin-solved when every averaged margin is strictly positive. Constant additive log-letter offsets cancel.
- **The oracle** (conjuncts 9 and 10): CW's masses through a fixed postprocessor, chosen per arity, on the check pairs
  themselves, to maximize each count separately. The family is, in order of application:
  1. an additive logit ``beta`` on one semantic option of every row and rotation (conjunct 10's family: the option
     named "unclear", or the longest displayed option by characters with ties to the earliest displayed), beta in
     {0, .05, ..., 3.00};
  2. additive log offsets per displayed letter, delta_A = 0 and every other letter in [-2, 2], step .05 for three
     options and .10 for four;
  3. softmax over the displayed options;
  4. a mixture (1 - lam) p + lam e_k toward one displayed letter k, lam in {0, .05, ..., .50}.
  Conjunct 9's family is beta = 0. Each pair's halves share an arity, so the best choice for the panel is the best
  choice per arity, summed (both arities' parameters are free).

The search is exact on the pinned grid. It uses three identities, each tested against a direct evaluation:
- with ``q`` the post-softmax masses and ``c = lam / (1 - lam)``, a rotation keeps gold strictly first iff
  ``q_g - q_s > -c`` for the rival sitting where gold is at k's slot, ``q_g - q_s > c`` when the rival sits at k, and
  ``q_g - q_s > 0`` otherwise;
- under cyclic rotations every option sits in every slot once, so the letter offsets cancel in every averaged margin;
  the mixture changes only the log-mass of the option at k's slot, so with ``K`` the offset-free summed margin,
  ``Q_j`` option j's mass in the rotation that puts it at k, the averaged margin is positive iff
  ``Q_g Q_o (1 - e^-K) + c (Q_o - e^-K Q_g) > 0``;
- each condition is linear in ``c``, so the set of mixture weights that solve a half is an interval, and a pair's
  is the intersection of its halves'.
"""
from __future__ import annotations

import os

import numpy as np

BETAS = tuple(round(i * 0.05, 2) for i in range(61))  # 0 .. 3.00
LAMS = tuple(round(i * 0.05, 2) for i in range(11))  # 0 .. .50
OFFSET_STEP = {3: 0.05, 4: 0.10}
OFFSET_MAX = 2.0
FAMILIES = ("unclear", "longest")
CHUNK = 3000


class OracleRefused(ValueError):
    pass


def offset_axis(arity: int) -> np.ndarray:
    n = int(round(OFFSET_MAX / OFFSET_STEP[arity]))
    return np.array([round(i * OFFSET_STEP[arity], 2) for i in range(-n, n + 1)], dtype=np.float64)


def offset_grid(arity: int, axis: np.ndarray | None = None) -> np.ndarray:
    """Every delta on the pinned grid, delta_A = 0, in lexicographic order of (delta_B, delta_C, ...)."""
    ax = offset_axis(arity) if axis is None else np.asarray(axis, dtype=np.float64)
    mesh = np.stack(np.meshgrid(*([ax] * (arity - 1)), indexing="ij"), -1).reshape(-1, arity - 1)
    return np.concatenate([np.zeros((mesh.shape[0], 1)), mesh], 1)


# ---------------------------------------------------------------------------------------------------- halves


def half_arrays(halves: list[dict]) -> dict:
    """Stack halves of one arity. Each half: ``ell`` [rotation][slot] log masses (renormalized over the displayed
    letters), ``opt`` [rotation][slot] semantic option index, ``gold`` option index, ``unclear`` option index or None,
    ``longest`` [rotation] option index. Refuses unless every option sits in every slot exactly once."""
    a = len(halves[0]["ell"])
    ell = np.array([h["ell"] for h in halves], dtype=np.float64)
    opt = np.array([h["opt"] for h in halves], dtype=np.int64)
    if ell.shape[1:] != (a, a) or opt.shape[1:] != (a, a) or not np.all(np.isfinite(ell)):
        raise OracleRefused("halves are not complete square rotation tables")
    for i in range(len(halves)):
        for o in range(a):
            if sorted(np.nonzero(opt[i] == o)[1].tolist()) != list(range(a)):
                raise OracleRefused(f"half {i}: option {o} does not visit every slot exactly once")
    gold = np.array([h["gold"] for h in halves], dtype=np.int64)
    targets = {"unclear": np.array([[-1 if h["unclear"] is None else h["unclear"]] * a for h in halves], dtype=np.int64),
               "longest": np.array([h["longest"] for h in halves], dtype=np.int64)}
    return {"a": a, "ell": ell, "opt": opt, "gold": gold, "targets": targets}


def _slot_of(opt: np.ndarray, which: np.ndarray) -> np.ndarray:
    """[h, r] slot holding option ``which[h]``."""
    return np.argmax(opt == which[:, None, None], axis=2)


# ---------------------------------------------------------------------------------------------------- direct


def transform(ell: np.ndarray, opt: np.ndarray, target: np.ndarray, beta: float, delta: np.ndarray, lam: float,
              k: int) -> np.ndarray:
    """The postprocessor applied directly: [h, r, s] probabilities."""
    x = ell + beta * (opt == target[:, :, None]) + delta[None, None, :]
    x = x - x.max(axis=2, keepdims=True)
    q = np.exp(x)
    q = q / q.sum(axis=2, keepdims=True)
    if lam:
        q = (1 - lam) * q
        q[:, :, k] += lam
    return q


def solved_direct(p: np.ndarray, opt: np.ndarray, gold: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[h] all-rotations solved and margin-solved, from [h, r, s] probabilities, by definition."""
    lp = np.log(p)
    gs = _slot_of(opt, gold)
    a = p.shape[1]
    lg = np.take_along_axis(lp, gs[:, :, None], 2)[:, :, 0]
    rival = np.ones_like(lp, dtype=bool)
    np.put_along_axis(rival, gs[:, :, None], False, 2)
    all_ok = np.all(np.where(rival, lg[:, :, None] > lp, True), axis=(1, 2))
    marg = np.ones(p.shape[0], dtype=bool)
    for o in range(a):
        so = _slot_of(opt, np.full_like(gold, o))
        lo = np.take_along_axis(lp, so[:, :, None], 2)[:, :, 0]
        m = (lg - lo).mean(axis=1)
        marg &= np.where(gold == o, True, m > 0)
    return all_ok, marg


def counts_direct(H: dict, pairs: list[tuple[int, int]], family: str, beta: float, delta, lam: float, k: int) -> tuple[int, int]:
    p = transform(H["ell"], H["opt"], H["targets"][family], beta, np.asarray(delta, dtype=np.float64), lam, k)
    a_ok, m_ok = solved_direct(p, H["opt"], H["gold"])
    return (sum(bool(a_ok[d] and a_ok[o]) for d, o in pairs), sum(bool(m_ok[d] and m_ok[o]) for d, o in pairs))


# ---------------------------------------------------------------------------------------------------- the search


def _pattern_bias(H: dict, family: str, beta: float) -> np.ndarray:
    return beta * (H["opt"] == H["targets"][family][:, :, None])


def _pattern_counts(task: tuple) -> tuple:
    """One (beta, family) postprocessor pattern over the whole offset grid: [delta, k, lam] pair counts for the
    all-rotations and the margin conditions (the identities in the module docstring)."""
    H, pairs, G, c, bias = task
    a, ell, opt, gold = H["a"], H["ell"], H["opt"], H["gold"]
    nh = ell.shape[0]
    gs = _slot_of(opt, gold)  # [h, r] gold's slot
    rstar = np.argmax(gs[:, :, None] == np.arange(a)[None, None, :], axis=1)  # [h, k] rotation putting gold at k
    rot_at = np.argmax(opt[:, :, None, :] == np.arange(a)[None, None, :, None], axis=1).transpose(0, 2, 1)  # [h, s, o]
    hh = np.arange(nh)
    d_idx = np.array([p[0] for p in pairs])
    o_idx = np.array([p[1] for p in pairs])
    x0 = ell + bias
    x0 = x0 - x0.max(axis=2, keepdims=True)
    A = np.exp(x0)  # [h, r, s]
    xs = np.log(A / A.sum(axis=2, keepdims=True))
    tot = np.stack([np.take_along_axis(xs, _slot_of(opt, np.full_like(gold, o))[:, :, None], 2)[:, :, 0].sum(1)
                    for o in range(a)], 1)  # [h, o]: summed log mass, offsets cancel under cyclic rotations
    K = np.take_along_axis(tot, gold[:, None], 1) - tot
    eK = np.exp(-K)  # [h, o]
    isg = np.arange(a)[None, None, :] == gold[None, :, None]  # [1, h, o]
    gmask = np.zeros((nh, a, a), dtype=bool)
    np.put_along_axis(gmask, gs[:, :, None], True, 2)
    res_all = np.zeros((G.shape[0], a, len(c)), dtype=np.int16)
    res_mar = np.zeros((G.shape[0], a, len(c)), dtype=np.int16)
    for c0 in range(0, G.shape[0], CHUNK):
        N = np.exp(G[c0:c0 + CHUNK])[:, None, None, :] * A[None]  # [m, h, r, s]
        q = N / N.sum(axis=3, keepdims=True)
        m = q.shape[0]
        qg = np.take_along_axis(q, np.broadcast_to(gs[None, :, :, None], (m, nh, a, 1)), 3)  # [m, h, r, 1]
        D = qg - q
        D[:, gmask] = np.inf
        order = np.argsort(D, axis=3, kind="stable")
        Ds = np.take_along_axis(D, order, 3)
        min1, min2, arg1 = Ds[..., 0], Ds[..., 1], order[..., 0]  # [m, h, r]
        lo_all = np.empty((m, nh, a))
        hi_all = np.empty((m, nh, a))
        lo_mar = np.empty((m, nh, a))
        hi_mar = np.empty((m, nh, a))
        for k in range(a):
            rs = rstar[:, k]
            u1 = min1[:, hh, rs]  # gold at k: every rival trails by more than -c
            Dk = D[..., k].copy()  # the rival at k trails gold by more than c
            Dk[:, hh, rs] = np.inf
            u2 = Dk.min(axis=2)
            e = np.where(arg1 == k, min2, min1)  # every other rival: > 0
            e[:, hh, rs] = np.inf
            ok = e.min(axis=2) > 0
            lo_all[:, :, k] = np.where(ok, -u1, np.inf)
            hi_all[:, :, k] = u2
            Q = np.take_along_axis(q[..., k], np.broadcast_to(rot_at[None, :, k, :], (m, nh, a)), 2)  # [m, h, o]
            Qg = np.take_along_axis(Q, np.broadcast_to(gold[None, :, None], (m, nh, 1)), 2)
            alpha = Qg * Q * (1 - eK[None])
            gamma = Q - eK[None] * Qg
            with np.errstate(divide="ignore", invalid="ignore"):
                thr = -alpha / gamma
            pos = alpha > 0
            lo = np.where(gamma > 0, thr, np.where((gamma < 0) | pos, -np.inf, np.inf))
            hi = np.where(gamma < 0, thr, np.where((gamma > 0) | pos, np.inf, -np.inf))
            lo_mar[:, :, k] = np.where(isg, -np.inf, lo).max(axis=2)
            hi_mar[:, :, k] = np.where(isg, np.inf, hi).min(axis=2)
        for lo_h, hi_h, res in ((lo_all, hi_all, res_all), (lo_mar, hi_mar, res_mar)):
            plo = np.maximum(lo_h[:, d_idx], lo_h[:, o_idx])[..., None]  # [m, P, k, 1]
            phi = np.minimum(hi_h[:, d_idx], hi_h[:, o_idx])[..., None]
            res[c0:c0 + m] = ((c > plo) & (c < phi)).sum(axis=1)
    return res_all, res_mar


def _workers() -> int:
    return max(1, min(int(os.environ.get("WITNESS_ORACLE_WORKERS", "12")), os.cpu_count() or 1))


def search(H: dict, pairs: list[tuple[int, int]], *, betas=None, families=None, lams=None, grid=None) -> dict:
    """The exact maxima of the all-rotations and the margin pair counts over the family, for one arity's halves.
    For each count, conjunct 9's family (beta = 0) and conjunct 10's (the whole family), the best count and its
    parameters (report only; each count is its own maximum): among the maximizers, the smallest beta, then family
    (FAMILIES order), lam, k (by letter), then the offsets nearest zero (sum of absolute offsets), then grid order. A pattern that equals an earlier one (the same bias on every row) is not searched again."""
    a = H["a"]
    betas = BETAS if betas is None else betas
    families = FAMILIES if families is None else families
    lams = LAMS if lams is None else lams
    G = offset_grid(a) if grid is None else np.asarray(grid, dtype=np.float64)
    c = np.array([lam / (1 - lam) for lam in lams], dtype=np.float64)
    patterns, seen = [], []
    for beta in betas:
        for family in (families if beta else families[:1]):
            bias = _pattern_bias(H, family, beta)
            if any(np.array_equal(bias, b) for b in seen):
                continue
            seen.append(bias)
            patterns.append((beta, family, bias))
    tasks = [(H, pairs, G, c, bias) for _, _, bias in patterns]
    l1 = np.round(np.abs(G).sum(axis=1), 6)
    n = _workers()
    if n > 1 and len(tasks) > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        # spawn (not fork: the caller may hold threads); a worker that dies raises instead of hanging the verdict
        with ProcessPoolExecutor(min(n, len(tasks)), mp_context=mp.get_context("spawn")) as pool:
            results = list(pool.map(_pattern_counts, tasks))
    else:
        results = [_pattern_counts(t) for t in tasks]
    best = {(scope, kind): None for scope in ("c9", "c10") for kind in ("all", "margin")}
    for (beta, family, _), (res_all, res_mar) in zip(patterns, results):
        for kind, res in (("all", res_all), ("margin", res_mar)):
            r = res.copy()
            r[:, 1:, 0] = -1  # lam = 0: the mixture letter is moot; keep k = A
            top = int(r.max())
            cand = np.argwhere(r == top)  # (delta index, k, lam index)
            j = min(cand.tolist(), key=lambda t: (t[2], t[1], l1[t[0]], t[0]))
            params = {"beta": beta, "family": family if beta else None, "lam": lams[j[2]],
                      "k": "ABCD"[j[1]] if j[2] else None, "delta": [round(float(v), 2) for v in G[j[0]]]}
            for scope in (("c9", "c10") if beta == 0 else ("c10",)):
                cur = best[(scope, kind)]
                if cur is None or top > cur["count"]:
                    best[(scope, kind)] = {"count": top, "params": params}
    return {f"{scope}_{kind}": v for (scope, kind), v in best.items()}


_MEMO: dict[str, dict] = {}


def family_spec() -> dict:
    """The searched family as pinned (read at call time)."""
    return {"betas": list(BETAS), "families": list(FAMILIES), "lams": list(LAMS),
            "offset_step": {str(a): OFFSET_STEP[a] for a in sorted(OFFSET_STEP)}, "offset_max": OFFSET_MAX}


def panel_oracle(halves_by_arity: dict[int, list[dict]], pairs_by_arity: dict[int, list[tuple[int, int]]]) -> dict:
    """Per-arity search, summed (each pair's halves share an arity, and each arity's parameters are free): each
    conjunct's best all-rotations and margin counts, with the parameters per arity. Memoized on the inputs and the
    family, so one verdict's repeated reads search once."""
    import hashlib
    import json

    spec = family_spec()
    key = hashlib.sha256(json.dumps([{str(a): [[h["ell"], h["opt"], h["gold"], h["unclear"], h["longest"]]
                                                for h in halves_by_arity[a]] for a in halves_by_arity},
                                     {str(a): pairs_by_arity[a] for a in pairs_by_arity}, spec],
                                    sort_keys=True).encode()).hexdigest()
    if key in _MEMO:
        return _MEMO[key]
    per = {a: search(half_arrays(halves_by_arity[a]), pairs_by_arity[a]) for a in sorted(halves_by_arity)}
    out = {"family": spec}
    for k in ("c9_all", "c9_margin", "c10_all", "c10_margin"):
        out[k] = {"count": sum(per[a][k]["count"] for a in per), "per_arity": {str(a): per[a][k] for a in per}}
    _MEMO[key] = out
    return out


def solved_halves(H: dict, params: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """[h] all-rotations solved and margin-solved under one postprocessor (``None``: the masses as scored), by the
    definitions, straight from the log masses."""
    if params is None:
        ell = H["ell"]
        gs = _slot_of(H["opt"], H["gold"])
        lg = np.take_along_axis(ell, gs[:, :, None], 2)[:, :, 0]
        rival = np.ones_like(ell, dtype=bool)
        np.put_along_axis(rival, gs[:, :, None], False, 2)
        all_ok = np.all(np.where(rival, lg[:, :, None] > ell, True), axis=(1, 2))
        marg = np.ones(ell.shape[0], dtype=bool)
        for o in range(H["a"]):
            so = _slot_of(H["opt"], np.full_like(H["gold"], o))
            lo = np.take_along_axis(ell, so[:, :, None], 2)[:, :, 0]
            marg &= np.where(H["gold"] == o, True, (lg - lo).sum(axis=1) > 0)
        return all_ok, marg
    p = transform(H["ell"], H["opt"], H["targets"][params["family"] or "unclear"], params["beta"],
                  np.asarray(params["delta"], dtype=np.float64), params["lam"],
                  "ABCD".index(params["k"]) if params["k"] else 0)
    return solved_direct(p, H["opt"], H["gold"])
