"""Paired comparison of two evals of the same items: the climb's keep/revert evidence (halo_env/cards/eval-q3b).

The unit is one unseen run: (item, unseen seed), passed or not under A and under B. ``lost`` counts runs A passed and B
failed, ``gained`` the reverse; the exact two-sided McNemar p is the binomial test of ``gained`` against ``lost + gained``
at one half. An item's unseen runs share one script, so they are not independent: the keep rule's test is over items, whose unseen
pass count went up (``items_better``) or down (``items_worse``). ``p_better`` is the one-sided exact sign test of more
items better than worse (it decides); ``p_items`` is the two-sided one and ``p_runs`` the run-level McNemar (reported). An item whose script never ran
fails all its unseen runs, as in ``pass_rate``. Ambiguous-slice rows are out, as in every cell.
"""
from __future__ import annotations

import collections
import math
from collections.abc import Callable, Mapping
from typing import Any


def exact_p(lost: int, gained: int) -> float:
    """Two-sided exact binomial p of ``min(lost, gained)`` successes in ``lost + gained`` trials at 1/2 (McNemar)."""
    n = lost + gained
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(lost, gained) + 1))
    return min(1.0, 2 * tail / 2**n)


def sign_p(worse: int, better: int) -> float:
    """One-sided exact sign test: the chance of at least ``better`` ups in ``worse + better`` fair coin flips."""
    n = worse + better
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(better, n + 1)) / 2**n


def unseen_passes(traj: Mapping[str, Any]) -> dict[int, bool]:
    """``{unseen seed: passed}`` for one item; every seed fails when the script never ran."""
    record = traj["record"]
    runs = {r["seed"]: bool(r["passed"]) for r in record.get("runs") or [] if r["role"] == "unseen"}
    return {int(s): runs.get(s, False) for s in record["unseen_seeds"]}


def _cell() -> dict[str, int]:
    return {"runs": 0, "both": 0, "lost": 0, "gained": 0, "neither": 0, "items": 0, "items_better": 0, "items_worse": 0,
            "items_tied": 0}  # fmt: skip


def compare(a_eps: Mapping[str, Mapping], a_traj: Mapping[str, Mapping], b_eps: Mapping[str, Mapping],
            b_traj: Mapping[str, Mapping], *, judged: Callable[[str], bool],
            writes: Callable[[str, int], bool] | None = None) -> dict[str, dict[str, Any]]:  # fmt: skip
    """``{"all" | "<split>|judged" | "<split>|plumbing" | "family|<id>": counts and p values}`` of B against A over the
    main rows. ``judged(family_id)``: whether the family asks judgment questions. With ``writes(family_id, seed)``
    (whether that instance expects at least one write) it adds the do-nothing floor's two halves: ``writes`` compares
    each item on its write-expecting unseen runs only, ``no_writes`` on the rest; an item with no run in a half is not
    in it. Raises unless both evals hold the same items with the same unseen seeds."""
    a_ids = sorted(k for k, e in a_eps.items() if not e.get("slice"))
    b_ids = sorted(k for k, e in b_eps.items() if not e.get("slice"))
    if a_ids != b_ids:
        raise ValueError(f"the two evals must hold the same items ({len(a_ids)} vs {len(b_ids)} main rows)")
    cells: dict[str, dict[str, Any]] = collections.defaultdict(_cell)
    for rid in a_ids:
        if "record" not in a_traj.get(rid, {}) or "record" not in b_traj.get(rid, {}):
            raise ValueError(f"{rid}: no record (the episode raised); an eval with errored episodes is not comparable")
        pa, pb = unseen_passes(a_traj[rid]), unseen_passes(b_traj[rid])
        if sorted(pa) != sorted(pb):
            raise ValueError(f"{rid}: the two evals must use the same items and unseen seeds")
        family = a_traj[rid]["record"]["family_id"]
        keys = ("all", f"{a_eps[rid]['split']}|{'judged' if judged(family) else 'plumbing'}", f"family|{family}")
        halves = [(keys, list(pa))]
        if writes is not None:
            w = [s for s in pa if writes(family, s)]
            halves += [(("writes",), w), (("no_writes",), [s for s in pa if s not in w])]
        for hkeys, seeds in halves:
            if not seeds:
                continue
            diff = sum(pb[s] for s in seeds) - sum(pa[s] for s in seeds)
            for key in hkeys:
                c = cells[key]
                for seed in seeds:
                    x, y = pa[seed], pb[seed]
                    c["runs"] += 1
                    c["both" if x and y else "lost" if x else "gained" if y else "neither"] += 1
                c["items"] += 1
                c["items_better" if diff > 0 else "items_worse" if diff < 0 else "items_tied"] += 1
    if writes is not None:
        for key in ("writes", "no_writes"):
            cells[key]  # noqa: B018  (present, possibly empty)
    out = {}
    for key, c in sorted(cells.items(), key=lambda kv: (kv[0] != "all", kv[0])):
        out[key] = {**c, "p_runs": exact_p(c["lost"], c["gained"]), "p_items": exact_p(c["items_worse"], c["items_better"]),
                    "p_better": sign_p(c["items_worse"], c["items_better"])}
    return out


KEEP_P = 0.05  # the one-sided item-level sign test p a kept change must be under (Holm-adjusted across siblings)
ITEM_FLOOR = 4  # better - worse on climb `all` must reach this too (keep rule v2)
BAND_MIN_PAIRS = 3  # 3 baseline evals at different sampling seeds give 3 pairs
BAND_SAMPLING_SEEDS = (0, 1, 2)  # keep rule v2: exactly these, never more
VETO_MAX_FALSE = (1, 10)  # the dev family veto's false-veto rate under the null, at most 1/10 (peer review r3)
GOLD_JUDGED_SLACK = 1  # judged gold rows may fall one below the baseline's (14/15), with a WARN naming it
# Every one must pass (True) for KEEP; False is REVERT, None (not given, not calibrated) INCOMPLETE.
KEEP_RULE_VERSION = "v2.1"  # HILLCLIMB.md amendment v2.1 (lead, 2026-12-02 ~07:30 UTC)
VERDICT_SAMPLING_SEED = 0  # v2.1: the seed-matched pair at this sampling seed decides; the others are reported only
GUARDRAILS = ("gold_probe", "gencheck", "contamination", "dev_not_worse", "dev_family_veto", "do_nothing_floor")
CONTAMINATION_SECTIONS = ("provenance_allowlist", "bank_text", "judged_text")  # required in every manifest's gate
# A gate's ``version`` names the sections it must carry. A gate with no version is v1 (every card built before
# V3CONTAM, the rung-2 GRPO card included) and is judged under v1. From v2 on (lead, 12-02 13:18 UTC) eval_overlap is
# required: no shared world or prompt with any eval-q3b eval or bank, v3_wf included. An unknown version is INCOMPLETE.
CONTAMINATION_GATE_VERSION = 2  # what build_card writes now
CONTAMINATION_GATE_SECTIONS = {1: CONTAMINATION_SECTIONS, 2: (*CONTAMINATION_SECTIONS, "eval_overlap")}
# The rung-3 judge SFT manifest (sft_gate.py): only version 2 exists, and a missing version is never read as v1.
JUDGE_SFT_GATE_SECTIONS = {2: ("provenance_allowlist", "eval_overlap", "judged_text", "semantic")}
JUDGE_SFT_BUILDER = "halo_env/halo_env/sft_gate.py"


def noise_band(baseline_pairs: list[Mapping[str, Any]]) -> float:
    """The band a kept change's ``items_better - items_worse`` must clear: over the baseline-vs-baseline pairs (the
    baseline scored under different sampling seeds, nothing else changed), the largest of ``|better - worse|`` and
    ``2 * sqrt(better + worse)`` on items, so one pair whose item changes happen to cancel still sets a band."""
    if len(baseline_pairs) < BAND_MIN_PAIRS:
        raise ValueError(f"the band needs at least {BAND_MIN_PAIRS} baseline-vs-baseline pairs (3 evals at different "
                         f"sampling seeds), got {len(baseline_pairs)}")  # fmt: skip
    return max(max(abs(c["items_better"] - c["items_worse"]), 2 * math.sqrt(c["items_better"] + c["items_worse"]))
               for c in baseline_pairs)  # fmt: skip


def families(out: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """``{family_id: cell}`` from a :func:`compare` result."""
    return {k.split("|", 1)[1]: c for k, c in out.items() if k.startswith("family|")}


def dev_not_worse(out: Mapping[str, Mapping[str, Any]]) -> tuple[bool, str]:
    """Over the dev cells (judged and plumbing), no more items got worse than better (a tie passes): the dev families are
    the generalization signal, since training rows sit close to the train families' prompts. Prints the dev p."""
    better = sum(c["items_better"] for k, c in out.items() if k.startswith("dev|"))
    worse = sum(c["items_worse"] for k, c in out.items() if k.startswith("dev|"))
    return better >= worse, f"dev items better {better}, worse {worse}, one-sided p {sign_p(worse, better):.4g}"


def dev_family_veto(fams: Mapping[str, Mapping[str, Any]], t: int | None) -> tuple[bool | None, str]:
    """No dev family with ``items_worse - items_better >= t``; None until ``t`` is calibrated (:func:`veto_threshold`)."""
    nets = {f: c["items_worse"] - c["items_better"] for f, c in sorted(fams.items())}
    shown = ", ".join(f"{f} {-n:+d}" for f, n in nets.items())
    if t is None:
        return None, f"t not calibrated (evalspec.py calibrate-veto); per family better - worse: {shown}"
    vetoed = [f for f, n in nets.items() if n >= t]
    return not vetoed, (f"t = {t}: " + (f"VETO {', '.join(vetoed)}; " if vetoed else "no family at worse - better >= t; ")
                        + f"per family better - worse: {shown}")


def do_nothing_floor(out: Mapping[str, Mapping[str, Any]]) -> tuple[bool | None, str]:
    """On the items' write-expecting unseen runs (where doing nothing is wrong), more items better than worse; the
    no-write half is reported. None when the comparison was made without a writes oracle."""
    if "writes" not in out:
        return None, "not computed (no writes oracle)"
    w, n = out["writes"], out["no_writes"]
    return w["items_better"] > w["items_worse"], (
        f"items where doing nothing is wrong: better {w['items_better']}, worse {w['items_worse']} ({w['items']} items); "
        f"where it is right (reported): better {n['items_better']}, worse {n['items_worse']} ({n['items']} items)")


def holm_rejects(p: float, sibling_ps: list[float], alpha: float = KEEP_P) -> bool:
    """Holm step-down at ``alpha`` over ``p`` and its siblings' p (each candidate against the same parent): whether
    ``p``'s hypothesis is rejected. Strict: the k-th smallest p must be under ``alpha / (m - k + 1)``."""
    ps = sorted([p, *sibling_ps])
    m = len(ps)
    rejected = 0
    for k, q in enumerate(ps):
        if q < alpha / (m - k):
            rejected += 1
        else:
            break
    # p is rejected when every p at or below it was (ties with a non-rejected p are not rejected)
    return rejected > 0 and p <= ps[rejected - 1] and (rejected == m or p < ps[rejected])


def null_weights(scores: tuple[int, int, int]) -> tuple[int, int, int]:
    """(W, tie, B) counts over the 6 ordered (candidate, base) assignments of an item's 3 base runs (peer review r3
    section 3): c unequal unordered pairs give c W, c B and 6 - 2c ties."""
    s0, s1, s2 = scores
    c = (s0 != s1) + (s0 != s2) + (s1 != s2)
    return c, 6 - 2 * c, c


def veto_threshold(triples_by_family: Mapping[str, list[tuple[int, int, int]]], *,
                   max_false_veto: tuple[int, int] = VETO_MAX_FALSE) -> dict[str, Any]:  # fmt: skip
    """The dev family veto's t (peer review r3, section 3): per family, the exact distribution of W - B under the null of
    each item's base-run triple (:func:`null_weights`), as integer counts over 6^n assignments; t is the smallest
    positive integer with P(no family at W - B >= t) >= 1 - num/den, i.e. ``den * prod C_f(t) >= (den - num) * 6^N``.
    Returns t, the per-family count tables, the tail rates at t - 1 and t (and every t up to it) and the item weight
    histogram."""
    num, den = max_false_veto
    tables: dict[str, dict[int, int]] = {}
    weights = collections.Counter()
    for fam, triples in sorted(triples_by_family.items()):
        dist = {0: 1}
        for scores in triples:
            w, tie, b = null_weights(tuple(int(x) for x in scores))
            weights[f"({w},{tie},{b})"] += 1
            nxt: dict[int, int] = collections.defaultdict(int)
            for z, n in dist.items():
                if w:
                    nxt[z + 1] += n * w
                if tie:
                    nxt[z] += n * tie
                if b:
                    nxt[z - 1] += n * b
            dist = dict(nxt)
        tables[fam] = dict(sorted(dist.items()))
    total = 6 ** sum(len(v) for v in triples_by_family.values())
    top = max(len(v) for v in triples_by_family.values()) + 1

    def stay(t: int) -> int:
        return math.prod(sum(n for z, n in tab.items() if z < t) for tab in tables.values())

    rates, chosen = {}, None
    for t in range(1, top + 1):
        rates[str(t)] = 1 - stay(t) / total
        if den * stay(t) >= (den - num) * total:
            chosen = t
            break
    for t in (chosen - 1,) if chosen and chosen > 1 else ():
        rates.setdefault(str(t), 1 - stay(t) / total)
    return {"t": chosen, "tail_rates": rates, "tables": {f: {str(z): n for z, n in tab.items()} for f, tab in tables.items()},
            "item_weights": {k: weights.get(k, 0) for k in ("(0,6,0)", "(2,2,2)", "(3,0,3)")},
            "max_false_veto": f"{num}/{den}"}


class NotComparable(ValueError):
    """A guardrail file that isn't the candidate's, was run another way than the spec, or a pair whose sampling seeds don't match."""


def read_kind(parent_seed: Any, candidate_seed: Any) -> str:
    """Keep rule v2.1's read unit: one seed-matched pair. ``"verdict"`` for parent and candidate both at
    :data:`VERDICT_SAMPLING_SEED`, ``"reported"`` for another matched seed. Raises :class:`NotComparable` when the
    seeds differ or either eval is unseeded: the band and t are single-pair calibrations at matched seeds."""
    if parent_seed is None or candidate_seed is None:
        raise NotComparable(f"keep rule {KEEP_RULE_VERSION} reads seed-matched pairs only: parent sampling seed "
                            f"{parent_seed!r}, candidate {candidate_seed!r} (an unseeded eval has no match)")  # fmt: skip
    if parent_seed != candidate_seed:
        raise NotComparable(f"keep rule {KEEP_RULE_VERSION} reads seed-matched pairs only: parent at sampling seed "
                            f"{parent_seed}, candidate at {candidate_seed}")  # fmt: skip
    return "verdict" if parent_seed == VERDICT_SAMPLING_SEED else "reported"


def veto_t(t_null: int, seed_pairs: Mapping[str, Mapping[str, int]]) -> dict[str, Any]:
    """Keep rule v2.1's family veto t: the larger of the null-calibrated t (:func:`veto_threshold`) and 1 + the largest
    one-sided ``worse - better`` in any dev family over the ordered base pairs (``{"a->b": {family: worse - better of b
    against a}}``), so no base-vs-base pair vetoes. The same construction as the band: the max over base pairs as a
    floor."""
    nets = [(n, pair, fam) for pair, by_fam in seed_pairs.items() for fam, n in by_fam.items()]
    if not nets:
        raise ValueError("no base seed pairs")
    n = max(x[0] for x in nets)
    return {"t": max(t_null, n + 1), "t_null": t_null, "t_base_pairs": n + 1, "base_pairs_max_worse_minus_better": n,
            "base_pairs_max_at": [{"pair": p, "family": f} for m, p, f in nets if m == n],
            "rule_version": KEEP_RULE_VERSION}  # fmt: skip


def keep(cell: Mapping[str, Any], band: float | None, guardrails: Mapping[str, bool | None], *,
         seeds: tuple[Any, Any], sibling_ps: list[float] | None = None) -> tuple[str, str]:  # fmt: skip
    """Keep rule v2.1's call (v2 plus the read unit, :func:`read_kind`): ``seeds`` are the parent's and the
    candidate's sampling seeds; a mismatch raises :class:`NotComparable`, and a matched pair at another seed than
    :data:`VERDICT_SAMPLING_SEED` is ``REPORTED ONLY`` whatever its counts. Otherwise keep rule v2's call on a
    candidate's ``all`` cell against its parent (HILLCLIMB.md; halo_env/cards/eval-q3b).
    KEEP only when (i) more items got better than worse with one-sided sign-test p under :data:`KEEP_P` (Holm across
    ``sibling_ps``, the other candidates read against the same parent), (ii) ``items_better - items_worse`` is above
    ``band`` and at least :data:`ITEM_FLOOR`, and (iii) every guardrail in :data:`GUARDRAILS` passed (True). A failed
    condition or guardrail (False) is REVERT. When nothing failed but the band or a guardrail is missing (None or
    absent), the call is INCOMPLETE, never KEEP. The run-level counts and p are in the facts and never decide."""
    sibling_ps = list(sibling_ps or [])
    net = cell["items_better"] - cell["items_worse"]
    failed = [g for g in GUARDRAILS if guardrails.get(g) is False]
    missing = [g for g in GUARDRAILS if guardrails.get(g) is None]
    p_ok = holm_rejects(cell["p_better"], sibling_ps)
    facts = (f"items better {cell['items_better']} worse {cell['items_worse']} (net {net:+d}, needs > band {band} and "
             f">= {ITEM_FLOOR}; one-sided p {cell['p_better']:.3g}"
             + (f", Holm over m = {len(sibling_ps) + 1}: {'pass' if p_ok else 'FAIL'}" if sibling_ps else "") + "); guardrails "
             + ", ".join(f"{g} {'pass' if guardrails.get(g) else 'FAIL' if g in failed else 'missing'}" for g in GUARDRAILS)
             + f"; run-level (reported, not decided on) gained {cell['gained']} lost {cell['lost']} p {cell['p_runs']:.3g}")
    items_ok = cell["items_better"] > cell["items_worse"] and p_ok and net >= ITEM_FLOOR
    if read_kind(*seeds) == "reported":
        return "REPORTED ONLY", (f"seed-matched pair at sampling seed {seeds[0]}: reported only, the verdict is the "
                                 f"pair at sampling seed {VERDICT_SAMPLING_SEED}; " + facts)  # fmt: skip
    if not items_ok or failed or (band is not None and not net > band):
        return "REVERT", facts
    if band is None or missing:
        return "INCOMPLETE", facts + "; missing: " + ", ".join((["band"] if band is None else []) + missing)
    return "KEEP", facts


def _weights_bound(got: Any, weights: str | None, what: str) -> tuple[bool | None, str] | None:
    """None when ``got`` is the candidate's weights; else the guardrail's (None, why) for missing weights. Raises
    :class:`NotComparable` for another checkpoint's."""
    if weights is None:
        return None, f"the candidate eval has no serving.weights, so the {what} can't be bound to it"
    if got is None:
        return None, f"the {what} has no serving.weights, so it can't be bound to the candidate"
    if got != weights:
        raise NotComparable(f"{what} serving.weights {got!r} are not the candidate's {weights!r}")
    return None


def gold_guardrail(report: Mapping[str, Any], expect: Mapping[str, Any], *, model: str,
                   weights: str | None) -> tuple[bool | None, str]:  # fmt: skip
    """The gold probe (hand-written gold workflows, the candidate as node model and judge; its ``as_served`` run)
    against the baseline's probe in ``expect`` (spec.json ``gold_probe``). Passes when the judged families' rows pass
    at least the baseline's count minus :data:`GOLD_JUDGED_SLACK` (14/15; at the slack it passes with a WARN naming
    the flipped rows) and every plumbing row passes (no judge or model call, so no drift can explain a miss). The probe
    is deterministic, so no band. None (INCOMPLETE) unless the report's ``serving.weights`` is given; raises
    :class:`NotComparable` unless it is the candidate's weights, on the spec's families, n and seed, with every row
    complete and every judge answer calibrated."""
    bound = _weights_bound((report.get("serving") or {}).get("weights"), weights, "gold probe")
    if bound is not None:
        return bound
    if report.get("model") != model:
        raise NotComparable(f"gold probe model {report.get('model')!r} is not the candidate's {model!r}")
    for key in ("families", "n", "seed"):
        if report.get(key) != expect[key]:
            raise NotComparable(f"gold probe {key} {report.get(key)!r} differ from the spec's {expect[key]!r}")
    run = report["as_served"]
    rows = run["rows"]
    if any(r["status"] != "complete" for r in rows):
        raise NotComparable(f"gold probe rows not complete: {sorted({r['status'] for r in rows} - {'complete'})}")
    if run.get("judge_answers_uncalibrated") or run.get("judge_answers_calibrated_false"):
        raise NotComparable(f"gold probe has uncalibrated judge answers ({run.get('judge_answers_uncalibrated')}, "
                            f"calibrated false {run.get('judge_answers_calibrated_false')})")  # fmt: skip
    judged = set(expect["judged_families"])
    base_judged = sum(int(v.split("/")[0]) for f, v in expect["by_family_as_served"].items() if f in judged)
    jp = sum(r["passed"] for r in rows if r["family_id"] in judged)
    jn = sum(1 for r in rows if r["family_id"] in judged)
    pp = sum(r["passed"] for r in rows if r["family_id"] not in judged)
    pn = sum(1 for r in rows if r["family_id"] not in judged)
    need = base_judged - GOLD_JUDGED_SLACK
    ok = jp >= need and pp == pn
    flipped = [f"{r['family_id']} seed {r['seed']}" for r in rows if r["family_id"] in judged and not r["passed"]]
    warn = f"; WARN: judged rows failed: {', '.join(flipped)}" if ok and flipped else ""
    return ok, (f"gold judged {jp}/{jn} (needs >= {need}: baseline {base_judged} minus {GOLD_JUDGED_SLACK}), plumbing "
                f"{pp}/{pn} (needs all){warn}")


def gencheck_guardrail(compare: Mapping[str, Any], *, model: str, weights: str | None) -> tuple[bool | None, str]:
    """general_check's ``compare.json`` for the candidate against base: passes with no clear drop in any category.
    None (INCOMPLETE) unless its candidate run carries ``serving.weights``; raises :class:`NotComparable` unless those
    are the candidate's weights and its model the candidate's."""
    cand = (compare.get("runs") or {}).get("cand") or {}
    bound = _weights_bound((cand.get("serving") or {}).get("weights"), weights, "gencheck")
    if bound is not None:
        return bound
    if cand.get("model") != model:
        raise NotComparable(f"gencheck candidate model {cand.get('model')!r} is not the candidate's {model!r}")
    drops = list(compare.get("clear_drops") or [])
    if drops:
        return False, f"clear drop in {', '.join(drops)}"
    noise = "with" if (compare.get("runs") or {}).get("noise") else "without"
    return True, f"no clear drop ({noise} a noise run)"


def contamination_guardrail(manifests: list[Mapping[str, Any]]) -> tuple[bool | None, str]:
    """The candidate's training-data manifests (sft_build's, the GRPO card's): each carries a ``gate`` whose ``pass``
    and every section's ``pass`` are true, with the sections its ``version`` requires present
    (:data:`CONTAMINATION_GATE_SECTIONS`; no version is v1). A gate of kind ``judge_sft`` (or any gate in a manifest
    sft_gate.py built) needs :data:`JUDGE_SFT_GATE_SECTIONS`, and there a missing version is not v1. A section or flag
    that says false is REVERT; no manifest, no gate, an unknown kind or version, or a missing required section is
    INCOMPLETE."""
    if not manifests:
        return None, "no training-data manifest given (--data_manifest)"
    failed, missing, shown = [], [], []
    for i, m in enumerate(manifests):
        gate = m.get("gate")
        name = m.get("name") or f"manifest {i + 1}"
        if not isinstance(gate, Mapping):
            missing.append(f"{name}: no gate section")
            continue
        kind = gate.get("kind", "judge_sft" if m.get("builder") == JUDGE_SFT_BUILDER else "card")
        if kind == "judge_sft":
            if gate.get("kind") != "judge_sft":
                missing.append(f"{name}: gate.kind (written by {JUDGE_SFT_BUILDER})")
            version, table = gate.get("version"), JUDGE_SFT_GATE_SECTIONS
        elif kind == "card":
            version, table = gate.get("version", 1), CONTAMINATION_GATE_SECTIONS
        else:
            missing.append(f"{name}: gate.kind {kind!r} unknown")
            version, table = gate.get("version"), {}
        required = table.get(version) if isinstance(version, int) and not isinstance(version, bool) else None
        if required is None:
            missing.append(f"{name}: gate.version {version!r} unknown")
            required = ()
        for sec in required:
            if not isinstance(gate.get(sec), Mapping):
                missing.append(f"{name}: gate.{sec} (gate v{version})")
        for sec, v in gate.items():
            if isinstance(v, Mapping):
                if v.get("pass") is not True:
                    failed.append(f"{name}: {sec}")
                shown.append(f"{name} {sec} {'pass' if v.get('pass') is True else 'FAIL'}"
                             + (f" (hits {v['hits']})" if "hits" in v else ""))
        if gate.get("pass") is not True:
            failed.append(f"{name}: gate.pass")
    why = "; ".join(shown)
    if failed:
        return False, f"FAILED {', '.join(failed)}; {why}"
    if missing:
        return None, f"missing {', '.join(missing)}; {why}"
    return True, why
