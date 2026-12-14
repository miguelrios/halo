"""Paired comparison of two evals on the same items (the climb's keep rule): discordant counts, exact McNemar p on
unseen runs, and an exact sign test over items (an item's unseen runs share one script, so they are not independent)."""
from __future__ import annotations

import math

import pytest

from halo_env import paired


@pytest.mark.parametrize(("lost", "gained", "p"), [
    (0, 0, 1.0),
    (1, 9, 2 * (1 + 10) / 1024),  # 0.021484375
    (9, 1, 2 * (1 + 10) / 1024),
    (5, 5, 1.0),
    (0, 6, 2 / 64),
    (3, 12, 2 * sum(math.comb(15, k) for k in range(4)) / 2**15),
])
def test_exact_two_sided_binomial(lost, gained, p):
    assert paired.exact_p(lost, gained) == pytest.approx(p, abs=1e-15)


def _episode(rid, split, passed, ran=True, judged=False, slice_=None):
    """(aggregate record, trajectory) with unseen runs passing as listed (None: the script never ran)."""
    seeds = [10 * int(rid[-1]) + i for i in range(len(passed))]
    runs = [{"seed": s, "role": "unseen", "passed": bool(p)} for s, p in zip(seeds, passed)] if ran else None
    ep = {"id": rid, "split": split, "solved": False, "compile": {"pass_rate": sum(map(bool, passed)) / len(passed) if ran else 0.0}}
    if slice_:
        ep["slice"] = slice_
    return ep, {"id": rid, "split": split, "family_id": "j.f" if judged else "p.f",
                "record": {"family_id": "j.f" if judged else "p.f", "unseen_seeds": seeds, "runs": runs}}


def _eval(*episodes):
    return {e["id"]: e for e, _ in episodes}, {t["id"]: t for _, t in episodes}


def judged_of(family_id):
    return family_id.startswith("j.")


def test_discordant_counts_by_unseen_run_and_by_item():
    a = _eval(_episode("x/1", "dev", [1, 1, 0, 0]), _episode("x/2", "dev", [0, 0, 0, 0], ran=False),
              _episode("x/3", "train", [1, 1, 1, 1], judged=True))
    b = _eval(_episode("x/1", "dev", [1, 0, 1, 1]), _episode("x/2", "dev", [1, 1, 0, 0]),
              _episode("x/3", "train", [1, 1, 1, 1], judged=True))
    out = paired.compare(*a, *b, judged=judged_of)
    allc = out["all"]
    assert (allc["runs"], allc["both"], allc["lost"], allc["gained"], allc["neither"]) == (12, 5, 1, 4, 2)
    assert allc["p_runs"] == pytest.approx(paired.exact_p(1, 4))
    assert (allc["items"], allc["items_better"], allc["items_worse"], allc["items_tied"]) == (3, 2, 0, 1)
    assert allc["p_items"] == pytest.approx(paired.exact_p(0, 2))
    assert out["dev|plumbing"]["gained"] == 4 and out["train|judged"]["runs"] == 4 and out["train|judged"]["gained"] == 0


def test_slice_rows_are_out_and_items_must_match():
    a = _eval(_episode("x/1", "dev", [1, 0, 0, 0]), _episode("x/9", "dev", [0, 0, 0, 0], slice_="ambiguous"))
    b = _eval(_episode("x/1", "dev", [1, 1, 0, 0]), _episode("x/9", "dev", [1, 1, 1, 1], slice_="ambiguous"))
    assert paired.compare(*a, *b, judged=judged_of)["all"]["runs"] == 4
    c = _eval(_episode("x/2", "dev", [1, 0, 0, 0]))
    with pytest.raises(ValueError, match="same items"):
        paired.compare(*a, *c, judged=judged_of)


def test_an_eval_against_itself_has_no_discordance():
    a = _eval(_episode("x/1", "dev", [1, 0, 1, 0]), _episode("x/2", "train", [1, 1, 1, 0], judged=True))
    out = paired.compare(*a, *a, judged=judged_of)["all"]
    assert (out["lost"], out["gained"], out["p_runs"], out["items_better"], out["items_worse"]) == (0, 0, 1.0, 0, 0)


def test_an_item_without_a_record_is_refused():
    a = _eval(_episode("x/1", "dev", [1, 0, 0, 0]))
    b = _eval(_episode("x/1", "dev", [1, 1, 0, 0]))
    del b[1]["x/1"]["record"]  # the episode raised
    with pytest.raises(ValueError, match="no record"):
        paired.compare(*a, *b, judged=judged_of)


@pytest.mark.parametrize(("worse", "better", "p"), [
    (0, 0, 1.0),
    (0, 5, 1 / 32),  # passes at 0.05
    (0, 4, 1 / 16),  # fails at 0.05
    (1, 8, (1 + 9) / 512),
    (5, 5, sum(math.comb(10, k) for k in range(5, 11)) / 1024),
    (6, 1, sum(math.comb(7, k) for k in range(1, 8)) / 128),  # more worse than better: p near 1
])
def test_one_sided_sign_test(worse, better, p):
    """P(at least ``better`` of ``worse + better`` fair coin flips land up): the item-level test, one-sided."""
    assert paired.sign_p(worse, better) == pytest.approx(p, abs=1e-15)


def test_compare_reports_the_one_sided_item_p():
    a = _eval(*[_episode(f"x/{i}", "dev", [0, 0, 0, 0]) for i in range(1, 6)])
    b = _eval(*[_episode(f"x/{i}", "dev", [1, 0, 0, 0]) for i in range(1, 6)])
    allc = paired.compare(*a, *b, judged=judged_of)["all"]
    assert (allc["items_better"], allc["items_worse"], allc["p_better"]) == (5, 0, 1 / 32)


def test_the_noise_band_is_item_level_from_three_or_more_evals():
    """Over the baseline-vs-baseline pairs, the largest of |better - worse| and 2 * sqrt(better + worse), counted on
    items, not runs; one pair whose item changes happen to cancel still gives a band. Fewer than 3 pairs (3 evals)
    give no band."""
    pairs = [{"items_better": 6, "items_worse": 6, "lost": 0, "gained": 40},
             {"items_better": 9, "items_worse": 1, "lost": 30, "gained": 0},
             {"items_better": 2, "items_worse": 2, "lost": 0, "gained": 0}]
    assert paired.noise_band(pairs) == 8  # max(|6-6|, 2*sqrt(12)=6.93), max(8, 6.32), max(0, 4)
    assert paired.noise_band(pairs[:1] * 3) == pytest.approx(2 * math.sqrt(12))
    with pytest.raises(ValueError, match="3"):
        paired.noise_band(pairs[:2])


ALL_PASS = {g: True for g in paired.GUARDRAILS}


def cell(worse, better, lost=0, gained=0):
    return {"lost": lost, "gained": gained, "items_worse": worse, "items_better": better,
            "p_runs": paired.exact_p(lost, gained), "p_better": paired.sign_p(worse, better)}


@pytest.mark.parametrize(("c", "band", "guards", "verdict"), [
    (cell(1, 9), 6.0, ALL_PASS, "KEEP"),  # items +8, p 0.011, above the band
    (cell(1, 9), 8.0, ALL_PASS, "REVERT"),  # net equal to the band is not above it
    (cell(0, 4), 3.0, ALL_PASS, "REVERT"),  # +4 > band but p 1/16
    (cell(0, 5), 4.0, ALL_PASS, "KEEP"),  # p 1/32
    (cell(5, 3), 1.0, ALL_PASS, "REVERT"),
    (cell(1, 9), 6.0, {**ALL_PASS, "gold_probe": False}, "REVERT"),  # a failed guardrail
    (cell(1, 9), 6.0, {**ALL_PASS, "gencheck": False}, "REVERT"),
    (cell(1, 9), 6.0, {**ALL_PASS, "dev_not_worse": False}, "REVERT"),
    (cell(1, 9), 6.0, {g: True for g in paired.GUARDRAILS if g != "gencheck"}, "INCOMPLETE"),  # gencheck not given
    (cell(1, 9), 6.0, {**ALL_PASS, "gencheck": None}, "INCOMPLETE"),
    (cell(1, 9), None, ALL_PASS, "INCOMPLETE"),  # no band measured yet
    (cell(6, 1), None, {}, "REVERT"),  # nothing missing can save it
    (cell(1, 9), None, {**ALL_PASS, "gold_probe": False}, "REVERT"),
])
def test_the_item_level_keep_rule(c, band, guards, verdict):
    got, why = paired.keep(c, band, guards, seeds=(0, 0))
    assert got == verdict and why


def test_clustered_run_gains_without_item_evidence_revert():
    """Three items each gain all 4 unseen runs: 12 runs gained, 0 lost (run-level p 0.0005), but only 3 items better,
    one-sided p 1/8. Runs within an item share one script, so this is REVERT, whatever the run-level p says."""
    a = _eval(*[_episode(f"x/{i}", "dev", [0, 0, 0, 0]) for i in range(1, 7)])
    b = _eval(*[_episode(f"x/{i}", "dev", [1, 1, 1, 1] if i <= 3 else [0, 0, 0, 0]) for i in range(1, 7)])
    allc = paired.compare(*a, *b, judged=judged_of)["all"]
    assert (allc["gained"], allc["lost"]) == (12, 0) and allc["p_runs"] < 0.001
    assert (allc["items_better"], allc["items_worse"], allc["p_better"]) == (3, 0, 1 / 8)
    verdict, why = paired.keep(allc, 1.0, ALL_PASS, seeds=(0, 0))
    assert verdict == "REVERT" and "run-level" in why


def test_dev_not_worse_reads_the_dev_cells():
    a = _eval(_episode("x/1", "dev", [1, 1, 0, 0]), _episode("x/2", "dev", [0, 0, 0, 0], judged=True),
              _episode("x/3", "train", [0, 0, 0, 0]))
    b = _eval(_episode("x/1", "dev", [1, 0, 0, 0]), _episode("x/2", "dev", [0, 0, 0, 0], judged=True),
              _episode("x/3", "train", [1, 1, 1, 1]))
    out = paired.compare(*a, *b, judged=judged_of)
    assert paired.dev_not_worse(out) == (False, "dev items better 0, worse 1, one-sided p 1")
    assert paired.dev_not_worse(paired.compare(*a, *a, judged=judged_of))[0] is True


GOLD_SPEC = {"families": ["p.a", "j.b", "j.c"], "n": 2, "seed": 0, "judged_families": ["j.b", "j.c"],
             "by_family_as_served": {"p.a": "2/2", "j.b": "2/2", "j.c": "2/2"}}


def gold_report(model="ckpt", passed=None, status="complete", uncalibrated=0, families=None, n=2, weights="w@1"):
    passed = passed or {}
    rows = [{"family_id": f, "seed": 1_000_000 + i, "status": status, "passed": passed.get((f, i), True)}
            for f in (families or GOLD_SPEC["families"]) for i in range(n)]
    return {"model": model, "families": families or GOLD_SPEC["families"], "n": n, "seed": 0, "serving": {"weights": weights},
            "as_served": {"rows": rows, "judge_answers_uncalibrated": uncalibrated, "judge_answers_calibrated_false": 0}}


def test_the_gold_probe_guardrail():
    """Judged gold rows may fall one below the baseline's count (WARN), plumbing rows (no judge or model call) all
    pass. test_keep_v2 covers the 14/15 case on the real shape."""
    ok, why = paired.gold_guardrail(gold_report(), GOLD_SPEC, model="ckpt", weights="w@1")
    assert ok and "judged 4/4" in why and "plumbing 2/2" in why
    one_judged_miss = gold_report(passed={("j.b", 1): False})
    assert paired.gold_guardrail(one_judged_miss, GOLD_SPEC, model="ckpt", weights="w@1")[0] is True
    assert paired.gold_guardrail(gold_report(passed={("j.b", 0): False, ("j.c", 1): False}), GOLD_SPEC, model="ckpt",
                                 weights="w@1")[0] is False  # fmt: skip
    plumbing_miss = gold_report(passed={("p.a", 0): False})
    assert paired.gold_guardrail(plumbing_miss, GOLD_SPEC, model="ckpt", weights="w@1")[0] is False


@pytest.mark.parametrize(("report", "match"), [
    (gold_report(model="other"), "model"),  # another checkpoint's probe
    (gold_report(weights="w@2"), "weights"),
    (gold_report(families=["p.a", "j.b"]), "families"),
    (gold_report(n=1), "n"),
    (gold_report(status="error"), "complete"),
    (gold_report(uncalibrated=2), "uncalibrated"),
])
def test_a_gold_probe_that_is_not_the_candidates_is_not_comparable(report, match):
    with pytest.raises(paired.NotComparable, match=match):
        paired.gold_guardrail(report, GOLD_SPEC, model="ckpt", weights="w@1")


def test_the_gencheck_guardrail():
    compare = {"runs": {"base": {"model": "base"}, "cand": {"model": "ckpt", "serving": {"weights": "w@1"}},
                        "noise": {"model": "base"}}, "clear_drops": []}  # fmt: skip
    ok, why = paired.gencheck_guardrail(compare, model="ckpt", weights="w@1")
    assert ok and "no clear drop" in why
    assert paired.gencheck_guardrail({**compare, "clear_drops": ["gsm8k"]}, model="ckpt", weights="w@1") == (False, "clear drop in gsm8k")
    with pytest.raises(paired.NotComparable, match="model"):
        paired.gencheck_guardrail(compare, model="another", weights="w@1")
