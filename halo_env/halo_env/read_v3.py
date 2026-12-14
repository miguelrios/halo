"""Rung 3's final read: the full 2-epoch child against its parent P, applied once (results/freeze-pins/
rung3-treatment-freeze*.md, "Read"; the bar is the calibration pin's, rung3-v3-calibration-pin.md, 36896a0).

KEEP needs every conjunct below. Each is computed, none short-circuits, and every value is printed:

- v3 (the v3_wf bank), ss0, child against P, paired by prompt: a prompt is better when the child passes more of its
  unseen worlds than P (``paired.compare``):
  - ``v3_net``: items better - items worse >= T;
  - ``v3_sign``: the one-sided exact sign test (ties dropped) has p < .05;
  - ``v3_write``: on the write-expecting subset, items better - items worse > 0. Each prompt is compared on its
    unseen worlds whose instance expects at least one write (``paired.compare``'s ``writes`` half; the worlds CALIB-V3's
    H-write counts), and a prompt with no such world is not in it;
  - ``v3_family_veto``: no v3 family with items worse - items better >= t.
- dev block 400 (``dev400_wf``), ss0: ``dev_not_worse`` (items better >= worse) and ``dev_family_veto`` at the
  workflow bar's t (spec.json ``keep_rule.workflow.family_veto.t``): keep rule v2.1's two dev guardrails.
- ``curated_net``: curated_wf ss0, items better - items worse >= -12.
- The frozen guards:
  - ``gold_probe``: keep rule v2.1's ``paired.gold_guardrail`` on the child's gold probe;
  - ``contamination``: ``paired.contamination_guardrail`` on the one SFTGATE manifest (gate judge_sft, version 2)
    whose ``combined_sha256`` is the pinned training file's (``recipe/qwen3.8-27b/inputs.json`` judge_sft_data,
    committed);
  - ``gencheck``: general_check, the child on seeds 1,2,3 against the frozen stock base on seeds 1,2,3 with the
    base on 4,5,6 as the noise band, no clear_drop in any of the four categories (knowledge and math bind here);
  - ``bfcl_irrelevance``: BFCL irrelevance, P minus the child, drops by at most 0.10, on 20 ids x seeds 1,2,3 complete.

Report only, never deciding: the matched v3 pairs at ss1 and ss2, keep rule v2.1 on curated_wf against P (P is the
stock base), and the do-nothing floor. Results from other seeds or single families can't rescue ss0. The KEEPCHECK class
coverage is not computed here.

T and t (v3) come from CALIB-V3's aggregates. The file must be the committed blob (``CALIBRATION``). P's inputs are
the three sessions that file names, read again by ``calib_v3.read_sessions``. Their files' sha256 and the recomputed
aggregates must equal the committed ones. Every child input names one weights digest, ``--child_weights``, which
differs from P's. Each v3 session names the pinned bank (manifest, gold). The curated and dev pairs are sampling seed 0
on both sides.

Exit 0 KEEP, 1 REVERT, 2 INCOMPLETE. INCOMPLETE covers a missing, unreadable, unbound or not-comparable input, a
conjunct that can't be computed, or any error the read stops on (shown by its type only). It is never a verdict: an INCOMPLETE read is INCOMPLETE even when another conjunct
failed. Output and record carry counts only, never a prompt id.

    PYTHONPATH=halo_env:worlds:bridge python -m halo_env.read_v3 --child_weights <repo@rev> \\
        --child_v3 <ss0> <ss1> <ss2> --curated <P curated_wf ss0> <child curated_wf ss0> \\
        --dev <P dev400_wf ss0> <child dev400_wf ss0> --gold <child gold_probe json> --data_manifest <manifest> ... \\
        --gencheck_base <dir s123> --gencheck_noise <dir s456> --gencheck_child <dir s123> --gencheck_p <dir s123> \\
        [--json <out>]
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import importlib.util
import io
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

from halo_env import general_check, paired

WORK = Path(__file__).resolve().parents[2]
CARD = WORK / "halo_env" / "cards" / "eval-q3b"
CALIBRATION = {"commit": "fa9c5d7", "path": "results/lane-c/v3-calibration/aggregates.json"}  # CALIB-V3 aggregates
SEEDS = (0, 1, 2)
VERDICT_SEED = 0  # the pin: v3 ss0 decides; ss1 and ss2 are reported
SIGN_P_MAX = 0.05  # one-sided exact sign p must be under this
CURATED_NET_MIN = -12  # old curated ss0 net >= -12 against P
BFCL_DROP_MAX = Fraction(1, 10)  # BFCL irrelevance, P minus the child, drops by at most 0.10
GENCHECK_CATEGORIES = ("instruction_following", "knowledge", "math", "tool_use")  # all four bind at this read
BFCL_IRRELEVANCE_IDS = 20  # 20 ids x seeds 1-3, complete
INPUTS = "recipe/qwen3.8-27b/inputs.json"  # judge_sft_data.sha256: the combined training file's pin
GATE = ("judge_sft", 2)  # SFTGATE v2
GC_SEEDS = {"base": [1, 2, 3], "noise": [4, 5, 6], "child": [1, 2, 3], "p": [1, 2, 3]}
IRRELEVANCE = "irrelevance"
CONJUNCTS = ("v3_net", "v3_sign", "v3_write", "v3_family_veto", "dev_not_worse", "dev_family_veto", "curated_net",
             "gold_probe", "gencheck", "bfcl_irrelevance", "contamination")
EXIT = {"KEEP": 0, "REVERT": 1, "INCOMPLETE": 2}


class Incomplete(Exception):
    """An input the read can't use: the read is INCOMPLETE (exit 2), never a verdict."""


@functools.cache
def _card(name: str):
    """An eval-q3b card module (evalspec, calib_v3, verify_rows), loaded once."""
    spec = importlib.util.spec_from_file_location(name, CARD / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- the decision (pure: comparisons and guard results in, a verdict out) -------------------------------------------


def _net(cell: Mapping[str, Any]) -> int:
    return cell["items_better"] - cell["items_worse"]


def decide(v3: Mapping[int, Mapping[str, Any] | None], dev: Mapping[str, Any] | None,
           curated: Mapping[str, Any] | None, guards: Mapping[str, tuple[bool | None, str]],
           bar: Mapping[str, int | None]) -> dict[str, Any]:  # fmt: skip
    """The read. ``v3``: {sampling seed: ``paired.compare`` of the child (B) against P (A), with the writes oracle};
    ``dev`` and ``curated``: the ss0 comparisons; ``guards``: {name: (passed, None when missing, why)} for
    gold_probe, gencheck, bfcl_irrelevance and contamination; ``bar``: {"T", "t"} (v3) and "dev_t" (block 400)."""
    got: dict[str, tuple[bool | None, str]] = {}
    T, t, dev_t = bar.get("T"), bar.get("t"), bar.get("dev_t")
    ss0 = v3.get(VERDICT_SEED)
    if ss0 is None or "all" not in ss0:
        for name in ("v3_net", "v3_sign", "v3_write", "v3_family_veto"):
            got[name] = (None, "no v3 ss0 pair")
    else:
        a = ss0["all"]
        b, w = a["items_better"], a["items_worse"]
        got["v3_net"] = (None, "T missing") if T is None else (
            b - w >= T, f"items better {b}, worse {w}, tied {a['items_tied']}: net {b - w:+d}, needs >= T {T}")
        p = paired.sign_p(w, b)
        got["v3_sign"] = (p < SIGN_P_MAX, f"one-sided exact sign p {p:.4g} (better {b}, worse {w}, ties dropped), "
                                          f"needs < {SIGN_P_MAX}")  # fmt: skip
        wr = ss0.get("writes")
        if wr is None or not wr.get("items"):
            got["v3_write"] = (None, "no write-expecting unseen world compared (no writes oracle, or no such prompt)")
        else:
            got["v3_write"] = (_net(wr) > 0, f"write-expecting subset: items better {wr['items_better']}, worse "
                                             f"{wr['items_worse']} of {wr['items']}: net {_net(wr):+d}, needs > 0")  # fmt: skip
        got["v3_family_veto"] = paired.dev_family_veto(paired.families(ss0), t)
    if dev is None:
        got["dev_not_worse"] = (None, "no dev block 400 pair")
        got["dev_family_veto"] = (None, "no dev block 400 pair")
    else:
        got["dev_not_worse"] = paired.dev_not_worse(dev)
        got["dev_family_veto"] = paired.dev_family_veto(paired.families(dev), dev_t)
    if curated is None:
        got["curated_net"] = (None, "no curated pair")
    else:
        c = curated["all"]
        got["curated_net"] = (_net(c) >= CURATED_NET_MIN, f"items better {c['items_better']}, worse {c['items_worse']}: "
                                                          f"net {_net(c):+d}, needs >= {CURATED_NET_MIN}")  # fmt: skip
    for name in ("gold_probe", "gencheck", "bfcl_irrelevance", "contamination"):
        got[name] = tuple(guards.get(name) or (None, "not given"))  # type: ignore[assignment]
    missing = [n for n in CONJUNCTS if got[n][0] is None]
    failed = [n for n in CONJUNCTS if got[n][0] is False]
    verdict = "INCOMPLETE" if missing else "REVERT" if failed else "KEEP"
    report = {}
    for seed in SEEDS:
        if seed != VERDICT_SEED and v3.get(seed) is not None:
            a = v3[seed]["all"]
            report[f"v3_ss{seed}"] = (f"items better {a['items_better']}, worse {a['items_worse']}: net {_net(a):+d}, "
                                      f"one-sided p {paired.sign_p(a['items_worse'], a['items_better']):.4g}; per family "
                                      + ", ".join(f"{f} {-(c['items_worse'] - c['items_better']):+d}"
                                                  for f, c in sorted(paired.families(v3[seed]).items())))  # fmt: skip
    return {"verdict": verdict, "missing": missing, "failed": failed,
            "conjuncts": {n: {"pass": got[n][0], "why": got[n][1]} for n in CONJUNCTS}, "report": report}


def render(record: Mapping[str, Any]) -> list[str]:
    lines = [f"READ-V3 {record['verdict']}" + (f": missing {', '.join(record['missing'])}" if record["missing"] else "")
             + (f"; failed {', '.join(record['failed'])}" if record["failed"] else "")]
    for name, c in record["conjuncts"].items():
        lines.append(f"  {name}: {'pass' if c['pass'] else 'missing' if c['pass'] is None else 'FAIL'}: {c['why']}")
    for name, text in record["report"].items():
        lines.append(f"  report only, {name}: {text}")
    return lines


# --- the inputs (files to comparisons, with every binding) ----------------------------------------------------------


def _git_bytes(commit: str, relpath: str) -> bytes | None:
    got = subprocess.run(["git", "show", f"{commit}:{relpath}"], cwd=WORK, capture_output=True)
    return got.stdout if got.returncode == 0 else None


def calibration(commit: str = CALIBRATION["commit"], relpath: str = CALIBRATION["path"]) -> dict[str, Any]:
    """CALIB-V3's aggregates, refused unless the working file is the committed blob and the headroom sufficed."""
    blob, path = _git_bytes(commit, relpath), WORK / relpath
    if blob is None or not path.is_file() or path.read_bytes() != blob:
        raise Incomplete(f"{relpath} is not the bytes committed at {commit}")
    cal = json.loads(blob)
    if cal.get("headroom") != "SUFFICIENT":
        raise Incomplete(f"the calibration says headroom {cal.get('headroom')!r}: the pin stops before training")
    for key in ("T", "t", "H"):
        if not isinstance(cal.get(key), int) or isinstance(cal.get(key), bool):
            raise Incomplete(f"the calibration has no integer {key}")
    return cal


def _seed_of(card, stem: str) -> Any:
    return card.load(stem)[0].get("sampling_seed")


def _quiet(fn, *args, **kw):
    """``fn`` with its stdout kept (evalspec prints check lines that name files); SystemExit becomes Incomplete."""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            return fn(*args, **kw)
    except SystemExit as exc:
        raise Incomplete(str(exc.code if exc.code is not None else exc)) from None


def v3_pairs(cal: Mapping[str, Any], child_weights: str, child_stems: Sequence[str], *, p_stems: Sequence[str] | None = None,
             require_committed: bool = True, check_serving: bool = True) -> dict[int, dict[str, Any]]:  # fmt: skip
    """{sampling seed: child against P on v3_wf}. P's sessions are the calibration's, read again through
    ``calib_v3.read_sessions`` and refused unless their files and recomputed aggregates are the committed ones; the
    child's go through the same reader under ``child_weights``."""
    calib, card = _card("calib_v3"), _card("evalspec")
    from halo_env import backends

    p_weights = cal.get("parent_weights")
    if not child_weights or child_weights == p_weights:
        raise Incomplete(f"the child's weights {child_weights!r} must be given and differ from P's {p_weights!r}")
    p_stems = list(p_stems or [cal["sessions"][f"ss{s}"]["stem"] for s in SEEDS])

    def read(stems, weights, who, records, require_session=False):  # the child's three bound to their session records
        try:
            return calib.read_sessions(stems, parent_weights=weights, require_committed=require_committed,
                                       check_serving=check_serving, require_session=require_session,
                                       records=records)  # fmt: skip
        except calib.Refused as why:
            raise Incomplete(f"{who}'s v3 sessions: {why}") from None

    p_rec: dict[int, Any] = {}
    c_rec: dict[int, Any] = {}  # the verified records, paired as read (pin c2.2): never a reload of the files
    p, child = read(p_stems, p_weights, "P", p_rec), read(child_stems, child_weights, "the child", c_rec, True)
    if p["files"] != cal.get("sessions"):
        raise Incomplete("P's v3 session files are not the ones the calibration read (stem or sha256)")
    for who, got in (("P", p), ("the child", child)):
        if got["bank"] != cal.get("bank"):
            raise Incomplete(f"{who}'s v3 sessions name another bank (manifest or gold) than the calibration's")
    again = calib.aggregates(p["families"], p["matrix"], p["write_failed_ss0"])
    differ = sorted(k for k, v in again.items() if cal.get(k) != v)
    if differ:
        raise Incomplete(f"P's sessions recompute other aggregates than the committed ones: {', '.join(differ)}")
    if child["ids"] != p["ids"]:
        raise Incomplete("the child's v3 sessions hold other prompts than P's, or another order")
    worlds = backends.load_worlds("halo_worlds")
    writes = card.writes_oracle(worlds)
    judged = lambda fid: bool(getattr(worlds.get(fid), "questions", None))  # noqa: E731
    out = {}
    for seed in SEEDS:
        _pm, p_eps, p_traj = p_rec[seed]
        _cm, c_eps, c_traj = c_rec[seed]
        try:
            out[seed] = paired.compare(p_eps, p_traj, c_eps, c_traj, judged=judged, writes=writes)
        except ValueError:  # its message names a prompt: the read prints none
            raise Incomplete(f"v3 ss{seed}: the child's and P's sessions don't pair (items, unseen seeds or a record)") from None
    return out


def climb_pair(child_weights: str, p_weights: str, p_stem: str, child_stem: str, which: str) -> dict[str, Any]:
    """``paired.compare`` of the child against P on the workflow-mode ``curated`` or ``dev`` eval at sampling seed 0,
    through evalspec's own pair checks, with both sides' weights bound."""
    card = _card("evalspec")
    from halo_env import backends

    spec = card.with_react(json.loads(card.SPEC.read_text()))
    worlds = backends.load_worlds("halo_worlds")
    want = card.eval_name(which, "workflow")
    _name, out, (meta_a, meta_b), _cells, _conduct = _quiet(card._pair, spec, worlds, p_stem, child_stem, "climb",
                                                            want=want, writes=card.writes_oracle(worlds))  # fmt: skip
    wa = (meta_a.get("serving") or {}).get("weights")
    if wa is None and _quiet(card._own_baseline, spec, p_stem):
        wa = (((spec.get("serving") or {}).get("pinned") or {}).get("facts") or {}).get("weights")
    for side, got, expect in (("P", wa, p_weights), ("the child", (meta_b.get("serving") or {}).get("weights"), child_weights)):
        if got != expect:
            raise Incomplete(f"{want}: {side}'s weights {got!r}, not {expect!r}")
    seeds = (meta_a.get("sampling_seed"), meta_b.get("sampling_seed"))
    if seeds != (VERDICT_SEED, VERDICT_SEED):
        raise Incomplete(f"{want}: sampling seeds {seeds} (P, child); the read is the ss0 pair")
    return {"out": out, "model": meta_b.get("model")}


def _gc_run(path: str | Path, name: str, weights: str) -> dict[str, Any]:
    try:
        run = general_check.load_run(path)
    except (OSError, ValueError, KeyError) as exc:
        raise Incomplete(f"general_check {name} run: {exc}") from None
    if list(run["meta"].get("seeds") or []) != GC_SEEDS[name]:
        raise Incomplete(f"the general_check {name} run is on seeds {run['meta'].get('seeds')}, the read pins {GC_SEEDS[name]}")
    got = (run["meta"].get("serving") or {}).get("weights")
    if got != weights:
        raise Incomplete(f"the general_check {name} run served {got!r}, not {weights!r}")
    return run


def _irrelevance(run: Mapping[str, Any], name: str) -> tuple[int, int]:
    """BFCL irrelevance passes and records, refused unless 20 ids each have exactly one scored record per seed."""
    rows = [r for r in run["records"] if r.get("category") == "tool_use" and r.get("subset") == IRRELEVANCE]
    cells = sorted((r.get("id"), r.get("seed")) for r in rows)
    ids = {i for i, _s in cells}
    full = sorted((i, s) for i in ids for s in GC_SEEDS[name])
    if len(ids) != BFCL_IRRELEVANCE_IDS or cells != full or any(r.get("score") is None for r in rows):
        raise Incomplete(f"BFCL {IRRELEVANCE} in the general_check {name} run is not {BFCL_IRRELEVANCE_IDS} ids x seeds "
                         f"{GC_SEEDS[name]} complete: {len(ids)} ids, {len(rows)} records, "
                         f"{sum(r.get('score') is None for r in rows)} endpoint errors")  # fmt: skip
    return int(sum(r["score"] for r in rows)), len(rows)


def combined_pin(relpath: str = INPUTS) -> str:
    """The combined training file's sha256 as the committed recipe inputs pin it (judge_sft_data)."""
    blob, path = _git_bytes("HEAD", relpath), WORK / relpath
    if blob is None or not path.is_file() or path.read_bytes() != blob:
        raise Incomplete(f"{relpath} is not the committed blob")
    got = (json.loads(blob).get("judge_sft_data") or {}).get("sha256")
    if not got:
        raise Incomplete(f"{relpath} pins no judge_sft_data sha256 yet")
    return got


def contamination(manifests: Sequence[Mapping[str, Any]], combined: str) -> tuple[bool | None, str]:
    """``paired.contamination_guardrail`` on the one SFTGATE v2 manifest bound to the combined training file. Any other
    manifest count, gate kind or version, or a manifest for another file, leaves the guard missing (INCOMPLETE)."""
    if len(manifests) != 1:
        return None, f"{len(manifests)} training-data manifests given; the read takes the one SFTGATE manifest"
    gate = manifests[0].get("gate") if isinstance(manifests[0].get("gate"), Mapping) else {}
    if (gate.get("kind"), gate.get("version")) != GATE:
        return None, f"gate kind {gate.get('kind')!r} version {gate.get('version')!r}, not SFTGATE {GATE[0]} v{GATE[1]}"
    if manifests[0].get("combined_sha256") != combined:
        return None, "the manifest gated another training file than the pinned combined sha"
    ok, why = paired.contamination_guardrail(list(manifests))
    return ok, f"combined sha bound; {why}"


def gencheck_guards(base: str, noise: str, child: str, p: str, *, base_weights: str, p_weights: str,
                    child_weights: str) -> dict[str, tuple[bool | None, str]]:  # fmt: skip
    """``gencheck`` (the child against the frozen stock base, the base's noise band) and ``bfcl_irrelevance`` (P minus
    the child)."""
    runs = {"base": _gc_run(base, "base", base_weights), "noise": _gc_run(noise, "noise", base_weights),
            "child": _gc_run(child, "child", child_weights), "p": _gc_run(p, "p", p_weights)}
    record, _ = general_check.server_args_check(runs)
    if not record["comparable"]:
        raise Incomplete(f"general_check server args differ: {', '.join(record['differ'])}")
    try:
        rows = general_check.paired(runs["base"], runs["child"], noise=runs["noise"])
    except general_check.Refused as exc:
        raise Incomplete(f"general_check child vs base: {exc}") from None
    categories = list(GENCHECK_CATEGORIES)
    if any(c not in rows or rows[c]["band"] is None for c in categories):
        raise Incomplete("general_check has a category with no row or no noise band")
    drops = [c for c in categories if rows[c]["clear_drop"]]
    gc = (not drops, ("clear drop in " + ", ".join(drops) + "; " if drops else "no clear drop; ")
          + "; ".join(f"{c} D {rows[c]['D']:+.4f} (threshold {rows[c]['threshold']:.4f})" for c in categories))
    (pp, pn), (cp, cn) = _irrelevance(runs["p"], "p"), _irrelevance(runs["child"], "child")
    drop = Fraction(pp, pn) - Fraction(cp, cn)
    bfcl = (drop <= BFCL_DROP_MAX, f"BFCL irrelevance P {pp}/{pn} -> child {cp}/{cn}, drop {float(drop):.4f}, needs "
                                   f"<= {float(BFCL_DROP_MAX):.2f}")  # fmt: skip
    return {"gencheck": gc, "bfcl_irrelevance": bfcl}


def read(args: argparse.Namespace, cal: Mapping[str, Any] | None = None, *, require_committed: bool = True,
         check_serving: bool = True, combined: str | None = None) -> dict[str, Any]:  # fmt: skip
    """Every input, bound and compared, then :func:`decide`. Any :class:`Incomplete` makes the read INCOMPLETE."""
    cal = cal if cal is not None else calibration()
    p_weights = cal["parent_weights"]
    card = _card("evalspec")
    spec = json.loads(card.SPEC.read_text())
    dev_t = ((card.bar(spec, "workflow").get("family_veto")) or {}).get("t")
    v3 = v3_pairs(cal, args.child_weights, args.child_v3, require_committed=require_committed,
                  check_serving=check_serving)
    cur = climb_pair(args.child_weights, p_weights, *args.curated, "curated")
    dev = climb_pair(args.child_weights, p_weights, *args.dev, "dev")
    guards = gencheck_guards(args.gencheck_base, args.gencheck_noise, args.gencheck_child, args.gencheck_p,
                             base_weights=p_weights if args.base_weights is None else args.base_weights,
                             p_weights=p_weights, child_weights=args.child_weights)  # fmt: skip
    try:
        gold = json.loads(Path(args.gold).read_text()) if args.gold else None
        manifests = [json.loads(Path(m).read_text()) for m in args.data_manifest or []]
    except (OSError, ValueError) as exc:
        raise Incomplete(f"gold or data manifest: {exc}") from None
    try:
        if gold is None:
            guards["gold_probe"] = (None, "not given (--gold)")
        else:
            problem = card.gold_executor_problem(spec, gold)
            if problem:
                raise paired.NotComparable(problem)
            guards["gold_probe"] = paired.gold_guardrail(gold, spec["gold_probe"], model=cur["model"],
                                                         weights=args.child_weights)  # fmt: skip
    except paired.NotComparable as exc:
        raise Incomplete(f"gold probe: {exc}") from None
    combined = combined_pin() if combined is None else combined
    guards["contamination"] = contamination(manifests, combined)
    record = decide(v3, dev["out"], cur["out"], guards, {"T": cal["T"], "t": cal["t"], "dev_t": dev_t})
    record["report"].update(keep_v21(record, cur["out"], ((card.bar(spec, "workflow").get("noise_band")) or {}).get("value")))
    record["bound"] = {"calibration": CALIBRATION, "T": cal["T"], "t": cal["t"], "H": cal["H"], "dev_t": dev_t,
                       "parent_weights": p_weights, "child_weights": args.child_weights, "bank": cal["bank"],
                       "p_sessions": cal["sessions"], "combined_sha256": combined}  # fmt: skip
    return record


def keep_v21(record: Mapping[str, Any], curated: Mapping[str, Any], band: float | None) -> dict[str, str]:
    """Report only: keep rule v2.1 on curated_wf against P (the stock base), on the guards this read already decided,
    and its do-nothing floor. Neither moves the verdict."""
    floor = paired.do_nothing_floor(curated)
    got = {g: record["conjuncts"][g]["pass"] for g in paired.GUARDRAILS if g in record["conjuncts"]}
    got["do_nothing_floor"] = floor[0]
    try:
        v21, why = paired.keep(curated["all"], band, got, seeds=(VERDICT_SEED, VERDICT_SEED))
    except paired.NotComparable as exc:
        v21, why = "not computed", str(exc)
    return {"keep_rule_v2.1_vs_stock_base": f"{v21}: {why}", "do_nothing_floor_curated": floor[1]}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--child_weights", required=True, help="the child's served weights, as every child file names them")
    ap.add_argument("--child_v3", nargs=3, required=True, help="the child's v3_wf sessions at sampling seeds 0, 1, 2")
    ap.add_argument("--curated", nargs=2, required=True, metavar=("P", "CHILD"), help="curated_wf at sampling seed 0")
    ap.add_argument("--dev", nargs=2, required=True, metavar=("P", "CHILD"), help="dev400_wf at sampling seed 0")
    ap.add_argument("--gold", help="the child's gold probe report")
    ap.add_argument("--data_manifest", nargs="*", help="the child's training-data manifests (SFTGATE)")
    ap.add_argument("--gencheck_base", required=True, help="general_check run dir: the frozen stock base, seeds 1,2,3")
    ap.add_argument("--gencheck_noise", required=True, help="general_check run dir: the stock base, seeds 4,5,6")
    ap.add_argument("--gencheck_child", required=True, help="general_check run dir: the child, seeds 1,2,3")
    ap.add_argument("--gencheck_p", required=True, help="general_check run dir: P, seeds 1,2,3")
    ap.add_argument("--base_weights", help="the stock base's weights in the general_check runs (default: P's)")
    ap.add_argument("--json", help="write the record here")
    args = ap.parse_args(argv)
    try:
        record = read(args)
    except Incomplete as why:
        record = {"verdict": "INCOMPLETE", "refused": str(why)}
        print(f"READ-V3 INCOMPLETE: {why}")
    except Exception as exc:  # noqa: BLE001  (a crash is never a verdict; its message may name a prompt, so not shown)
        record = {"verdict": "INCOMPLETE", "refused": f"the read stopped on {type(exc).__name__}"}
        print(f"READ-V3 INCOMPLETE: {record['refused']}")
    else:
        print("\n".join(render(record)))
    if args.json:
        Path(args.json).write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    return EXIT[record["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
