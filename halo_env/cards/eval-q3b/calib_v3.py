#!/usr/bin/env python3
"""Rung 3's parent calibration on the v3 judged dev bank (freeze-pins/rung3-v3-calibration-pin.md, 36896a0): from P's
three committed v3_wf sessions at sampling seeds 0, 1 and 2, the pin's aggregates and nothing else.

- the 240 x 3 matrix of unseen-pass counts (0 to 4), rows in the manifest's order, columns ss0, ss1, ss2. It goes to
  ``<out>/sealed-matrix.json`` and is never printed;
- per pair 0->1, 0->2, 1->2: B and W, the prompts whose second score rises or falls (and the same per family);
- A unrounded = max over the pairs of max(|B - W|, 2 sqrt(B + W)), and T = max(4, floor(A) + 1);
- t-null: the smallest positive integer with at most 10% chance of any family false veto under the exact within-item
  seed-assignment null (``paired.veto_threshold``), and t = max(t-null, 1 + the largest family W - B over the six
  ordered pairs) (``paired.veto_t``);
- H = ss0 prompts below 4/4, H by family and seed, H-write = ss0 prompts with any failed write-expecting unseen world
  (the pinned gold's ``expected.writes`` non-empty), H - T, and HEADROOM INSUFFICIENT when H < T, 2^-H >= .05 or
  H-write = 0.

It refuses, printing counts only, unless: there are three sessions at sampling seeds exactly 0, 1 and 2; each one's
files are committed unchanged; verify_rows says VERIFIED and check_eval (meta, items in manifest order, system prompt,
cell sizes, serving facts) accepts it as v3_wf; each names the pinned items manifest, whose bytes are those of its
pinned commit; the gold file is the pinned one and its write-expecting runs are spec.json's cell sizes; and every
session's ``serving.weights`` is ``--parent_weights``. A model's refused script is a session row like any other and
scores zero; a host fault (an errored or invalid episode, an infra_error run) refuses the session.

    PYTHONPATH=halo_env:worlds:bridge python halo_env/cards/eval-q3b/calib_v3.py <stem> <stem> <stem> \
        --parent_weights <repo@revision> --out <dir>

Writes ``<out>/aggregates.json`` (what is printed, the session files' sha256 and the matrix file's) and
``<out>/sealed-matrix.json``. Exit 0 when headroom suffices, 3 on HEADROOM INSUFFICIENT, 2 when refused.

``--bank r4_wf`` (R4CAL, lead 12-02 15:40) runs the same method on rung 4's bank, spec.json's banks.r4_wf, read
through the worlds its meta names; ``--bank r5_wf`` (lead 12-03 09:01Z) runs it on rung 5's bank, banks.r5_wf (R5-BANK,
manifest 203d1c2), the same way. Every bank also reports the wrapped prompts at ss0: the WRAPRATE classifier
(``halo_env.wraprate``) on each ss0 prompt's final script, wrapped = ``named_uncalled``, ``anonymous_unparsable`` or
``async_closure_rejected``, with the five class counts. It is report only and decides nothing; a classifier that can't
run records "not computed" and never refuses. Each prompt's class goes to the sealed matrix only.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import itertools
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[2]
BANK = "v3_wf"  # the default bank (CALIB-V3)
PINS = {"v3_wf": "results/freeze-pins/rung3-v3-calibration-pin.md (36896a0)",
        "r4_wf": "lead 2026-12-02 15:40 (R4CAL): CALIB-V3's method on rung 4's bank",
        "r5_wf": "lead 2026-12-03 09:01Z (R5-BANK 203d1c2): CALIB-V3's method on rung 5's bank"}  # fmt: skip
TAGS = {"v3_wf": "v3", "r4_wf": "r4", "r5_wf": "r5"}
WRAP_CLASSES = ("named_uncalled", "anonymous_unparsable", "async_closure_rejected")  # wraprate's wrap classes
SEEDS = (0, 1, 2)
PAIRS = ((0, 1), (0, 2), (1, 2))  # the band's pairs (second against first)
FULL = 4  # unseen worlds per prompt: below FULL is headroom
T_FLOOR = 4
P_MAX_INV = 20  # 2^-H >= .05 (= 1/20) is insufficient, i.e. 2^H <= 20, in integers
WRITES_CELL = "all|dev|judged|writes"


class Refused(Exception):
    """A session set the pin does not let the calibration read."""


def _module(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --- the aggregates (pure: a matrix in, numbers out) ----------------------------------------------------------------


def floor_band(b: int, w: int) -> int:
    """floor(max(|b - w|, 2 sqrt(b + w))) in integers: floor(2 sqrt(n)) = isqrt(4n)."""
    return max(abs(b - w), math.isqrt(4 * (b + w)))


def aggregates(families: Sequence[str], matrix: Sequence[Sequence[int]], write_failed_ss0: Sequence[bool]) -> dict[str, Any]:
    """The pin's aggregates from per-prompt rows: ``families[i]``, ``matrix[i]`` = unseen passes at ss0, ss1, ss2 and
    ``write_failed_ss0[i]`` = some write-expecting unseen world of prompt i failed at ss0."""
    from halo_env import paired

    if not (len(families) == len(matrix) == len(write_failed_ss0)) or not matrix:
        raise ValueError("families, matrix and write mask need one row per prompt, at least one")
    for row in matrix:
        if len(row) != len(SEEDS) or any(not isinstance(x, int) or isinstance(x, bool) or not 0 <= x <= FULL for x in row):
            raise ValueError(f"each matrix row is {len(SEEDS)} integers from 0 to {FULL}")
    fams = sorted(set(families))
    pairs, cells = {}, []
    for a, b in PAIRS:
        up = [i for i, r in enumerate(matrix) if r[b] > r[a]]
        down = [i for i, r in enumerate(matrix) if r[b] < r[a]]
        by_fam = {f: {"B": sum(families[i] == f for i in up), "W": sum(families[i] == f for i in down)} for f in fams}
        pairs[f"{a}->{b}"] = {"B": len(up), "W": len(down), "families": by_fam}
        cells.append({"items_better": len(up), "items_worse": len(down)})
    band = paired.noise_band(cells)
    floor_a = max(floor_band(c["items_better"], c["items_worse"]) for c in cells)
    triples = collections.defaultdict(list)
    for f, row in zip(families, matrix):
        triples[f].append(tuple(row))
    null = paired.veto_threshold(dict(triples))
    ordered = {}
    for a, b in itertools.permutations(range(len(SEEDS)), 2):
        ordered[f"{a}->{b}"] = {f: sum(1 for g, r in zip(families, matrix) if g == f and r[b] < r[a])
                                - sum(1 for g, r in zip(families, matrix) if g == f and r[b] > r[a]) for f in fams}
    veto = paired.veto_t(null["t"], ordered)
    h_by = {str(s): {f: sum(1 for g, r in zip(families, matrix) if g == f and r[s] < FULL) for f in fams} for s in SEEDS}
    h = sum(h_by["0"].values())
    h_write = sum(1 for flag in write_failed_ss0 if flag)
    t_big = max(T_FLOOR, floor_a + 1)
    reasons = [why for why, hit in ((f"H {h} < T {t_big}", h < t_big),
                                    (f"2^-H >= .05 (H {h})", 2**h <= P_MAX_INV),
                                    ("H-write 0", h_write == 0)) if hit]  # fmt: skip
    return {
        "prompts": len(matrix),
        "family_prompts": {f: families.count(f) for f in fams},
        "pairs": pairs,
        "A": band,
        "T": t_big,
        "t_null": null["t"],
        "t_null_false_veto": null["tail_rates"][str(null["t"])],
        "max_false_veto": null["max_false_veto"],
        "ordered_pairs_family_W_minus_B": ordered,
        "t_base_pairs": veto["t_base_pairs"],
        "t": veto["t"],
        "H": h,
        "H_by_seed_family": h_by,
        "H_write": h_write,
        "H_minus_T": h - t_big,
        "headroom": "INSUFFICIENT" if reasons else "SUFFICIENT",
        "insufficient_because": reasons,
    }


def render(agg: dict[str, Any]) -> list[str]:
    """The printed form: the aggregates and nothing per prompt."""
    fams = list(agg["family_prompts"])
    out = [f"prompts {agg['prompts']}: " + ", ".join(f"{f} {n}" for f, n in agg["family_prompts"].items())]
    for name, p in agg["pairs"].items():
        out.append(f"pair {name}: B {p['B']}, W {p['W']}; by family "
                   + ", ".join(f"{f} B {p['families'][f]['B']} W {p['families'][f]['W']}" for f in fams))  # fmt: skip
    out.append(f"A {agg['A']!r} (unrounded); T {agg['T']}")
    out.append(f"t-null {agg['t_null']} (any-family false veto {agg['t_null_false_veto']:.4f} <= {agg['max_false_veto']}); "
               f"1 + max family W-B over the six ordered pairs {agg['t_base_pairs']}; t {agg['t']}")  # fmt: skip
    for name, nets in agg["ordered_pairs_family_W_minus_B"].items():
        out.append(f"  ordered pair {name}: family W-B " + ", ".join(f"{f} {n:+d}" for f, n in nets.items()))
    out.append(f"H (ss0 prompts below 4/4) {agg['H']}; H-write {agg['H_write']}; H-T {agg['H_minus_T']:+d}")
    for s, by in agg["H_by_seed_family"].items():
        out.append(f"  H at ss{s}: {sum(by.values())}; " + ", ".join(f"{f} {n}" for f, n in by.items()))
    if agg["headroom"] == "INSUFFICIENT":
        out.append(f"HEADROOM INSUFFICIENT: {'; '.join(agg['insufficient_because'])}")
    else:
        out.append("headroom sufficient: H >= T, 2^-H < .05, H-write > 0")
    return out


# --- the wrapped-prompt count (report only) --------------------------------------------------------------------------


def wraps(trajectories: Sequence[dict[str, Any]]) -> tuple[dict[str, Any], list[str | None]]:
    """``(counts, each trajectory's final-script class)``; ``({"not_computed": why}, [None, ...])`` when the
    classifier can't run."""
    from halo_env import wraprate

    try:
        rows = wraprate.episodes(trajectories)
    except (RuntimeError, OSError, subprocess.TimeoutExpired, SystemExit) as why:
        return {"not_computed": (str(why).splitlines() or [type(why).__name__])[0][:200]}, [None] * len(trajectories)
    per = [r["final"]["class"] for r in rows]
    final = {c: per.count(c) for c in wraprate.CLASSES}
    return {"episodes": len(per), "wrapped": sum(final[c] for c in WRAP_CLASSES), "final": final,
            "classifier_sha256": sha256(wraprate.CLASSIFIER.read_bytes())}, per  # fmt: skip


def wrap_line(w: dict[str, Any]) -> str:
    if "not_computed" in w:
        return f"wrapped prompts at ss0 (final reply): not computed ({w['not_computed']})"
    classes = ", ".join(f"{c} {n}" for c, n in w["final"].items())
    return f"wrapped prompts at ss0 (final reply): {w['wrapped']} of {w['episodes']} ({classes}; report only)"


# --- the sessions --------------------------------------------------------------------------------------------------


def committed(path: Path) -> bool:
    """The file is tracked and its bytes are HEAD's."""
    try:
        relpath = path.resolve().relative_to(WORK)
    except ValueError:
        return False
    head = subprocess.run(["git", "rev-parse", f"HEAD:{relpath}"], cwd=WORK, capture_output=True, text=True)
    here = subprocess.run(["git", "hash-object", str(path)], cwd=WORK, capture_output=True, text=True)
    return head.returncode == 0 and here.returncode == 0 and head.stdout.strip() == here.stdout.strip()


def name_of(stem: str) -> str:
    """A stem relative to the work tree, or its last part outside it (never a machine path)."""
    path = Path(stem) if Path(stem).is_absolute() else WORK / stem
    try:
        return str(path.resolve().relative_to(WORK))
    except ValueError:
        return path.name


def committed_bytes(path: str | Path, shas: dict[str, str]) -> bool:
    """The session pair at ``path`` (no suffix) as verify_rows read it (``shas``) is HEAD's blob at its own name under
    WORK: the check is on the bytes read, so nothing read later can differ from what passed (pin c2.2)."""
    for suffix, key in ((".json", "summary_sha256"), (".trajectories.jsonl", "trajectories_sha256")):
        try:
            rel = str(Path(f"{path}{suffix}").relative_to(WORK))
        except ValueError:
            return False
        blob = git_bytes("HEAD", rel)
        if blob is None or hashlib.sha256(blob).hexdigest() != shas.get(key):
            return False
    return True


def loaded_records(summary: dict[str, Any], lines: list[dict[str, Any]]) -> tuple[Any, Any, Any]:
    """verify_rows.read's records as check_eval's ``loaded`` (meta, {id: episode}, {id: trajectory line})."""
    return summary["meta"], {r["id"]: r for r in summary["episodes"]}, {e["id"]: e for e in lines if "id" in e}


def git_bytes(commit: str, relpath: str) -> bytes | None:
    got = subprocess.run(["git", "show", f"{commit}:{relpath}"], cwd=WORK, capture_output=True)
    return got.stdout if got.returncode == 0 else None


def session_record(stem: str) -> Path:
    """The session record a run writes beside its eval files: ``<dir>/session__<model>.json`` for an eval stem
    ``<dir>/<bank>__<model>__seed<n>`` (halo_modal's names). Refused for a stem of another form."""
    path = Path(stem) if Path(stem).is_absolute() else WORK / stem
    parts = path.name.split("__")
    if len(parts) < 3 or not parts[-1].startswith("seed") or not parts[-1][4:].isdigit():
        raise Refused(f"{name_of(stem)} is not a <bank>__<model>__seed<n> stem, so it names no session record")
    return path.parent / f"session__{'__'.join(parts[1:-1])}.json"


def bind_session(stem: str, meta: dict[str, Any], *, require: bool, expected: str | None = None,
                 require_committed: bool = True) -> str | None:
    """The eval record's session id, bound to its run (review 2337a): an id the record carries (evalspec's
    VARIABLE_META lets ``session_id`` differ, so check_eval alone accepts any) must be a non-empty string equal to the
    ``session_id`` of the session record its run wrote beside it (:func:`session_record`, committed unchanged when
    ``require_committed``) and to ``expected`` when given. ``require``: a record without the key is refused too (a
    child's); else such a record is legacy (CW's and P's, which predate session ids) and returns None, bound by its
    caller's file pins instead. Called before any comparison; a mismatch or a missing id is Refused."""
    if "session_id" not in meta and not require:
        return None
    rec = session_record(stem)
    try:  # the registered name, never resolved (review 0034a): a symlinked record or directory is another file's blob
        relpath = rec.relative_to(WORK)
    except ValueError:
        relpath = None
    if relpath is None or ".." in relpath.parts or any((WORK / Path(*relpath.parts[:i])).is_symlink()
                                                       for i in range(1, len(relpath.parts) + 1)):
        raise Refused(f"{name_of(str(rec))} is not the registered session record (outside the tree, or a symlink)")
    try:
        buf = rec.read_bytes()  # read once: the bytes checked against HEAD are the bytes parsed (review 2350a item 2)
    except OSError:
        buf = None
    if require_committed and (buf is None or git_bytes("HEAD", str(relpath)) != buf):
        raise Refused(f"{name_of(str(rec))} is not committed unchanged")
    try:
        sid = json.loads(buf).get("session_id")
    except (TypeError, ValueError, AttributeError):
        sid = None
    got = meta.get("session_id")
    if not isinstance(sid, str) or not sid or got != sid or (expected is not None and expected != sid):
        raise Refused(f"{name_of(stem)} carries session_id {got!r}, not its session record's {sid!r}"
                      + ("" if expected is None else f" (expected {expected!r})"))
    return sid


def read_sessions(stems: Sequence[str], *, parent_weights: str, bank_name: str = BANK, require_committed: bool = True,
                  check_serving: bool = True, require_session: bool = False,
                  records: dict[int, tuple[Any, Any, Any]] | None = None) -> dict[str, Any]:  # fmt: skip
    """The matrix and its inputs, or :class:`Refused` (whose message names no prompt). Each session's id is bound by
    :func:`bind_session` (``require_session``: a child's three, where no file pin binds them) before any matrix.
    Each session's files are read once (pin c2.2, review 0115a): the bytes hashed, compared with HEAD and verified are
    the records check_eval checks and the matrix counts. ``records``, when given, receives them as
    {sampling seed: (meta, episodes, trajectories)}, so a caller pairs what was verified instead of reading again."""
    from halo_env import backends, dataset, paired

    card, verifier = _module("evalspec"), _module("verify_rows")
    raw = json.loads(card.SPEC.read_text())
    spec = card.with_react(raw)
    BANK = bank_name  # noqa: N806 (the bank this read checks every session against)
    bank = (raw.get("banks") or {}).get(BANK)
    if BANK not in PINS or not bank:
        raise Refused(f"spec.json has no banks.{BANK}")
    if len(stems) != len(SEEDS):
        raise Refused(f"three sessions (ss0, ss1, ss2), got {len(stems)}")
    pin = bank["manifest"]
    manifest_path = WORK / pin["path"]
    here = manifest_path.read_bytes() if manifest_path.exists() else None
    if here is None or here != git_bytes(pin["commit"], pin["path"]):
        raise Refused(f"the items manifest is not the bytes of its pinned commit {pin['commit']}")
    manifest = json.loads(here)
    if dataset.canon_sha256(manifest["ids"]) != pin["ids_sha256"] or manifest.get("ids_sha256") != pin["ids_sha256"]:
        raise Refused("the items manifest's ids are not the pinned ones")
    if manifest.get("spec_items_sha256") != pin["spec_items_sha256"]:
        raise Refused("the items manifest's items are not the pinned ones")
    gold, problem = verifier.read_gold(bank)
    if problem:
        raise Refused(f"gold: {problem}")
    items = bank["items"]
    ids = [it["id"] for it in items]
    if ids != manifest["ids"]:
        raise Refused(f"spec.json's {BANK} items are not the manifest's, in order")
    writes = {(i, s): bool((gold.get((i, s)) or {}).get("writes")) for it in items for i in (it["id"],) for s in it["unseen_seeds"]}
    want = bank["cell_sizes"][WRITES_CELL]
    target = sum(1 for it in items if (gold.get((it["id"], it["prompt_seed"])) or {}).get("writes"))
    got = {"items": target, "unseen_n": sum(writes.values())}  # the cell counts an item by its target world's writes
    if got != {"items": want["items"], "unseen_n": want["unseen_n"]}:
        raise Refused(f"the gold's write-expecting unseen runs are {got}, spec.json's {WRITES_CELL} {want}")
    worlds = dataset.bank_worlds(bank, backends.load_worlds("halo_worlds"))
    by_seed, files = {}, {}
    for stem in stems:
        path = card.path_of(stem)
        summary, lines, shas = verifier.read(str(path))
        if require_committed and not committed_bytes(path, shas):
            raise Refused(f"a session's files are not committed unchanged ({name_of(stem)})")
        counts, failures = verifier.verify(summary, lines, raw)
        if failures or counts.get("spec_eval") != BANK:
            raise Refused(f"verify_rows: {name_of(stem)} is not VERIFIED as {BANK} ({len(failures)} failures)")
        ok, _line, (meta, eps, traj) = card.check_eval(spec, BANK, str(path), worlds, check_serving=check_serving,
                                                       loaded=loaded_records(summary, lines))  # fmt: skip
        if not ok:
            raise Refused(f"check_eval does not accept {name_of(stem)} as {BANK}")
        if meta.get("items_manifest") != {"path": pin["path"], "ids_sha256": pin["ids_sha256"],
                                          "spec_items_sha256": pin["spec_items_sha256"]}:  # fmt: skip
            raise Refused(f"{name_of(stem)} names another items manifest than the pinned one")
        bind_session(stem, meta, require=require_session, require_committed=require_committed)
        weights = (meta.get("serving") or {}).get("weights")
        if weights != parent_weights:
            raise Refused(f"{name_of(stem)} served weights {weights!r}, not the parent's {parent_weights!r}")
        seed = meta.get("sampling_seed")
        if seed not in SEEDS or seed in by_seed:
            raise Refused(f"sampling seeds must be exactly {list(SEEDS)}, each once; {name_of(stem)} has {seed!r}")
        by_seed[seed] = traj
        if records is not None:
            records[seed] = (meta, eps, traj)
        files[f"ss{seed}"] = {"stem": name_of(stem), **shas}
    families, matrix, write_failed = [], [], []
    for it in items:
        rid = it["id"]
        passes = [paired.unseen_passes(by_seed[s][rid]) for s in SEEDS]
        families.append(it["family_id"])
        matrix.append([sum(p.values()) for p in passes])
        write_failed.append(any(writes[(rid, s)] and not passes[0].get(int(s), False) for s in it["unseen_seeds"]))
    wrap, wrap_per = wraps([by_seed[0][rid] for rid in ids])
    return {"ids": ids, "bank_name": BANK, "wraps_ss0": wrap, "wrap_final_ss0": wrap_per, "families": families, "matrix": matrix, "write_failed_ss0": write_failed,
            "files": dict(sorted(files.items())), "parent_weights": parent_weights,
            "bank": {"manifest": pin, "gold_sha256": bank["gold"]["sha256"]}}  # fmt: skip


def calibrate(stems: Sequence[str], out: Path, *, parent_weights: str, bank: str = BANK, require_committed: bool = True,
              check_serving: bool = True, pin_label: str | None = None) -> tuple[dict[str, Any], list[str]]:  # fmt: skip
    """Read, compute and write both files; ``(aggregates record, printed lines)``. ``pin_label`` names a run that is
    not the bank's pinned calibration (another parent, a candidate): it replaces the record's ``pin`` and the first
    printed line's "calibration of P". Without it both are byte for byte as before."""
    if pin_label is not None and not pin_label.strip():
        raise Refused("--pin_label must name the run")
    got = read_sessions(stems, parent_weights=parent_weights, bank_name=bank, require_committed=require_committed,
                        check_serving=check_serving)  # fmt: skip
    tag = TAGS[bank]
    agg = aggregates(got["families"], got["matrix"], got["write_failed_ss0"])
    out.mkdir(parents=True, exist_ok=True)
    matrix_doc = {"what": f"{tag} calibration ({bank}): unseen passes per prompt at ss0, ss1, ss2, whether a "
                          "write-expecting unseen world failed at ss0, and the ss0 final script's WRAPRATE class; "
                          f"per-prompt {tag} outcomes, never printed",
                  "columns": ["ss0", "ss1", "ss2", "write_failed_ss0", "wrap_final_ss0"],
                  "rows": [[i, *m, w, c] for i, m, w, c in zip(got["ids"], got["matrix"], got["write_failed_ss0"],
                                                               got["wrap_final_ss0"])],
                  "files": got["files"]}  # fmt: skip
    matrix_bytes = (json.dumps(matrix_doc, indent=1, ensure_ascii=False) + "\n").encode()
    (out / "sealed-matrix.json").write_bytes(matrix_bytes)
    record = {"pin": PINS[bank] if pin_label is None else pin_label, "eval": bank,
              "parent_weights": got["parent_weights"], "bank": got["bank"], "sessions": got["files"],
              "matrix_sha256": sha256(matrix_bytes), **agg, "wraps_ss0": got["wraps_ss0"]}  # fmt: skip
    (out / "aggregates.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    who = "calibration of P" if pin_label is None else f"{pin_label}: calibration of the parent"
    lines = [f"{tag} {who} (weights {got['parent_weights']}) on {bank}, manifest {got['bank']['manifest']['commit']}",
             *(f"  {k} {v['stem']}: summary {v['summary_sha256'][:12]}, trajectories {v['trajectories_sha256'][:12]}"
               for k, v in got["files"].items()),
             *render(agg), wrap_line(got["wraps_ss0"])]  # fmt: skip
    return record, lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stems", nargs=3, help="P's three session stems on the bank (any order; read by sampling seed)")
    parser.add_argument("--bank", choices=sorted(PINS), default=BANK, help="spec.json's bank: v3_wf (CALIB-V3), r4_wf (R4CAL) or r5_wf (R5-BANK)")
    parser.add_argument("--parent_weights", required=True, help="P's served weights, as each session's meta.serving.weights")
    parser.add_argument("--out", required=True, help="directory for aggregates.json and sealed-matrix.json")
    parser.add_argument("--pin_label", default=None,
                        help="the record's pin for a run that is not the bank's pinned calibration (default: the pin)")
    args = parser.parse_args(argv)
    try:
        record, lines = calibrate(args.stems, Path(args.out), parent_weights=args.parent_weights, bank=args.bank,
                                  pin_label=args.pin_label)  # fmt: skip
    except Refused as why:
        print(f"REFUSED: {why}")
        return 2
    print("\n".join(lines))
    print(f"aggregates sha256 {sha256((Path(args.out) / 'aggregates.json').read_bytes())}")
    return 3 if record["headroom"] == "INSUFFICIENT" else 0


if __name__ == "__main__":
    sys.exit(main())
