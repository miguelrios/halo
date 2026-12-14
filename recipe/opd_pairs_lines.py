"""OPD-PAIRS: preference pairs from step-OPD's s2 blind filter, for one DPO pass on CW (Peer 2205n lever #2).

Each pair is one s2 anchor whose patch converted (step_opd.converted: the row admitted by the per-row AST rule and
the patched script passing all 4 hidden and all 4 clear blind worlds the CW draft failed at least one of):

- ``prompt``: the anchor's prompt messages (a system then a user message), byte for byte, from the s1 selection;
- ``rejected``: CW's failing draft, the selection record's ``reply`` (its sha256 the record's ``reply_sha256``);
- ``chosen``: the AST-minimal verified patch spliced into that draft, s2's ``facts.edited_reply``.

The inputs are committed blobs only, read at their pinned commits (:data:`S2`, :data:`SELECTION`), never a working
file: s2's ``results.jsonl`` and ``verdict.json`` (``step_opd.py filter --out DIR``) and the s1 ``selection.json``
the filter ran on. Stage 1 of the pre-stated bar (peer-push-2205n.md section 1.4 item 2) refuses the whole build,
writing nothing, unless:

1. the results are exactly one per selection anchor (no repeat, no stranger, at most step_opd.N_TARGETS), each naming
   its anchor's procedure, and no anchor's blind run had an infra error;
2. there are 0 clear breaks over every patch (recounted from the results; ``verdict.json`` must say the same count
   and the same conversions);
3. at least :data:`MIN_PAIRS` clean pairs across at least :data:`MIN_PROCS` procedures (every converted anchor is a
   pair: no per-procedure cap, no filter, no refill);
4. both sides of every pair, as message rows, give 0 R4BANK conflicts (``r4bank_guard.conflicts``) and 0 R5BANK
   conflicts (``r5bank_guard.Guard().conflicts``); any other count refuses;
5. no pair prompt is one of the GATE adoption probe's 17 (``gate_pairs.probe_check``);
6. every pair renders within the DPO config's ``max_length`` through Halo's preference render and tokenize
   (``gate_pairs.measure``, the GATE-PAIRS launch's own length check).

``config`` writes the DPO draft bound to CW (:data:`PARENT_PLACEHOLDER`): gate_pairs.DPO with only the rows' path and
the output directory moved, so the one variable against GATE-PAIRS is the pairs and the parent. With ``use_peft`` the
adapter-free base, CW, is the reference.

    python recipe/opd_pairs_lines.py build --out DIR        (refused until S2 is pinned)
    python recipe/opd_pairs_lines.py config [--out yaml]

Exit 0 written, 3 refused (nothing written), 5 an input can't be read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

RECIPE = Path(__file__).resolve().parent
WORK = RECIPE.parent
for _p in (RECIPE, WORK / "modal_launch"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import gate_pairs as gp  # noqa: E402

jr, tm = gp.jr, gp.tm

NAME = "opd-pairs"
VERSION = 1
SOURCE = "opd-pairs"  # never an SFT dose source: r4dose admits only its registered sources
PAIRS, RECORD = "pairs.jsonl", "pairs.json"
DATA_DIR = "recipe/qwen3.8-27b/data/opd-pairs"
DPO_YAML = RECIPE / "qwen3.8-27b" / "opd_pairs_dpo.yaml"
PARENT_PLACEHOLDER = "<CW.weights>"
MIN_PAIRS, MIN_PROCS = 20, 8  # Peer 2205n 1.4 item 2, stage 1
N_TARGETS = 60  # step_opd.N_TARGETS (test: equal)
# The s1 selection the s2 filter ran on (step_opd select, s1 complete at d6833d22).
SELECTION: dict = {"commit": "d6833d22027c024650e60d728edc58d0e4692d9a",
                   "path": "results/step-opd/s1-20261205T205631Z/selection.json",
                   "sha256": "3705373accb55caef014708a0eef5a9c5ff30953ba06a886364f4587cad957f9"}
# s2's committed filter output: {"commit", "dir", "results_sha256", "verdict_sha256"}; pinned when lane-probe commits it.
S2: dict | None = None
RULE = ("each converted s2 anchor (step_opd.converted: admitted row, patch passes 4/4 hidden and 4/4 clear blind worlds "
        "the draft failed) paired with its CW draft: prompt the selection record's messages, chosen s2's edited_reply, "
        "rejected the record's reply; refused unless results are one per anchor with no infra error, 0 clear breaks "
        "over every patch, >= 20 pairs over >= 8 procedures, R4BANK and R5BANK conflicts 0, no GATE-17 prompt, every "
        "pair within max_length; no cap, no filter, no refill")


PairRefused = gp.PairRefused  # one refusal class with gate_pairs' probe_check and measure: the build writes nothing


def sha256(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def key(t: dict) -> str:
    return f"{t.get('prompt_id')}#{t.get('subseed')}"


def committed(commit: str, rel: str, want: str | None = None, work: Path = WORK) -> bytes:
    """The blob at ``commit:rel`` (never a working file), refused when absent or off ``want``."""
    p = subprocess.run(["git", "show", f"{commit}:{rel}"], cwd=work, capture_output=True)
    if p.returncode != 0:
        raise PairRefused(f"{rel} is not committed at {commit}")
    if want and sha256(p.stdout) != want:
        raise PairRefused(f"{rel} at {commit} is sha256 {sha256(p.stdout)}, not the pinned {want}")
    return p.stdout


def results_of(data: bytes) -> list[dict]:
    out = []
    for n, line in enumerate(data.decode("utf-8").splitlines()):
        if line.strip():
            r = json.loads(line)
            if not isinstance(r, dict):
                raise PairRefused(f"results line {n} is not an object")
            out.append(r)
    return out


def pair_of(target: dict, result: dict) -> dict:
    """The pair row and its facts for one converted anchor, or PairRefused."""
    k, rec = key(target), target.get("record") or {}
    facts, blind = result.get("facts") or {}, result.get("blind") or {}
    chosen, rejected = facts.get("edited_reply"), rec.get("reply")
    if result.get("converted") is not True or blind.get("edit_converted") is not True or facts.get("problems"):
        raise PairRefused(f"{k}: not a converted, admitted anchor")
    if not isinstance(chosen, str) or not isinstance(rejected, str) or not chosen or chosen == rejected:
        raise PairRefused(f"{k}: the chosen and rejected replies are not two different texts")
    if sha256(rejected) != rec.get("reply_sha256"):
        raise PairRefused(f"{k}: the rejected reply is not the selection record's reply_sha256")
    msgs = rec.get("messages")
    if not isinstance(msgs, list) or [m.get("role") for m in msgs if isinstance(m, dict)] != ["system", "user"] or \
            not all(isinstance(m.get("content"), str) and m["content"] for m in msgs):
        raise PairRefused(f"{k}: the prompt is not one system then one user message")
    row = {"prompt": [jr.message(m["role"], m["content"]) for m in msgs],
           "chosen": [jr.message("assistant", chosen)], "rejected": [jr.message("assistant", rejected)]}
    f = {"id": f"opdpair/{k}", "prompt_id": target["prompt_id"], "subseed": target["subseed"],
         "family_id": rec.get("family_id"), "procedure": target.get("procedure"),
         "chosen_sha256": sha256(chosen), "rejected_sha256": sha256(rejected), "diff": facts.get("diff"),
         "edit_chars": len(chosen) - len(rejected)}
    return {"row": row, "facts": f}


def message_rows(rows: list[dict], facts: list[dict]) -> list[dict]:
    """Both sides of every pair as SFT-shaped message rows, for the guards."""
    out = []
    for row, f in zip(rows, facts, strict=True):
        for side in ("chosen", "rejected"):
            out.append({"id": f["id"], "source": SOURCE, "tools": "null", "family_id": f["family_id"],
                        "procedure": f["procedure"], "messages": row["prompt"] + row[side]})
    return out


def guard_counts(rows: list[dict]) -> dict[str, int]:
    """R4BANK and R5BANK conflict counts on message rows (each guard fails closed on its own bank)."""
    from halo_env import r4bank_guard, r5bank_guard

    return {"r4bank": len(r4bank_guard.conflicts(rows)), "r5bank": len(r5bank_guard.Guard().conflicts(rows))}


def build(results: bytes, verdict: bytes, selection: bytes, probe_manifest: Path, *,
          guards: Callable[[list[dict]], dict] | None = None,
          measure: Callable[[bytes], dict] | None = None) -> tuple[bytes, dict]:
    """(pairs.jsonl, its record) from the three committed blobs, or PairRefused. ``guards`` (message rows) ->
    {"r4bank": n, "r5bank": n}, :func:`guard_counts` by default; ``measure`` (pairs bytes) -> gate_pairs.measure's
    record, gate_pairs.measure on :data:`DPO_YAML` by default."""
    sel = json.loads(selection)
    targets = sel.get("targets") if isinstance(sel, dict) else None
    if not isinstance(targets, list) or not targets or len(targets) > N_TARGETS:
        raise PairRefused(f"the selection holds {len(targets) if isinstance(targets, list) else None} anchors, not 1..{N_TARGETS}")
    by_t = {key(t): t for t in targets}
    if len(by_t) != len(targets):
        raise PairRefused("the selection repeats an anchor")
    res = results_of(results)
    keys = [r.get("key") for r in res]
    if len(set(keys)) != len(keys) or sorted(keys) != sorted(by_t):
        raise PairRefused(f"the s2 results are not one per selection anchor ({len(res)} results, {len(set(keys))} "
                          f"distinct, {len(by_t)} anchors)")
    off = [r["key"] for r in res if r.get("procedure") != by_t[r["key"]].get("procedure")]
    if off:
        raise PairRefused(f"{len(off)} results name another procedure than their anchor's, e.g. {off[0]}")
    infra = [r["key"] for r in res if not isinstance(r.get("blind"), dict) or r["blind"].get("infra") is not False]
    if infra:
        raise PairRefused(f"{len(infra)} anchors had an infra error (or no blind record): an incomplete verification "
                          f"cannot certify zero breaks, e.g. {infra[0]}")
    breaks = sum(bool(r["blind"].get("clear_break")) for r in res)
    converted = sum(r.get("converted") is True for r in res)
    v = json.loads(verdict)
    if not isinstance(v, dict) or v.get("clear_breaks") != breaks or v.get("converted") != converted:
        raise PairRefused(f"verdict.json (clear_breaks {v.get('clear_breaks') if isinstance(v, dict) else None!r}, "
                          f"converted {v.get('converted') if isinstance(v, dict) else None!r}) is not the results' "
                          f"({breaks}, {converted})")
    if breaks:
        raise PairRefused(f"{breaks} clear breaks over the compiled patches: OPD-PAIRS needs 0")
    rows, facts = [], []
    for r in res:
        if r.get("converted") is True:
            got = pair_of(by_t[r["key"]], r)
            rows.append(got["row"])
            facts.append(got["facts"])
    procs = sorted({f["procedure"] for f in facts})
    if len(rows) < MIN_PAIRS or len(procs) < MIN_PROCS:
        raise PairRefused(f"{len(rows)} clean pairs over {len(procs)} procedures: stage 1 needs >= {MIN_PAIRS} over "
                          f">= {MIN_PROCS}")
    counts = (guards or guard_counts)(message_rows(rows, facts))
    if not isinstance(counts, dict) or counts.get("r4bank") != 0 or counts.get("r5bank") != 0:
        raise PairRefused(f"the bank guards report {counts!r}: both must be 0")
    probe = gp.probe_check(rows, facts, probe_manifest)
    data = gp.dumps(rows)
    m = (measure or (lambda d: gp.measure(d, DPO_YAML)))(data)
    record = {"name": NAME, "version": VERSION, "source": SOURCE, "rule": RULE, "parent": PARENT_PLACEHOLDER,
              "inputs": {"selection_sha256": sha256(selection), "results_sha256": sha256(results),
                         "verdict_sha256": sha256(verdict), "anchors": len(targets)},
              "s2": {"clear_breaks": 0, "converted": converted, "verdict": v.get("verdict")},
              "guards": {"r4bank": 0, "r5bank": 0, "rows": "both sides of every pair as message rows"},
              "probe": probe, "measure": gp.measure_facts(m),
              "pairs": {"path": PAIRS, "sha256": sha256(data), "rows": len(rows), "procedures": gp.count(f["procedure"] for f in facts),
                        "families": gp.count(f["family_id"] for f in facts),
                        "edit_chars": sum(f["edit_chars"] for f in facts)},
              "index": facts}
    return data, record


def build_pinned(probe_manifest: Path | None = None, work: Path = WORK, **kw) -> tuple[bytes, dict]:
    """:func:`build` on the pinned commits' blobs (:data:`S2`, :data:`SELECTION`); refused while S2 is unset."""
    if not S2:
        raise PairRefused("S2 is unset: the pairs are built from step-OPD s2's committed filter output only")
    sel = committed(SELECTION["commit"], SELECTION["path"], SELECTION["sha256"], work)
    res = committed(S2["commit"], f"{S2['dir']}/results.jsonl", S2.get("results_sha256"), work)
    ver = committed(S2["commit"], f"{S2['dir']}/verdict.json", S2.get("verdict_sha256"), work)
    return build(res, ver, sel, probe_manifest or work / gp.PROBE_MANIFEST, **kw)


# ---- the DPO draft, bound to CW -----------------------------------------------------------------------------------------

DPO = {**gp.DPO, "dataset": [f"{DATA_DIR}/{PAIRS}"], "output_dir": "checkpoints/qwen3.8-27b/opd-pairs-dpo"}
HEADER = ("# OPD-PAIRS DPO on CW. Written by recipe/opd_pairs_lines.py config; don't edit by hand.\n"
          "# model_name_or_path is CW's weights (697d2e41, set in the container); with use_peft the adapter-free\n"
          "# base, CW, is the reference. gate_pairs.DPO with only the rows' path and the output directory moved.\n")


def dpo_yaml(weights: str = PARENT_PLACEHOLDER) -> str:
    import yaml

    return HEADER + yaml.safe_dump({"model_name_or_path": weights, **DPO}, sort_keys=False, default_flow_style=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True, type=Path)
    c = sub.add_parser("config")
    c.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "build":
            try:
                data, record = build_pinned()
            except (OSError, ValueError) as e:
                if isinstance(e, PairRefused):
                    raise
                print(f"opd_pairs_lines: the inputs cannot be read: {e}", file=sys.stderr)
                return 5
            a.out.mkdir(parents=True, exist_ok=True)
            (a.out / PAIRS).write_bytes(data)
            (a.out / RECORD).write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            print(json.dumps({"pairs": record["pairs"]["sha256"], "rows": record["pairs"]["rows"],
                              "procedures": len(record["pairs"]["procedures"])}))
        else:
            text = dpo_yaml()
            if a.out:
                a.out.write_text(text)
            else:
                print(text, end="")
    except PairRefused as e:
        print(f"opd_pairs_lines: refused: {e}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
