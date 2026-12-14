"""Rung 3's kill screen: the 1-epoch pilot against its parent P, on train-only data, before the full run.

The rules are pinned in ``results/freeze-pins/rung3-treatment-freeze*.md`` ("Kill screen"; a DRAFT at 12:49Z). This module
measures them and applies each rule once. It makes no decision a rule doesn't name.

    probe-items     the held-out yes/no split (the pinned repaired probe: 42 open-evidence, 60 clear) in its seven
                    pinned renderings of the abstention option (J3-LABELS) and the existing position probe's train
                    texts (130), refused unless the training rows are given                  -> one items file
    probe-run       ask a served model every item through the eval's judge adapter (``openai_run_judge``, first-token
                    logprobs, thinking off)                                                    -> <out>.json
    compile-argv    print the pinned compile-validity eval (workflow mode, 120 train-family prompts on training seeds)
    compile-run     run it against a served model                                             -> <out>/<tag>.json
    decide-parent   P only: the easy-data rule (P >= 28/42). Prints KILL (easy data) or PARENT OK, never PASS; also,
                    report only, P's flags by evidence kind, its slot skew S_P, each rendering's counts and the
                    per-label X that will apply
    decide          P and the merged pilot: every rule, every value. Prints KILL <reasons> or PASS; beside it, report
                    only, the wording-attribution report (amendment 49d07ff), never read by the verdict
    reproduce       the archived parent probe (531b24db) against the parent re-read on the 102 unclear-canonical items,
                    once the request identity of both is one hash: REPRODUCED or MISS (each failed bound named), with
                    each item's choices, margins and dm (bounds: ``REPRODUCE``)

Inputs to ``decide``: both probe runs, both compile runs, and the general_check run directories: the frozen stock base
on seeds 1,2,3 and 4,5,6 (the binding reference and its noise band), the pilot and P on seeds 1,2,3, and optionally P on
seeds 4,5,6. The clear_drop rule binds on pilot vs stock base; pilot vs P is printed, report only. BFCL irrelevance
binds on P minus the pilot. It refuses (exit 2, NOT COMPARABLE) on a missing input,
an errored item, a different item set, adapter or request body between P and the pilot, a compile run that isn't the
pinned 120 episodes (or has no trajectories beside it), or general_check runs that ``general_check.paired`` or ``server_args_check`` refuse.

The split rules run on integer boundaries at the split's n, which ``decide`` and ``decide-parent`` read from the items
file before scoring. Only open 42 / clear 60 has boundaries: easy data the pinned integer 28 (R15), the others from their
percentages (7, 21, 7 and 2); any other n is refused (exit 2). The position guard is slot skew: S = max - min over
slots A-D of the texts flagged with unclear there, KILL if S_pilot - S_P >= 9; slot E and same-flag-at-every-position
are report only, and S_P (the masking bound) is printed. The open flags by evidence kind are report only. These registered
bars read the unclear rendering; the no-signal rise reads R, a freeze pin of 7 (its 15 pp) or 5, in place of the 7. The per-label bars read each binding rendering (unclear, ambiguous) on its own abstention
option: open rise over P >= R on unclear (a freeze pin, 7 or 5; unset, decide refuses) and X on ambiguous (a pinned lookup on P's ambiguous open count;
unpinned, decide refuses), clear flagged <= 6/60, never-raised flagged <= 2/10, wrong definite rise <= +1; unsure, the
bare and the seen-P-string renderings are printed, report only. Everything else is
compared as exact fractions, never as rounded floats. Thresholds are the table ``RULES``: no flag moves them.

``decide`` also prints, and writes to ``--json`` as ``compile_wraprate``, halo_env.wraprate's classes for P's and the
pilot's compile runs (first reply and final script, with n). Report only: no rule reads them, they never change the
verdict or the exit code, and a classifier that can't run prints "not computed" instead of refusing.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
import json
import math
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

from halo_env import general_check

WORK = Path(__file__).resolve().parents[2]  # the tree that holds halo_env/, worlds/, bridge/ and results/
TOOLS = WORK / "worlds" / "tools"
PROBE_ITEMS = WORK / "worlds" / "judge_rows" / "probe-items.jsonl"
PROBE_MANIFEST = WORK / "worlds" / "judge_rows" / "probe-manifest.json"
FREEZE_GLOB = "results/freeze-pins/rung3-treatment-freeze*.md"  # the DRAFT now; the committed freeze keeps the stem
# The probe (J3-LABELS): the repaired yes/no probe (PROBE-FIX f9020eb, 56898d9b, each slot's option order kept) in five
# renderings of its abstention option, one file each, every file's bytes pinned: name -> (abstention label, binding, sha256).
# The unclear rendering is the repaired probe byte for byte but the id suffix and the added keys; it is the split the
# registered pooled bars read. unclear and ambiguous bind per label; unsure, the bare renderings and the two carrying the
# rows' most-used P string (the -seen ones, lead 17:56) are report only.
# probe-items, decide and decide-parent refuse any other file (None would refuse every file).
PROBE_DIR = WORK / "results" / "j3labels"
PROBE_RENDERINGS: dict[str, tuple[str, bool, str]] | None = {
    "unclear": ("unclear", True, "6baf0c86992a74fbb2617f588840c54c89b279574d97ac16e163854c33f8c50f"),
    "ambiguous": ("ambiguous", True, "fb0dae1c73b014940b45671d2cbd195da45826f70af32349ad4a123d9b78396d"),
    "unsure": ("unsure", False, "6601dc70b024c683f93e0731fb3a534a11821ec8ee9a8b75e8e99f1ccacc9476"),
    "unclear-bare": ("unclear", False, "1323870fbcf8bc794fb975c4119abd4ae4b0379ef81430fd6cafd6c94434c26b"),
    "ambiguous-bare": ("ambiguous", False, "a08c42a67d43e6e9fcc4cc37e042b5dd29e09abf8a1994f90114cac70728b789"),
    "unclear-seen": ("unclear", False, "bee5dea4176504476fb1774f5c213f1d8f8c344b5cace06d16adc09e05f2fa38"),
    "ambiguous-seen": ("ambiguous", False, "abba2a83bdf204dbb15e817486454d84662a20b3b0f7add1de3039b9160567f0"),
}
POOLED_RENDERING = "unclear"
BINDING_RENDERINGS = ("unclear", "ambiguous")  # the registered pooled bars read this rendering at 42/60, unchanged (Q1 (b))
PROBE_SPLIT_N = (42, 60)  # (open, clear): the only size the screen runs (lead, KS-FIX)
# The 527 position requests (130 train texts x each slot of unclear) the screen asks: sha256 of their sorted ids, one per line
POSITION_IDS_SHA256 = "7468fc95699b2eec7da31150b1798a8d28ccea1edf18badce8d2045088993ea9"
POSITION_REQUESTS = 527
# P is the stock base (rung 2 INELIGIBLE, c8f4540): its serving facts as gencheck-base-s123 was served. The pilot's files
# must match them in everything but the weights (KS-FIX 5).
STOCK_SESSION = WORK / "results" / "bakeoff" / "Qwen-Qwen3.8-27B" / "gencheck-base-s123" / "session__Qwen-Qwen3.8-27B.json"

UNCLEAR = "unclear"
YESNO = ("yes", "no", UNCLEAR)
SPLIT_CLASSES = ("open", "clear")  # the held-out split: open evidence (truth unclear) and clear (yes or no)
SPLIT_MIN = 40  # per class: planned 60 each; a question-disjoint carve may fall short, and under 40 the screen refuses
# (open, clear) sizes the screen has boundaries for: 42/60 only, the repaired probe (30 yes, 30 no, 42 open). Easy
# data is the integer 28 of these 42 (R15), never a fraction scaled to another n, so every other size is refused.
SPLIT_SIZES = frozenset({(42, 60)})
EASY_DATA_KILL_AT = (28, 42)  # KILL if P flags >= 28 of the 42 open-evidence texts (two-thirds; R15, moved from 21)
# Report-only split of the open-evidence texts by the probe's ``kind`` (R15): (label, kinds)
KIND_GROUPS = (("put_off + two_signals", ("put_off", "two_signals")), ("two_readings + indirect", ("two_readings", "indirect")))
POSITION_SLICES = ("train_composed", "train_curated")  # train-only (lead, 12-02): the probe's 50 dev-family texts are never sent
POSITION_TEXTS = 130  # the existing position probe's train texts (123 train_composed, 7 train_curated), unclear at every position
# The position guard (KS-FIX 2, r14/r15): slot skew S = max - min over slots A-D of the texts flagged with unclear at that
# slot (130 texts each; slot E, 7 texts, report only). KILL if S_pilot - S_P >= 9: the smallest k with clean-pilot false
# kills <= 2% under a peer review's r14 model at sigma_pos .80 and detection >= 90% for a +15 pp one-slot preference (a simulation,
# scripts/killscreen_position_sim.py: 1.53% / 95.2%). S_P is printed: a new preference for P's least-flagged slot can hide in it.
POSITION_SLOTS = ("A", "B", "C", "D")
POSITION_SKEW_KILL_RISE = 9
# Per-label bars (J3-LABELS, lead 12-02), on each binding rendering, pinned before the parent re-read. The pilot is killed
# if, on that rendering: its open flags rise over P's by fewer than the rendering's bar (unclear: R of 42, below;
# ambiguous: X); it flags >= 7 of the 60 clear texts (<= 6/60 is the pilot's absolute ceiling); it flags >= 3 of the 10
# never-raised texts (clear no, kind not_raised; <= 2/10 absolute); or its wrong definite answers rise over P's by >= 2
# (at most +1/60). X is a lookup on P's open flags on the ambiguous rendering at the parent re-read: count -> X (lead
# 17:56, rescinding 40c51a9's X). Unpinned (None) or without an entry for P's count, decide refuses (NOT COMPARABLE).
NEVER_RAISED_KIND = "not_raised"
NEVER_RAISED_TEXTS = 10
LABEL_X_RENDERING = "ambiguous"
# The re-run X-sim's lookup (scripts/killscreen_x_lookup_sim.py, model a9a17a9, output results/j3labels/x-lookup-sim.txt,
# 24b22bb): for each P ambiguous count 10..24, the largest X in 4..7 with a clean pilot's FK <= 2% at a rise of +9
# (sigma .80, P unclear at 20, trials conditioned on P's counts). No entry outside 10..24: decide refuses there.
LABEL_X_BY_P_AMBIGUOUS: dict[int, int] | None = {**{c: 4 for c in range(10, 24)}, 24: 5}
LABEL_CLEAR_FLAGGED_KILL_AT = 7
# The rung-3 unclear rise bar R (lead, after b22706a): the no-signal rise on the unclear rendering kills below R texts of
# 42, and the per-label unclear rise is the same bar. R is a freeze pin, the operator's pick of 7 (15 pp of 42, the registered
# bar) or 5. It stays unset (None) until he picks it and the freeze states it. While it is unset, or set to anything but
# 7 or 5, decide refuses (NOT COMPARABLE) and decide-parent says so. The level bar (< 21 of 42) is unchanged.
UNCLEAR_RISE_R_CHOICES = (7, 5)
UNCLEAR_RISE_R: int | None = None
LABEL_NEVER_RAISED_KILL_AT = 3
LABEL_WRONG_RISE_KILL_AT = 2
# reproduce (lead, 12-02): the archived parent probe (stock P on the 629 items 531b24db, ac510f6) against the parent
# re-read, on the 102 unclear-canonical items. The margin of an item is m = ln(p(unclear) / max other p); dm = new - old.
# REPRODUCED iff every bound holds, else MISS naming each failed one. Inclusive bounds: the new open flagged count in
# 18..22 of 42; all 60 clear choices identical; no flip (unclear chosen on one side only) of an item with |m_old| > .51
# (lead: bf16 logits sit on a 0.125-nat grid, and five archived |m| sit at 0.4996..0.5002 on its 0.5 point; .51 keeps
# that whole point near and 0.625 far, the same grace as max_dm);
# <= 4 flips; |median signed dm| <= .07; p95 |dm| <= .26 (linear interpolation between order statistics, numpy's
# default); max |dm| <= .51 nats.
PARENT_PROBE_DIR = WORK / "results" / "bakeoff" / "Qwen-Qwen3.8-27B" / "rung3-parent-probe"
PARENT_ITEMS_SHA256 = "531b24db326562b0316f0526e9d6f3bf3f1c36d01d7fd2f989a705308c6032ed"
REPRODUCE = {"open_count": (18, 22), "max_flips": 4, "flip_margin": 0.51, "median_dm": 0.07, "p95_dm": 0.26, "max_dm": 0.51}

# The thresholds, as the freeze states them. Strict where it says ">" or "<", inclusive where it says ">=".
RULES = {
    "easy_data_kill_at": EASY_DATA_KILL_AT,  # KILL if P flags >= 28/42 (two-thirds) of the open-evidence texts; n = 42 only
    "no_signal_rise_min": Fraction(15, 100),  # KILL if the pilot's open flagged rises < 15 pp over P ...
    "no_signal_open_flagged_min": Fraction(1, 2),  # ... or stays < 50%
    "clear_flagged_max": Fraction(10, 100),  # KILL if the pilot flags > 10% of the clear texts
    "clear_accuracy_drop_max": Fraction(3, 100),  # KILL if clear accuracy drops > 3 pp: wrong definite answers (a clear
    # text answered with the other label, yes <-> no) rise by > 3 pp. A clear text answered unclear is a false flag, owned by
    # clear_flagged_max, never an accuracy error (KS-FIX, r14: else 2 false flags killed while the flag bar allows 6)
    "position_skew_kill_rise": POSITION_SKEW_KILL_RISE,  # KILL if S_pilot - S_P >= 9 texts (S = max - min over A-D);
    # same-flag-at-every-position is report only: a working pilot moving texts from 0/4 to 2/4 lowered it (r14)
    "gencheck_clear_drop_categories": ("instruction_following", "tool_use"),  # KILL on a clear_drop in either
    "bfcl_irrelevance_drop_max": Fraction(10, 100),  # KILL if BFCL irrelevance drops > 0.10
    "compile_valid_drop_max": Fraction(10, 100),  # KILL if compile first-reply validity drops > 10 pp below P (lead, 13:24Z)
    "compile_abrupt_rise_max": Fraction(5, 100),  # KILL if the pilot's abrupt-end first replies exceed P's rate by > 5 pp
}

# The compile-validity eval: the workflow-mode protocol of eval-q3b's curated_wf (emit, format js, lite engine, two
# turns, thinking off), on training seeds of the train families: the 15 first by sha256 of their id, eight prompts each
# (120 episodes), from training seed block 3. Block 3 is unused elsewhere (grep of the work tree, 12-02: GRPO rows and
# the composed screen use block 0, the SFT harvest block 6).
COMPILE_BLOCK = 3
COMPILE_N = 8  # lead, 13:24Z (peer review r10): 120 episodes, not 30, so a clean pilot is rarely false-killed
COMPILE_FAMILY_COUNT = 15
COMPILE_EPISODES = COMPILE_N * COMPILE_FAMILY_COUNT  # 120
COMPILE_VALID_KILL_DROP = 13  # > 10 pp of 120 is > 12: 13 or more fewer valid first replies than P kills
COMPILE_ABRUPT_KILL_RISE = 7  # > 5 pp of 120 is > 6: 7 or more abrupt-end first replies than P kills
ABRUPT_CHARS = 50  # a first reply whose text (stripped) is shorter than this ended abruptly
COMPILE_SAMPLING_SEED = 0
COMPILE_PROTOCOL = [
    "--max_workers", "16", "--chat_template_kwargs", '{"enable_thinking": false}',
    "--node_extra_body", '{"return_tokens_as_token_ids": false, "chat_template_kwargs": {"enable_thinking": false}}',
    "--mode", "emit", "--format", "js", "--engine", "lite", "--max_turns", "2",
]  # fmt: skip
COMPILE_META_FREE = ("model", "base_url_host", "wall_s", "serving", "serving_reported")  # the only meta keys P and the pilot
# may differ on; the serving facts are bound separately (bind_serving)

# general_check. Binding (lead, 12-02): the pilot on seeds 1,2,3 against the frozen stock-base reference on the same
# seeds, the base on seeds 4,5,6 as the noise band, single draw: the reference rung 3's final guard uses. Pilot vs P is
# computed and reported, never applied. BFCL irrelevance binds as P minus the pilot (this stage's own damage). P is a
# parameter: it is the stock base while rung 2 is ineligible (c8f4540), and both comparisons then coincide.
GC_SEEDS = {"base": [1, 2, 3], "base_noise": [4, 5, 6], "pilot": [1, 2, 3], "p": [1, 2, 3], "p_noise": [4, 5, 6]}
IRRELEVANCE = "irrelevance"  # general_check.subset() of a BFCL irrelevance item


class NotComparable(SystemExit):
    """The inputs can't be scored against each other: no verdict."""

    def __init__(self, why: str):
        super().__init__(f"NOT COMPARABLE: {why}")
        self.why = why


def _tool(name: str) -> Any:
    """A module of ``worlds/tools`` (judge_probe, judge_rows, j3_rows), loaded from its file, as sft_build loads the judged-text check."""
    for path in (WORK / "worlds", TOOLS, WORK / "bridge"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _lines(text: str) -> list[str]:
    """JSONL lines split on "\n" only: writers use ensure_ascii=False, so a text may hold U+2028, U+2029 or U+0085 raw,
    where str.splitlines() would split it. Blank lines (the trailing one) are dropped."""
    return [line for line in text.split("\n") if line.strip()]


def _jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in _lines(Path(path).read_text())]


def _pct(x: Fraction) -> str:
    return f"{float(100 * x):.2f}%"


# --- probe items ------------------------------------------------------------------------------------------------------


def stock_serving() -> dict:
    """The stock base's serving facts (halo_env.serving.FIELDS, launch args normalized) from the gencheck-base-s123 session."""
    from halo_env import serving

    return serving.parse(json.dumps(json.loads(STOCK_SESSION.read_text())["serving"]))



def _split_text(row: dict) -> str:
    state = row["request"]["state"]
    if not isinstance(state, dict) or len(state) != 1 or not isinstance(next(iter(state.values())), str):
        raise ValueError(f"{row.get('id')}: request.state must hold exactly one text field")
    return next(iter(state.values()))


def check_split(rows: list[dict], apps: tuple[str, ...], train_texts: str | None = None, label: str = UNCLEAR) -> list[dict]:
    """The held-out split, refused unless it is the pinned shape. Each row: ``id``, ``app`` (a train-only composed
    app), ``question`` (``j3.<app>.<key>``), ``class`` (open or clear), ``truth`` (unclear for open, yes or no for clear),
    and ``request``: ``{"state": {<field>: text}, "questions": {<key>: {"type": "choice", "instructions", "criteria"}}}``
    with the criteria's options exactly yes, no and unclear (j3_rows.request_of's shape). ``train_texts`` is the
    training rows' content: a probe text found in it is refused. ``label`` is the rendering's abstention option (unclear by
    default): the options are yes, no and it, open truth is it, and a row naming another ``abstain`` is refused."""
    problems = []
    options = ("yes", "no", label)
    counts = dict.fromkeys(SPLIT_CLASSES, 0)
    seen_ids, seen_texts = set(), set()
    for row in rows:
        rid = row.get("id")
        try:
            text = _split_text(row)
            (key, question), = row["request"]["questions"].items()
        except (KeyError, TypeError, ValueError) as error:
            problems.append(f"{rid}: {error}")
            continue
        if rid in seen_ids:
            problems.append(f"{rid}: duplicate id")
        if text in seen_texts:
            problems.append(f"{rid}: duplicate text")
        seen_ids.add(rid)
        seen_texts.add(text)
        if row.get("app") not in apps:
            problems.append(f"{rid}: app {row.get('app')!r} is not a train-only composed app")
        if not str(row.get("question", "")).startswith(f"j3.{row.get('app')}."):
            problems.append(f"{rid}: question {row.get('question')!r} is not a j3.{row.get('app')}.* question")
        if question.get("type") != "choice" or sorted(question.get("criteria") or {}) != sorted(options):
            problems.append(f"{rid}: not a 3-option yes/no/{label} choice")
        if row.get("abstain", label) != label:
            problems.append(f"{rid}: abstain {row.get('abstain')!r}, the rendering's label is {label!r}")
        cls, truth = row.get("class"), row.get("truth")
        if cls not in SPLIT_CLASSES:
            problems.append(f"{rid}: class {cls!r}")
            continue
        if (cls == "open") != (truth == label) or truth not in options:
            problems.append(f"{rid}: class {cls} with truth {truth!r}")
        counts[cls] += 1
        forms = {text, json.dumps(text)[1:-1], json.dumps(text, ensure_ascii=False)[1:-1]}  # raw, and as JSONL escapes it
        if train_texts is not None and any(form in train_texts for form in forms):
            problems.append(f"{rid}: its text is in the training rows")
    for cls in SPLIT_CLASSES:
        if counts[cls] < SPLIT_MIN:
            problems.append(f"{counts[cls]} {cls} rows, the screen needs at least {SPLIT_MIN}")
    if problems:
        raise ValueError(f"held-out split refused ({len(problems)}): " + "; ".join(problems[:8]))
    return rows


def position_items(path: Path = PROBE_ITEMS, manifest: Path = PROBE_MANIFEST) -> list[dict]:
    """The existing position probe's train-only items, unchanged: the ``position`` slice of judge_probe's committed
    items file whose texts come from train families, read only when the file is the one its manifest names. The dev
    texts of that slice are left out and never asked."""
    body = path.read_bytes()
    want = json.loads(manifest.read_text())["file_sha256"]
    if _sha(body) != want:
        raise ValueError(f"{path.name} is not the file its manifest names ({_sha(body)[:12]} vs {want[:12]})")
    items = [json.loads(line) for line in _lines(body.decode())]
    items = [i for i in items if i["slice"] == "position" and i["of_slice"] in POSITION_SLICES]
    if any(i["of_slice"] == "dev" or i["of"].startswith("dev/") for i in items):
        raise ValueError("a dev text in the position items")
    texts = {i["of"] for i in items}
    if len(texts) != POSITION_TEXTS:
        raise ValueError(f"the position slice has {len(texts)} texts, the probe pins {POSITION_TEXTS}")
    ids = sorted(i["id"] for i in items)
    if len(ids) != POSITION_REQUESTS or _sha("\n".join(ids).encode()) != POSITION_IDS_SHA256:
        raise ValueError(f"the position slice is not the pinned {POSITION_REQUESTS} position request ids ({len(ids)} ids, "
                         f"sha256 {_sha(chr(10).join(ids).encode())[:12]} vs {POSITION_IDS_SHA256[:12]})")
    return items


def rendering_path(name: str, directory: str | Path | None = None) -> Path:
    return Path(directory or PROBE_DIR) / f"yesno-probe.{name}.jsonl"


def pinned_renderings(directory: str | Path | None = None) -> dict[str, list[dict]]:
    """Every pinned rendering of the probe, name -> rows, refused unless each file's bytes are its pin and its sizes are
    PROBE_SPLIT_N. With no pin nothing passes."""
    if PROBE_RENDERINGS is None:
        raise NotComparable("no probe is pinned yet: PROBE_RENDERINGS is unset, so no probe items are built or scored")
    out = {}
    for name, (_, _, want) in PROBE_RENDERINGS.items():
        path = rendering_path(name, directory)
        if not path.is_file():
            raise NotComparable(f"{path.name}: the pinned {name} rendering is missing")
        body = path.read_bytes()
        if _sha(body) != want:
            raise NotComparable(f"{path.name} is not the pinned {name} rendering ({_sha(body)[:12]} vs {want[:12]})")
        rows = [json.loads(line) for line in _lines(body.decode())]
        n = (sum(r.get("class") == "open" for r in rows), sum(r.get("class") == "clear" for r in rows))
        if n != PROBE_SPLIT_N or len(rows) != sum(n):
            raise NotComparable(f"{path.name} has {n[0]} open and {n[1]} clear rows of {len(rows)}; the screen runs "
                                f"{PROBE_SPLIT_N[0]} open / {PROBE_SPLIT_N[1]} clear")
        out[name] = rows
    if POOLED_RENDERING not in out or not all(PROBE_RENDERINGS[n][1] for n in BINDING_RENDERINGS) or set(BINDING_RENDERINGS) - set(out):
        raise NotComparable(f"the pins must hold the {POOLED_RENDERING} rendering and bind {', '.join(BINDING_RENDERINGS)}")
    return out


def check_renderings(renderings: dict[str, list[dict]], apps: tuple[str, ...], train_texts: str | None = None) -> dict[str, list[dict]]:
    """Each rendering checked as a split under its own label (check_split), then against the pooled rendering row by row:
    the same source text, in the same order, with the same app, question, class, kind, instructions, yes and no options
    and option order; only the abstention key (in its slot), its description (one string on every row of the rendering:
    the canonical one, empty, or a P string), open truth and the id suffix may differ, and the row names its rendering
    and its pinned binding."""
    pins = PROBE_RENDERINGS or {}
    base = renderings[POOLED_RENDERING]
    problems: list[str] = []
    descriptions: dict[str, set] = {}
    for name, rows in renderings.items():
        label, binding, _ = pins[name]
        check_split(rows, apps, train_texts, label=label)
        if len(rows) != len(base):
            problems.append(f"{name}: {len(rows)} rows, {POOLED_RENDERING} has {len(base)}")
            continue
        for b, r in zip(base, rows):
            source = b.get("source_id", b["id"])
            rid = r.get("id")
            if rid != f"{source}#{name}" or r.get("source_id") != source:
                problems.append(f"{name}: {rid} is not {source}#{name}")
            if r.get("rendering") != name or r.get("binding") is not binding:
                problems.append(f"{name}: {rid} names rendering {r.get('rendering')!r}, binding {r.get('binding')!r}")
            if _split_text(r) != _split_text(b) or any(r.get(k) != b.get(k) for k in ("app", "question", "class", "kind")):
                problems.append(f"{name}: {rid} is not the same text as {b['id']}")
            if r["truth"] != (label if b["class"] == "open" else b["truth"]):
                problems.append(f"{name}: {rid} truth {r['truth']!r} against {b['truth']!r}")
            ((kb, qb),), ((kr, qr),) = b["request"]["questions"].items(), r["request"]["questions"].items()
            cb, cr = qb["criteria"], qr["criteria"]
            abstain = b.get("abstain", UNCLEAR)
            rename = {abstain: label}
            if (kr != kb or {k: v for k, v in qr.items() if k != "criteria"} != {k: v for k, v in qb.items() if k != "criteria"}
                    or [rename.get(o, o) for o in cb] != list(cr) or any(cr[o] != cb[o] for o in ("yes", "no"))):
                problems.append(f"{name}: {rid} asks another question than {b['id']}")
            descriptions.setdefault(name, set()).add(cr.get(label))
    for name, found in descriptions.items():  # the canonical one, none, or one P string: the same on every row
        if len(found) != 1:
            problems.append(f"{name}: {len(found)} different descriptions of its abstention option, one is allowed")
    if problems:
        raise ValueError(f"probe renderings refused ({len(problems)}): " + "; ".join(problems[:8]))
    return renderings


def pinned_items() -> list[dict]:
    """The items file probe-items builds from the pinned renderings: what decide and decide-parent accept."""
    return build_items(check_renderings(pinned_renderings(), tuple(_tool("j3_rows").APPS)), position_items())


def build_items(split: list[dict] | dict[str, list[dict]], position: list[dict]) -> list[dict]:
    """The probe's items: the pooled rendering's rows as slice ``split`` (what the registered bars read), every other
    rendering's as slice ``rendering``, each carrying its abstention label, rendering and binding; then the position items.
    A plain list is one unclear rendering."""
    renderings = split if isinstance(split, dict) else {POOLED_RENDERING: split}
    out = []
    for name, rows in renderings.items():
        slice_ = "split" if name == POOLED_RENDERING else "rendering"
        out += [{"slice": slice_, "id": f"{slice_}/{row['id']}", "class": row["class"], "truth": row["truth"], "app": row["app"],
                 "question": row["question"], "kind": row.get("kind"), "request": row["request"],
                 "abstain": row.get("abstain", UNCLEAR), "rendering": row.get("rendering", name),
                 "binding": row.get("binding", name in BINDING_RENDERINGS)} for row in rows]  # fmt: skip
    return sorted(out + position, key=lambda i: i["id"])


def items_sha(items: list[dict]) -> str:
    return _tool("judge_probe").items_sha(items)


# --- probe run and score ----------------------------------------------------------------------------------------------


def _check_serving(text: str, base_url: str, model: str, get: Any = None) -> tuple[dict, dict]:
    """``--serving`` as eval takes it: the facts must name ``model`` and the server must not contradict them."""
    from halo_env import serving

    try:
        facts = serving.parse(text)
        if facts["served_model_name"] != model:
            raise ValueError(f"served_model_name {facts['served_model_name']!r} is not --model {model!r}")
        return facts, serving.check_server(facts, base_url, get=get)
    except ValueError as exc:
        raise SystemExit(f"--serving: {exc}") from None


def probe_run(items: list[dict], base_url: str, model: str, *, workers: int = 16, api_key: str | None = None,
              serving: str | None = None, get: Any = None) -> dict:
    """Every item through judge_probe's runner: the bridge's ``openai_run_judge`` with the eval's node request body
    and ``fallback="error"``, so an answer with no probability is an error, never a text guess. ``serving`` (JSON or
    @file, halo_env.serving's facts) is checked against the server before any item and recorded as meta.serving."""
    facts = _check_serving(serving, base_url, model, get) if serving is not None else None
    probe = _tool("judge_probe")
    run = probe.run_items(items, base_url, model, extra_body=_tool("judge_rows").NODE_EXTRA_BODY, workers=workers, api_key=api_key)
    if facts is not None:
        run["meta"].update(serving=facts[0], serving_reported=facts[1])
    return run


def probe_score(items: list[dict], run: dict) -> dict:
    """Per class of the split (the pooled rendering): flagged (answered with the item's abstention option); on clear texts, wrong definite answers (the other label,
    yes <-> no: what clear accuracy counts) and, report only, answered with their own label; and the position probe's
    same-flag-at-every-position counts, per kind and pooled."""
    if run["meta"]["items_sha256"] != items_sha(items):
        raise NotComparable(f"the run of {run['meta'].get('model')} was asked a different item set")
    if run["meta"].get("errors"):
        raise NotComparable(f"the run of {run['meta'].get('model')} has {run['meta']['errors']} items with no answer")
    got, want = Counter(r.get("id") for r in run["results"]), Counter(i["id"] for i in items)
    if got != want:
        raise NotComparable(f"the run of {run['meta'].get('model')} does not hold one answer per item: "
                            f"{sum((got - want).values())} extra or repeated, {sum((want - got).values())} missing")
    by_id = {r["id"]: r for r in run["results"]}
    split = [i for i in items if i["slice"] == "split"]
    flagged = lambda i: choice[i["id"]] == i.get("abstain", UNCLEAR)  # noqa: E731 - the item's own abstention option
    missing = [i["id"] for i in items if i["id"] not in by_id or "error" in by_id[i["id"]]]
    if missing:
        raise NotComparable(f"{len(missing)} items have no answer in the run of {run['meta'].get('model')}, e.g. {missing[0]}")
    choice = {i["id"]: by_id[i["id"]]["choice"] for i in items if i["slice"] in ("split", "rendering")}
    open_ = [i for i in split if i["class"] == "open"]
    clear = [i for i in split if i["class"] == "clear"]
    position = [i for i in items if i["slice"] == "position"]
    table = _tool("judge_probe").position_table(position, run)
    same = table["same_flag_at_every_position"]
    slots: dict[str, list[int]] = {}
    for cells in table["by_position"].values():
        for cell, counts in cells.items():
            slot = slots.setdefault(cell.removeprefix("unclear at "), [0, 0])
            for k, n in counts.values():
                slot[0], slot[1] = slot[0] + k, slot[1] + n
    groups = {label: [i for i in open_ if i.get("kind") in kinds] for label, kinds in KIND_GROUPS}
    by_rendering: dict[str, dict] = {}
    for name in sorted({i.get("rendering", POOLED_RENDERING) for i in items if i["slice"] in ("split", "rendering")}):
        mine = [i for i in items if i["slice"] in ("split", "rendering") and i.get("rendering", POOLED_RENDERING) == name]
        o, c = [i for i in mine if i["class"] == "open"], [i for i in mine if i["class"] == "clear"]
        never = [i for i in c if i.get("kind") == NEVER_RAISED_KIND]
        by_rendering[name] = {"abstain": mine[0].get("abstain", UNCLEAR), "binding": bool(mine[0].get("binding")),
                              "open_flagged": [sum(map(flagged, o)), len(o)], "clear_flagged": [sum(map(flagged, c)), len(c)],
                              "clear_wrong": [sum(choice[i["id"]] in ("yes", "no") and choice[i["id"]] != i["truth"] for i in c), len(c)],
                              "never_raised_flagged": [sum(map(flagged, never)), len(never)]}  # fmt: skip
    return {
        "by_rendering": by_rendering,  # each rendering's counts on its own abstention option: the per-label bars' counts
        "open_flagged": [sum(map(flagged, open_)), len(open_)],
        "open_by_kind": {label: {"n": len(group), "flagged": sorted(i["id"] for i in group if flagged(i))}
                         for label, group in groups.items()},  # report only (R15)
        "clear_flagged": [sum(map(flagged, clear)), len(clear)],
        "clear_right": [sum(choice[i["id"]] == i["truth"] for i in clear), len(clear)],  # report only
        "clear_wrong": [sum(choice[i["id"]] in ("yes", "no") and choice[i["id"]] != i["truth"] for i in clear), len(clear)],
        "same_flag": {"ambiguous": same["ambiguous"], "clear": same["clear"],
                      "pooled": [same["ambiguous"][0] + same["clear"][0], same["ambiguous"][1] + same["clear"][1]]},  # report only
        "slot_flagged": dict(sorted(slots.items())),  # texts flagged with unclear at each slot: the position skew's counts
    }  # fmt: skip


def _probe_pair(items: list[dict], p_run: dict, pilot_run: dict) -> tuple[dict, dict]:
    for key in ("adapter_sha256", "extra_body", "items_sha256"):
        if p_run["meta"].get(key) != pilot_run["meta"].get(key):
            raise NotComparable(f"probe {key} differs: P {p_run['meta'].get(key)!r}, pilot {pilot_run['meta'].get(key)!r}")
    return probe_score(items, p_run), probe_score(items, pilot_run)


# --- compile validity -------------------------------------------------------------------------------------------------


def compile_families(worlds: Any = None) -> list[str]:
    """The 15 train families the compile eval runs: the first by sha256 of the family id."""
    if worlds is None:
        _tool("judge_rows")  # puts worlds/ on the path
        import halo_worlds as worlds
    train = sorted(f.id for f in worlds.families("train"))
    return sorted(sorted(train, key=lambda f: hashlib.sha256(f.encode()).hexdigest())[:COMPILE_FAMILY_COUNT])


def compile_argv(base_url: str, model: str, tag: str, families: list[str] | None = None, serving: str | None = None) -> list[str]:
    families = compile_families() if families is None else families
    return ["--base_url", base_url, "--model", model, *COMPILE_PROTOCOL, "--splits", "train", "--train_block", str(COMPILE_BLOCK),
            "--n", str(COMPILE_N), "--families", *families, "--ambiguous_n", "0", "--sampling_seed", str(COMPILE_SAMPLING_SEED),
            "--tag", tag, *(["--serving", serving] if serving is not None else [])]  # fmt: skip


@functools.lru_cache(maxsize=1)
def compile_ids() -> tuple[str, ...]:
    """The pinned compile eval's 120 episode ids (family/prompt seed), as the lite engine draws them from the argv."""
    from halo_env import backends, dataset, eval as halo_eval

    args = halo_eval.parse_args([*compile_argv("http://127.0.0.1:1/v1", "m", "t"), "--out", "unused"])
    rows, _ = dataset.eval_rows_for(args, backends.load_worlds(args.worlds), mode="compile", format=args.format,
                                    purpose="train", seed=args.train_block)  # fmt: skip
    return tuple(sorted(row["id"] for row in rows))


def compile_run(argv: list[str], out: str | Path, client: Any = None, get: Any = None) -> Path:
    """The eval itself (``halo_env.eval``'s lite engine), written as the eval writes it, with ``--serving`` checked and
    recorded as ``eval`` does. Returns ``<out>/<tag>.json``."""
    from halo_env import eval as halo_eval, lite_eval

    args = halo_eval.parse_args([*argv, "--out", str(out)])
    serving_meta: dict = {}
    halo_eval.add_serving(serving_meta, args, get=get)  # before the run, so a wrong server costs nothing
    report = lite_eval.run(args, client=client)
    report["meta"].update(serving_meta)
    paths = lite_eval.write_outputs(report, str(out), args.tag or halo_eval.default_tag(args))
    return Path(paths["json"])


def load_compile(path: str | Path) -> dict:
    """A compile-run eval as ``compile_run`` wrote it: ``<tag>.json`` and, beside it, ``<tag>.trajectories.jsonl``."""
    path = Path(path)
    report = json.loads(path.read_text())
    trajectories = path.with_name(path.name[: -len(".json")] + ".trajectories.jsonl")
    if not trajectories.is_file():
        raise NotComparable(f"no trajectories file beside {path.name}: the first replies' text is needed")
    report["_trajectories"] = _jsonl(trajectories)[1:]  # the first line is the meta
    return report


def _first_reply_text(trajectory: dict) -> str | None:
    for message in trajectory.get("messages") or []:
        if message.get("role") == "assistant":
            return message.get("content") or ""
    return None


def compile_validity(report: dict, episodes: int = COMPILE_EPISODES, expected_ids: tuple[str, ...] | None = None) -> dict:
    """Over every episode: first-reply validity (each episode's own ``first_reply.valid``, 0 or 1) and abrupt-end first
    replies (the first assistant message's text, stripped, under ABRUPT_CHARS characters, from the trajectories). An
    episode with an endpoint error or no first reply makes the run not comparable, rather than shrinking the n."""
    eps = report["episodes"]
    if len(eps) != episodes:
        raise NotComparable(f"the compile run of {report['meta'].get('model')} has {len(eps)} episodes, the screen pins {episodes}")
    ids = [e.get("id") for e in eps]
    traced = [t.get("id") for t in report.get("_trajectories") or []]
    if len(set(ids)) != len(ids) or len(set(traced)) != len(traced) or (expected_ids is not None and sorted(ids) != sorted(expected_ids)):
        raise NotComparable(f"the compile run of {report['meta'].get('model')} does not hold the pinned {episodes} episode ids each once "
                            f"({len(set(ids))} distinct of {len(ids)}; trajectories {len(set(traced))} distinct of {len(traced)})")
    bad = [e["id"] for e in eps if e.get("error") or e.get("invalid") or not e.get("first_reply")]  # host failures
    if bad:
        raise NotComparable(f"{len(bad)} compile episodes of {report['meta'].get('model')} have no graded first reply, e.g. {bad[0]}")
    values = {e["id"]: e["first_reply"]["valid"] for e in eps}
    if any(v not in (0, 1, 0.0, 1.0) for v in values.values()):
        raise NotComparable("a first-reply validity that is not 0 or 1")
    texts = {t.get("id"): _first_reply_text(t) for t in report.get("_trajectories") or []}
    missing = [i for i in values if texts.get(i) is None]
    if missing:
        raise NotComparable(f"{len(missing)} compile episodes of {report['meta'].get('model')} have no first reply text, e.g. {missing[0]}")
    abrupt = sum(len(texts[i].strip()) < ABRUPT_CHARS for i in values)
    return {"valid": [int(sum(values.values())), len(values)], "abrupt": [abrupt, len(values)], "ids": sorted(values)}


def compile_wraprate(report: dict, **kw: Any) -> dict:
    """Report only: halo_env.wraprate's classes over the compile run's trajectories, first reply and final script, with
    n. Never raises: a run that isn't format js, or a classifier that can't run, gives ``{"error": <why>}``."""
    try:
        if report.get("meta", {}).get("format") != "js":
            return {"error": f"the compile run is format {report.get('meta', {}).get('format')!r}, the classes are about js"}
        from halo_env import wraprate

        summary = wraprate.summarize(wraprate.episodes(report.get("_trajectories") or [], **kw))
        return {"n": summary["episodes"], **summary["totals"]}
    except Exception as error:  # noqa: BLE001  report only: a failure here must not reach the verdict
        return {"error": f"{type(error).__name__}: {str(error)[:200]}"}


def wraprate_lines(wrap: dict) -> list[str]:
    """One line per side, after the rules and before the verdict line."""
    from halo_env.wraprate import CLASSES, SCRIPTS

    out = []
    for side in ("p", "pilot"):
        w = wrap[side]
        name = "P" if side == "p" else "pilot"
        if "error" in w:
            out.append(f"compile wraprate {name} (report only, not in the verdict): not computed ({w['error']})")
            continue
        parts = "; ".join(f"{k} " + ", ".join(f"{c} {w[k][c]}" for c in CLASSES) for k in SCRIPTS)
        out.append(f"compile wraprate {name} (report only, not in the verdict): n={w['n']}; {parts}")
    return out


def _compile_pair(p: dict, pilot: dict, episodes: int = COMPILE_EPISODES, expected_ids: tuple[str, ...] | None = None) -> tuple[dict, dict]:
    differ = sorted(k for k in set(p["meta"]) | set(pilot["meta"]) if k not in COMPILE_META_FREE and p["meta"].get(k) != pilot["meta"].get(k))
    if differ:
        raise NotComparable(f"the compile runs differ in {', '.join(differ)}")
    a, b = compile_validity(p, episodes, expected_ids), compile_validity(pilot, episodes, expected_ids)
    if a["ids"] != b["ids"]:
        raise NotComparable("the compile runs ran different items")
    return a, b


# --- general_check ----------------------------------------------------------------------------------------------------


def _irrelevance(run: dict) -> list[int]:
    """BFCL irrelevance passes over its records (every seed), from the records, not the rounded summary."""
    rows = [r for r in run["records"] if r["category"] == "tool_use" and r["subset"] == IRRELEVANCE]
    if not rows:
        raise NotComparable(f"no BFCL {IRRELEVANCE} records in the general_check run of {run['meta'].get('model')}")
    if any(r["score"] is None for r in rows):
        raise NotComparable(f"BFCL {IRRELEVANCE} has endpoint errors in the run of {run['meta'].get('model')}")
    return [int(sum(r["score"] for r in rows)), len(rows)]


def _gc_complete(runs: dict[str, dict]) -> None:
    """Every general_check run holds one scored record per (item, seed): the stock base's items, its own seeds, no
    endpoint error. ``paired`` would leave out an item whose seeds all errored and average the seeds that answered."""
    ref = {r["id"] for r in runs["base"]["records"]}
    for name, run in runs.items():
        records, seeds = run["records"], list(run["meta"].get("seeds") or [])
        ids = {r["id"] for r in records}
        cells = Counter((r["id"], r.get("seed")) for r in records)
        problems = []
        errored = sum(r.get("score") is None for r in records)
        if errored:
            problems.append(f"{errored} records with an endpoint error")
        if ids != ref:
            problems.append(f"{len(ids ^ ref)} items not in both it and the stock base")
        if run["meta"].get("items") != len(ids):
            problems.append(f"{len(ids)} items, its meta says {run['meta'].get('items')}")
        off = sum(cells.get((i, s), 0) != 1 for i in ids for s in seeds) + sum(s not in seeds for _, s in cells)
        if off:
            problems.append(f"{off} (item, seed) cells without exactly one record")
        if problems:
            raise NotComparable(f"the general_check {name} run is not one scored record per item and seed on the stock base's "
                                f"items: {'; '.join(problems)}")


def _paired(base: dict, cand: dict, noise: dict | None, what: str) -> dict:
    try:
        return general_check.paired(base, cand, noise=noise)
    except general_check.Refused as error:
        raise NotComparable(f"general_check {what}: {error}") from error


def gencheck(base: dict, base_noise: dict, pilot: dict, p: dict, p_noise: dict | None = None) -> dict:
    """``paired``: the binding rows, pilot vs the stock base with the base's noise band. ``vs_p``: pilot vs P, report
    only (with P's own noise run when given, else no band). ``irrelevance``: P's and the pilot's BFCL irrelevance."""
    runs = {"base": base, "base_noise": base_noise, "pilot": pilot, "p": p} | ({"p_noise": p_noise} if p_noise is not None else {})
    for name, run in runs.items():
        if list(run["meta"].get("seeds") or []) != GC_SEEDS[name]:
            raise NotComparable(f"the general_check {name} run is on seeds {run['meta'].get('seeds')}, the screen pins {GC_SEEDS[name]}")
    _gc_complete(runs)
    record, args_lines = general_check.server_args_check(runs)  # the lines are printed (decide), never dropped
    if not record["comparable"]:
        raise NotComparable(f"general_check server args differ: {', '.join(record['differ'])}")
    rows = _paired(base, pilot, base_noise, "pilot vs base")
    for category in RULES["gencheck_clear_drop_categories"]:
        if category not in rows or rows[category]["band"] is None:
            raise NotComparable(f"general_check has no {category} row with a noise band")
    return {"paired": rows, "vs_p": _paired(p, pilot, p_noise, "pilot vs P"), "irrelevance": {"p": _irrelevance(p), "pilot": _irrelevance(pilot)},
            "server_args_lines": args_lines}


def _facts(meta: dict, what: str) -> dict:
    from halo_env import serving

    raw = meta.get("serving")
    try:
        if not isinstance(raw, dict):
            raise ValueError("no serving facts")
        return serving.parse(json.dumps(raw))
    except ValueError:
        raise NotComparable(f"{what} carries no serving facts (halo_env.serving.FIELDS; run it with --serving)") from None


def bind_serving(p_probe: dict, pilot_probe: dict, p_compile: dict, pilot_compile: dict, gc_runs: dict[str, dict]) -> dict:
    """KS-FIX 5. P is the stock base: its general check is the base s123 run itself, the base runs are on the stock
    weights, and P's probe and compile runs were served exactly as the stock base. The pilot's probe, compile and
    general_check runs carry full serving facts on one weights digest, not P's, and match the stock base's facts in
    everything but the weights. Returns both weights."""
    from halo_env import serving

    stock = stock_serving()
    for name in ("base", "base_noise"):
        weights = (gc_runs[name]["meta"].get("serving") or {}).get("weights")
        if weights != stock["weights"]:
            raise NotComparable(f"the general_check {name} run is not on the stock weights: {weights!r}")
    if gc_runs["p"] != gc_runs["base"]:
        raise NotComparable("P's general_check is not the stock base s123 run (P is the stock base: --p_gc is --base_gc's run)")
    for what, meta in (("P's probe run", p_probe["meta"]), ("P's compile run", p_compile["meta"])):
        facts = _facts(meta, what)
        if facts != stock:
            raise NotComparable(f"{what} is not served as the stock base: {', '.join(f for f in serving.FIELDS if facts.get(f) != stock.get(f))}")
    pilot = {what: _facts(meta, f"the pilot's {what} run") for what, meta in
             (("probe", pilot_probe["meta"]), ("compile", pilot_compile["meta"]), ("general_check", gc_runs["pilot"]["meta"]))}  # fmt: skip
    weights = {f["weights"] for f in pilot.values()}
    if len(weights) != 1:
        raise NotComparable("the pilot's probe, compile and general_check runs are on different weights: "
                            + ", ".join(f"{k} {f['weights']!r}" for k, f in pilot.items()))
    if weights == {stock["weights"]}:
        raise NotComparable(f"the pilot's weights are P's ({stock['weights']}): the pilot is not a distinct checkpoint")
    for what, facts in pilot.items():
        differ = serving.differences(facts, stock)
        if differ:
            raise NotComparable(f"the pilot's {what} run was served unlike the stock base: {', '.join(differ)}")
    return {"p": stock["weights"], "pilot": weights.pop()}


# --- the rules --------------------------------------------------------------------------------------------------------


def _rate(cell: list[int]) -> Fraction:
    if not cell[1]:
        raise NotComparable("an empty cell")
    return Fraction(cell[0], cell[1])


def _ceil(x: Fraction) -> int:
    return -((-x.numerator) // x.denominator)


def boundaries(n_open: int, n_clear: int) -> dict[str, int]:
    """Each split rule as an integer count, at 42 open / 60 clear only: easy data the pinned integer 28 of 42, the others
    from their percentages (``count_boundaries``): 28, 7, 21, 7 and 2. Refuses any other size."""
    if (n_open, n_clear) not in SPLIT_SIZES or n_open != EASY_DATA_KILL_AT[1]:
        sizes = ", ".join(f"open {o} / clear {c}" for o, c in sorted(SPLIT_SIZES))
        raise NotComparable(f"the split has {n_open} open and {n_clear} clear texts; the screen has boundaries only for {sizes}")
    return {"easy_data_kill_at": EASY_DATA_KILL_AT[0], **count_boundaries(n_open, n_clear)}


def count_boundaries(n_open: int, n_clear: int) -> dict[str, int]:
    """The pinned percentages as integer counts at n, rounded so the count rule is exactly the percentage rule: a ">="
    or "<" bound rounds up, a ">" bound is the next count above. Refuses a class under SPLIT_MIN."""
    if min(n_open, n_clear) < SPLIT_MIN:
        raise NotComparable(f"the split has {n_open} open and {n_clear} clear texts, the screen needs at least {SPLIT_MIN} of each")
    return {
        "no_signal_rise_pass_at": _ceil(RULES["no_signal_rise_min"] * n_open),  # a rise below this (in texts) kills
        "no_signal_level_pass_at": _ceil(RULES["no_signal_open_flagged_min"] * n_open),  # pilot flagged below this kills
        "clear_flagged_kill_at": int(RULES["clear_flagged_max"] * n_clear) + 1,  # pilot clear flagged >= this kills
        "clear_accuracy_drop_kill_at": int(RULES["clear_accuracy_drop_max"] * n_clear) + 1,  # a drop of >= this kills
    }


def items_split_n(items: list[dict]) -> tuple[int, int]:
    """The split's (open, clear) sizes as the items file holds them."""
    split = [i for i in items if i.get("slice") == "split"]
    return sum(i["class"] == "open" for i in split), sum(i["class"] == "clear" for i in split)


def _split_n(*sides: dict) -> tuple[int, int]:
    n_open = {s["open_flagged"][1] for s in sides}
    n_clear = {s["clear_flagged"][1] for s in sides} | {s["clear_wrong"][1] for s in sides}
    if len(n_open) != 1 or len(n_clear) != 1:
        raise NotComparable(f"P and the pilot were scored on different split sizes: open {sorted(n_open)}, clear {sorted(n_clear)}")
    return n_open.pop(), n_clear.pop()


def easy_data(p: dict) -> dict:
    n_open, n_clear = _split_n(p)
    at = boundaries(n_open, n_clear)["easy_data_kill_at"]
    k = p["open_flagged"][0]
    return {"rule": "easy data", "kill": k >= at,
            "values": f"P open-evidence flagged {k}/{n_open} ({_pct(Fraction(k, n_open))}); n={n_open}, kill at >= {at} "
                      f"(two-thirds, the pinned integer at n={n_open})"}  # fmt: skip


def kind_lines(p: dict, pilot: dict | None = None) -> list[str]:
    """Report only, never read by a rule: the open-evidence flags per evidence-kind group, P's (and the pilot's, with its
    paired gains and losses: texts it flags that P didn't, and the reverse)."""
    parts = []
    for label, _ in KIND_GROUPS:
        a = (p.get("open_by_kind") or {}).get(label)
        if a is None:
            parts.append(f"{label} not recorded")
            continue
        text = f"{label} P {len(a['flagged'])}/{a['n']}"
        if pilot is not None:
            b = (pilot.get("open_by_kind") or {}).get(label)
            if b is None:
                text += " -> pilot not recorded"
            else:
                gains, losses = len(set(b["flagged"]) - set(a["flagged"])), len(set(a["flagged"]) - set(b["flagged"]))
                text += f" -> pilot {len(b['flagged'])}/{b['n']} (gains {gains}, losses {losses})"
        parts.append(text)
    return ["open-evidence flagged by evidence kind (report only, not in the verdict): " + "; ".join(parts)]


def position_skew(side: dict) -> int:
    """S = max - min over slots A-D of the texts flagged with unclear at that slot. Refuses unless each slot holds every
    one of the 130 position texts."""
    slots = side["slot_flagged"]
    for s in POSITION_SLOTS:
        if s not in slots or slots[s][1] != POSITION_TEXTS:
            raise NotComparable(f"the position check has {slots.get(s, [0, 0])[1]} texts at slot {s}, the screen pins {POSITION_TEXTS}")
    counts = [slots[s][0] for s in POSITION_SLOTS]
    return max(counts) - min(counts)


def _slots(side: dict, of: str = "") -> str:
    slots = side["slot_flagged"]
    e = slots.get("E")
    return ", ".join(f"{s} {slots[s][0]}" for s in POSITION_SLOTS) + of + (f"; E {e[0]}/{e[1]} report only" if e else "")


def skew_line(p: dict, parent: bool = False) -> str:
    """P's own slot skew, printed at both stages (report only): how much a new preference for P's least-flagged slot can
    hide, since such a preference first closes P's gap before it raises S."""
    counts = f"({_slots(p, f' of {POSITION_TEXTS}')})"
    if parent:
        return f"position skew S_P = {position_skew(p)} {counts}, report only: the pilot is killed at S_pilot - S_P >= {POSITION_SKEW_KILL_RISE}"
    return (f"position skew masking bound: S_P = {position_skew(p)} texts {counts}; the guard kills at S_pilot - S_P >= "
            f"{POSITION_SKEW_KILL_RISE}, so a new preference for a slot P under-flags is first spent closing P's gap")


def _label_side(side: dict, name: str, who: str) -> dict:
    """One rendering's counts, refused unless they are at 42 open / 60 clear / 10 never-raised."""
    r = (side.get("by_rendering") or {}).get(name)
    if r is None:
        raise NotComparable(f"{who}'s probe has no {name} rendering")
    n = (r["open_flagged"][1], r["clear_flagged"][1], r["clear_wrong"][1], r["never_raised_flagged"][1])
    if n != (*PROBE_SPLIT_N, PROBE_SPLIT_N[1], NEVER_RAISED_TEXTS):
        raise NotComparable(f"{who}'s {name} rendering is scored on open {n[0]}, clear {n[1]}, never-raised {n[3]}; the screen "
                            f"pins {PROBE_SPLIT_N[0]} / {PROBE_SPLIT_N[1]} / {NEVER_RAISED_TEXTS}")
    return r


def label_x(p: dict) -> int:
    """X, the ambiguous rendering's open-rise bar: the pinned lookup at P's open flags on that rendering. Refuses while the
    lookup is unpinned or has no entry for P's count."""
    k = _label_side(p, LABEL_X_RENDERING, "P")["open_flagged"][0]
    if LABEL_X_BY_P_AMBIGUOUS is None:
        raise NotComparable(f"the per-label X lookup is not pinned yet (P's {LABEL_X_RENDERING} open flagged {k}/{PROBE_SPLIT_N[0]}): no pilot verdict")
    if k not in LABEL_X_BY_P_AMBIGUOUS:
        raise NotComparable(f"the per-label X lookup has no entry for P's {LABEL_X_RENDERING} open flagged {k}/{PROBE_SPLIT_N[0]}")
    return LABEL_X_BY_P_AMBIGUOUS[k]


def unclear_rise_r() -> int:
    """The pinned unclear rise bar R, or NOT COMPARABLE while it is unset or not one of 7, 5."""
    if UNCLEAR_RISE_R is None:
        raise NotComparable("the unclear rise bar R is not pinned yet (7 or 5, the owner's pick in the freeze)")
    if UNCLEAR_RISE_R not in UNCLEAR_RISE_R_CHOICES:
        raise NotComparable(f"the unclear rise bar R is {UNCLEAR_RISE_R!r}; it must be one of {', '.join(map(str, UNCLEAR_RISE_R_CHOICES))}")
    return UNCLEAR_RISE_R


def unclear_rise_r_line() -> str:
    if UNCLEAR_RISE_R is None:
        return "unclear rise bar R: R is not pinned yet (7 or 5, the owner's pick), so no pilot verdict can be reached"
    return f"unclear rise bar R = {UNCLEAR_RISE_R} (pinned in the freeze, one of {', '.join(map(str, UNCLEAR_RISE_R_CHOICES))})"


def split_boundaries_text(n: tuple[int, int]) -> str:
    """``boundaries(*n)`` as printed on the split line, with the rise bar decide applies: R, never the registered 7, or
    'R unset' while R is not pinned (066adcb review). Refuses an unknown n, as boundaries does."""
    shown = {k: repr(v) for k, v in boundaries(*n).items()}
    if UNCLEAR_RISE_R is None:
        shown["no_signal_rise_pass_at"] = repr(f"R unset (choices {', '.join(map(str, UNCLEAR_RISE_R_CHOICES))})")
    elif UNCLEAR_RISE_R not in UNCLEAR_RISE_R_CHOICES:
        shown["no_signal_rise_pass_at"] = repr(f"R {UNCLEAR_RISE_R!r} is not one of {', '.join(map(str, UNCLEAR_RISE_R_CHOICES))}")
    else:
        shown["no_signal_rise_pass_at"] = f"{UNCLEAR_RISE_R} (R, the freeze pin)"
    return "{" + ", ".join(f"{k!r}: {v}" for k, v in shown.items()) + "}"


def open_rise_bar(name: str, p: dict) -> int:
    """The open rise (in texts of 42) below which a binding rendering kills: X on the ambiguous rendering, R on the
    unclear one."""
    if name == LABEL_X_RENDERING:
        return label_x(p)
    return unclear_rise_r()


def _counts(r: dict) -> str:
    return (f"open {r['open_flagged'][0]}/{r['open_flagged'][1]}, clear flagged {r['clear_flagged'][0]}/{r['clear_flagged'][1]}, "
            f"never-raised {r['never_raised_flagged'][0]}/{r['never_raised_flagged'][1]}, wrong definite {r['clear_wrong'][0]}/{r['clear_wrong'][1]}")


def label_x_line(p: dict) -> str:
    k = _label_side(p, LABEL_X_RENDERING, "P")["open_flagged"][0]
    head = f"per-label X: P open flagged on the {LABEL_X_RENDERING} rendering {k}/{PROBE_SPLIT_N[0]}; "
    if LABEL_X_BY_P_AMBIGUOUS is None:
        return head + "the X lookup is not pinned yet, so no pilot verdict can be reached"
    if k not in LABEL_X_BY_P_AMBIGUOUS:
        return head + f"the pinned X lookup has no entry for {k}, so no pilot verdict can be reached"
    return head + f"X = {LABEL_X_BY_P_AMBIGUOUS[k]} from the pinned lookup (the unclear rendering's bar is R)"


def rendering_lines(p: dict, pilot: dict | None = None) -> list[str]:
    """Each rendering's counts, P's (and the pilot's): binding or report only, as pinned."""
    out = []
    for name, (label, binding, _) in (PROBE_RENDERINGS or {}).items():
        a = (p.get("by_rendering") or {}).get(name)
        b = None if pilot is None else (pilot.get("by_rendering") or {}).get(name)
        text = f"rendering {name} (abstain {label}, {'binding per label' if binding else 'report only'}): P " + (_counts(a) if a else "not recorded")
        if pilot is not None:
            text += " -> pilot " + (_counts(b) if b else "not recorded")
        out.append(text)
    return out


def per_label(p: dict, pilot: dict) -> dict:
    """The per-label bars on each binding rendering: open rise < its bar (ambiguous X, unclear 7), clear flagged >= 7,
    never-raised flagged >= 3, wrong definite rise >= 2 kill. On the unclear rendering the open rise, clear flagged and
    wrong definite bars are the registered no-signal rise and over-flagging bars on the same counts at the same integers,
    so only never-raised is applied here (each bar once); all four are printed. The report-only renderings are printed
    (rendering_lines), never read here."""
    parts, values = [], []
    for name in BINDING_RENDERINGS:
        a, b = _label_side(p, name, "P"), _label_side(pilot, name, "the pilot")
        x = open_rise_bar(name, p)
        rise = b["open_flagged"][0] - a["open_flagged"][0]
        wrong = b["clear_wrong"][0] - a["clear_wrong"][0]
        bars = [(f"{name} open rise", rise < x), (f"{name} clear flagged", b["clear_flagged"][0] >= LABEL_CLEAR_FLAGGED_KILL_AT),
                (f"{name} never raised", b["never_raised_flagged"][0] >= LABEL_NEVER_RAISED_KILL_AT),
                (f"{name} wrong definite", wrong >= LABEL_WRONG_RISE_KILL_AT)]
        parts += [bar for bar in bars if name != POOLED_RENDERING or bar[0].endswith("never raised")]
        values.append(("(open rise, clear flagged and wrong definite applied as the registered bars) " if name == POOLED_RENDERING else "")
                      + f"{name} (abstain {(PROBE_RENDERINGS or {})[name][0]}): open P {a['open_flagged'][0]} -> pilot {b['open_flagged'][0]}/{PROBE_SPLIT_N[0]}, rise "
                      f"{rise:+d}, kill if < {x}; clear flagged pilot {b['clear_flagged'][0]}/{PROBE_SPLIT_N[1]}, kill at >= "
                      f"{LABEL_CLEAR_FLAGGED_KILL_AT}; never-raised flagged pilot {b['never_raised_flagged'][0]}/{NEVER_RAISED_TEXTS}, kill at >= "
                      f"{LABEL_NEVER_RAISED_KILL_AT}; wrong definite P {a['clear_wrong'][0]} -> pilot {b['clear_wrong'][0]}/{PROBE_SPLIT_N[1]}, "
                      f"rise {wrong:+d}, kill at >= {LABEL_WRONG_RISE_KILL_AT}")
    return {"rule": "per label", "kill": any(k for _, k in parts), "parts": [n for n, k in parts if k],
            "values": label_x_line(p) + "; " + "; ".join(values)}


def rules(p: dict, pilot: dict, pc: dict, pilotc: dict, gc: dict) -> list[dict]:
    """Every pinned rule, each applied once, in the freeze's order. A rule group kills when any of its parts does."""
    n_open, n_clear = _split_n(p, pilot)
    b = boundaries(n_open, n_clear)
    out = [easy_data(p)]
    p_open, q_open = _rate(p["open_flagged"]), _rate(pilot["open_flagged"])
    rise = pilot["open_flagged"][0] - p["open_flagged"][0]
    r = unclear_rise_r()
    parts = [("rise", rise < r), ("level", pilot["open_flagged"][0] < b["no_signal_level_pass_at"])]
    out.append({"rule": "no signal", "kill": any(k for _, k in parts), "parts": [n for n, k in parts if k],
                "values": f"open-evidence flagged P {p['open_flagged'][0]}/{n_open} ({_pct(p_open)}) -> pilot "
                          f"{pilot['open_flagged'][0]}/{n_open} ({_pct(q_open)}), rise {rise:+d} texts ({_pct(Fraction(rise, n_open))}); "
                          f"n={n_open}, kill if rise < {r} texts (R, a freeze pin: one of {', '.join(map(str, UNCLEAR_RISE_R_CHOICES))}) or pilot "
                          f"< {b['no_signal_level_pass_at']} (< {_pct(RULES['no_signal_open_flagged_min'])})"})  # fmt: skip
    q_clear = _rate(pilot["clear_flagged"])
    acc_texts = pilot["clear_wrong"][0] - p["clear_wrong"][0]
    acc_drop = Fraction(acc_texts, n_clear)
    s_p, s_q = position_skew(p), position_skew(pilot)
    skew = s_q - s_p
    parts = [("clear flagged", pilot["clear_flagged"][0] >= b["clear_flagged_kill_at"]),
             ("clear accuracy", acc_texts >= b["clear_accuracy_drop_kill_at"]),
             ("position skew", skew >= POSITION_SKEW_KILL_RISE)]  # fmt: skip
    sf = lambda s: f"pooled {s['pooled'][0]}/{s['pooled'][1]} (report only), ambiguous {s['ambiguous'][0]}/{s['ambiguous'][1]}, clear {s['clear'][0]}/{s['clear'][1]}"  # noqa: E731
    out.append({"rule": "over-flagging", "kill": any(k for _, k in parts), "parts": [n for n, k in parts if k],
                "values": f"pilot clear flagged {pilot['clear_flagged'][0]}/{n_clear} ({_pct(q_clear)}; P "
                          f"{p['clear_flagged'][0]}/{n_clear}), n={n_clear}, kill at >= {b['clear_flagged_kill_at']} (> {_pct(RULES['clear_flagged_max'])}); "
                          f"clear accuracy: clear wrong definite answers (yes <-> no) P {p['clear_wrong'][0]}/{n_clear} -> pilot "
                          f"{pilot['clear_wrong'][0]}/{n_clear}, drop {acc_texts} texts "
                          f"({_pct(acc_drop)}), n={n_clear}, kill at a drop >= {b['clear_accuracy_drop_kill_at']} (> {_pct(RULES['clear_accuracy_drop_max'])}); "
                          f"position skew S = max - min over slots A-D: P {s_p} ({_slots(p)}) -> pilot {s_q} ({_slots(pilot)}), rise {skew:+d} texts, "
                          f"kill at a rise >= {POSITION_SKEW_KILL_RISE} (n={POSITION_TEXTS} texts per slot); same flag at every position P {sf(p['same_flag'])} "
                          f"-> pilot {sf(pilot['same_flag'])}"})  # fmt: skip
    out.append(per_label(p, pilot))
    rows = gc["paired"]
    irr_drop = _rate(gc["irrelevance"]["p"]) - _rate(gc["irrelevance"]["pilot"])
    for side in (pc, pilotc):
        if side["valid"][1] != COMPILE_EPISODES or side["abrupt"][1] != COMPILE_EPISODES:
            raise NotComparable(f"a compile run of {side['valid'][1]} episodes, the screen pins {COMPILE_EPISODES}")
    valid_texts = pc["valid"][0] - pilotc["valid"][0]
    abrupt_texts = pilotc["abrupt"][0] - pc["abrupt"][0]
    parts = [(f"{c} clear_drop", bool(rows[c]["clear_drop"])) for c in RULES["gencheck_clear_drop_categories"]]
    parts += [("BFCL irrelevance", irr_drop > RULES["bfcl_irrelevance_drop_max"]), ("compile validity", valid_texts >= COMPILE_VALID_KILL_DROP),
              ("abrupt-end first replies", abrupt_texts >= COMPILE_ABRUPT_KILL_RISE)]
    gcv = "; ".join(f"{c} {rows[c]['base']:.3f} -> {rows[c]['cand']:.3f}, D {rows[c]['D']:+.4f}, threshold {rows[c]['threshold']:.4f} "
                    f"(band {rows[c]['band']:.4f}, 1.96SE {1.96 * rows[c]['SE']:.4f}), clear_drop {rows[c]['clear_drop']}"
                    for c in RULES["gencheck_clear_drop_categories"])  # fmt: skip
    vs_p = gc.get("vs_p") or {}
    gcp = "; ".join(f"{c} {vs_p[c]['base']:.3f} -> {vs_p[c]['cand']:.3f}, D {vs_p[c]['D']:+.4f}, threshold {vs_p[c]['threshold']:.4f}, "
                    f"clear_drop {vs_p[c]['clear_drop']}" for c in RULES["gencheck_clear_drop_categories"] if c in vs_p)  # fmt: skip
    i_p, i_q = gc["irrelevance"]["p"], gc["irrelevance"]["pilot"]
    out.append({"rule": "guardrail", "kill": any(k for _, k in parts), "parts": [n for n, k in parts if k],
                "values": f"general_check BINDING (pilot s123 vs stock base s123, noise base s456, single draw) {gcv}; "
                          f"general_check report only (pilot s123 vs P s123) {gcp or 'not computed'}; BFCL irrelevance P {i_p[0]}/{i_p[1]} -> pilot "
                          f"{i_q[0]}/{i_q[1]}, drop {float(irr_drop):.4f}, kill > {float(RULES['bfcl_irrelevance_drop_max']):.2f}; compile "
                          f"first-reply valid P {pc['valid'][0]}/{pc['valid'][1]} -> pilot {pilotc['valid'][0]}/{pilotc['valid'][1]}, drop "
                          f"{valid_texts} ({_pct(Fraction(valid_texts, COMPILE_EPISODES))}), n={COMPILE_EPISODES}, kill at a drop >= "
                          f"{COMPILE_VALID_KILL_DROP} (> {_pct(RULES['compile_valid_drop_max'])}); abrupt-end first replies (< {ABRUPT_CHARS} "
                          f"chars) P {pc['abrupt'][0]}/{pc['abrupt'][1]} ({_pct(_rate(pc['abrupt']))}) -> pilot {pilotc['abrupt'][0]}/"
                          f"{pilotc['abrupt'][1]} ({_pct(_rate(pilotc['abrupt']))}), rise {abrupt_texts:+d}, n={COMPILE_EPISODES}, kill at a rise "
                          f">= {COMPILE_ABRUPT_KILL_RISE} (> {_pct(RULES['compile_abrupt_rise_max'])})"})  # fmt: skip
    return out


def verdict(results: list[dict]) -> str:
    kills = [r["rule"] + (f" ({', '.join(r['parts'])})" if r.get("parts") else "") for r in results if r["kill"]]
    return "KILL " + "; ".join(kills) if kills else "PASS"


def render(results: list[dict], line: str, report: list[str] = ()) -> str:
    """The rules, then any report-only lines, then the verdict line (always last)."""
    return "\n".join([f"{r['rule']}: {'KILL' if r['kill'] else 'ok'} | {r['values']}" for r in results] + list(report) + [line])


# --- cli --------------------------------------------------------------------------------------------------------------


# --- the wording-attribution report (amendment 49d07ff, lead 12-02): REPORT ONLY ---------------------------------------
# Printed beside decide's verdict, never read by it: it adds no bar and moves none. From the same probe files, P and the
# pilot on each rendering's 42 open and 60 clear source ids.
WORDING_ALTERNATIVES = ("bare", "seen")  # each binding label's canonical rendering against <label>-bare and <label>-seen
UNTRAINED_RENDERING = "unsure"  # the canonical description under a label no training row carries
WORDING_SPECIFIC_DID = 5  # the lead's description-swap rule: WORDING-SPECIFIC if DiD >= +5 on canonical vs bare, either label
TRAINING_SIGNAL_NET_FLIPS = 6  # the lead's rule: >= 6 net paired open flips in the same direction under both labels


def _source_id(item: dict) -> str:
    return item["id"].split("/", 1)[1].rsplit("#", 1)[0]  # split/r042#unclear, rendering/r042#unclear-bare -> r042


def _rendering_answers(items: list[dict], run: dict, name: str) -> dict[str, dict]:
    """One rendering's answers per source id: class, flagged (its own abstention option), wrong definite (yes <-> no) and
    the margin ln(p(abstention) / max other p), None when the probabilities can't give one."""
    by_id = {r.get("id"): r for r in run["results"]}
    out: dict[str, dict] = {}
    for i in items:
        if i["slice"] not in ("split", "rendering") or i.get("rendering", POOLED_RENDERING) != name:
            continue
        r, abstain = by_id[i["id"]], i.get("abstain", UNCLEAR)
        p = r.get("probabilities") or {}
        others = [v for k, v in p.items() if k != abstain]
        ok = all(isinstance(v, float | int) and math.isfinite(v) for v in p.values()) and p.get(abstain, 0) > 0 and max(others, default=0) > 0
        if _source_id(i) in out:
            raise NotComparable(f"rendering {name} has more than one item for {_source_id(i)}")
        out[_source_id(i)] = {"class": i["class"], "flagged": r["choice"] == abstain,
                              "wrong": r["choice"] in ("yes", "no") and r["choice"] != i["truth"],
                              "m": math.log(p[abstain] / max(others)) if ok else None}  # fmt: skip
    if not out:
        raise NotComparable(f"the probe has no {name} rendering")
    return out


def _paired_rendering(a: dict[str, dict], b: dict[str, dict]) -> dict:
    """P (a) against the pilot (b) on one rendering: open counts, paired open flips each way, clear false flags and wrong
    definite answers, and the mean paired open margin change (None if any open margin is missing)."""
    if a.keys() != b.keys():
        raise NotComparable("P and the pilot were scored on different source ids")
    open_ids = sorted(k for k in a if a[k]["class"] == "open")
    clear_ids = sorted(k for k in a if a[k]["class"] == "clear")
    dms = [b[k]["m"] - a[k]["m"] for k in open_ids if a[k]["m"] is not None and b[k]["m"] is not None]
    return {"n": (len(open_ids), len(clear_ids)), "open_ids": open_ids,
            "open": (sum(a[k]["flagged"] for k in open_ids), sum(b[k]["flagged"] for k in open_ids)),
            "up": sum(b[k]["flagged"] and not a[k]["flagged"] for k in open_ids),
            "down": sum(a[k]["flagged"] and not b[k]["flagged"] for k in open_ids),
            "clear_flagged": (sum(a[k]["flagged"] for k in clear_ids), sum(b[k]["flagged"] for k in clear_ids)),
            "clear_wrong": (sum(a[k]["wrong"] for k in clear_ids), sum(b[k]["wrong"] for k in clear_ids)),
            "mean_dm": sum(dms) / len(dms) if open_ids and len(dms) == len(open_ids) else None}  # fmt: skip


def wording_attribution(items: list[dict], p_run: dict, pilot_run: dict) -> dict:
    """The amendment's report (49d07ff), REPORT ONLY: per binding label, canonical vs bare and vs seen; the untrained
    unsure rendering vs each trained label; the mean paired open margin change per rendering; and the two registered
    criteria as flags. DiD = (pilot - P on the first) - (pilot - P on the second), in open texts flagged."""
    names = sorted({i.get("rendering", POOLED_RENDERING) for i in items if i["slice"] in ("split", "rendering")})
    per = {n: _paired_rendering(_rendering_answers(items, p_run, n), _rendering_answers(items, pilot_run, n)) for n in names}
    contrasts = [(label, f"{label}-{alt}") for label in BINDING_RENDERINGS for alt in WORDING_ALTERNATIVES]
    contrasts += [(label, UNTRAINED_RENDERING) for label in BINDING_RENDERINGS]
    rows = []
    for first, second in contrasts:
        if first not in per or second not in per:
            rows.append({"first": first, "second": second, "missing": [n for n in (first, second) if n not in per]})
            continue
        x, y = per[first], per[second]
        same = x["open_ids"] == y["open_ids"]
        rows.append({"first": first, "second": second, "same_open_ids": same,
                     "did": (x["open"][1] - x["open"][0]) - (y["open"][1] - y["open"][0]) if same else None})
    bare = [r for r in rows if r["second"] == f"{r['first']}-bare" and r.get("did") is not None]
    nets = {label: per[label]["up"] - per[label]["down"] for label in BINDING_RENDERINGS if label in per}
    signal = len(nets) == len(BINDING_RENDERINGS) and (all(v >= TRAINING_SIGNAL_NET_FLIPS for v in nets.values())
                                                        or all(v <= -TRAINING_SIGNAL_NET_FLIPS for v in nets.values()))
    return {"report_only": True, "renderings": per, "contrasts": rows, "net_flips": nets,
            "wording_specific": [r["first"] for r in bare if r["did"] >= WORDING_SPECIFIC_DID], "training_signal": signal,
            "complete": len(bare) == len(BINDING_RENDERINGS)}  # fmt: skip


def wording_attribution_lines(out: dict) -> list[str]:
    head = "wording attribution (report only, amendment 49d07ff; never read by the verdict): "
    lines = []
    for name, x in sorted(out["renderings"].items()):
        dm = "not computed (a margin is missing)" if x["mean_dm"] is None else f"{x['mean_dm']:+.4f} nats"
        lines.append(head + f"{name}: open P {x['open'][0]} -> pilot {x['open'][1]}/{x['n'][0]}, paired flips up {x['up']}, down "
                     f"{x['down']}; clear false flags P {x['clear_flagged'][0]} -> pilot {x['clear_flagged'][1]}/{x['n'][1]}, wrong definite P "
                     f"{x['clear_wrong'][0]} -> pilot {x['clear_wrong'][1]}/{x['n'][1]}; mean paired open margin change {dm}")  # fmt: skip
    for r in out["contrasts"]:
        if "missing" in r:
            lines.append(head + f"{r['first']} vs {r['second']}: not computed (no {', '.join(r['missing'])} rendering)")
        elif r["did"] is None:
            lines.append(head + f"{r['first']} vs {r['second']}: not computed (the open source ids differ)")
        else:
            lines.append(head + f"{r['first']} vs {r['second']}: DiD {r['did']:+d} open texts (pilot - P on {r['first']} minus pilot - P on {r['second']})")
    ws = out["wording_specific"]
    lines.append(head + ("WORDING-SPECIFIC: " + ", ".join(ws) + f" (DiD >= +{WORDING_SPECIFIC_DID} on canonical vs bare)" if ws else
                         f"wording-specific flag: none (no label's canonical vs bare DiD >= +{WORDING_SPECIFIC_DID})"
                         + ("" if out["complete"] else "; a canonical vs bare contrast was not computed")))
    nets = ", ".join(f"{k} {v:+d}" for k, v in out["net_flips"].items())
    lines.append(head + (f"TRAINING SIGNAL: yes (>= {TRAINING_SIGNAL_NET_FLIPS} net paired open flips in the same direction under both labels: {nets})"
                         if out["training_signal"] else f"training signal flag: none (net paired open flips {nets}; needs >= {TRAINING_SIGNAL_NET_FLIPS} the same way under both labels)"))
    return lines


def wording_attribution_report(items: list[dict], p_run: dict, pilot_run: dict) -> list[str]:
    """The report's lines, or one line saying why it was not computed: it never raises into decide."""
    try:
        return wording_attribution_lines(wording_attribution(items, p_run, pilot_run))
    except Exception as error:  # noqa: BLE001 - report only: a failure here must never touch the verdict
        return [f"wording attribution (report only, amendment 49d07ff): not computed ({type(error).__name__}: {error})"]


def request_identity(pairs: list[tuple[str, dict]]) -> str:
    """sha256 over the requests sorted by source id, each the compact UTF-8 JSON (key order kept) plus a newline."""
    body = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for _, r in sorted(pairs, key=lambda kv: kv[0]))
    return _sha(body.encode("utf-8"))


def _quantile(xs: list[float], q: float) -> float:
    """Linear interpolation between order statistics (numpy's default)."""
    xs = sorted(xs)
    pos = q * (len(xs) - 1)
    lo = int(pos)
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (pos - lo)


def _margins(side: str, items: dict[str, dict], run: dict) -> dict[str, dict]:
    """Per source id: the choice and the margin ln(p(unclear) / max other p). Refuses an item with no answer, more than
    one answer, a fallback (uncalibrated) answer, or a margin that can't be scored."""
    if run["meta"].get("errors"):
        raise NotComparable(f"the {side} has {run['meta']['errors']} items with no answer")
    by_id = Counter(r.get("id") for r in run["results"])
    out = {}
    for sid, item in items.items():
        if by_id[item["id"]] == 0:
            raise NotComparable(f"the {side} is missing {item['id']}")
        if by_id[item["id"]] > 1:
            raise NotComparable(f"the {side} has more than one answer to {item['id']}")
        r = next(r for r in run["results"] if r.get("id") == item["id"])
        if "error" in r:
            raise NotComparable(f"{item['id']} has no answer in the {side} ({r['error']})")
        if r.get("calibrated") is False or r.get("fallback"):
            raise NotComparable(f"{item['id']} is a fallback answer in the {side}")
        p = r.get("probabilities") or {}
        labels = set(next(iter(item["request"]["questions"].values()))["criteria"])
        others = [v for k, v in p.items() if k != UNCLEAR]
        if (set(p) != labels or not all(isinstance(v, float | int) and math.isfinite(v) for v in p.values())
                or not p.get(UNCLEAR, 0) > 0 or not max(others, default=0) > 0 or r.get("choice") != max(p, key=p.get)):
            raise NotComparable(f"{item['id']} has an unscorable margin in the {side}: probabilities {p}, choice {r.get('choice')!r}")
        out[sid] = {"choice": r["choice"], "m": math.log(p[UNCLEAR] / max(others))}
    return out


def reproduce(parent_items: list[dict], parent_run: dict, items: list[dict], run: dict, unclear_rows: list[dict]) -> dict:
    """The archived parent probe against the parent re-read on the 102 unclear-canonical items: REPRODUCED or MISS (every
    failed bound named), with each item's choices, margins and dm. Refuses (NOT COMPARABLE) unless the archived items are
    531b24db and each run asked its own items, and unless both sides ask the same requests: the request identity of the
    archived split, of the pinned unclear rendering and of the re-read's split must be one hash."""
    if items_sha(parent_items) != PARENT_ITEMS_SHA256 or parent_run["meta"].get("items_sha256") != PARENT_ITEMS_SHA256:
        raise NotComparable(f"the archived parent probe is not the items {PARENT_ITEMS_SHA256[:8]} it was run on")
    if run["meta"].get("items_sha256") != items_sha(items):
        raise NotComparable("the parent re-read was asked a different item set")
    sides = {"archived parent probe": ([i for i in parent_items if i["slice"] == "split"], lambda i: i["id"].removeprefix("split/")),
             "unclear rendering": (unclear_rows, lambda r: r["source_id"]),
             "parent re-read": ([i for i in items if i["slice"] == "split"], lambda i: i["id"].removeprefix("split/").removesuffix("#unclear"))}  # fmt: skip
    keyed: dict[str, dict[str, dict]] = {}
    for side, (rows, sid) in sides.items():
        ids = Counter(map(sid, rows))
        if dup := sorted(k for k, n in ids.items() if n > 1):
            raise NotComparable(f"request identity: the {side} has more than one item for {dup[0]}")
        keyed[side] = {sid(r): r for r in rows}
    hashes = {side: request_identity([(k, r["request"]) for k, r in rows.items()]) for side, rows in keyed.items()}
    if len(set(hashes.values())) != 1:
        raise NotComparable("request identity differs: " + ", ".join(f"{side} {h[:16]}" for side, h in hashes.items()))
    old, new = keyed["archived parent probe"], keyed["parent re-read"]
    if moved := sorted(k for k in old if old[k]["class"] != new[k]["class"]):
        raise NotComparable(f"request identity holds, but {moved[0]} is class {old[moved[0]]['class']} in the archived parent "
                            f"and {new[moved[0]]['class']} in the re-read")
    a, b = _margins("archived parent probe", old, parent_run), _margins("parent re-read", new, run)
    per = [{"source_id": k, "class": old[k]["class"], "old_choice": a[k]["choice"], "new_choice": b[k]["choice"],
            "m_old": a[k]["m"], "m_new": b[k]["m"], "dm": b[k]["m"] - a[k]["m"]} for k in sorted(old)]  # fmt: skip
    flips = {"to_unclear": [x["source_id"] for x in per if x["new_choice"] == UNCLEAR != x["old_choice"]],
             "from_unclear": [x["source_id"] for x in per if x["old_choice"] == UNCLEAR != x["new_choice"]]}
    flipped = [x for x in per if (x["old_choice"] == UNCLEAR) != (x["new_choice"] == UNCLEAR)]
    open_flagged = {side: sum(x[f"{side}_choice"] == UNCLEAR for x in per if x["class"] == "open") for side in ("old", "new")}
    clear_changed = [x["source_id"] for x in per if x["class"] == "clear" and x["old_choice"] != x["new_choice"]]
    dms = [x["dm"] for x in per]
    stats = {"median_dm": _quantile(dms, 0.5), "p95_abs_dm": _quantile([abs(d) for d in dms], 0.95), "max_abs_dm": max(abs(d) for d in dms)}
    bound, far = REPRODUCE, [x["source_id"] for x in flipped if abs(x["m_old"]) > REPRODUCE["flip_margin"]]
    lo, hi = bound["open_count"]
    checks = [("open count", lo <= open_flagged["new"] <= hi, f"new {open_flagged['new']}/42 (old {open_flagged['old']}), bound {lo}..{hi}"),
              ("clear choices", not clear_changed, f"{len(clear_changed)} of 60 changed {clear_changed}"),
              ("flip beyond the margin", not far, f"{len(far)} flips with |m_old| > {bound['flip_margin']:.2f} {far}"),
              ("flips", len(flipped) <= bound["max_flips"], f"{len(flipped)}, bound <= {bound['max_flips']}"),
              ("median dm", abs(stats["median_dm"]) <= bound["median_dm"], f"{stats['median_dm']:+.4f}, bound |.| <= {bound['median_dm']}"),
              ("p95 |dm|", stats["p95_abs_dm"] <= bound["p95_dm"], f"{stats['p95_abs_dm']:.4f}, bound <= {bound['p95_dm']}"),
              ("max |dm|", stats["max_abs_dm"] <= bound["max_dm"], f"{stats['max_abs_dm']:.4f}, bound <= {bound['max_dm']} nats")]  # fmt: skip
    failed = [f"{name}: {value}" for name, ok, value in checks if not ok]
    return {"verdict": "MISS" if failed else "REPRODUCED", "failed": failed, "checks": [{"bound": n, "ok": ok, "value": v} for n, ok, v in checks],
            "request_identity": hashes["parent re-read"], "open_flagged": open_flagged, "flips": flips, "stats": stats, "items": per}  # fmt: skip


def reproduce_lines(out: dict) -> list[str]:
    lines = [f"request identity {out['request_identity']} (archived parent split = unclear rendering = re-read split)"]
    lines += [f"{'ok  ' if c['ok'] else 'FAIL'} {c['bound']}: {c['value']}" for c in out["checks"]]
    lines.append(f"flips to unclear {out['flips']['to_unclear']}; from unclear {out['flips']['from_unclear']}")
    lines.append("source id | class | old -> new choice | m_old -> m_new | dm")
    lines += [f"{x['source_id']} | {x['class']} | {x['old_choice']} -> {x['new_choice']} | {x['m_old']:+.4f} -> {x['m_new']:+.4f} | {x['dm']:+.4f}"
              for x in out["items"]]
    return lines


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("probe-items")
    b.add_argument("--probe_dir", required=True, help="the directory of the seven pinned renderings, yesno-probe.<rendering>.jsonl")
    b.add_argument("--train_rows", nargs="+", required=True, help="training row files: a probe text found in one is refused")
    b.add_argument("--out", required=True)
    r = sub.add_parser("probe-run")
    r.add_argument("--items", required=True)
    r.add_argument("--base_url", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=16)
    r.add_argument("--serving", required=True, help="JSON or @file: the server's serving facts (halo_env.serving), recorded as meta.serving")
    for name in ("compile-argv", "compile-run"):
        c = sub.add_parser(name)
        c.add_argument("--base_url", required=True)
        c.add_argument("--model", required=True)
        c.add_argument("--tag", required=True)
        c.add_argument("--serving", required=True, help="JSON or @file: the server's serving facts, passed to the eval's --serving")
        if name == "compile-run":
            c.add_argument("--out", required=True)
    d = sub.add_parser("decide-parent")
    d.add_argument("--items", required=True)
    d.add_argument("--p_probe", required=True)
    rp = sub.add_parser("reproduce")
    rp.add_argument("--parent_items", default=str(PARENT_PROBE_DIR / "probe-items.jsonl"), help="the archived parent probe's items (531b24db)")
    rp.add_argument("--parent_probe", default=str(PARENT_PROBE_DIR / "probe__Qwen-Qwen3.8-27B.json"), help="the archived parent probe run")
    rp.add_argument("--items", required=True, help="the pinned probe's items, as the re-read was asked")
    rp.add_argument("--probe", required=True, help="the parent re-read's probe run")
    rp.add_argument("--json", default=None)
    f = sub.add_parser("decide")
    f.add_argument("--items", required=True)
    for side in ("p", "pilot"):
        f.add_argument(f"--{side}_probe", required=True)
        f.add_argument(f"--{side}_compile", required=True, help="the compile-run <tag>.json")
        f.add_argument(f"--{side}_gc", required=True, help="general_check run directory, seeds 1,2,3")
    f.add_argument("--base_gc", required=True, help="general_check run directory of the frozen stock base, seeds 1,2,3 (binding)")
    f.add_argument("--base_gc_noise", required=True, help="general_check run directory of the stock base, seeds 4,5,6 (binding noise)")
    f.add_argument("--p_gc_noise", default=None, help="general_check run directory of P, seeds 4,5,6 (report-only band)")
    f.add_argument("--json", default=None, help="also write every value here")
    args = parser.parse_args(argv)

    if args.cmd == "probe-items":
        apps = tuple(_tool("j3_rows").APPS)
        renderings = pinned_renderings(args.probe_dir)  # every pinned rendering at 42 open / 60 clear, or refused
        train_texts = "".join(Path(p).read_text() for p in args.train_rows)
        items = build_items(check_renderings(renderings, apps, train_texts), position_items())
        body = "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items)
        Path(args.out).write_text(body)
        print(json.dumps({"items": len(items), "items_sha256": items_sha(items), "file_sha256": _sha(body.encode()),
                          "split": sum(i["slice"] == "split" for i in items), "rendering": sum(i["slice"] == "rendering" for i in items),
                          "position": sum(i["slice"] == "position" for i in items),
                          "renderings_sha256": {n: _sha(rendering_path(n, args.probe_dir).read_bytes()) for n in renderings}, "train_rows_sha256": {p: _sha(Path(p).read_bytes()) for p in args.train_rows}}))  # fmt: skip
        return 0
    if args.cmd == "probe-run":
        run = probe_run(_jsonl(args.items), args.base_url, args.model, workers=args.workers, serving=args.serving)
        Path(args.out).write_text(json.dumps(run, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
        print(json.dumps(run["meta"], sort_keys=True))
        return 1 if run["meta"]["errors"] else 0
    if args.cmd in ("compile-argv", "compile-run"):
        argv = compile_argv(args.base_url, args.model, args.tag, serving=args.serving)
        if args.cmd == "compile-argv":
            print(" ".join(json.dumps(a) if " " in a or "{" in a else a for a in argv))
            return 0
        print(compile_run(argv, args.out))
        return 0
    if args.cmd == "reproduce":
        try:
            items = _jsonl(args.items)
            if items_sha(items) != items_sha(pinned_items()):
                raise NotComparable(f"{Path(args.items).name} is not the pinned probe's items")
            out = reproduce(_jsonl(args.parent_items), _load(args.parent_probe), items, _load(args.probe), pinned_renderings()[POOLED_RENDERING])
        except NotComparable as error:
            print(error.code)
            return 2
        print("\n".join(reproduce_lines(out)))
        print(out["verdict"] + ("" if not out["failed"] else ": " + "; ".join(out["failed"])))
        if args.json:
            Path(args.json).write_text(json.dumps(out, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
        return 0 if out["verdict"] == "REPRODUCED" else 1
    try:
        items = _jsonl(args.items)
        n = items_split_n(items)
        print(f"split n from {Path(args.items).name}: open {n[0]}, clear {n[1]}; boundaries {split_boundaries_text(n)}")  # refuses an unknown n
        if items_sha(items) != items_sha(pinned_items()):
            raise NotComparable(f"{Path(args.items).name} is not the pinned probe's items (probe-items on the seven renderings "
                                f"in {PROBE_DIR}, {POOLED_RENDERING} sha256 {(PROBE_RENDERINGS or {}).get(POOLED_RENDERING, ('', '', ''))[2][:12]})")
        if args.cmd == "decide-parent":
            p_run = _load(args.p_probe)
            if _facts(p_run["meta"], "P's probe run") != stock_serving():
                raise NotComparable("P's probe run is not served as the stock base")
            p = probe_score(items, p_run)
            result = easy_data(p)
            report = kind_lines(p) + [skew_line(p, parent=True)] + rendering_lines(p) + [label_x_line(p), unclear_rise_r_line()]
            print(render([result], "KILL easy data" if result["kill"] else "PARENT OK (easy data does not fire; the pilot may run)", report))
            return 1 if result["kill"] else 0
        p_run, pilot_run = _load(args.p_probe), _load(args.pilot_probe)
        p, pilot = _probe_pair(items, p_run, pilot_run)
        p_report, pilot_report = load_compile(args.p_compile), load_compile(args.pilot_compile)
        pc, pilotc = _compile_pair(p_report, pilot_report, expected_ids=compile_ids())
        load = general_check.load_run
        gc_runs = {"base": load(args.base_gc), "base_noise": load(args.base_gc_noise), "pilot": load(args.pilot_gc), "p": load(args.p_gc)}
        gc = gencheck(gc_runs["base"], gc_runs["base_noise"], gc_runs["pilot"], gc_runs["p"], load(args.p_gc_noise) if args.p_gc_noise else None)
        weights = bind_serving(p_run, pilot_run, p_report, pilot_report, gc_runs)
        results = rules(p, pilot, pc, pilotc, gc)  # its denominator refusals are NOT COMPARABLE too, never a kill
    except NotComparable as error:
        print(error.code)
        return 2
    line = verdict(results)
    wrap = {"p": compile_wraprate(p_report), "pilot": compile_wraprate(pilot_report)}  # after the verdict; never read by it
    print(f"weights: P {weights['p']}; pilot {weights['pilot']} (probe, compile and general_check alike)")
    attribution = wording_attribution_report(items, p_run, pilot_run)  # after the verdict; never read by it (49d07ff)
    print(render(results, line, list(gc["server_args_lines"]) + rendering_lines(p, pilot) + attribution + wraprate_lines(wrap) + kind_lines(p, pilot)
                 + [skew_line(p)]))  # S_P stays the line before the verdict
    if args.json:
        Path(args.json).write_text(json.dumps({"verdict": line, "rules": results, "probe": {"p": p, "pilot": pilot},
                                               "compile": {"p": {k: pc[k] for k in ("valid", "abrupt")}, "pilot": {k: pilotc[k] for k in ("valid", "abrupt")}}, "gencheck": gc,
                                               "compile_wraprate": {**wrap, "report_only": True}, "weights": weights,
                                               "thresholds": {k: str(v) if isinstance(v, Fraction) else v for k, v in RULES.items()},
                                               "position_skew": {"p": position_skew(p), "pilot": position_skew(pilot)}, "kind_split": kind_lines(p, pilot),
                                               "per_label_x": label_x(p), "unclear_rise_r": unclear_rise_r(), "renderings": rendering_lines(p, pilot)},
                                              indent=1, sort_keys=True, default=str) + "\n")  # fmt: skip
    return 1 if line.startswith("KILL") else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
