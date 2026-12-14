#!/usr/bin/env python3
"""The shared 1017 rewrite writer: WRITER-MIX-DRAFT r2 sec. 1.2-1.5 (results/headroom/WRITER-MIX-DRAFT.md at
7b45f382). STYLE-PRECHECK (2ebad82f) uses it unchanged under its own namespace. One rewrite of one bank text per
call, in a style drawn to differ from the text's recorded brief, admitted only when 1017 still reads it the way the
source is labelled.

    PYTHONPATH=worlds:halo_env:bridge python worlds/tools/write_rewrites.py run --namespace writer-mix-v1 \\
        --sources <sources.json> --sources-sha <sha256> --read-config <read-config.json> --read-config-sha <sha256> \\
        --drafts results/writer-mix/drafts.jsonl
    PYTHONPATH=worlds:halo_env:bridge python worlds/tools/write_rewrites.py admit --namespace writer-mix-v1 \\
        --sources <sources.json> --sources-sha <sha256> --drafts results/writer-mix/drafts.jsonl
    PYTHONPATH=worlds:halo_env:bridge python worlds/tools/write_rewrites.py run --namespace style-precheck-v1 \\
        --candidates <candidates.jsonl> --candidates-sha <sha256> --want clear=150,unclear=150 \\
        --read-config <read-config.json> --read-config-sha <sha256> --drafts <drafts.jsonl> \\
        --out results/style-precheck/<run>/rewrites.jsonl

**Namespaces.** ``writer-mix-v1`` (WRITER-MIX) and ``style-precheck-v1`` (STYLE-PRECHECK), nothing else. A job's seed
string is ``"<namespace>|<key>|<round>"``. The bank writer's seeds start with a question id (which always has a
dot), and HA's and HC's seeds start with ``hard-ambig-v1`` and ``hard-clear-v1``, so no other writer takes these.

**Interface (agreed with e3-launcher 12-06, who builds STYLE-PRECHECK's items on it).**

- A *source row* is ``{"key", "question", "intended", "between", "text", "brief": {"length", "voice", "detail"}}``,
  copied from the bank row.
  - ``key`` is the seed key: the item id under writer-mix-v1, and the text's sha256 (hex of the UTF-8 bytes) under
    style-precheck-v1, where any other key is refused.
  - ``between`` is the bank row's pair for ``unclear`` and None for a clear label.
  - :func:`writable` gives the reason a question cannot be rewritten: template slots, or its own lengths, voices or
    details (the draft's axes would not apply). :func:`check_source` refuses such a row.
- ``rewrite_job(source_row, question_spec, ns, round_no, *, client, filters, seen=frozenset()) -> dict`` runs one
  candidate and returns its draft record. ``client`` is a :class:`Client`. ``filters`` is a :class:`Filters`.
  ``seen`` holds the ``bank.norm`` of the question's earlier kept rewrites. Refused and CapReached propagate. The
  record is:

      {job, version, key, question, intended, want, between, round, seed, axes{length, voice, detail, register},
       differs, redraws, prompt_hash, source_sha256, thinking{write, blind, pair}, write{ok, error?}, text, filtered, jaccard,
       blind{answer, raw} | None, pair_check{ab, ba, ab_raw, ba_raw} | None, calls}

- ``admit(drafts) -> (admitted, decisions)`` is pure: no model call, no bank read, no judged set. It replays the
  records in (round, key) order.
  - ``decisions`` has one entry per record, ``{job, key, round, kept, admitted, reason}``. The reason is one of
    admitted, write_failed, duplicate, hand_written, shared_with_judged, shared_with_read_set, too_close,
    blind_unreadable, blind_not_label, blind_not_unclear, pair_not_no or source_done.
  - ``admitted`` holds the first admitted rewrite of each key, as an output row: key, question, intended, between,
    text (the rewrite), source_sha256, axes, differs, jaccard, blind, pair_check, model, prompt_hash, seed, job, round,
    version.
- Sources come from ``--sources`` (JSON ``{"namespace", "sources": [source rows]}``) or ``--candidates``
  (e3-launcher's candidates JSONL). Either way the file is pinned by sha256. Each candidates line has the six
  source fields plus ``class`` ("ambiguous" / "clear", matching intended), ``rank`` (0..n-1 within its class, each
  once), ``text_sha256`` (equal to the key) and extras that are ignored. The walk order is rank within class; for
  ``--sources`` it is list order.

**The walk** (``--want clear=N,unclear=M``, STYLE-PRECHECK sec. "n").
- Each round, for each wanted class, the walk goes through the order and collects every unresolved key. A key is
  unresolved when it is not admitted and has had fewer than 4 candidates. The walk stops as soon as the collected
  keys plus the admitted keys passed reach the want, and those collected keys are the ones opened.
- So the walk opens only what the want can still use. If every opened key is admitted, the class has exactly its
  want.
- A class is done when nothing is left to open. Then every key before its want-th admitted key is resolved: either
  admitted, or 4 candidates with none admitted.
- rc 0 when every wanted class is reached, 4 when a class runs out of keys, and 3 at the call cap.
- The stats carry, per class, ``kept`` (the first ``want`` admitted keys in order), ``reached``,
  ``unresolved_before`` and ``overshoot``.
- Without ``--want``, every source is open until admitted or out of candidates.

**The draw** (sec. 1.2). ``rng = random.Random(seed string)``. First comes ``seed = rng.randrange(1, 2**31)``. Then
length (``write_train_texts.LENGTHS``), voice (``VOICES``) and detail (:data:`DETAILS`, the draft's content-neutral
four) are drawn in that order. They are drawn again until at least two of the three differ from the source's
recorded brief; ``redraws`` counts the repeats. The register (:data:`REGISTERS`) is drawn last, always. No typos are
asked for.

**The call** (sec. 1.2, 1.5). The prompt is one user message, :func:`write_prompt`: the question, its options, the
pinned :data:`INSTRUCTION` filled with the axes, then the source text. Nothing else goes in, and no hand-written text.
- Every request goes to 1017 through the 9421 broker. Each call kind has its own thinking mode (lead ruling
  12-06, after sec. 1.3's "the bank writer's rule for its class, with HA's pair check added"), recorded in each draft
  as ``thinking`` (:data:`THINKING`):
  - write: thinking off (:data:`NO_THINK`), temperature 1.0, max_tokens 6000, the job's seed;
  - blind: exactly write_train_texts.blind's body (``blind_prompt``, temperature 0, max_tokens 6000, the job's seed),
    with thinking at the broker's default and no ``chat_template_kwargs``. A rewrite thus passes the same reader its
    source passed;
  - pair check: thinking off (:data:`NO_THINK`), :func:`pair_prompt` in the orders (a, b) and (b, a), temperature 0,
    max_tokens 64, the job's seed, as in HA.
- A reply naming another model stops the run.
- No key is ever sent. OPENAI_API_KEY is not read.
- The reply must be JSON ``{"text": <str>}``. That text gets write_train_texts' rules: 8 to 700 characters, dashes
  and curly quotes plainened, no braces. Anything else is a failed write, and the failed write still counts as a
  candidate.

**Filters** (sec. 1.4), applied before admission and in this order. The first failing filter is the reason.
1. duplicate: ``bank.norm`` equals a bank text of the question or an earlier kept rewrite.
2. hand_written: the rewrite is, or contains, a hand-written evaluation text of the question.
3. shared_with_judged: ``judged_text_check.bank_shared`` against ``judged_for_bank()`` finds a shared fragment.
4. shared_with_read_set: the rewrite shares a sentence or six-word run with the namespace's read set. The rule is
   the same ``fragments`` rule as filter 3. :func:`load_read_set` loads the read set from the source files a read
   config names (lead rulings 12-06), so no agent opens them.
   - The read config is JSON ``{"namespace", "items": {"path", "sha256"}, "ba4_rows": {...}, "judge_labels": {...}}``,
     pinned by its own sha256. Each named file must have the sha256 in :data:`REAL_READ_PINS`, and its bytes must
     match it.
   - ``items``: TG-SET's items file (e624c872, recipe/qwen3.8-27b/transfer-gap/items.jsonl). The slice counts must
     equal the pin: transfer (W0) 450, transfer_sib 150, train_composed (W1) 493, dev (W2) 201. An item's texts are
     its ``text`` (when it has one) and every string anywhere in ``request.state``.
   - ``ba4_rows`` and ``judge_labels``: BA4's rows (v1, 702de78b) and judge-labels (e353aadf). BA4's drawn texts are
     the bank draws (``provenance.bank[].text_sha256``) of every judge-labels row whose id is a BA4 ``item`` row,
     joined to the bank rows by text_sha256. There must be 649, and a draw that is not a bank text is refused.
   - writer-mix-v1 reads the slices transfer and train_composed (r2: W0 and the train_composed probe texts) and no
     BA4 draws.
   - style-precheck-v1 reads all four slices plus BA4's drawn texts.
   - Both namespaces also hold every rewrite against judged_for_bank as it stands; that is filter 3.
5. too_close: ``bank.norm(rewrite) == bank.norm(source)``, or ``decontam.shingle_jaccard(rewrite, source, n=5) >
   0.30``, so 0.30 itself passes. Every record carries its Jaccard score.
   - Note: decontam scores a text under five words as one shingle. Two such texts therefore score 1.0 when their
     words match and 0.0 when they don't. The draft says they score 0; the norm check catches the identical case
     either way.

A kept rewrite gets the blind call. Only an ``unclear`` source whose blind answer is ``unclear`` gets the pair check.

**Admission** (sec. 1.3).
- Clear: the blind answer is exactly ``want``, which is ``write_train_texts.intended(spec, label)["answer"]``: the
  label itself, or an ``extra`` label's option.
- Ambiguous: the blind answer is ``unclear`` AND the pair check answers ``no`` in both orders.
- An unreadable reply fails: no JSON, or a non-string answer. ``also`` questions are not asked; the draft admits on
  the blind answer alone.
- No served output, perception filter or other model's reading is ever read.

**Rounds** (sec. 1.5). Round r opens every source with no admitted rewrite and fewer than :data:`CANDIDATES` (4)
candidates. It runs one job per open source, :data:`JOBS` (16) at a time. The run stops when no source is open: rc 0
if every source has an admitted rewrite, else rc 4. It also stops at the call cap with rc 3: 2,500 calls for
writer-mix and 2,000 for STYLE-PRECHECK, counting HTTP attempts.

**Files.** Every finished job is appended to ``--drafts``. A job that hit the cap or was refused mid-way is not
recorded. A rerun never sends a recorded job again, and the rounds replay from the drafts to the same decisions.
Outputs are rebuilt from the drafts on every round and by ``admit`` alone, with no model call.
- writer-mix-v1 writes ``banks/<app>/train_texts_1017_rewrite.jsonl``: the admitted rows, sorted by key. It takes
  no ``--out``.
- style-precheck-v1 writes nothing under banks/, because its rewrites are read-side texts. It writes ``--out``
  (required, and refused anywhere but strictly under results/style-precheck/), with the admitted rows, sorted by key. Next to it go
  ``<out stem>.decisions.jsonl`` (one decision per record, in replay order) and ``<out stem>.stats.json``.
- Each output has a ``.stats.json``: counts and reasons per class, calls, the sorted Jaccard scores of the admitted
  rewrites, and the walk when ``--want`` is given.

The shared bank file and the HA and HC files are never written. A run refuses to start when an output file exists
with no drafts behind it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "halo_env"))

import halo_worlds  # noqa: E402,F401  (registers the hand-written apps' questions)
from halo_worlds import bank, compose  # noqa: E402,F401  (registers the composed apps' questions)
from halo_env.decontam import shingle_jaccard  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judged_text_check  # noqa: E402
import write_train_texts as wt  # noqa: E402

NAMESPACES = ("writer-mix-v1", "style-precheck-v1")
TEACHER = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
BROKER = "http://127.0.0.1:9421/v1"
BROKER_NETLOCS = ("127.0.0.1:9421", "localhost:9421")
NO_THINK = {"chat_template_kwargs": {"thinking": False}}  # 3b536469 (judge-distill canary): content, 0 reasoning tokens
WRITE_MAX_TOKENS = 6000  # write_train_texts.chat's
PAIR_MAX_TOKENS = 64
PAIR_QUESTION = "Does the text settle which of the two applies?"  # HA's pair check, write_hard_texts at 9667d489
LENGTHS = wt.LENGTHS
VOICES = wt.VOICES
DETAILS = ("starts with a bit of background", "includes one irrelevant aside", "refers to something that happened earlier",
           "gives no specifics")
REGISTERS = ("plain everyday wording", "very informal, like a quick text message", "stiff and bureaucratic",
             "workplace shorthand", "long-winded, with run-on sentences")
INSTRUCTION = ('Rewrite the message below so it says the same things and leaves the same things unsaid, in a different '
               'style: length {length}; voice {voice}; register {register}; {detail}. Do not add or remove any fact that '
               'bears on the question. Reply as JSON: {"text": ...}.')
MIN_DIFFER = 2
MAX_REDRAWS = 1000
CANDIDATES = 4
JOBS = 16
CALL_CAPS = {"writer-mix-v1": 2500, "style-precheck-v1": 2000}
JACCARD_MAX = 0.30
SHINGLE = 5
OUT_FILES = {"writer-mix-v1": "train_texts_1017_rewrite.jsonl"}  # banks/<app>/; style-precheck-v1 writes --out only
REPO = Path(__file__).resolve().parents[2]
REAL_SP_OUT_DIR = REPO / "results" / "style-precheck"
SP_OUT_DIR = REAL_SP_OUT_DIR  # style-precheck-v1's --out must sit strictly under it (lead 12-06)
# Filter 4's sources (lead 12-06). TG-SET items: e624c872's PINS["transfer-gap"]. BA4: transfer_gap_items.BA4_ROWS and
# brier_rows.SOURCE at e624c872; 649 = ba4-screener's drawn-text count (transfer_gap_items.EXPECTED_SIBLING).
REAL_READ_PINS = {
    "items": {"sha256": "09d107815653c555cc58d23c7d7d948feb8d346f3652e6a7e5a2bc5cd3266d66",
              "counts": {"transfer": 450, "transfer_sib": 150, "train_composed": 493, "dev": 201}},
    "ba4_rows": {"sha256": "702de78b293c50b6a93d9e80d8fcbf8758aac2397acff8373b1539e4b2832e14"},
    "judge_labels": {"sha256": "e353aadf8fdc62b1a60f50278aa8aed6e03fbf995b77a6151d4ba9917f39eb71"},
    "ba4_drawn_texts": 649,
}
READ_PINS = REAL_READ_PINS
READ_SLICES = {"writer-mix-v1": ("transfer", "train_composed"),
               "style-precheck-v1": ("transfer", "transfer_sib", "train_composed", "dev")}
READ_BA4 = {"writer-mix-v1": False, "style-precheck-v1": True}
CLASSES = ("clear", "unclear")
CANDIDATE_CLASSES = {"ambiguous": "unclear", "clear": "clear"}  # e3-launcher's candidates file -> the class here
RETRIES = 2
UNCLEAR = bank.UNCLEAR
FILTER_REASONS = ("duplicate", "hand_written", "shared_with_judged", "shared_with_read_set", "too_close")


class Refused(SystemExit):
    """The run stops; what finished is in the drafts."""


class CapReached(Exception):
    pass


def sha256(b: bytes | str) -> str:
    return hashlib.sha256(b.encode() if isinstance(b, str) else b).hexdigest()


def check_namespace(ns: str) -> None:
    if ns not in NAMESPACES:
        raise Refused(f"namespace {ns!r} is not one of {NAMESPACES}")


def seed_string(ns: str, key: str, round_no: int) -> str:
    return f"{ns}|{key}|{round_no}"


# ----------------------------------------------------------------------------------------------- sources

def writable(spec: dict, row: dict | None = None) -> str | None:
    """Why a question's texts cannot be rewritten here, or None."""
    if spec.get("slots"):
        return "template question"
    for axis in ("lengths", "voices", "details"):
        if spec.get(axis):
            return f"own {axis}"
    return None


def check_source(ns: str, row: dict, spec: dict | None) -> None:
    check_namespace(ns)
    if not isinstance(row, dict) or not {"key", "question", "intended", "between", "text", "brief"} <= row.keys():
        raise Refused(f"source {row!r:.80}: needs key, question, intended, between, text and brief")
    where = f"source {row['key']!r}"
    if spec is None:
        raise Refused(f"{where}: no such bank question {row['question']!r}")
    why = writable(spec, row)
    if why:
        raise Refused(f"{where}: {row['question']} is not rewritable ({why})")
    if not isinstance(row["key"], str) or not row["key"]:
        raise Refused(f"{where}: empty key")
    if not isinstance(row["text"], str) or not row["text"].strip():
        raise Refused(f"{where}: no text")
    if ns == "style-precheck-v1" and row["key"] != sha256(row["text"]):
        raise Refused(f"{where}: a style-precheck-v1 key is the text's sha256")
    if row["intended"] not in bank.labels(spec):
        raise Refused(f"{where}: {row['intended']!r} is not a label of {row['question']}")
    between = row["between"]
    if row["intended"] == UNCLEAR:
        if (not isinstance(between, list) or len(between) != 2 or between[0] == between[1]
                or any(o not in spec["options"] for o in between)):
            raise Refused(f"{where}: an unclear source needs a pair of two different options, not {between!r}")
    elif between is not None:
        raise Refused(f"{where}: a clear source has no between pair")
    brief = row["brief"]
    if not isinstance(brief, dict) or any(not isinstance(brief.get(k), str) for k in ("length", "voice", "detail")):
        raise Refused(f"{where}: the recorded brief needs length, voice and detail")


def load_pinned(path: Path, want_sha: str) -> bytes:
    raw = Path(path).read_bytes()
    if sha256(raw) != want_sha:
        raise Refused(f"{path} is sha256 {sha256(raw)}, not {want_sha}")
    return raw


def load_sources(path: Path, want_sha: str, ns: str) -> list[dict]:
    check_namespace(ns)
    doc = json.loads(load_pinned(path, want_sha))
    if doc.get("namespace") != ns:
        raise Refused(f"{path} is for namespace {doc.get('namespace')!r}, not {ns}")
    sources = doc["sources"]
    keys = set()
    for row in sources:
        check_source(ns, row, bank.SPECS.get(row.get("question")) if isinstance(row, dict) else None)
        if row["key"] in keys:
            raise Refused(f"source {row['key']!r} twice")
        keys.add(row["key"])
    return sources


SOURCE_FIELDS = ("key", "question", "intended", "between", "text", "brief")


def source_of(line: dict) -> dict:
    return {k: line[k] for k in SOURCE_FIELDS if k in line}


def class_of(source: dict) -> str:
    return "unclear" if source["intended"] == UNCLEAR else "clear"


def load_candidates(path: Path, want_sha: str, ns: str) -> tuple[list[dict], dict[str, list[str]]]:
    """(sources, class -> keys in walk order) from e3-launcher's candidates file: JSONL, one line per original, with the
    six source fields plus ``class`` ("ambiguous" / "clear"), ``rank`` (0-based within class), ``text_sha256`` (== key)
    and extras that are ignored here."""
    check_namespace(ns)
    lines = [json.loads(x) for x in load_pinned(path, want_sha).decode().splitlines() if x.strip()]
    sources, ranked, keys = [], {c: [] for c in CLASSES}, set()
    for line in lines:
        src = source_of(line)
        check_source(ns, src, bank.SPECS.get(src.get("question")))
        where = f"{path}: candidate {src['key']!r}"
        if line.get("text_sha256") != src["key"]:
            raise Refused(f"{where}: text_sha256 is not its key")
        cls = CANDIDATE_CLASSES.get(line.get("class"))
        if cls is None or cls != class_of(src):
            raise Refused(f"{where}: class {line.get('class')!r} does not match intended {src['intended']!r}")
        if type(line.get("rank")) is not int:
            raise Refused(f"{where}: rank {line.get('rank')!r}")
        if src["key"] in keys:
            raise Refused(f"{where}: twice")
        keys.add(src["key"])
        sources.append(src)
        ranked[cls].append((line["rank"], src["key"]))
    order = {}
    for cls, got in ranked.items():
        got.sort()
        if [r for r, _ in got] != list(range(len(got))):
            raise Refused(f"{path}: the {cls} ranks are not 0..{len(got) - 1}, each once")
        order[cls] = [k for _, k in got]
    return sources, order


def parse_want(text: str | None) -> dict[str, int] | None:
    """``clear=150,unclear=150`` -> {class: admitted rewrites wanted}."""
    if text is None:
        return None
    want = {}
    for part in text.split(","):
        cls, _, n = part.partition("=")
        if cls not in CLASSES or cls in want or not n.isdigit() or int(n) < 1:
            raise Refused(f"--want {text!r}: give clear=N and/or unclear=M, each N >= 1")
        want[cls] = int(n)
    return want


def walk_open(order: dict[str, list[str]], want: dict[str, int], got: set[str], tried: dict[str, int]) -> list[str]:
    """The keys a walk round opens: per wanted class, walking the order, every unresolved key until the admitted ones
    plus the unresolved ones reach the want (or the want is met). Unresolved = not admitted, under CANDIDATES tries."""
    out = []
    for cls, n in want.items():
        c, unresolved = 0, []
        for k in order.get(cls, []):
            if k in got:
                c += 1
            elif tried.get(k, 0) < CANDIDATES:
                unresolved.append(k)
            if len(unresolved) + c >= n:
                break
        out += unresolved
    return out


def walk_stats(order: dict[str, list[str]], want: dict[str, int], got: set[str], tried: dict[str, int]) -> dict:
    """Per wanted class: ``kept``, the first ``want`` admitted keys in order; ``reached``, whether there are that many
    and every key before the last of them is resolved; ``unresolved_before`` those that are not; ``overshoot``, admitted
    keys past the last kept one."""
    out = {}
    for cls, n in want.items():
        keys = order.get(cls, [])
        kept = [k for k in keys if k in got][:n]
        last = keys.index(kept[-1]) if kept else len(keys)
        before = [k for k in keys[:last] if k not in got and tried.get(k, 0) < CANDIDATES]
        out[cls] = {"want": n, "kept": kept, "reached": len(kept) == n and not before, "unresolved_before": before,
                    "overshoot": [k for k in keys[last + 1:] if k in got] if kept else []}
    return out


def tries(drafts: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for e in drafts:
        out[e["key"]] = out.get(e["key"], 0) + 1
    return out


def strings_in(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [t for v in value.values() for t in strings_in(v)]
    if isinstance(value, list):
        return [t for v in value for t in strings_in(v)]
    return []


def item_texts(item: dict) -> list[str]:
    """An item's texts: its ``text``, when it has one, and every string in its request's state."""
    out = [item["text"]] if isinstance(item.get("text"), str) else []
    out += strings_in(((item.get("request") or {}).get("state")))
    if not out:
        raise Refused(f"item {item.get('id')!r} has no text")
    return out


def pinned_file(entry, name: str) -> bytes:
    """The bytes of a read-config file entry, whose sha256 must be the module's pin for ``name``."""
    if not isinstance(entry, dict) or not isinstance(entry.get("path"), str) or entry.get("sha256") != READ_PINS[name]["sha256"]:
        raise Refused(f"read config {name}: needs path and sha256 {READ_PINS[name]['sha256']}")
    return load_pinned(REPO / entry["path"], entry["sha256"])


def ba4_drawn_texts(rows: bytes, labels: bytes) -> list[str]:
    ids = {r["id"] for r in (json.loads(x) for x in rows.decode().splitlines() if x.strip()) if r.get("kind") == "item"}
    drawn, seen = set(), set()
    for line in labels.decode().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["id"] in ids:
            seen.add(row["id"])
            drawn |= {d["text_sha256"] for d in json.loads(row["provenance"])["bank"]}
    if seen != ids:
        raise Refused(f"{len(ids - seen)} BA4 items have no judge-labels row")
    by_sha = {sha256(x[1] if isinstance(x, tuple) else x): (x[1] if isinstance(x, tuple) else x)
              for labels_ in bank.rows().values() for texts in labels_.values() for x in texts}
    missing = sorted(drawn - by_sha.keys())
    if missing:
        raise Refused(f"{len(missing)} BA4 draws are not bank texts, first {missing[0]}")
    if len(drawn) != READ_PINS["ba4_drawn_texts"]:
        raise Refused(f"{len(drawn)} BA4 drawn texts, not {READ_PINS['ba4_drawn_texts']}")
    return [by_sha[t] for t in sorted(drawn)]


def load_read_set(path: Path, want_sha: str, ns: str) -> list[str]:
    """Filter 4's read set for ``ns``, loaded from the pinned read config's source files."""
    check_namespace(ns)
    cfg = json.loads(load_pinned(path, want_sha))
    if cfg.get("namespace") != ns:
        raise Refused(f"{path} is a read config for {cfg.get('namespace')!r}, not {ns}")
    names = {"namespace", "items"} | ({"ba4_rows", "judge_labels"} if READ_BA4[ns] else set())
    if set(cfg) != names:
        raise Refused(f"{path}: a {ns} read config names exactly {sorted(names)}, not {sorted(cfg)}")
    items = [json.loads(x) for x in pinned_file(cfg["items"], "items").decode().splitlines() if x.strip()]
    counts: dict[str, int] = {}
    for i in items:
        counts[i.get("slice")] = counts.get(i.get("slice"), 0) + 1
    if counts != READ_PINS["items"]["counts"]:
        raise Refused(f"the items file holds {counts}, not {READ_PINS['items']['counts']}")
    texts = [t for i in items if i["slice"] in READ_SLICES[ns] for t in item_texts(i)]
    if READ_BA4[ns]:
        texts += ba4_drawn_texts(pinned_file(cfg["ba4_rows"], "ba4_rows"), pinned_file(cfg["judge_labels"], "judge_labels"))
    return texts


# ----------------------------------------------------------------------------------------------- the draw and prompt

def draw(ns: str, source: dict, round_no: int) -> dict:
    """{seed, axes, differs, redraws}: the job's seed and style, replayable from the namespace, key and round."""
    check_namespace(ns)
    brief = source["brief"]
    rng = random.Random(seed_string(ns, source["key"], round_no))
    seed = rng.randrange(1, 2**31)
    redraws = 0
    while True:
        axes = {"length": rng.choice(LENGTHS), "voice": rng.choice(VOICES), "detail": rng.choice(DETAILS)}
        differs = [k for k in ("length", "voice", "detail") if axes[k] != brief[k]]
        if len(differs) >= MIN_DIFFER:
            break
        redraws += 1
        if redraws > MAX_REDRAWS:
            raise Refused(f"source {source['key']!r}: no draw differs from its brief on {MIN_DIFFER} axes")
    axes["register"] = rng.choice(REGISTERS)
    return {"seed": seed, "axes": axes, "differs": differs, "redraws": redraws}


def instruction(axes: dict) -> str:
    out = INSTRUCTION
    for k in ("length", "voice", "register", "detail"):
        out = out.replace("{" + k + "}", axes[k])
    return out


def write_prompt(spec: dict, text: str, axes: dict) -> str:
    return (f"Question: {spec['question']}\nAnswers:\n{wt.options_block(spec)}\n\n{instruction(axes)}\n\nMessage:\n{text}")


def pair_prompt(spec: dict, text: str, first: str, second: str) -> str:
    """HA's pair check (write_hard_texts at 9667d489), unchanged."""
    def crit(o: str) -> str:
        return spec["options"][o].strip().rstrip(".")

    return (f"Text:\n{text}\n\nAnswer a: {crit(first)}. Answer b: {crit(second)}. {PAIR_QUESTION}\n\n"
            'Reply as JSON and nothing else: {"answer": "yes"} or {"answer": "no"}')


THINKING = {"write": "off", "blind": "default", "pair": "off"}


def body(kind: str, content: str, temperature: float, max_tokens: int, seed: int) -> dict:
    """The request of call kind ``kind``; thinking per :data:`THINKING`. The blind body is write_train_texts.chat's."""
    out = {"model": TEACHER, "messages": [{"role": "user", "content": content}], "temperature": temperature,
           "max_tokens": max_tokens, "seed": seed}
    if THINKING[kind] == "off":
        out.update(NO_THINK)
    return out


def clean(text) -> str | None:
    """write_train_texts.one_batch's rules for a text of a question without slots."""
    if not isinstance(text, str) or not 8 <= len(text) <= 700:
        return None
    text = re.sub(r"\s*—\s*", ", ", text).translate({0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"', 0x2013: "-"}).strip()
    if "{" in text or "}" in text:
        return None
    return text


def answer_of(content: str) -> str | None:
    try:
        got = wt.parse(content)
    except Exception:  # noqa: BLE001 - unreadable is recorded as None
        return None
    a = got.get("answer") if isinstance(got, dict) else None
    return a if isinstance(a, str) else None


def yes_no(content: str) -> str | None:
    a = answer_of(content)
    return a.strip().lower() if a is not None and a.strip().lower() in ("yes", "no") else None


# ----------------------------------------------------------------------------------------------- the client

def check_target(model: str, base_url: str) -> None:
    if model != TEACHER:
        raise Refused(f"the writer is {TEACHER}, not {model!r}")
    u = urllib.parse.urlsplit(base_url)
    if u.scheme != "http" or u.netloc not in BROKER_NETLOCS or u.path.rstrip("/") != "/v1" or u.query or u.fragment:
        raise Refused(f"1017 goes through the 9421 broker ({BROKER}) only, not {base_url!r}")


def http_post(base_url: str, payload: dict, timeout: float) -> dict:
    """One POST to the broker. No key is sent: the broker needs none, and OPENAI_API_KEY is never read."""
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310  the broker, checked by check_target
        return json.loads(r.read())


class Client:
    """Posts to the broker, counts HTTP attempts against the cap, and refuses a reply from any model but 1017."""

    def __init__(self, base_url: str, cap: int, timeout: float):
        check_target(TEACHER, base_url)
        self.base_url, self.cap, self.timeout = base_url, cap, timeout
        self.calls = 0
        self.stopped: str | None = None
        self.lock = threading.Lock()

    def refuse(self, why: str):
        with self.lock:
            self.stopped = self.stopped or why
        raise Refused(why)

    def post(self, payload: dict) -> dict:
        err = None
        for attempt in range(RETRIES + 1):
            with self.lock:
                if self.stopped:
                    raise Refused(f"stopped: {self.stopped}")
                if self.calls >= self.cap:
                    raise CapReached()
                self.calls += 1
            try:
                got = http_post(self.base_url, payload, self.timeout)
                break
            except urllib.error.HTTPError as e:
                if e.code < 500 and e.code != 429:
                    self.refuse(f"HTTP {e.code} from the broker")
                err = f"HTTP {e.code}"
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                err = type(e).__name__
            if attempt == RETRIES:
                raise RuntimeError(f"{err} after {RETRIES} retries")
            time.sleep(2.0 * (attempt + 1))
        if got.get("model") != TEACHER:
            self.refuse(f"a reply from {got.get('model')!r}, not {TEACHER}")
        return got


def content_of(got: dict) -> str:
    return ((got.get("choices") or [{}])[0].get("message") or {}).get("content") or ""


# ----------------------------------------------------------------------------------------------- filters

class Filters:
    """Filters 1-5 of sec. 1.4. ``read_texts``: the read set (train_composed probe texts, TG-SET W0 texts)."""

    def __init__(self, specs: dict[str, dict], read_texts: list[str]):
        self.specs = specs
        self.judged = judged_text_check.judged_for_bank()
        self.taken = {q: {bank.norm(t) for t in bank.eval_texts(s)} for q, s in specs.items()}
        rows = bank.rows()
        self.bank = {q: {bank.norm(x[1] if isinstance(x, tuple) else x) for texts in rows.get(q, {}).values() for x in texts}
                     for q in specs}
        self.read = set()
        for t in read_texts:
            self.read |= self.fragments(t)

    @staticmethod
    def fragments(text: str) -> set[str]:
        return judged_text_check.fragments(text, run_words=judged_text_check.BANK_RUN_WORDS,
                                           run_real_words=judged_text_check.BANK_RUN_REAL_WORDS)

    def reason(self, question: str, text: str, source_text: str, seen=frozenset()) -> tuple[str | None, float]:
        """(the first filter the rewrite fails, or None; its 5-shingle Jaccard to the source)."""
        jac = shingle_jaccard(text, source_text, n=SHINGLE)
        n = bank.norm(text)
        if n in self.bank[question] or n in seen:
            return "duplicate", jac
        if n in self.taken[question] or any(t in n for t in self.taken[question] if len(t) >= 20):
            return "hand_written", jac
        if judged_text_check.bank_shared(text, self.specs[question], self.judged):
            return "shared_with_judged", jac
        if self.fragments(text) & self.read:
            return "shared_with_read_set", jac
        if n == bank.norm(source_text) or jac > JACCARD_MAX:
            return "too_close", jac
        return None, jac


# ----------------------------------------------------------------------------------------------- one job

def rewrite_job(source: dict, spec: dict, ns: str, round_no: int, *, client: Client, filters: Filters,
                seen=frozenset()) -> dict:
    """One candidate: write, filter, blind, and for an unclear source read unclear, the pair check. The draft record."""
    check_source(ns, source, spec)
    d = draw(ns, source, round_no)
    seed = d["seed"]
    prompt = write_prompt(spec, source["text"], d["axes"])
    entry = {"job": seed_string(ns, source["key"], round_no), "version": ns, "key": source["key"],
             "question": source["question"], "intended": source["intended"],
             "want": wt.intended(spec, source["intended"])["answer"], "between": source["between"], "round": round_no,
             "seed": seed, "axes": d["axes"], "differs": d["differs"], "redraws": d["redraws"],
             "prompt_hash": sha256(prompt)[:16], "source_sha256": sha256(source["text"]), "thinking": dict(THINKING), "write": {"ok": False},
             "text": None, "filtered": None, "jaccard": None, "blind": None, "pair_check": None, "calls": 0}

    def post(payload: dict) -> str:
        entry["calls"] += 1
        return content_of(client.post(payload))

    try:
        got = wt.parse(post(body("write", prompt, 1.0, WRITE_MAX_TOKENS, seed)))
        text = clean(got.get("text")) if isinstance(got, dict) else None
        if text is None:
            raise ValueError("no usable text")
    except (Refused, CapReached):
        raise
    except Exception as e:  # noqa: BLE001 - a failed write is recorded and counts as a candidate
        entry["write"] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:200]}
        return entry
    entry["write"] = {"ok": True}
    entry["text"] = text
    entry["filtered"], entry["jaccard"] = filters.reason(source["question"], text, source["text"], seen)
    if entry["filtered"]:
        return entry
    try:
        raw = post(body("blind", wt.blind_prompt(spec["question"], spec["options"], text), 0.0, WRITE_MAX_TOKENS, seed))
        entry["blind"] = {"answer": answer_of(raw), "raw": raw[:200]}
    except (Refused, CapReached):
        raise
    except Exception as e:  # noqa: BLE001 - unreadable
        entry["blind"] = {"answer": None, "raw": type(e).__name__}
    if source["intended"] == UNCLEAR and entry["blind"]["answer"] == UNCLEAR:
        a, b = source["between"]
        pc = {}
        for key, (first, second) in (("ab", (a, b)), ("ba", (b, a))):
            try:
                raw = post(body("pair", pair_prompt(spec, text, first, second), 0.0, PAIR_MAX_TOKENS, seed))
                pc[key], pc[f"{key}_raw"] = yes_no(raw), raw[:200]
            except (Refused, CapReached):
                raise
            except Exception as e:  # noqa: BLE001 - not a no
                pc[key], pc[f"{key}_raw"] = None, type(e).__name__
        entry["pair_check"] = pc
    return entry


# ----------------------------------------------------------------------------------------------- admission

def decide(e: dict) -> str:
    """Admission of a kept record, from its recorded replies alone."""
    ans = (e.get("blind") or {}).get("answer")
    if ans is None:
        return "blind_unreadable"
    if e["intended"] != UNCLEAR:
        return "admitted" if ans == e["want"] else "blind_not_label"
    if ans != UNCLEAR:
        return "blind_not_unclear"
    pc = e.get("pair_check") or {}
    return "admitted" if pc.get("ab") == "no" and pc.get("ba") == "no" else "pair_not_no"


def admit(drafts: list[dict]) -> tuple[list[dict], list[dict]]:
    """(admitted rows, one decision per record), replayed in (round, key) order."""
    admitted, decisions, done = [], [], set()
    seen: dict[str, set[str]] = {}
    for e in sorted(drafts, key=lambda e: (e["round"], e["key"])):
        mine = seen.setdefault(e["question"], set())
        kept = False
        if e["key"] in done:
            reason = "source_done"
        elif not e["write"]["ok"]:
            reason = "write_failed"
        elif e["filtered"]:
            reason = e["filtered"]
        elif bank.norm(e["text"]) in mine:
            reason = "duplicate"
        else:
            kept = True
            mine.add(bank.norm(e["text"]))
            reason = decide(e)
        ok = reason == "admitted"
        decisions.append({"job": e["job"], "key": e["key"], "round": e["round"], "kept": kept, "admitted": ok, "reason": reason})
        if ok:
            done.add(e["key"])
            admitted.append({"key": e["key"], "question": e["question"], "intended": e["intended"], "between": e["between"],
                             "text": e["text"], "source_sha256": e["source_sha256"], "axes": e["axes"], "differs": e["differs"],
                             "jaccard": e["jaccard"], "blind": {"answer": e["blind"]["answer"]},
                             "pair_check": None if e["pair_check"] is None else {"ab": e["pair_check"]["ab"], "ba": e["pair_check"]["ba"]},
                             "model": TEACHER, "prompt_hash": e["prompt_hash"], "seed": e["seed"], "job": e["job"],
                             "round": e["round"], "version": e["version"]})
    return admitted, decisions


def summarize(ns: str, sources: list[dict], admitted: list[dict], decisions: list[dict], drafts: list[dict]) -> dict:
    cls = {s["key"]: ("unclear" if s["intended"] == UNCLEAR else "clear") for s in sources}
    by = {c: {"sources": 0, "admitted": 0, "candidates": 0, "reasons": {}} for c in ("clear", "unclear")}
    for s in sources:
        by[cls[s["key"]]]["sources"] += 1
    for d in decisions:
        st = by[cls[d["key"]]]
        st["candidates"] += 1
        if d["admitted"]:
            st["admitted"] += 1
        else:
            st["reasons"][d["reason"]] = st["reasons"].get(d["reason"], 0) + 1
    got = {r["key"] for r in admitted}
    return {"namespace": ns, "model": TEACHER, "by_class": by, "calls": sum(e["calls"] for e in drafts),
            "jaccard_admitted": sorted(r["jaccard"] for r in admitted),
            "unadmitted": sorted(s["key"] for s in sources if s["key"] not in got),
            "_notes": {"admission": {"clear": "blind answer == want", "unclear": "blind answer unclear and the pair check no in both orders"},
                       "filters": list(FILTER_REASONS), "jaccard_max_inclusive": JACCARD_MAX, "shingle": SHINGLE,
                       "no_think": NO_THINK, "thinking": THINKING, "pair_max_tokens": PAIR_MAX_TOKENS, "candidates": CANDIDATES,
                       "also_questions": "not asked: admission reads the blind answer alone (draft r2 sec. 1.3)"}}


def out_path(ns: str, out: str | None) -> Path | None:
    """writer-mix writes its banks files and takes no --out; style-precheck writes --out only, never under banks/."""
    if ns in OUT_FILES:
        if out is not None:
            raise Refused(f"{ns} writes banks/<app>/{OUT_FILES[ns]}, not --out")
        return None
    if out is None:
        raise Refused(f"{ns} needs --out: its rewrites are read-side texts and never go under banks/")
    p = Path(out).resolve()
    if p == bank.ROOT.resolve() or bank.ROOT.resolve() in p.parents:
        raise Refused(f"--out {out} is under banks/")
    if Path(SP_OUT_DIR).resolve() not in p.parents:
        raise Refused(f"--out {out} is not under {SP_OUT_DIR}")
    return Path(out)


def outputs_of(ns: str, sources: list[dict], out: Path | None) -> list[Path]:
    if out is not None:
        return [out]
    return [bank.ROOT / app / OUT_FILES[ns] for app in sorted({s["question"].split(".")[0] for s in sources})]


def write_outputs(ns: str, sources: list[dict], drafts: list[dict], out: Path | None = None,
                  want: dict[str, int] | None = None, order: dict[str, list[str]] | None = None) -> None:
    groups = ([(out, sources)] if out is not None else
              [(f, [s for s in sources if s["question"].split(".")[0] == f.parent.name]) for f in outputs_of(ns, sources, None)])
    for f, mine in groups:
        keys = {s["key"] for s in mine}
        entries = [e for e in drafts if e["key"] in keys]
        admitted, decisions = admit(entries)
        stats = summarize(ns, mine, admitted, decisions, entries)
        if want is not None:
            stats["walk"] = walk_stats(order, want, {r["key"] for r in admitted}, tries(entries))
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in sorted(admitted, key=lambda r: r["key"])))
        f.with_suffix(".stats.json").write_text(json.dumps(stats, indent=1, sort_keys=True) + "\n")
        if out is not None:
            f.with_suffix(".decisions.jsonl").write_text("".join(json.dumps(d, sort_keys=True) + "\n" for d in decisions))


def read_drafts(path: Path, ns: str, sources: list[dict]) -> list[dict]:
    entries = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []
    keys = {s["key"] for s in sources}
    for e in entries:
        if e.get("version") != ns or e.get("key") not in keys:
            raise Refused(f"{path}: job {e.get('job')!r} is not a {ns} job of these sources")
    return entries


# ----------------------------------------------------------------------------------------------- the run

def inputs(args) -> tuple[list[dict], dict[str, list[str]], dict[str, int] | None, Path | None]:
    """(sources, class -> keys in order, want, --out) from the command line."""
    ns = args.namespace
    if (args.sources is None) == (args.candidates is None):
        raise Refused("give --sources or --candidates, one of them")
    if args.candidates is not None:
        sources, order = load_candidates(Path(args.candidates), args.candidates_sha, ns)
    else:
        sources = load_sources(Path(args.sources), args.sources_sha, ns)
        order = {c: [s["key"] for s in sources if class_of(s) == c] for c in CLASSES}
    return sources, order, parse_want(args.want), out_path(ns, args.out)


def run(args) -> int:
    check_target(args.model, args.base_url)
    ns = args.namespace
    sources, order, want, out = inputs(args)
    read_texts = load_read_set(Path(args.read_config), args.read_config_sha, ns)
    specs = {s["question"]: bank.SPECS[s["question"]] for s in sources}
    by_key = {s["key"]: s for s in sources}
    drafts = Path(args.drafts)
    if not drafts.exists():
        for f in outputs_of(ns, sources, out):
            if f.exists():
                raise Refused(f"{f} exists with no drafts behind it")
    entries = read_drafts(drafts, ns, sources)
    filters = Filters(specs, read_texts)
    drafts.parent.mkdir(parents=True, exist_ok=True)
    done = {e["job"] for e in entries}
    client = Client(args.base_url, CALL_CAPS[ns] if args.call_cap is None else args.call_cap, args.timeout)
    lock = threading.Lock()
    round_no = 0
    while True:
        prior = [e for e in entries if e["round"] < round_no]
        admitted, decisions = admit(prior)
        got = {r["key"] for r in admitted}
        tried = tries(prior)
        if want is None:
            open_ = [s for s in sources if s["key"] not in got and tried.get(s["key"], 0) < CANDIDATES]
        else:
            open_ = [by_key[k] for k in walk_open(order, want, got, tried)]
        if not open_:
            if want is None:
                rc = 0 if len(got) == len(sources) else 4
            else:
                rc = 0 if all(w["reached"] for w in walk_stats(order, want, got, tried).values()) else 4
            break
        kept = {d["job"] for d in decisions if d["kept"]}
        seen = {q: frozenset(bank.norm(e["text"]) for e in prior if e["job"] in kept and e["question"] == q) for q in specs}
        todo = [s for s in open_ if seed_string(ns, s["key"], round_no) not in done]

        def one(s):
            e = rewrite_job(s, specs[s["question"]], ns, round_no, client=client, filters=filters, seen=seen[s["question"]])
            with lock, drafts.open("a") as f:
                f.write(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n")
                entries.append(e)
                done.add(e["job"])
            return e

        capped = False
        errors = []
        with ThreadPoolExecutor(args.jobs) as pool:
            futures = [pool.submit(one, s) for s in todo]
            for fu in futures:
                try:
                    fu.result()
                except CapReached:
                    capped = True
                except BaseException as e:  # noqa: BLE001 - every finished job is in the drafts first
                    errors.append(e)
        write_outputs(ns, sources, entries, out, want, order)
        if errors:
            raise errors[0]
        if capped:
            rc = 3
            break
        print(f"round {round_no}: {len(admit(entries)[0])} admitted, {client.calls} calls", flush=True)
        round_no += 1
    write_outputs(ns, sources, entries, out, want, order)
    print(json.dumps({"rc": rc, "calls": client.calls, "admitted": len(admit(entries)[0]), "sources": len(sources)}))
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "admit"):
        p = sub.add_parser(name)
        p.add_argument("--namespace", required=True, choices=NAMESPACES)
        p.add_argument("--sources")
        p.add_argument("--sources-sha")
        p.add_argument("--candidates")
        p.add_argument("--candidates-sha")
        p.add_argument("--want")
        p.add_argument("--out")
        if name == "run":
            p.add_argument("--read-config", required=True)
            p.add_argument("--read-config-sha", required=True)
        p.add_argument("--drafts", required=True)
        if name == "run":
            p.add_argument("--base_url", default=BROKER)
            p.add_argument("--model", default=TEACHER)
            p.add_argument("--jobs", type=int, default=JOBS)
            p.add_argument("--timeout", type=float, default=300.0)
            p.add_argument("--call-cap", type=int, default=None)
    args = ap.parse_args(argv)
    if args.cmd == "admit":
        sources, order, want, out = inputs(args)
        write_outputs(args.namespace, sources, read_drafts(Path(args.drafts), args.namespace, sources), out, want, order)
        return 0
    return run(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Refused as exc:
        print(f"REFUSED {exc}", file=sys.stderr)
        sys.exit(2)
