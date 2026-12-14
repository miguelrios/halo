"""Training rows with no text from a writer whose output may not train a released model (the clean recipe).

BA4's rows carry DeepSeek-V4.1-Flash-1017 text in two ways: the judged record texts of every training world come from
the 1017 text banks (``worlds/halo_worlds/banks/<app>/train_texts_1017*.jsonl``), and 45 decision-model items are
"teacher" items whose question and option wording a 1017-written teacher script chose. 1017 was served through
Fireworks AI, whose terms bar training a model on its output, so the clean recipe takes neither.

    python3 recipe/clean_rows.py check --brier FILE [--sft FILE]   # counts of refused rows by reason; exit 1 on any
    python3 recipe/clean_rows.py labels --in judge-labels.jsonl --out FILE   # teacher items re-worded by the spec
    HALO_TEXT_BANK=qwen38 python3 recipe/clean_rows.py build --labels F --labels-sha S --dose F --dose-sha S --out DIR

**build** makes the clean Brier rows: ``modal_launch/brier_rows.py``'s build, unchanged, with its two pins swapped for
the clean label file and the clean stage-1 file (as ``recipe/brier_rows_repro.py`` swaps the shipped labels in), its
live guards (r4bank, r5bank, judged text: they read the held-out banks) plus the bank-text test as a fourth guard (an
item holding an untrainable writer's text is left out, no refill, its id in the manifest's ``guard_ids``), and then
**check** over every row it wrote.
It refuses, writing nothing, unless the active bank's writer may train a released model (``bank.require_trainable``),
the label file holds no teacher row, and check refuses no row. It writes ``v1.rows.jsonl``, ``v1.rows-manifest.json``
(the builder's, with the writer recorded) and ``receipt.json``.

**check** refuses, for a Brier rows file (``kind: item`` lines) or an SFT messages file:

- ``teacher item``: an id under ``judge/teacher/``;
- ``question not the generator's``: a decision-model request whose question is not a registered spec's question;
- ``options not the spec's``: its option wording is not the spec's (``unclear`` takes the composer's wording, and a
  generator item, ``judge/generator/<family>/``, takes that family's ``criteria_override`` in generator-items.json);
- ``untrainable bank text``: a text holding an eight-word run of a bank text written by an untrainable writer
  (``bank.WRITERS``), after ``bank.norm``. Eight words is the shortest run that flags none of DOSE3's 280 replay rows and
  none of the hand-written evaluation texts (six flags 16 replay rows and 4 evaluation texts, seven flags 3 and 2). A
  short bank text (under eight words) is also refused when a whole string of the row is that text after ``bank.norm``.
  A run that is also in the composer's own source as committed before the 1017 bank landed (``COMPOSER_SOURCE``, read
  by git: its hand-written fact strings, which some 1017 texts reuse word for word) is ours and is not counted.

The text test reads the banks as committed; it is a check on rows already built, not the guarantee. The guarantee is
the build: ``bank.require_trainable`` stops any build of training data on an untrainable writer's bank, and a
trainable writer's bank never falls back to the hand-written evaluation texts.

**labels** re-words the 45 teacher items with the generator's own wording: the question is the spec's ``question``
(``bank.SPECS``, the one the family asks), each option's criterion the spec's ``options`` text, and ``unclear`` the
composer's ``UNCLEAR``. A teacher yes/no row is dropped: its wording is the teacher's and the Brier build trains no
yes/no row, so the clean label file holds no teacher row at all. The record, the option order and the label (and so its letter) are kept, the request is
re-rendered through the bridge (``calib_rows.Renderer``) and its id moves from ``judge/teacher/`` to
``judge/spec/``. Every other row is copied unchanged. The record texts are still the bank's: only a rebuild on a
trainable writer's bank replaces them.
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
for _p in (WORK / "worlds", WORK / "halo_env", WORK / "bridge", WORK / "modal_launch", WORK / "recipe", WORK):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import halo_worlds  # noqa: E402  (registers the hand-written apps' questions)
from halo_worlds import bank  # noqa: E402
from halo_worlds.compose.script import UNCLEAR as UNCLEAR_TEXT  # noqa: E402

RUN = 8  # words in a refused run (see the module notes)
LANDING_SHARE = 0.5  # bank_overlap's rule: a text with more than half its eight-word runs in 1017 texts is dropped
TEACHER = "judge/teacher/"
GENERATOR = "judge/generator/"
GENERATOR_ITEMS = WORK / "recipe/qwen3.8-27b/clean/generator-items.json"
SPEC_PREFIX = "judge/spec/"


def untrainable_models() -> set[str]:
    return {w["model"] for w in bank.WRITERS.values() if not w["train"]}


def _words(text: str) -> list[str]:
    return bank.norm(re.sub(r"\{[a-z_]+\}", " ", text)).split()


# The composer's app files as committed before the 1017 bank landed (c2ea29c1e, 2026-12-01 20:33Z; the bank landed in
# 629bc29b5 at 23:18Z). Their fact strings were written by hand, and some 1017 texts reuse them word for word, so a run
# found in them is ours, not 1017's. Read by git, never from today's tree, which later edits could have changed.
COMPOSER_SOURCE = {"commit": "c2ea29c1e107a68fd535b9437081c61385d4eb40", "dir": "worlds/halo_worlds/compose/apps/",
                   "before": "629bc29b5bbb0b0a952cc6dc27c87e007413f5bb"}


def _git(*args: str) -> bytes:
    env = {**os.environ, "GIT_NO_REPLACE_OBJECTS": "1", "GIT_ALLOW_PROTOCOL": "none"}
    return subprocess.run(["git", "-C", str(WORK), *args], check=True, capture_output=True, env=env).stdout


def composer_source() -> dict[str, bytes]:
    """{path: bytes} of every ``*.py`` file directly in COMPOSER_SOURCE's dir at its commit, by git; refused unless
    that commit is an ancestor of the 1017 bank landing."""
    src = COMPOSER_SOURCE
    try:
        _git("merge-base", "--is-ancestor", src["commit"], src["before"])
    except subprocess.CalledProcessError:
        raise Refused(f"{src['commit']} is not an ancestor of {src['before']}, the 1017 bank landing") from None
    out = {}
    for entry in _git("ls-tree", "-z", f"{src['commit']}^{{commit}}", "--", src["dir"]).split(b"\0"):
        if not entry:
            continue
        meta, path = entry.decode("utf-8").split("\t", 1)
        mode, kind, blob = meta.split()
        if mode == "100644" and kind == "blob" and path.endswith(".py") and path.startswith(src["dir"]):
            out[path] = _git("cat-file", "blob", blob)
    if not out:
        raise Refused(f"no composer source at {src['commit']}:{src['dir']}")
    return out


def composer_runs(files: dict[str, bytes]) -> set[str]:
    """The eight-word runs of the composer source, after ``bank.norm``."""
    runs: set[str] = set()
    for data in files.values():
        w = bank.norm(data.decode("utf-8")).split()
        runs.update(" ".join(w[i:i + RUN]) for i in range(len(w) - RUN + 1))
    return runs


class BankText:
    """The eight-word runs and short whole texts of every bank row an untrainable writer wrote."""

    def __init__(self, root: Path | None = None):
        root = root or bank.ROOT
        bad = untrainable_models()
        self.runs: set[str] = set()
        self.short: set[str] = set()
        self.whole: set[str] = set()
        self.rows = 0
        for file in sorted(glob.glob(str(root / "*" / "train_texts_*.jsonl"))):
            for line in Path(file).read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if row.get("model") not in bad:
                    continue
                self.rows += 1
                w = _words(row["text"])
                self.whole.add(" ".join(w))
                if len(w) < RUN:
                    self.short.add(" ".join(w))
                self.runs.update(" ".join(w[i:i + RUN]) for i in range(len(w) - RUN + 1))
        self.template_runs_exempt, self.exempt_source = 0, None
        if self.rows:  # no untrainable bank in this tree (the fork): nothing to exempt, and no history to read
            files = composer_source()
            ours = composer_runs(files)
            self.template_runs_exempt = len(self.runs & ours)
            self.runs -= ours
            self.exempt_source = {**COMPOSER_SOURCE, "paths": sorted(files)}

    def holds(self, text: str, strings: list[str] = ()) -> bool:
        w = bank.norm(text).split()
        if any(" ".join(w[i:i + RUN]) in self.runs for i in range(len(w) - RUN + 1)):
            return True
        return any(" ".join(bank.norm(s).split()) in self.short for s in strings)

    def landing_rule(self, row: dict) -> tuple[bool, list[str]]:
        """(drop, shared runs): the bank landing's overlap rule (recipe/bank_overlap.py) on each text of a row, its
        messages and the strings of a request's record. Drop when a text is an untrainable writer's text after
        ``bank.norm``, or more than half of its eight-word runs are in such texts. Shared runs under that are listed."""
        drop, shared = False, set()
        for t in _row_texts(row):
            parsed = _request(t)
            for text in [t, *(_strings(parsed[0]) if parsed else [])]:
                w = bank.norm(text).split()
                if not w:
                    continue
                if " ".join(w) in self.whole:
                    drop = True
                runs = [" ".join(w[i:i + RUN]) for i in range(len(w) - RUN + 1)]
                hit = [r for r in runs if r in self.runs]
                shared.update(hit)
                if runs and len(hit) / len(runs) > LANDING_SHARE:
                    drop = True
        return drop, sorted(shared)


def _strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def _spec_by_question() -> dict[str, dict]:
    return {s["question"]: s for s in bank.SPECS.values()}


def _request(user: str) -> tuple[object, str, list[tuple[str, str]]] | None:
    """(state, question, [(option, criterion)]) of a bridge choice request, or None when it is not one."""
    head, sep = "Record:\n", "\n\nQuestion: "
    if not user.startswith(head) or sep not in user:
        return None
    cut = user.index(sep)
    try:
        state = json.loads(user[len(head):cut])
    except ValueError:
        return None
    tail = user[cut + len(sep):]
    if "\nOptions:\n" not in tail:
        return None
    question, block = tail.split("\nOptions:\n", 1)
    opts = [tuple(m.groups()) for m in re.finditer(r"^[A-Z]\. ([a-z_]+)(?:: (.*))?$", block, re.M)]
    return state, question, [(o, c or "") for o, c in opts]


def criteria_overrides() -> dict[str, dict[str, str]]:
    """{family id: {option: criterion}}: the recorded replacements judge_rows uses for that family's generator items."""
    return json.loads(GENERATOR_ITEMS.read_text(encoding="utf-8")).get("criteria_override", {})


def refusals_of_request(user: str, specs: dict[str, dict], override: dict[str, str] | None = None) -> list[str]:
    parsed = _request(user)
    if parsed is None:
        return []
    _, question, options = parsed
    spec = specs.get(question)
    if spec is None:
        return ["question not the generator's"]
    want = {**spec["options"], bank.UNCLEAR: UNCLEAR_TEXT, **(override or {})}
    if any(want.get(o) != c for o, c in options):
        return ["options not the spec's"]
    return []


def _row_texts(row: dict) -> list[str]:
    if row.get("kind") == "item":
        return [m["content"] for r in row.get("rows", []) for m in r["prompt"]]
    return [m["content"] for m in row.get("messages", []) if isinstance(m.get("content"), str)]


def holds_bank_text(row: dict, banktext: BankText) -> bool:
    texts = _row_texts(row)
    strings = [s for t in texts for s in _strings(_request(t)[0] if _request(t) else t)]
    return any(banktext.holds(t, strings) for t in texts)


class BankTextGuard:
    """brier_rows' guards plus one more conflict, ``untrainable_bank_text``: a row holding an untrainable writer's
    bank text. The builder leaves such an item out as it does a guard conflict (no refill), and its manifest records
    the ids under ``left_out.guard_ids`` and the count under ``guard_by_check``."""

    def __init__(self, base, banktext: BankText, retention_path: str | None = None):
        self.base, self.banktext, self.retention_path = base, banktext, retention_path
        self.left_out: set[str] = set()
        self.kept_with_shared: dict[str, list[str]] = {}

    def conflicts(self, rows: list[dict], path: str | None = None) -> dict[str, list[str]]:
        if path is not None and path == self.retention_path:  # retention rows: the landing rule's threshold
            hit = []
            for r in rows:
                drop, shared = self.banktext.landing_rule(r)
                if drop:
                    hit.append(r["id"])
                elif shared:
                    self.kept_with_shared[r["id"]] = shared
            return {**self.base.conflicts(rows, path), "untrainable_bank_text": hit}
        hit = [r["id"] for r in rows if holds_bank_text(r, self.banktext)]
        if path is None:  # the builder's per-item call: an item row and its rotations (ids ``<item>/r<n>``)
            self.left_out.update(re.sub(r"/r\d+$", "", i) for i in hit)
        return {**self.base.conflicts(rows, path), "untrainable_bank_text": hit}

    def record(self) -> dict:
        return {**self.base.record(), "untrainable_bank_text": {
            "run_words": RUN, "bank_rows": self.banktext.rows, "template_runs_exempt": self.banktext.template_runs_exempt,
            "exempt_source": self.banktext.exempt_source, "left_out_ids": sorted(self.left_out),
            "retention_rule": f"identical, or more than {LANDING_SHARE:.0%} of a text's runs shared",
            "retention_kept_with_shared": dict(sorted(self.kept_with_shared.items()))}}


# ------------------------------------------------------------------- rendering defects (step-3 amendment 7)
# Three renderings put a defect into a judge item's record that no label can fix: the orders generator draws the
# "other" product independently of the ordered one (orders.gen_triage), a bank text can carry its own order number
# beside the generator's, and textgen.message adds filler ("Sorry for the long message.") or fills a singular slot
# with a plural product. The generators stay as they are (the harvest and DOSE3 were built on their worlds); an
# item whose record shows one of these is left out like a guard conflict, with no refill. Two defects no rule can
# see are listed by id with their cause (DEFECTS_LISTED).
DEFECTS_LISTED = WORK / "recipe/qwen3.8-27b/clean/brier-defects.json"
_ORDER_NO = re.compile(r"\bORD-(\d+)|\border\s*(?:#|number|no\.?|num)?\s*(?:is\s*)?#?\s*(\d{3,})", re.I)
_SHORT = re.compile(r"sorry (?:for|about) (?:the|this|my) (?:short|brief|quick)|(?:short|quick|brief) (?:text|note|message)\b", re.I)
_TWO = r"(?:instead of|for an?|or if it'?s actually an?|not the|rather than)"


def _catalog() -> tuple[list[str], dict[str, list[str]]]:
    from halo_worlds.textgen import CATALOG

    names = sorted({p for ps in CATALOG.values() for p in ps}, key=len, reverse=True)
    plural = [p for p in names if re.search(r"[^aus]s$", p.split()[-1])]  # "shoes", "poles"; not "atlas", "glass"

    def typos(word: str) -> set[str]:  # textgen._typo: one adjacent swap or one dropped letter, inside the word
        out = {word}
        for j in range(1, len(word) - 2):
            out |= {word[:j] + word[j + 1] + word[j] + word[j + 2:], word[:j] + word[j + 1:]}
        return out

    variants = {p: sorted({" ".join(p.split()[:i] + [t] + p.split()[i + 1:]) for i, w in enumerate(p.split())
                           for t in typos(w)}) for p in plural}
    return names, variants


def defects(strings: list[str]) -> list[str]:
    """The rendering defects a record's strings show, in a fixed order."""
    names, plural = _catalog()
    found = set()
    for s in strings:
        low = s.lower()
        if any(re.search(rf"\b{re.escape(p)}\b.{{0,40}}\b{_TWO}\b.{{0,12}}\b{re.escape(p)}\b", low) for p in names):
            found.add("same_product_both_sides")
        if len({a or b for a, b in _ORDER_NO.findall(s)}) > 1:
            found.add("more_than_one_order_number")
        if "sorry for the long message" in low and _SHORT.search(s):
            found.add("apologizes_for_short_and_long")
        for forms in plural.values():
            alt = "|".join(re.escape(f) for f in forms)
            if re.search(rf"\ban? (?:{alt})\b|\b(?:{alt})\b[^.?!,]{{0,40}}?\b(?:is|was|has)\b", low):
                found.add("plural_product_singular_grammar")
    return [r for r in ("same_product_both_sides", "more_than_one_order_number", "apologizes_for_short_and_long",
                        "plural_product_singular_grammar") if r in found]


def record_strings(row: dict) -> list[str]:
    """The strings of each request record a row holds (a label row's messages, or an item's rotation prompts)."""
    out = []
    for t in _row_texts(row):
        parsed = _request(t)
        if parsed:
            out += _strings(parsed[0])
    return out


def listed_defects() -> dict[str, str]:
    return json.loads(DEFECTS_LISTED.read_text(encoding="utf-8"))["items"]


class DefectGuard:
    """One more conflict, ``defect``: an item whose record shows a rendering defect (``defects``), or a listed one.
    Only the builder's per-item calls (no path) are judged; the record lists each left-out item and why."""

    def __init__(self, base, listed: dict[str, str] | None = None):
        self.base, self.listed = base, listed if listed is not None else listed_defects()
        self.by_rule: dict[str, list[str]] = {}
        self.by_id: dict[str, str] = {}

    def conflicts(self, rows: list[dict], path: str | None = None) -> dict[str, list[str]]:
        hit = []
        if path is None:
            for r in rows:
                item = re.sub(r"/r\d+$", "", r["id"])
                rules = defects(record_strings(r))
                if rules:
                    self.by_rule[item] = rules
                if item in self.listed:
                    self.by_id[item] = self.listed[item]
                if rules or item in self.listed:
                    hit.append(r["id"])
        return {**self.base.conflicts(rows, path), "defect": hit}

    def record(self) -> dict:
        return {**self.base.record(), "defect": {"by_rule": dict(sorted(self.by_rule.items())),
                                                 "by_id": dict(sorted(self.by_id.items()))}}


def check_rows(rows: list[dict], banktext: BankText, sft: bool = False) -> dict[str, list[str]]:
    """{row id: [reasons]} for every refused row of a Brier rows file or an SFT messages file. SFT rows (``sft``) and a
    Brier file's retention rows are judged by the bank landing's threshold (R1, clean prereg part B amendment 2); a Brier
    item by any shared run."""
    specs = _spec_by_question()
    overrides = criteria_overrides()
    out: dict[str, list[str]] = {}
    for row in rows:
        reasons: list[str] = []
        rid = row.get("id", "")
        override = overrides.get(rid[len(GENERATOR):].split("/", 1)[0]) if rid.startswith(GENERATOR) else None
        if TEACHER in rid:
            reasons.append("teacher item")
        if row.get("kind") == "item":
            users = [m["content"] for r in row["rows"] for m in r["prompt"] if m["role"] == "user"]
        else:
            users = [m["content"] for m in row.get("messages", []) if isinstance(m.get("content"), str)]
        for user in users:
            for reason in refusals_of_request(user, specs, override):
                if reason not in reasons:
                    reasons.append(reason)
        if (banktext.landing_rule(row)[0] if sft or row.get("kind") == "retention" else holds_bank_text(row, banktext)):
            reasons.append("untrainable bank text")
        if reasons:
            out[rid] = reasons
    return out


# --------------------------------------------------------------------------------------- teacher items, re-worded


def teacher_to_spec(row: dict, renderer) -> dict | None:
    """A judge-labels teacher row re-worded with the spec's question and criteria; None for a teacher yes/no row (its
    wording is the teacher's, and no yes/no row trains); any other row unchanged."""
    if TEACHER not in row["id"]:
        return row
    parsed = _request(row["messages"][1]["content"])
    if parsed is None or not parsed[2]:
        return None
    family = halo_worlds.get(row["family_id"])
    (qdef,) = [q for q in family.questions.values() if q["type"] == "choice"]
    spec = _spec_by_question()[qdef["question"]]
    state, _, options = parsed
    keys = [o for o, _ in options]
    if set(keys) != set(spec["options"]) | {bank.UNCLEAR}:
        raise ValueError(f"{row['id']}: options {keys} are not the spec's {sorted(spec['options'])} and unclear")
    criteria = {o: (UNCLEAR_TEXT if o == bank.UNCLEAR else spec["options"][o]) for o in keys}
    msgs = renderer.messages(state, spec["question"], criteria)
    out = dict(row)
    out["id"] = row["id"].replace(TEACHER, SPEC_PREFIX, 1)
    out["messages"] = [*msgs, row["messages"][2]]  # the label's letter: the option order is kept
    out["reworded_from"] = row["id"]
    return out


class Refused(SystemExit):
    """The clean build stops: nothing is written."""


def _pin(path: Path, sha: str) -> tuple[bytes, list[dict]]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise Refused(f"{path} is not sha256 {sha}")
    return raw, [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _recorded(path: Path) -> str:
    """The path the manifest records: repo-relative for a file in the work tree (no machine path in a shipped record);
    a file outside it (a test's tmp dir) keeps its absolute path, which brier_rows opens as it is."""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(WORK.resolve()))
    except ValueError:
        return str(p)


def build(labels: Path, labels_sha: str, dose: Path, dose_sha: str, out: Path, *, guards=None, banktext=None) -> dict:
    writer = bank.require_trainable("clean Brier rows")
    _, label_rows = _pin(labels, labels_sha)
    _, dose_rows = _pin(dose, dose_sha)
    if any(TEACHER in r["id"] for r in label_rows):
        raise Refused(f"{labels}: teacher rows left; run `labels` first")
    if out.exists() and any(out.iterdir()):
        raise Refused(f"{out} is not new or empty")
    import brier_rows as br

    pins = (br.SOURCE, br.RETENTION)
    br.SOURCE = {"path": _recorded(labels), "sha256": labels_sha, "rows": len(label_rows)}
    br.RETENTION = {"path": _recorded(dose), "sha256": dose_sha, "rows": len(dose_rows),
                    "sources": dict(collections.Counter(r.get("source") for r in dose_rows))}
    banktext = banktext or BankText()
    try:
        data, manifest = br.build(guards=DefectGuard(BankTextGuard(guards or br.Guards(), banktext, br.RETENTION["path"])))
    finally:
        br.SOURCE, br.RETENTION = pins
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    refused = check_rows(rows, banktext)
    if refused:
        raise Refused(f"check refuses {len(refused)} built rows: "
                      f"{dict(collections.Counter(r for rs in refused.values() for r in rs))}")
    manifest["writer"] = {"bank": writer, "model": bank.WRITERS[writer]["model"], "file": bank.file_name(writer)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "v1.rows.jsonl").write_bytes(data)
    (out / "v1.rows-manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    receipt = {"rows_sha256": manifest["rows_sha256"], "items": manifest["items"]["kept"],
               "retention": manifest["retention"]["kept"], "writer": manifest["writer"], "check_refused": 0,
               "labels": {"sha256": labels_sha, "rows": len(label_rows)}, "dose": {"sha256": dose_sha, "rows": len(dose_rows)}}
    (out / "receipt.json").write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    return receipt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--brier")
    c.add_argument("--sft")
    b = sub.add_parser("build")
    b.add_argument("--labels", required=True, help="the clean judge-labels.jsonl, teacher items already re-worded")
    b.add_argument("--labels-sha", required=True)
    b.add_argument("--dose", required=True, help="the clean stage-1 messages.jsonl (replay rows, then script rows)")
    b.add_argument("--dose-sha", required=True)
    b.add_argument("--out", required=True)
    lab = sub.add_parser("labels")
    lab.add_argument("--in", dest="src", required=True)
    lab.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "check":
        banktext, report, bad = BankText(), {}, 0
        for name, path in (("brier", a.brier), ("sft", a.sft)):
            if not path:
                continue
            rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
            refused = check_rows(rows, banktext, sft=name == "sft")
            report[name] = {"rows": len(rows), "refused": len(refused),
                            "by_reason": dict(collections.Counter(r for rs in refused.values() for r in rs))}
            bad += len(refused)
        print(json.dumps(report))
        return 1 if bad else 0
    if a.cmd == "build":
        receipt = build(Path(a.labels), a.labels_sha, Path(a.dose), a.dose_sha, Path(a.out))
        print(json.dumps(receipt))
        return 0
    import calib_rows

    renderer = calib_rows.Renderer()
    rows = [json.loads(line) for line in Path(a.src).read_text(encoding="utf-8").splitlines() if line.strip()]
    out = [t for r in rows if (t := teacher_to_spec(r, renderer)) is not None]
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    print(json.dumps({"rows_in": len(rows), "rows": len(out), "reworded": sum("reworded_from" in r for r in out),
                      "teacher_yes_no_dropped": len(rows) - len(out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
