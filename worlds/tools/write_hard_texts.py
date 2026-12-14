#!/usr/bin/env python3
"""HARD-AMBIG's texts (results/ambig-mech/ADDENDUM-1.md sec. 2 at f518e492): ambiguous texts 1017 reads as definite
blind, admitted when a pair check finds them torn between the brief's two answers.

    PYTHONPATH=worlds:halo_env:bridge python worlds/tools/write_hard_texts.py run \\
        --needs recipe/qwen3.8-27b/brier/hard.needs.json --needs-sha <sha256> --drafts results/hard-ambig/drafts.jsonl
    PYTHONPATH=worlds:halo_env:bridge python worlds/tools/write_hard_texts.py admit --needs ... --needs-sha ... --drafts ...

**What is asked for.** The needs file (modal_launch/hard_rows.py plan, sha256 given and matched) lists every
(question, between pair) the swap needs, with a target of admitted texts. Template questions (``slots``) are refused.

**Writing, as write_train_texts.py does it** (its functions imported unchanged: ``write_prompt``, ``blind_prompt``,
``parse``, ``SYSTEM``, ``LENGTHS``/``VOICES``/``DETAILS``, ``BATCH``). A job is one batch of ``BATCH`` unclear briefs,
each with a length, voice and detail drawn as write_train_texts draws them, and every brief torn between the need's
pair. Its seed comes from ``random.Random("hard-ambig-v1|<question>|<a>|<b>|<round>|<j>")``, a namespace of its own
that the bank writer's ``<question>|<label>|<round>`` seeds never take. The write call (temperature 1.0) and the blind
call (temperature 0, the job's seed) send write_train_texts.chat's body: model, messages, temperature, max_tokens 6000,
seed. Each text gets write_train_texts' rules (8 to 700 characters, dashes and curly quotes plainened, no braces). The
blind check's ``also`` questions are not asked: for an unclear text they have no intended answer, so they never decide.

**Kept and admitted.** A text is kept when its blind answer is *definite* (one of the spec's options, not ``unclear``),
it is not a bank text of the question or an earlier kept text (``bank.norm``), it is not or does not hold a
hand-written evaluation text, and it shares no sentence and no six-word run with a judged dev or held-out text
(``judged_text_check.bank_shared``). Only a kept text is pair-checked: 1017, thinking off
(``chat_template_kwargs.thinking`` false, as 3b536469's canary pinned for 1017 on 9421), temperature 0, is asked
:func:`pair_prompt` in both orders. It is admitted iff both replies are ``no``; an unreadable reply is not a no.

**Rounds.** Round r opens every need below its target and under its cap (``CAP_PER_TARGET`` x target texts written; a
batch that returns nothing counts as one written, as in write_train_texts) and runs ``min(4, ceil(missing / 2))`` jobs
for it, 16 at a time by default. The run stops when no need is open (rc 0 when all reached their target, else 4) or at
``--call-cap`` model calls (rc 3).

**Files.** Every finished job is appended to ``--drafts`` (texts, blind answers, pair answers, calls); on a rerun a
job already in it is never sent again, and the rounds replay from it to the same decisions. The kept texts go to
``banks/<app>/train_texts_1017_hard.jsonl`` with ``admitted`` and the pair answers, and the counts per need to
``train_texts_1017_hard.stats.json``, both rebuilt from the drafts (``admit`` does that alone, with no model call). The
shared bank file is never written. Only 1017 through the 9421 broker is called, and a reply naming another model stops
the run. The key, if one is set, comes from OPENAI_API_KEY, as for write_train_texts.

**--side definite (HARD-CLEAR, results/headroom/HARD-CLEAR.md sec. 1 at f5308c5b).** The default side is the one above,
``--side ambiguous``, and writes the same bytes it did before this side existed. The definite side reads a
``hard-clear-needs`` file whose ``between`` is (the gold label ``a``, the decoy ``b``). Its seeds come from the
``hard-clear-v1`` namespace, and its briefs carry no ``between``. The write prompt is write_train_texts' prompt on
``a``, with its "no other answer fits" sentence replaced by :data:`DEFINITE_BRIEF`. The same draws, :func:`clean`
and :class:`Filters` apply, plus HARD-AMBIG's admitted texts of the question (``banks/<app>/train_texts_1017_hard.jsonl``
at the needs file's pinned shas), used only as a dedupe filter (``hard_ambig``) and never written. A text is kept iff
1017's blind answer is ``a``, and admitted iff :func:`pair_prompt` in both orders answers ``yes`` (an unreadable reply
is not a yes). The kept texts go to ``banks/<app>/train_texts_1017_hard_clear.jsonl`` and its ``.stats.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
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

import halo_worlds  # noqa: E402,F401  (registers the hand-written apps' questions)
from halo_worlds import bank, compose  # noqa: E402,F401  (registers the composed apps' questions)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judged_text_check  # noqa: E402
import write_train_texts as wt  # noqa: E402

VERSION = "hard-ambig-v1"
TEACHER = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
BROKER = "http://127.0.0.1:9421/v1"
BROKER_NETLOCS = ("127.0.0.1:9421", "localhost:9421")
NO_THINK = {"chat_template_kwargs": {"thinking": False}}  # 3b536469 (judge-distill canary): content, 0 reasoning tokens
WRITE_MAX_TOKENS = 6000  # write_train_texts.chat's
PAIR_MAX_TOKENS = 64
PAIR_QUESTION = "Does the text settle which of the two applies?"
HARD_FILE = "train_texts_1017_hard.jsonl"
CAP_PER_TARGET = 10
BATCHES_MAX = 4
CALL_CAP = 3000
RETRIES = 2
UNCLEAR = bank.UNCLEAR
# --side definite (HARD-CLEAR)
CLEAR_VERSION = "hard-clear-v1"
CLEAR_FILE = "train_texts_1017_hard_clear.jsonl"
CLEAR_KIND = "hard-clear-needs"
SIDES = ("ambiguous", "definite")
# write_train_texts.write_prompt's sentence for a plain label, which the definite brief replaces
PLAIN_WANT = "For every text the answer is clearly '{a}' ({crit_a}), and no other answer fits."
DEFINITE_BRIEF = ("For every text the answer is clearly '{a}' ({crit_a}). Each text also includes one detail that, taken "
                  "alone, would point toward '{b}' ({crit_b}), but the text's own facts rule '{b}' out or clearly outweigh "
                  "it, so a careful reader settles on '{a}'. The writer is not arguing either way; they just wrote what "
                  "was on their mind. Do not have the writer name or weigh the answers.")
ALSO_NOTE = ("not asked: write_train_texts.blind also asks a spec's `also` yes/no questions, but for an unclear text "
             "they have no intended answer (write_train_texts.intended gives None), so they never decide; here only "
             "support.topic has them (lead ruling (c), 12-06)")


class Refused(SystemExit):
    """The run stops; what finished is in the drafts."""


class CapReached(Exception):
    pass


def sha256(b: bytes | str) -> str:
    return hashlib.sha256(b.encode() if isinstance(b, str) else b).hexdigest()


def check_target(model: str, base_url: str) -> None:
    if model != TEACHER:
        raise Refused(f"the writer is {TEACHER}, not {model!r}")
    u = urllib.parse.urlsplit(base_url)
    if u.scheme != "http" or u.netloc not in BROKER_NETLOCS or u.path.rstrip("/") != "/v1" or u.query or u.fragment:
        raise Refused(f"1017 goes through the 9421 broker ({BROKER}) only, not {base_url!r}")


def http_post(base_url: str, body: dict, timeout: float) -> dict:
    headers = {"Content-Type": "application/json"}
    if os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['OPENAI_API_KEY']}"
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310  the broker, checked by check_target
        return json.loads(r.read())


class Client:
    """Posts to the broker, counts calls against the cap, and refuses a reply from any model but 1017."""

    def __init__(self, base_url: str, cap: int, timeout: float):
        self.base_url, self.cap, self.timeout = base_url, cap, timeout
        self.calls = 0
        self.stopped: str | None = None
        self.lock = threading.Lock()

    def refuse(self, why: str):
        with self.lock:
            self.stopped = self.stopped or why
        raise Refused(why)

    def post(self, body: dict) -> dict:
        err = None
        for attempt in range(RETRIES + 1):
            with self.lock:
                if self.stopped:
                    raise Refused(f"stopped: {self.stopped}")
                if self.calls >= self.cap:
                    raise CapReached()
                self.calls += 1
            try:
                got = http_post(self.base_url, body, self.timeout)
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


def write_body(messages: list, temperature: float, seed: int) -> dict:
    """write_train_texts.chat's body, with 1017 as the model."""
    return {"model": TEACHER, "messages": messages, "temperature": temperature, "max_tokens": WRITE_MAX_TOKENS, "seed": seed}


def pair_body(messages: list, seed: int) -> dict:
    return {"model": TEACHER, "messages": messages, "temperature": 0.0, "max_tokens": PAIR_MAX_TOKENS, "seed": seed, **NO_THINK}


def pair_prompt(spec: dict, text: str, first: str, second: str) -> str:
    """The addendum's targeted question: answer a's and answer b's criteria, then whether the text settles which."""
    def crit(o: str) -> str:
        return spec["options"][o].strip().rstrip(".")

    return (f"Text:\n{text}\n\nAnswer a: {crit(first)}. Answer b: {crit(second)}. {PAIR_QUESTION}\n\n"
            'Reply as JSON and nothing else: {"answer": "yes"} or {"answer": "no"}')


def yes_no(content: str) -> str | None:
    try:
        got = wt.parse(content)
    except Exception:  # noqa: BLE001 - unreadable is recorded as None
        return None
    a = got.get("answer") if isinstance(got, dict) else None
    return a.strip().lower() if isinstance(a, str) and a.strip().lower() in ("yes", "no") else None


def briefs(spec: dict, need: dict, round_no: int, j: int, version: str = VERSION, between: bool = True) -> tuple[int, list[dict]]:
    """(seed, the job's briefs): write_train_texts' draws, every brief torn between the need's pair (``between``; the
    definite side's briefs carry none), seeded in ``version``'s namespace."""
    a, b = need["between"]
    rng = random.Random(f"{version}|{need['question']}|{a}|{b}|{round_no}|{j}")
    seed = rng.randrange(1, 2**31)
    out = [{"length": rng.choice(spec.get("lengths", wt.LENGTHS)), "voice": rng.choice(spec.get("voices", wt.VOICES)),
            "detail": rng.choice(spec.get("details", wt.DETAILS)), **({"between": [a, b]} if between else {})}
           for _ in range(wt.BATCH)]
    return seed, out


def definite_prompt(spec: dict, a: str, b: str, bs: list[dict]) -> str:
    """write_train_texts' write prompt on label ``a``, its plain-label sentence replaced by :data:`DEFINITE_BRIEF`."""
    plain = wt.write_prompt(spec, a, bs)
    old = PLAIN_WANT.format(a=a, crit_a=spec["options"][a])
    if plain.count(old) != 1:
        raise Refused(f"{spec.get('id')}: write_train_texts' prompt for {a!r} does not hold its plain-label sentence once")
    return plain.replace(old, DEFINITE_BRIEF.format(a=a, b=b, crit_a=spec["options"][a], crit_b=spec["options"][b]))


def clean(text) -> str | None:
    """write_train_texts.one_batch's rules for a text of a question without slots."""
    if not isinstance(text, str) or not 8 <= len(text) <= 700:
        return None
    text = re.sub(r"\s*—\s*", ", ", text).translate({0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"', 0x2013: "-"}).strip()
    if "{" in text or "}" in text:
        return None
    return text


class Filters:
    """The bank writer's refusals for a kept text: a bank text of the question or an earlier kept one, a hand-written
    evaluation text, wording shared with a judged text."""

    def __init__(self, specs: dict[str, dict], hard_taken: dict[str, set[str]] | None = None):
        self.hard_taken = hard_taken or {}  # the definite side: HARD-AMBIG's admitted texts by question (normed)
        self.judged = judged_text_check.judged_for_bank()
        self.taken = {q: {bank.norm(t) for t in bank.eval_texts(s)} for q, s in specs.items()}
        rows = bank.rows()
        self.bank = {q: {bank.norm(x[1] if isinstance(x, tuple) else x) for texts in rows.get(q, {}).values() for x in texts}
                     for q in specs}
        self.specs = specs

    def reason(self, question: str, text: str, seen: set[str]) -> str | None:
        n = bank.norm(text)
        if n in self.bank[question] or n in seen:
            return "duplicate"
        if n in self.hard_taken.get(question, ()):
            return "hard_ambig"
        if n in self.taken[question] or any(t in n for t in self.taken[question] if len(t) >= 20):
            return "hand_written"
        if judged_text_check.bank_shared(text, self.specs[question], self.judged):
            return "shared_with_judged"
        return None


def job_key(need: dict, round_no: int, j: int) -> str:
    return f"{need['question']}|{need['between'][0]}|{need['between'][1]}|{round_no}|{j}"


def run_job(client: Client, spec: dict, need: dict, round_no: int, j: int, filters: Filters, seen: set[str],
            side: str = "ambiguous") -> dict:
    """One batch: write, blind each text, filter, pair-check each kept text. The entry the drafts get."""
    definite = side == "definite"
    if definite:
        seed, bs = briefs(spec, need, round_no, j, version=CLEAR_VERSION, between=False)
        prompt = definite_prompt(spec, need["between"][0], need["between"][1], bs)
    else:
        seed, bs = briefs(spec, need, round_no, j)
        prompt = wt.write_prompt(spec, UNCLEAR, bs)
    entry = {"job": job_key(need, round_no, j), "version": CLEAR_VERSION if definite else VERSION, "question": need["question"],
             "between": list(need["between"]), "round": round_no, "j": j, "seed": seed,
             "prompt_hash": sha256(wt.SYSTEM + "\n" + prompt)[:16], "write": {"ok": False}, "texts": []}
    try:
        got = client.post(write_body([{"role": "system", "content": wt.SYSTEM}, {"role": "user", "content": prompt}], 1.0, seed))
        raw = wt.parse(content_of(got))
        assert isinstance(raw, list)
    except (Refused, CapReached):
        raise
    except Exception as e:  # noqa: BLE001 - a failed batch is recorded, as write_train_texts counts it
        entry["write"] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:200]}
        return entry
    entry["write"] = {"ok": True, "returned": len(raw)}
    mine = set(seen)
    for brief, text in zip(bs, raw):
        text = clean(text)
        if text is None:
            continue
        row = {"text": text, "brief": {k: brief[k] for k in ("length", "voice", "detail")}}
        try:
            got = client.post(write_body([{"role": "user", "content": wt.blind_prompt(spec["question"], spec["options"], text)}], 0.0, seed))
            row["blind"] = {"answer": wt.parse(content_of(got)).get("answer")}
        except (Refused, CapReached):
            raise
        except Exception:  # noqa: BLE001 - as write_train_texts: a text whose blind check fails is dropped
            continue
        # the ambiguous side keeps a definite blind answer; the definite side keeps exactly the need's label
        row["definite"] = (row["blind"]["answer"] == need["between"][0]) if definite else row["blind"]["answer"] in spec["options"]
        row["filtered"] = filters.reason(need["question"], text, mine) if row["definite"] else None
        row["pair_check"] = None
        if row["definite"] and row["filtered"] is None:
            mine.add(bank.norm(text))
            a, b = need["between"]
            answers = {}
            for key, (first, second) in (("ab", (a, b)), ("ba", (b, a))):
                try:
                    got = client.post(pair_body([{"role": "user", "content": pair_prompt(spec, text, first, second)}], seed))
                    answers[key] = yes_no(content_of(got))
                    answers[f"{key}_raw"] = content_of(got)[:200]
                except (Refused, CapReached):
                    raise
                except Exception as e:  # noqa: BLE001 - not a no
                    answers[key], answers[f"{key}_raw"] = None, f"{type(e).__name__}"[:200]
            row["pair_check"] = answers
        entry["texts"].append(row)
    return entry


def load_needs(path: Path, want_sha: str) -> list[dict]:
    raw = Path(path).read_bytes()
    if sha256(raw) != want_sha:
        raise Refused(f"{path} is sha256 {sha256(raw)}, not {want_sha}")
    needs = json.loads(raw)["needs"]
    for n in needs:
        spec = bank.SPECS.get(n["question"])
        if spec is None:
            raise Refused(f"{n['question']}: no such bank question")
        if spec.get("slots"):
            raise Refused(f"{n['question']}: a template question; the swap cannot fill its slots")
        a, b = n["between"]
        if a == b or a not in spec["options"] or b not in spec["options"] or UNCLEAR not in bank.labels(spec):
            raise Refused(f"{n['question']}: pair {n['between']} is not two of its options")
        if type(n["target"]) is not int or n["target"] < 1:
            raise Refused(f"{n['question']}: target {n['target']!r}")
    return needs


def load_needs_definite(path: Path, want_sha: str) -> tuple[list[dict], dict[str, set[str]]]:
    """(needs, HARD-AMBIG's admitted texts by question, normed) from a ``hard-clear-needs`` file at ``want_sha``. Each
    need's ``between`` is (the gold label, the decoy); HARD-AMBIG's hard files are read at the file's pinned shas."""
    raw = Path(path).read_bytes()
    if sha256(raw) != want_sha:
        raise Refused(f"{path} is sha256 {sha256(raw)}, not {want_sha}")
    doc = json.loads(raw)
    if doc.get("kind") != CLEAR_KIND:
        raise Refused(f"{path} is a {doc.get('kind')!r} file, not {CLEAR_KIND}: --side definite reads HARD-CLEAR's needs")
    needs = doc["needs"]
    for n in needs:
        spec = bank.SPECS.get(n["question"])
        if spec is None:
            raise Refused(f"{n['question']}: no such bank question")
        if spec.get("slots"):
            raise Refused(f"{n['question']}: a template question; the swap cannot fill its slots")
        a, b = n["between"]
        if a == b or a not in spec["options"] or b not in spec["options"]:
            raise Refused(f"{n['question']}: (label, decoy) {n['between']} is not two of its options")
        if a in spec.get("extra", {}):
            raise Refused(f"{n['question']}: label {a!r} has an `extra` brief; the definite brief replaces the plain one only")
        if type(n["target"]) is not int or n["target"] < 1:
            raise Refused(f"{n['question']}: target {n['target']!r}")
    pin = doc.get("hard_ambig") or {}
    if pin.get("file") != HARD_FILE:
        raise Refused(f"{path}: hard_ambig.file is {pin.get('file')!r}, not {HARD_FILE}")
    taken: dict[str, set[str]] = {}
    for app in sorted({n["question"].split(".")[0] for n in needs}):
        want = (pin.get("sha256") or {}).get(app)
        f = bank.ROOT / app / HARD_FILE
        got = sha256(f.read_bytes()) if f.exists() else None
        if want is None or got != want:
            raise Refused(f"{app}/{HARD_FILE} is sha256 {got}, not the pinned {want}")
        for line in f.read_text().splitlines():
            r = json.loads(line) if line.strip() else None
            if r and r.get("admitted") is True:
                taken.setdefault(r["question"], set()).add(bank.norm(r["text"]))
    return needs, taken


def need_key(n: dict) -> str:
    return f"{n['question']}|{n['between'][0]}|{n['between'][1]}"


def admit(entries: list[dict], needs: list[dict], filters: Filters, side: str = "ambiguous") -> tuple[dict[str, list[dict]], dict[str, dict]]:
    """(app -> kept rows, need -> counts), from the drafts in job order: the decisions every round replays from."""
    definite = side == "definite"
    settled = "yes" if definite else "no"
    order = {need_key(n): i for i, n in enumerate(needs)}
    entries = sorted(entries, key=lambda e: (e["round"], order.get(f"{e['question']}|{e['between'][0]}|{e['between'][1]}", 1 << 30), e["j"]))
    rows: dict[str, list[dict]] = {}
    stats: dict[str, dict] = {need_key(n): {"written": 0, "blind": {}, "definite": 0, "filtered": {}, "pair_checked": 0,
                                            "admitted": 0, "batches": 0, "failed_batches": 0, "rounds": 0} for n in needs}
    seen: dict[str, set[str]] = {}
    for e in entries:
        k = f"{e['question']}|{e['between'][0]}|{e['between'][1]}"
        st = stats.setdefault(k, {"written": 0, "blind": {}, "definite": 0, "filtered": {}, "pair_checked": 0,
                                  "admitted": 0, "batches": 0, "failed_batches": 0, "rounds": 0})
        st["batches"] += 1
        st["rounds"] = max(st["rounds"], e["round"] + 1)
        if not e["texts"]:
            st["written"] += 1  # a batch with nothing usable still counts toward the cap
            st["failed_batches"] += 0 if e["write"]["ok"] else 1
        mine = seen.setdefault(e["question"], set())
        for r in e["texts"]:
            st["written"] += 1
            ans = str(r["blind"]["answer"])
            st["blind"][ans] = st["blind"].get(ans, 0) + 1
            if not r["definite"]:
                continue
            st["definite"] += 1
            why = r["filtered"] or ("duplicate" if bank.norm(r["text"]) in mine else None)
            if why:
                st["filtered"][why] = st["filtered"].get(why, 0) + 1
                continue
            mine.add(bank.norm(r["text"]))
            pc = r["pair_check"] or {}
            st["pair_checked"] += 1
            ok = pc.get("ab") == settled and pc.get("ba") == settled
            st["admitted"] += ok
            rows.setdefault(e["question"].split(".")[0], []).append(
                {"question": e["question"], "intended": e["between"][0] if definite else UNCLEAR, "between": e["between"],
                 "text": r["text"], "blind": r["blind"], "pair_check": {"ab": pc.get("ab"), "ba": pc.get("ba")},
                 "admitted": ok, "model": TEACHER, "prompt_hash": e["prompt_hash"], "seed": e["seed"],
                 "brief": r["brief"], "job": e["job"], "version": CLEAR_VERSION if definite else VERSION})
    return rows, stats


def write_outputs(rows: dict[str, list[dict]], stats: dict[str, dict], needs: list[dict], side: str = "ambiguous") -> None:
    definite = side == "definite"
    for app in sorted({n["question"].split(".")[0] for n in needs}):
        f = bank.ROOT / app / (CLEAR_FILE if definite else HARD_FILE)
        f.parent.mkdir(parents=True, exist_ok=True)
        mine = rows.get(app, [])
        f.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in mine))
        st = {k: v for k, v in stats.items() if k.split(".")[0] == app}
        if definite:
            st["_notes"] = {"version": CLEAR_VERSION, "side": "definite", "model": TEACHER, "also_questions": ALSO_NOTE,
                            "between": "[a, b]: a the need's gold label, b its decoy",
                            "brief": DEFINITE_BRIEF, "replaces": PLAIN_WANT,
                            "kept": "blind answer exactly the need's label a (stats `definite` counts these); not a bank "
                                    "text of the question or an earlier kept text; not one of HARD-AMBIG's admitted "
                                    "texts of the question (hard_ambig); not a hand-written eval text; no bank_shared "
                                    "fragment",
                            "pair_check": {"no_think": NO_THINK, "temperature": 0.0, "max_tokens": PAIR_MAX_TOKENS,
                                           "admitted_iff": "both orders answer yes"}}
            f.with_suffix(".stats.json").write_text(json.dumps(st, indent=1, sort_keys=True) + "\n")
            continue
        st["_notes"] = {"version": VERSION, "model": TEACHER, "also_questions": ALSO_NOTE,
                        "kept": "blind answer one of the spec's options; not a bank text of the question or an earlier "
                                "kept text; not a hand-written eval text; no bank_shared fragment",
                        "pair_check": {"no_think": NO_THINK, "temperature": 0.0, "max_tokens": PAIR_MAX_TOKENS,
                                       "admitted_iff": "both orders answer no"}}
        f.with_suffix(".stats.json").write_text(json.dumps(st, indent=1, sort_keys=True) + "\n")


def read_drafts(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def run(args, needs: list[dict], side: str = "ambiguous", hard_taken: dict[str, set[str]] | None = None) -> int:
    check_target(args.model, args.base_url)
    specs = {n["question"]: bank.SPECS[n["question"]] for n in needs}
    filters = Filters(specs, hard_taken)
    drafts = Path(args.drafts)
    out_file = CLEAR_FILE if side == "definite" else HARD_FILE
    if not drafts.exists():
        for app in sorted({q.split(".")[0] for q in specs}):
            if (bank.ROOT / app / out_file).exists():
                raise Refused(f"{app}/{out_file} exists with no drafts behind it")
    drafts.parent.mkdir(parents=True, exist_ok=True)
    entries = read_drafts(drafts)
    done = {e["job"] for e in entries}
    client = Client(args.base_url, args.call_cap, args.timeout)
    lock = threading.Lock()
    rc = 0
    round_no = 0
    while True:
        prior = [e for e in entries if e["round"] < round_no]
        rows, stats = admit(prior, needs, filters, side)
        open_ = [n for n in needs if stats[need_key(n)]["admitted"] < n["target"]
                 and stats[need_key(n)]["written"] < CAP_PER_TARGET * n["target"]]
        if not open_:
            rc = 0 if all(stats[need_key(n)]["admitted"] >= n["target"] for n in needs) else 4
            break
        seen = {q: {bank.norm(r["text"]) for app_rows in rows.values() for r in app_rows if r["question"] == q} for q in specs}
        jobs = [(n, j) for n in open_ for j in range(min(BATCHES_MAX, math.ceil((n["target"] - stats[need_key(n)]["admitted"]) / 2)))]
        todo = [(n, j) for n, j in jobs if job_key(n, round_no, j) not in done]

        def one(nj):
            n, j = nj
            e = run_job(client, specs[n["question"]], n, round_no, j, filters, seen[n["question"]], side)
            with lock, drafts.open("a") as f:
                f.write(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n")
                entries.append(e)
                done.add(e["job"])
            return e

        capped = False
        with ThreadPoolExecutor(args.jobs) as pool:
            futures = [pool.submit(one, nj) for nj in todo]
            errors = []
            for fu in futures:
                try:
                    fu.result()
                except CapReached:
                    capped = True
                except BaseException as e:  # noqa: BLE001 - every finished job is in the drafts first
                    errors.append(e)
        rows, stats = admit(entries, needs, filters, side)
        write_outputs(rows, stats, needs, side)
        if errors:
            raise errors[0]
        if capped:
            rc = 3
            break
        print(f"round {round_no}: {sum(s['admitted'] for s in stats.values())} admitted, {client.calls} calls", flush=True)
        round_no += 1
    rows, stats = admit(entries, needs, filters, side)
    write_outputs(rows, stats, needs, side)
    print(json.dumps({"rc": rc, "calls": client.calls, "admitted": sum(s["admitted"] for s in stats.values()),
                      "short": [k for k, s in stats.items() if s["admitted"] < next(n["target"] for n in needs if need_key(n) == k)]}))
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "admit"):
        p = sub.add_parser(name)
        p.add_argument("--side", choices=SIDES, default="ambiguous")
        p.add_argument("--needs", required=True)
        p.add_argument("--needs-sha", required=True)
        p.add_argument("--drafts", required=True)
        if name == "run":
            p.add_argument("--base_url", default=BROKER)
            p.add_argument("--model", default=TEACHER)
            p.add_argument("--jobs", type=int, default=16)
            p.add_argument("--timeout", type=float, default=300.0)
            p.add_argument("--call-cap", type=int, default=CALL_CAP)
    args = ap.parse_args(argv)
    if args.side == "definite":
        needs, taken = load_needs_definite(Path(args.needs), args.needs_sha)
        if args.cmd == "admit":
            specs = {n["question"]: bank.SPECS[n["question"]] for n in needs}
            rows, stats = admit(read_drafts(Path(args.drafts)), needs, Filters(specs, taken), "definite")
            write_outputs(rows, stats, needs, "definite")
            return 0
        return run(args, needs, "definite", taken)
    needs = load_needs(Path(args.needs), args.needs_sha)
    if args.cmd == "admit":
        specs = {n["question"]: bank.SPECS[n["question"]] for n in needs}
        rows, stats = admit(read_drafts(Path(args.drafts)), needs, Filters(specs))
        write_outputs(rows, stats, needs)
        return 0
    return run(args, needs)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Refused as exc:
        print(f"REFUSED {exc}", file=sys.stderr)
        sys.exit(2)
