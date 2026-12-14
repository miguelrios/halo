"""Judge-label rows: the exact first-token judge request a script's models.classify() sends, with the label's letter.

A run of the eval answers every `models.classify` call through the bridge's `openai_run_judge`: one chat request per
question, the answer read from the first token (a letter for a choice, yes/no for a bool). This builder makes rows that
train that one token:

1. Scripts come from a built SFT file (the compile targets of judged train families: 1017-written teacher scripts and
   the composer's own scripts), sha256 asserted.
2. Each script runs on train-seed items in the env's QuickJS host (`halo_env.codemode_mode.run_script`), answered by
   the verifier's oracle (`halo_env.equivalence.oracle_adapters`, with the row's stored question map).
3. Every question the script asks also goes through the real `openai_run_judge` against the bridge's local
   `FakeOpenAI`, twice: once to record the request body, once with the fake answering the label's letter, to check
   that the adapter reads that letter back as the oracle's answer.
4. The rows that make the mix get their options reordered, so that `unclear` sits at every position equally often
   and the answer is not a fixed letter. The reordered question goes through the same adapter: it is the request
   the script would send had its `criteria` listed the options in that order (object key order is all that changes).
5. A row is the recorded system and user message plus the letter as the assistant message.

Nothing calls a model. The label is the generator's own label for the text; the text is a 1017-written bank text.

    PYTHONPATH=worlds:halo_env:bridge python worlds/tools/judge_rows.py build --rows <messages.jsonl> --out worlds/judge_rows
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import pathlib
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
WORK = HERE.parents[1]
for sub in ("worlds", "halo_env", "bridge"):
    if str(WORK / sub) not in sys.path:
        sys.path.insert(0, str(WORK / sub))

import halo_worlds  # noqa: E402
from halo_worlds import bank, core  # noqa: E402
from halo_worlds import compose  # noqa: E402,F401  (registers the composed questions)

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import judged_text_check  # noqa: E402

BUILD_SHA256 = "0823e283eacf270b88dcb7f043b5caca5da9a9e79b15be4cacc95cfe632e031b"  # the submission SFT rows (worlds 9858c47c)
MODEL = "Qwen/Qwen3.8-27B"  # the served name the eval sends; it decides the adapter's request body
NODE_EXTRA_BODY = {"return_tokens_as_token_ids": False, "chat_template_kwargs": {"enable_thinking": False}}  # eval-q3b
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
UNCLEAR = bank.UNCLEAR
FLAGS = ("extra", "crossed", "off_labels", "unverifiable")
SEED_START = 400_000  # a block of train seeds of its own; any seed below core.TRAIN_SEED_LIMIT draws 1017 bank texts


def sha(text: str, n: int = 16) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:n]


def dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


# --- which bank text an item drew ------------------------------------------------------------------------------------

_DRAWS = threading.local()
_real_draw = bank.draw


def _recording_draw(b, rng, question, label, pool):
    value = _real_draw(b, rng, question, label, pool)
    log = getattr(_DRAWS, "log", None)
    if log is not None:
        text = value[1] if label == UNCLEAR else value
        written = bank.rows().get(question, {}).get(label) or []
        from_bank = getattr(b, "texts", "eval") == "train" and value in written
        log.append({"question": question, "label": label, "text": text, "source": "bank" if from_bank else "hand"})
    return value


def sample(family, seed: int):
    """`family.sample(seed)` and the bank draws it made. The generator is untouched: the wrapper only listens."""
    if bank.draw is not _recording_draw:
        raise AssertionError("call listen() first")
    _DRAWS.log = []
    try:
        return family.sample(seed), _DRAWS.log
    finally:
        _DRAWS.log = None


def listen() -> None:
    """Load the bank and install the listener, once, before any thread samples (`bank.rows()` fills a module global)."""
    bank.rows()
    bank.draw = _recording_draw


# --- scripts of a built SFT file -------------------------------------------------------------------------------------


def scripts_of(rows_path: pathlib.Path, expect_sha: str | None = BUILD_SHA256) -> list[dict]:
    """Distinct (family, script) compile targets of judged train families, sorted."""
    data = rows_path.read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if expect_sha and got != expect_sha:
        raise SystemExit(f"{rows_path.name} is {got}, not build {expect_sha}")
    out: dict[tuple[str, str], dict] = {}
    for line in data.decode().splitlines():
        row = json.loads(line)
        if row.get("category") != "compile":
            continue
        family = halo_worlds.get(row["family_id"])
        script = row["messages"][-1]["content"]
        if family.split != "train" or not family.questions or "models.classify" not in script:
            continue
        prov = json.loads(row["provenance"])
        verify = prov.get("verify") or {}
        if not verify.get("passed"):
            raise SystemExit(f"{row['id']} is in the build without a passed verification")
        source = "teacher" if prov["kind"] == "1017-codemode" else "composed"
        qmap = (verify.get("question_map") or {}).get("map") if source == "teacher" else None
        out.setdefault((family.id, script), {"family_id": family.id, "script": script, "script_sha": sha(script), "source": source,
                                             "question_map": qmap, "built_row": row["id"]})
    return [out[k] for k in sorted(out)]


def scripts_of_composer() -> list[dict]:
    """The composed judged train families' scripts, written by the composer itself (``compose.script.script``), in
    scripts_of's order. No file is read: the composer regenerates the 108 composed scripts of the SFT build byte for
    byte (repro-builder, 2026-12-09), and no teacher script is run."""
    from halo_worlds.compose import script as compose_script

    out: dict[tuple[str, str], dict] = {}
    for family in compose.composed():
        if family.split != "train" or not family.questions:
            continue
        script = compose_script.script(family.plan)
        if "models.classify" not in script:
            continue
        out[(family.id, script)] = {"family_id": family.id, "script": script, "script_sha": sha(script), "source": "composed",
                                    "question_map": None, "built_row": "composer"}
    return [out[k] for k in sorted(out)]


def generator_candidates(family_id: str, seeds: list[int], capture: "Capture", override: dict | None = None) -> list[dict]:
    """Choice candidates straight from the generator, with no script: each world's own label record for the family's
    choice question (its text, drawn from the bank, and the generator's answer), asked in the spec's wording (the bank
    spec whose question is the family's) with the composer's unclear criterion. The record is the input field that
    holds the text, or else the world-table field that holds it (a ticket's body). Nothing is run; the request goes
    through the bridge's real adapter as every other row's does."""
    from halo_worlds.compose.script import UNCLEAR as UNCLEAR_TEXT

    family = halo_worlds.get(family_id)
    (qid, qdef), = [(k, q) for k, q in family.questions.items() if q["type"] == "choice"]
    (spec,) = [s for s in bank.SPECS.values() if s["question"] == qdef["question"]]
    options = list(qdef["options"]) + [UNCLEAR]
    criteria = {**{o: spec["options"][o] for o in qdef["options"]}, UNCLEAR: UNCLEAR_TEXT}
    for option, text in (override or {}).items():  # a recorded replacement for a criterion (generator-items.json)
        if option not in criteria or CATCH_ALL.search(text):
            raise SystemExit(f"{family_id}: criteria_override {option!r} is not an option or reads as a catch-all")
        criteria[option] = text
    question = {"type": "choice", "instructions": spec["question"], "criteria": criteria}
    out = []
    for seed in seeds:
        instance, draws = sample(family, seed)
        (lab,) = [x for x in instance.labels if x["question"] == qdef["question"]]
        keys = [k for k, v in instance.inputs.items() if v == lab["text"]]
        if not keys:  # the text is a row's field in the world (a ticket's body), not an input
            keys = sorted({k for rows in instance.world.tables.values() for row in rows for k, v in row.items() if v == lab["text"]})
        if len(keys) != 1:
            continue
        unsure = lab["answer"] == halo_worlds.UNSURE
        option = UNCLEAR if unsure else lab["answer"]
        label = LETTERS[options.index(option)]
        state = {keys[0]: lab["text"]}
        body, _ = capture.ask(state, qid, question, None)
        again, read = capture.ask(state, qid, question, label)
        if body != again or read["choice"] != option:
            raise AssertionError(f"{family_id} seed {seed}: the adapter read {read} for {label!r}")
        out.append({"family_id": family_id, "seed": seed, "script_sha": sha(f"generator|{family_id}|{qid}"), "source": "generator",
                    "qid": qid, "key": qid, "type": "choice", "unclear": unsure, "label": label, "option": option,
                    "options": options, "text": lab["text"], "messages": body["messages"],
                    "params": {k: v for k, v in body.items() if k != "messages"}, "draws": draws,
                    "request": {"state": state, "questions": {qid: question}}})  # fmt: skip
    return out


def pick_quota(candidates: list[dict], quota: dict[str, int], used: set[str], family_id: str = "?") -> list[dict]:
    """Per option, the first ``quota[option]`` candidates in seed order whose bank texts are not used yet."""
    chosen, got = [], collections.Counter()
    for c in sorted(candidates, key=lambda c: (c["seed"], c["qid"])):
        if got[c["option"]] < quota.get(c["option"], 0) and not any(k in used for k in text_keys(c)):
            chosen.append(c)
            got[c["option"]] += 1
            used.update(text_keys(c))
    short = {o: n - got[o] for o, n in quota.items() if got[o] < n}
    if short:
        raise SystemExit(f"{family_id}: the generator gave too few items for {short} ({len(candidates)} candidates)")
    return chosen


# --- one run, every question captured --------------------------------------------------------------------------------


class Capture:
    """The bridge's real judge adapter pointed at the bridge's fake server, one question at a time."""

    def __init__(self):
        from agentrun_bridge.openai import openai_run_judge
        from agentrun_bridge.testing import FakeOpenAI

        self.lock = threading.Lock()
        self.reply = "A"
        self.fake = FakeOpenAI(self._answer)
        self.fake.__enter__()
        self.judge = openai_run_judge(self.fake.base_url, MODEL, api_key="", extra_body=NODE_EXTRA_BODY, fallback="error")

    def _answer(self, body: dict) -> dict:
        # A first pass has no letter yet: "A" and "yes" both get mass, so a choice and a bool both parse.
        tokens = {self.reply: 0.97} if self.reply else {"A": 0.5, "yes": 0.5}
        return {"content": next(iter(tokens)), "logprobs": tokens}

    def close(self) -> None:
        self.fake.__exit__()

    def ask(self, state, qid: str, question: dict, label: str | None) -> tuple[dict, dict]:
        """(request body, the adapter's answer when the server says `label`). One POST, to chat/completions."""
        with self.lock:
            self.reply = label
            before = len(self.fake.calls)
            reply = self.judge({"state": state, "questions": {qid: question}})
            calls = self.fake.calls[before:]
            if len(calls) != 1 or calls[0][0] != "/v1/chat/completions":
                raise AssertionError(f"{qid}: expected one chat request, got {[path for path, _ in calls]}")
            return calls[0][1], reply["answers"][qid]


def run_one(entry: dict, seed: int, capture: Capture, *, texts: str = "train") -> dict:
    """Run one script of a train family on one item. `{passed, candidates, dropped}`; a candidate is one captured
    question. `texts` "train" takes a train seed (1017 bank texts); "eval" takes an eval seed (hand-written texts)."""
    from halo_env import backends, codemode_mode, equivalence, js_surface

    family = halo_worlds.get(entry["family_id"])
    if family.split != "train" or (texts == "train") != (seed < core.TRAIN_SEED_LIMIT):
        raise AssertionError(f"{family.id} seed {seed}: not a train family on a {texts}-text seed")
    instance, draws = sample(family, seed)
    world = backends.world_of(instance)
    asked: list[dict] = []
    run_node, oracle = equivalence.oracle_adapters(instance, family, asked, entry["question_map"], None)
    candidates: list[dict] = []
    dropped: collections.Counter = collections.Counter()

    def run_judge(request: dict) -> dict:
        start = len(asked)
        reply = oracle(request)
        seen = equivalence._flat(request.get("state"))
        for record, (qid, question) in zip(asked[start:], request["questions"].items(), strict=True):
            answer = reply["answers"][qid]
            flagged = [flag for flag in FLAGS if record.get(flag)]
            if flagged or record.get("key") is None:
                dropped["oracle:" + (flagged[0] if flagged else "no_key")] += 1
                continue
            row = equivalence._label(instance, family, record["key"], seen)
            unsure = row["answer"] == halo_worlds.UNSURE
            if question["type"] == "noul":
                if unsure:
                    dropped["bool_question_on_unclear_text"] += 1
                    continue
                label, option, options = ("yes" if answer["noul"] > 0.5 else "no"), None, ["yes", "no"]
            elif question["type"] == "choice":
                options = list(question["criteria"])
                if len(options) > len(LETTERS):
                    dropped["too_many_options"] += 1
                    continue
                if unsure and UNCLEAR not in options:
                    dropped["unclear_text_without_unclear_option"] += 1
                    continue
                option = answer["choice"]
                if unsure != (option == UNCLEAR):
                    dropped["clear_text_answered_unclear"] += 1
                    continue
                label = LETTERS[options.index(option)]
            else:
                dropped[f"type:{question['type']}"] += 1
                continue
            body, _ = capture.ask(request["state"], qid, question, None)
            again, read = capture.ask(request["state"], qid, question, label)
            if body != again:
                raise AssertionError(f"{family.id} seed {seed} {qid}: the request is not the same twice")
            if (read["choice"] != option) if option is not None else ((read["noul"] > 0.5) != (label == "yes")):
                raise AssertionError(f"{family.id} seed {seed} {qid}: the adapter read {read} for {label!r}")
            candidates.append({
                "family_id": family.id, "seed": seed, "script_sha": entry["script_sha"], "source": entry["source"], "qid": qid,
                "key": record["key"], "type": question["type"], "unclear": unsure, "label": label,
                "option": option if option is not None else label, "options": options, "text": row["text"],
                "messages": body["messages"], "params": {k: v for k, v in body.items() if k != "messages"},
                "draws": draws, "request": {"state": request["state"], "questions": {qid: question}},
            })  # fmt: skip
        return reply

    tools = [t.name for t in family.tools]
    host_tools = [t.name for t in js_surface.host_tools_for(family)]
    res = codemode_mode.run_script(entry["script"], instance.inputs, world, tools, run_judge, run_node=run_node, host_tools=host_tools)
    passed = res["status"] == "complete" and bool(instance.check(world, res.get("output")).passed)
    return {"passed": passed, "status": res["status"], "candidates": candidates if passed else [], "dropped": dropped}


def run_many(entries: list[dict], seeds: list[int], workers: int, *, texts: str = "train") -> tuple[list[dict], dict]:
    """Every (script, seed), in a fixed order whatever the thread timing."""
    listen()
    capture = Capture()
    jobs = [(entry, seed) for seed in seeds for entry in entries]
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(lambda job: run_one(job[0], job[1], capture, texts=texts), jobs))
    finally:
        capture.close()
    stats = {"runs": len(jobs), "runs_passed": sum(r["passed"] for r in results), "dropped": collections.Counter()}
    candidates = []
    for result in results:
        stats["dropped"].update(result["dropped"])
        candidates += result["candidates"]
    stats["dropped"] = dict(sorted(stats["dropped"].items()))
    return candidates, stats


# --- the mix ---------------------------------------------------------------------------------------------------------


def text_keys(candidate: dict) -> list[str]:
    return [f"{d['question']}|{d['label']}|{bank.norm(d['text'])}" for d in candidate["draws"]]


def gate(candidate: dict) -> None:
    """Train item, train seed, and every text it drew is a 1017 bank text."""
    family = halo_worlds.get(candidate["family_id"])
    assert family.split == "train", candidate["family_id"]
    assert 0 <= candidate["seed"] < core.TRAIN_SEED_LIMIT, candidate["seed"]
    assert candidate["draws"], f"{candidate['family_id']} seed {candidate['seed']}: no bank draw behind the text"
    for draw in candidate["draws"]:
        assert draw["source"] == "bank", f"{candidate['family_id']} seed {candidate['seed']}: hand-written text"


def pick(candidates: list[dict], unclear_n: int, clear_n: int) -> list[dict]:
    """Round-robin over bank questions (and, for clear texts, over their labels), no bank text twice."""
    used: set[str] = set()
    chosen: list[dict] = []
    ordered = sorted(candidates, key=lambda c: (c["seed"], c["family_id"], c["script_sha"], c["qid"]))
    for want_unclear, quota in ((True, unclear_n), (False, clear_n)):
        queues: dict[str, dict[str, collections.deque]] = {}
        for c in ordered:
            if c["unclear"] == want_unclear:
                queues.setdefault(c["draws"][0]["question"], {}).setdefault(c["option"], collections.deque()).append(c)
        turn = {question: 0 for question in queues}
        got = 0
        while got < quota and queues:
            progressed = False
            for question in sorted(queues):
                if got >= quota:
                    break
                labels = sorted(queues[question])
                for step in range(len(labels)):
                    queue = queues[question][labels[(turn[question] + step) % len(labels)]]
                    taken = None
                    while queue and taken is None:
                        c = queue.popleft()
                        if not any(key in used for key in text_keys(c)):
                            taken = c
                    if taken is not None:
                        turn[question] = (turn[question] + step + 1) % len(labels)
                        used.update(text_keys(taken))
                        chosen.append(taken)
                        got += 1
                        progressed = True
                        break
            if not progressed:
                break
    return chosen


def reordered(question: dict, options: list[str]) -> dict:
    """The same question with its criteria listed in `options` order."""
    assert sorted(options) == sorted(question["criteria"])
    return {**question, "criteria": {option: question["criteria"][option] for option in options}}


CATCH_ALL = re.compile(r"\b(anything else|none of|above|below|preceding|remaining)\b", re.I)


def with_unclear_at(options: list[str], position: int, rng: random.Random | None = None, after: frozenset = frozenset()) -> list[str]:
    """`options` with `unclear` at `position`; the others shuffled by `rng`, or in their own order without one.
    Options in `after` stay behind the other clear options: a catch-all ("Anything else") reads wrong listed first."""
    rest = [o for o in options if o != UNCLEAR and o not in after]
    if rng is not None:
        rng.shuffle(rest)
    rest += [o for o in options if o in after]
    return rest[:position] + [UNCLEAR] + rest[position:]


def catch_alls(question: dict) -> frozenset:
    """Options whose meaning refers to the other options, by its wording."""
    return frozenset(o for o, meaning in question["criteria"].items() if o != UNCLEAR and CATCH_ALL.search(meaning or ""))


def assign_orders(chosen: list[dict]) -> None:
    """Give every choice row an option order (`c["order"]`): within the rows of one option count, apart for unclear
    and clear texts, `unclear` takes each position in turn, so its position says nothing about the answer."""
    turn: collections.Counter = collections.Counter()
    for c in sorted(chosen, key=lambda c: sha(row_id(c), 64)):
        if c["type"] != "choice" or UNCLEAR not in c["options"]:
            c["order"] = list(c["options"])
            continue
        group = (len(c["options"]), c["unclear"])
        (question,) = c["request"]["questions"].values()
        c["order"] = with_unclear_at(c["options"], turn[group] % len(c["options"]), random.Random(sha(row_id(c), 64)), catch_alls(question))
        turn[group] += 1


def render(c: dict, capture: Capture) -> dict:
    """The candidate as sent with its assigned option order: request, letter, and the read-back check."""
    if c["type"] != "choice":
        return c
    (qid, question), = c["request"]["questions"].items()
    question = reordered(question, c["order"])
    label = LETTERS[c["order"].index(c["option"])]
    body, _ = capture.ask(c["request"]["state"], qid, question, None)
    again, read = capture.ask(c["request"]["state"], qid, question, label)
    assert body == again and read["choice"] == c["option"], row_id(c)
    params = {k: v for k, v in body.items() if k != "messages"}
    assert params == c["params"], row_id(c)
    return {**c, "script_options": c["options"], "options": list(c["order"]), "label": label, "messages": body["messages"]}


def row_id(c: dict) -> str:
    return f"judge/{c['source']}/{c['family_id']}/{c['script_sha']}/{c['seed']}/{c['qid']}"


def to_row(c: dict, prompt_version: str, teacher_model: str | None = "deepseek-ai/DeepSeek-V4.1-Flash-1017") -> dict:
    """The SFT row shape of the compile rows: `tools` and `provenance` are JSON strings."""
    provenance = {
        "kind": "judge-label", "label_by": ("halo_worlds generator label" if c["source"] == "generator"
                                             else "halo_worlds generator label, read by the verifier's oracle"),
        "text_by": bank.WRITERS[bank.writer()]["model"],
        "script_source": c["source"], "script_sha": c["script_sha"], "seed": c["seed"], "qid": c["qid"], "key": c["key"],
        "question_type": c["type"], "options": c["options"], "option": c["option"], "unclear": c["unclear"],
        "script_options": c.get("script_options", c["options"]),
        "bank": [{"question": d["question"], "label": d["label"], "text_sha256": sha(d["text"], 64)} for d in c["draws"]],
    }  # fmt: skip
    return {
        "id": row_id(c),
        "source": "oracle-label", "teacher_model": teacher_model, "category": "judge",
        "family_id": c["family_id"], "messages": [*c["messages"], {"role": "assistant", "content": c["label"]}],
        "tools": "null", "format": "judge-first-token", "prompt_version": prompt_version, "provenance": dumps(provenance),
    }  # fmt: skip


def spread(chosen: list[dict]) -> dict:
    """Where the unclear option sits among the letters, and how the answers spread."""
    position, answers, by_question = collections.Counter(), collections.Counter(), collections.Counter()
    for c in chosen:
        if c["type"] == "choice" and UNCLEAR in c["options"]:
            position[f"{LETTERS[c['options'].index(UNCLEAR)]} of {len(c['options'])}"] += 1
        answers[("unclear:" if c["unclear"] else "clear:") + c["label"]] += 1
        by_question[c["draws"][0]["question"] + (" unclear" if c["unclear"] else " clear")] += 1
    return {"unclear_option_position": dict(sorted(position.items())), "answer": dict(sorted(answers.items())),
            "by_bank_question": dict(sorted(by_question.items()))}  # fmt: skip


def build(args) -> int:
    if args.reproduce_record:  # the recorded rows' worlds draw the 1017 texts; nothing new trains on them
        os.environ[bank.REPRODUCE] = "1"
    else:  # training rows read the bank's texts: its writer's output must be allowed to train
        bank.require_trainable("judge_rows build")
    if args.scripts == "composer":
        if args.rows:
            raise SystemExit("--scripts composer reads no rows file: drop --rows")
        rows_path, entries = None, scripts_of_composer()
    else:
        if not args.rows:
            raise SystemExit("--scripts rows needs --rows")
        rows_path = pathlib.Path(args.rows)
        entries = scripts_of(rows_path, None if args.any_build else BUILD_SHA256)
    if args.limit_scripts:
        entries = entries[: args.limit_scripts]
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    candidates, stats = run_many(entries, seeds, args.workers)
    for c in candidates:
        gate(c)
    params = {dumps(c["params"]) for c in candidates}
    assert len(params) == 1, f"{len(params)} request shapes"
    unclear_n = args.rows_n // 3
    chosen = pick(candidates, unclear_n, args.rows_n - unclear_n)
    seen: set[str] = set()
    generator_picked: list[dict] = []
    if args.generator_items:
        spec_items = json.loads(pathlib.Path(args.generator_items).read_text())
        used = {k for c in chosen for k in text_keys(c)}
        capture_g = Capture()
        try:
            gseeds = seeds
            if "seeds" in spec_items:  # the generator items' own seed range, scanned in order (its own prereg amendment)
                gseeds = list(range(spec_items["seeds"]["start"], spec_items["seeds"]["start"] + spec_items["seeds"]["count"]))
                assert gseeds[-1] < core.TRAIN_SEED_LIMIT, gseeds[-1]
            for family_id, quota in sorted(spec_items["quota"].items()):
                gen = generator_candidates(family_id, gseeds, capture_g, spec_items.get("criteria_override", {}).get(family_id))
                for c in gen:
                    gate(c)
                picked = pick_quota(gen, quota, used, family_id)
                generator_picked += [{"family_id": c["family_id"], "option": c["option"], "seed": c["seed"]} for c in picked]
                chosen += picked
        finally:
            capture_g.close()
    for c in chosen:
        for key in text_keys(c):
            assert key not in seen, key
            seen.add(key)
    before = spread(chosen)
    assign_orders(chosen)
    capture = Capture()
    try:
        chosen = [render(c, capture) for c in chosen]
    finally:
        capture.close()
    adapter = WORK / "bridge" / "agentrun_bridge" / "openai.py"
    prompt_version = "bridge-judge-" + hashlib.sha256(adapter.read_bytes()).hexdigest()[:12]
    teacher_model = "deepseek-ai/DeepSeek-V4.1-Flash-1017" if args.scripts == "rows" else None
    rows = sorted((to_row(c, prompt_version, teacher_model) for c in chosen), key=lambda r: r["id"])
    assert len({r["id"] for r in rows}) == len(rows)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    body = "".join(dumps(r) + "\n" for r in rows)
    (out / "judge-labels.jsonl").write_text(body)
    n_unclear = sum(c["unclear"] for c in chosen)
    manifest = {
        "rows": len(rows), "unclear": n_unclear, "clear": len(rows) - n_unclear, "rows_sha256": hashlib.sha256(body.encode()).hexdigest(),
        "scripts_from": {**({"file": rows_path.name, "sha256": hashlib.sha256(rows_path.read_bytes()).hexdigest()} if rows_path
                            else {"composer": "halo_worlds.compose.script.script(family.plan); no file read"}),
                         **({"generator_items": json.loads(pathlib.Path(args.generator_items).read_text()),
                             "generator_items_picked": generator_picked} if args.generator_items else {}),
                         "scripts": len(entries), "teacher": sum(e["source"] == "teacher" for e in entries),
                         "composed": sum(e["source"] == "composed" for e in entries),
                         "families": len({e["family_id"] for e in entries})},
        "rows_by_script_source": dict(sorted(collections.Counter(c["source"] for c in chosen).items())),
        "families_in_rows": len({c["family_id"] for c in chosen}),
        "seeds": {"start": args.seed_start, "count": args.seeds, "limit": core.TRAIN_SEED_LIMIT},
        "request": {"adapter": "agentrun_bridge.openai.openai_run_judge", "adapter_sha256": hashlib.sha256(adapter.read_bytes()).hexdigest(),
                    "params": json.loads(next(iter(params))), "system": chosen[0]["messages"][0]["content"]},
        "worlds_fingerprint": judged_text_check.worlds_fingerprint(),  # the gate reads rows built from other worlds as stale
        "bank": {"file": bank.FILE, "writer": bank.writer(), "trainable": bank.WRITERS[bank.writer()]["train"], "sha256": {p.parent.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(bank.ROOT.glob(f"*/{bank.FILE}"))}},
        "candidates": len(candidates), "runs": stats, "spread": spread(chosen), "spread_in_script_order": before, "model_calls": 0,
        "catch_all_kept_after_clear_options": sum(bool(catch_alls(next(iter(c["request"]["questions"].values())))) for c in chosen if c["type"] == "choice"),
    }  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    print(json.dumps({k: manifest[k] for k in ("rows", "unclear", "clear", "rows_sha256", "candidates", "runs")}, sort_keys=True))
    print("script order:", json.dumps(before["unclear_option_position"]), json.dumps(before["answer"]))
    print("as built:", json.dumps(manifest["spread"]["unclear_option_position"]), json.dumps(manifest["spread"]["answer"]))
    gen_n = gen_unclear = 0
    if args.generator_items:
        quota = json.loads(pathlib.Path(args.generator_items).read_text())["quota"]
        gen_n = sum(sum(q.values()) for q in quota.values())
        gen_unclear = sum(q.get(UNCLEAR, 0) for q in quota.values())
    return 0 if len(rows) == args.rows_n + gen_n and n_unclear == unclear_n + gen_unclear else 1


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--rows", help="the built SFT messages.jsonl whose scripts are run (--scripts rows)")
    b.add_argument("--scripts", choices=("rows", "composer"), default="rows",
                   help="rows: the SFT file's compile scripts (the recorded build); composer: the composer's own scripts, no file read")
    b.add_argument("--generator_items", help="JSON {\"quota\": {family_id: {option: n}}}: choice items straight from the generator")
    b.add_argument("--out", required=True)
    b.add_argument("--rows_n", type=int, default=1200)
    b.add_argument("--seed_start", type=int, default=SEED_START)
    b.add_argument("--seeds", type=int, default=40)
    b.add_argument("--workers", type=int, default=16)
    b.add_argument("--limit_scripts", type=int, default=0, help="first N scripts only (a quick look)")
    b.add_argument("--any_build", action="store_true", help="skip the build sha check (tests)")
    b.add_argument("--reproduce_record", action="store_true",
                   help="allow an untrainable writer's bank (the 1017 bank): reproduces the recorded rows, which train nothing new")
    args = parser.parse_args(argv)
    return build(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
