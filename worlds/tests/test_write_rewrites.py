"""The shared 1017 rewrite writer (results/headroom/WRITER-MIX-DRAFT.md r2 sec. 1.2-1.5 at 7b45f382; STYLE-PRECHECK
2ebad82f uses it unchanged). 1017 is scripted here. Nothing is sent anywhere: every test runs with urlopen and socket
connects replaced by a guard that raises NetworkForbidden, a BaseException no writer code path can swallow.

Draft tests covered here: 4 (planted train_composed / dev / W0 fragment), 5 (axis draw), 6 (admission per class,
unreadable replies), 7 (Jaccard bar inclusive), 8 (served outputs next to the drafts change nothing), 9 (namespaces).
Tests 1-3 are the swap module's (writer_mix_rows.py), not the writer's."""
import hashlib
import itertools
import json
import os
import pathlib
import random
import shutil
import socket
import sys
import tempfile
import threading
import unittest
import urllib.request
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))

import judged_text_check as check  # noqa: E402
import write_rewrites as rw  # noqa: E402
import write_train_texts as wt  # noqa: E402
from halo_worlds import bank  # noqa: E402

REAL_SPEC_IDS = sorted(bank.SPECS)  # the registered questions, read before any test patches bank.SPECS

SPEC = {"id": "toy.kind", "about": "A shop.", "source": "a note", "question": "What is the note about?",
        "options": {"refund": "The customer wants their money back.", "swap": "The customer wants another item.",
                    "other": "Anything else."},
        "eval": {"refund": ("Hand-written refund text, please.",), "swap": ("Hand-written swap text.",), "other": ("Hand-written other.",)},
        "unclear": ((("refund", "swap"), "Hand-written unclear text here."),)}
JUDGED = "The parcel came late and the lid was cracked when we finally opened it today."  # a planted dev text
COMPOSED = "Our standing order of printer paper was billed twice in the same week again."  # a planted train_composed text
W0 = "The courier left the crate by the back gate without ringing anyone at all."  # a planted TG-SET W0 text
SIB = "The second invoice for the garden hoses arrived after we had already cancelled it."  # a planted transfer_sib text
DEV_ITEM = "Somebody from the warehouse phoned to say the pallet of tiles was dropped twice."  # a planted TG-SET dev (W2) text
BA4_DRAWN = "We booked the van for Tuesday but the depot gave our slot away to someone else."  # a bank text BA4 drew
BANK_ROWS = (
    {"question": "toy.kind", "intended": "refund", "between": None, "text": "Please send the money back for the broken lamp.",
     "brief": {"length": "one sentence", "voice": "polite", "detail": "gives no specifics"}},
    {"question": "toy.kind", "intended": "unclear", "between": ["refund", "swap"],
     "text": "The lamp is broken and I am not sure what I want done about it.",
     "brief": {"length": "one sentence", "voice": "worried", "detail": "gives no specifics"}},
    {"question": "toy.kind", "intended": "other", "between": None, "text": BA4_DRAWN,
     "brief": {"length": "one sentence", "voice": "dry", "detail": "names a specific day or date"}},
)


def source(key: str, text: str, intended: str = "refund", between=None, brief=None) -> dict:
    return {"key": key, "question": "toy.kind", "intended": intended, "between": between, "text": text,
            "brief": brief or {"length": "one sentence", "voice": "polite", "detail": "names a specific day or date"}}


CLEAR = source("item-c1", "I paid for the blue kettle and want the money returned to my card.")
AMBIG = source("item-u1", "The kettle leaks from the base and I am not sure what should happen next.", "unclear", ["refund", "swap"])


def sp_source(text: str, **kw) -> dict:
    return source(hashlib.sha256(text.encode()).hexdigest(), text, **kw)


class NetworkForbidden(BaseException):
    """Raised by every network entry point during the tests."""


def _no_network(*a, **k):
    raise NetworkForbidden("a test tried to reach the network")


def reply(content: str, model: str = rw.TEACHER) -> dict:
    return {"model": model, "choices": [{"message": {"content": content}, "finish_reason": "stop"}], "usage": {"completion_tokens": 5}}


class Broker:
    """A scripted 1017 behind the 9421 broker.

    ``rewrites``: source text -> the write replies, in order (a str is wrapped as {"text": ...}; a ("raw", s) tuple is
    sent as is). Past the list, or for an unlisted source, a fresh text is made up. ``blind``: text -> answer (or
    ("raw", s)), default ``blind_default``. ``pair``: (text, first option) -> "yes" / "no" / ("raw", s), default "no"."""

    def __init__(self, rewrites=None, blind=None, pair=None, blind_default="refund", model=rw.TEACHER, fail=None):
        self.rewrites = {k: iter(v) for k, v in (rewrites or {}).items()}
        self.blind, self.pair, self.blind_default, self.model, self.fail = blind or {}, pair or {}, blind_default, model, fail
        self.bodies = []
        self.lock = threading.Lock()
        self.made = itertools.count()

    def __call__(self, base_url, body, timeout):
        with self.lock:
            self.bodies.append(body)
            if self.fail:
                raise self.fail
            user = body["messages"][0]["content"]
            if "Rewrite the message below" in user:
                src = user.split("\nMessage:\n", 1)[1]
                got = next(self.rewrites.get(src, iter(())), None)
                if got is None:
                    got = f"Made up rewrite {next(self.made)}: the order is not right and somebody should look at it soon."
                content = got[1] if isinstance(got, tuple) else json.dumps({"text": got})
            elif rw.PAIR_QUESTION in user:
                text = user.split("Text:\n", 1)[1].split("\n\n", 1)[0]
                first = next(o for o, c in SPEC["options"].items() if f"Answer a: {c.rstrip('.')}." in user)
                got = self.pair.get((text, first), "no")
                content = got[1] if isinstance(got, tuple) else json.dumps({"answer": got})
            else:
                text = user.split("Text:\n", 1)[1].split("\n\n", 1)[0]
                got = self.blind.get(text, self.blind_default)
                content = got[1] if isinstance(got, tuple) else json.dumps({"answer": got})
            return reply(content, self.model)

    def kinds(self):
        out = []
        for b in self.bodies:
            user = b["messages"][0]["content"]
            out.append("write" if "Rewrite the message below" in user else "pair" if rw.PAIR_QUESTION in user else "blind")
        return out


class Guarded(unittest.TestCase):
    """Every test: no network, no sleeping, no printing; the toy question registered; bank.ROOT in a temp folder."""

    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="rw-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.root = self.tmp / "banks"
        (self.root / "toy").mkdir(parents=True)
        self.shared = "".join(json.dumps(r, sort_keys=True) + "\n" for r in BANK_ROWS)
        (self.root / "toy" / bank.FILE).write_text(self.shared)
        judged = {f: {"fam.dev/kind"} for f in check.fragments(JUDGED, run_words=check.BANK_RUN_WORDS, run_real_words=check.BANK_RUN_REAL_WORDS)}
        for p in (mock.patch.object(urllib.request, "urlopen", _no_network), mock.patch.object(socket.socket, "connect", _no_network),
                  mock.patch.object(socket, "create_connection", _no_network), mock.patch.object(rw.time, "sleep", lambda s: None),
                  mock.patch.object(bank, "ROOT", self.root), mock.patch.object(bank, "SPECS", {"toy.kind": SPEC}),
                  mock.patch.object(bank, "_ROWS", None), mock.patch.object(check, "judged_for_bank", lambda: judged),
                  mock.patch("builtins.print"), mock.patch.object(rw, "SP_OUT_DIR", self.tmp / "results" / "style-precheck")):
            p.start()
            self.addCleanup(p.stop)

    def read_config(self, ns="writer-mix-v1", folder=None, items=None, ba4=True, mutate=lambda cfg: cfg):
        """TG-SET-shaped items (all four slices, as the real file has), BA4's rows and judge-labels, and a config naming
        them. The module's pins are patched to these files' sha256s and counts."""
        folder = folder or self.tmp
        sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
        items = items if items is not None else [
            {"id": "transfer/1", "slice": "transfer", "text": W0, "request": {"state": {"message": "Hi there. " + W0}, "questions": {}}},
            {"id": "transfer_sib/1", "slice": "transfer_sib", "text": SIB, "request": {"state": {"message": SIB}, "questions": {}}},
            {"id": "train_composed/1", "slice": "train_composed",
             "request": {"state": {"inbox": [{"from": "Ann Lee", "body": COMPOSED}], "count": 3}, "questions": {}}},
            {"id": "dev/1", "slice": "dev", "request": {"state": {"message": DEV_ITEM}, "questions": {}}}]
        fi, fr, fl = folder / "tg-items.jsonl", folder / "ba4.rows.jsonl", folder / "judge-labels.jsonl"
        fi.write_text("".join(json.dumps(i) + "\n" for i in items))
        fr.write_text(json.dumps({"id": "ba4-1", "kind": "item"}) + "\n" + json.dumps({"id": "ret-1", "kind": "retention"}) + "\n")

        def label(row_id, text):
            prov = {"bank": [{"text_sha256": hashlib.sha256(text.encode()).hexdigest(), "question": "toy.kind"}]}
            return json.dumps({"id": row_id, "provenance": json.dumps(prov)}) + "\n"

        fl.write_text(label("ba4-1", BA4_DRAWN) + label("other-9", BANK_ROWS[0]["text"]))
        counts = {}
        for i in items:
            counts[i["slice"]] = counts.get(i["slice"], 0) + 1
        pins = {"items": {"sha256": sha(fi), "counts": counts}, "ba4_rows": {"sha256": sha(fr)},
                "judge_labels": {"sha256": sha(fl)}, "ba4_drawn_texts": 1}
        p = mock.patch.object(rw, "READ_PINS", pins)
        p.start()
        self.addCleanup(p.stop)
        cfg = {"namespace": ns, "items": {"path": str(fi), "sha256": sha(fi)}}
        if ba4 and ns == "style-precheck-v1":
            cfg |= {"ba4_rows": {"path": str(fr), "sha256": sha(fr)}, "judge_labels": {"path": str(fl), "sha256": sha(fl)}}
        cfg = mutate(cfg)
        fc = folder / f"read-config-{ns}.json"
        fc.write_text(json.dumps(cfg, indent=1, sort_keys=True) + "\n")
        return fc, sha(fc)

    def files(self, sources, ns="writer-mix-v1", folder=None):
        folder = folder or self.tmp
        sf = folder / "sources.json"
        sf.write_text(json.dumps({"namespace": ns, "sources": list(sources)}, indent=1, sort_keys=True) + "\n")
        fc, fc_sha = self.read_config(ns, folder)
        sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
        return ["--namespace", ns, "--sources", str(sf), "--sources-sha", sha(sf)], ["--read-config", str(fc), "--read-config-sha", fc_sha]

    def run_cli(self, broker, sources, ns="writer-mix-v1", extra=(), drafts=None, expect_rc=0):
        src, rs = self.files(sources, ns)
        drafts = drafts or self.tmp / "drafts.jsonl"
        with mock.patch.object(rw, "http_post", broker):
            rc = rw.main(["run", *src, *rs, "--drafts", str(drafts), "--jobs", "1", *extra])
        self.assertEqual(rc, expect_rc)
        return self.outputs(ns), self.logged(drafts)

    def outputs(self, ns="writer-mix-v1"):
        if ns not in rw.OUT_FILES:  # style-precheck has no banks file; its --out files are read by its own tests
            return [], None
        out = self.root / "toy" / rw.OUT_FILES[ns]  # writer-mix's banks file
        rows = [json.loads(x) for x in out.read_text().splitlines()] if out.exists() else []
        st = out.with_suffix(".stats.json")
        return rows, (json.loads(st.read_text()) if st.exists() else None)

    @staticmethod
    def logged(drafts):
        return [json.loads(x) for x in drafts.read_text().splitlines()] if drafts.exists() else []

    def job(self, src, broker, ns="writer-mix-v1", round_no=0, read_texts=(COMPOSED, W0), seen=frozenset(), cap=100):
        client = rw.Client(rw.BROKER, cap, 10)
        filters = rw.Filters({"toy.kind": SPEC}, list(read_texts))
        with mock.patch.object(rw, "http_post", broker):
            return rw.rewrite_job(src, SPEC, ns, round_no, client=client, filters=filters, seen=seen)


# ----------------------------------------------------------------------------------------------- the network guard

class FailClosed(Guarded):
    def test_an_unstubbed_call_reaches_the_guard_and_is_not_swallowed(self):
        with self.assertRaises(NetworkForbidden):
            rw.http_post(rw.BROKER, {"model": rw.TEACHER}, 1)
        with self.assertRaises(NetworkForbidden):  # not retried, not recorded as a failed write
            rw.rewrite_job(CLEAR, SPEC, "writer-mix-v1", 0, client=rw.Client(rw.BROKER, 10, 1),
                           filters=rw.Filters({"toy.kind": SPEC}, []))

    def test_a_run_with_no_stub_fails_closed(self):
        src, rs = self.files([CLEAR])
        with self.assertRaises(NetworkForbidden):
            rw.main(["run", *src, *rs, "--drafts", str(self.tmp / "d.jsonl"), "--jobs", "1"])

    def test_no_key_is_sent_even_when_openai_api_key_is_set(self):
        seen = []

        class Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return json.dumps(reply("{}")).encode()

        def urlopen(req, timeout):
            seen.append(req)
            return Resp()

        with mock.patch.object(urllib.request, "urlopen", urlopen), mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-not-real"}):
            rw.http_post(rw.BROKER, {"model": rw.TEACHER}, 1)
        self.assertEqual(seen[0].full_url, rw.BROKER + "/chat/completions")
        self.assertIsNone(seen[0].get_header("Authorization"))


# ----------------------------------------------------------------------------------------------- draft test 5: axes

def pinned_draw(ns: str, key: str, round_no: int, brief: dict):
    """The draw as the draft states it, written out here independently of the module."""
    rng = random.Random(f"{ns}|{key}|{round_no}")
    seed = rng.randrange(1, 2**31)
    redraws = 0
    while True:
        axes = {"length": rng.choice(wt.LENGTHS), "voice": rng.choice(wt.VOICES), "detail": rng.choice(
            ("starts with a bit of background", "includes one irrelevant aside", "refers to something that happened earlier", "gives no specifics"))}
        differs = [k for k in ("length", "voice", "detail") if axes[k] != brief[k]]
        if len(differs) >= 2:
            break
        redraws += 1
    axes["register"] = rng.choice(("plain everyday wording", "very informal, like a quick text message", "stiff and bureaucratic",
                                   "workplace shorthand", "long-winded, with run-on sentences"))
    return seed, axes, differs, redraws


class Axes(Guarded):
    def test_the_axis_values_are_the_drafts(self):
        self.assertEqual(rw.LENGTHS, wt.LENGTHS)
        self.assertEqual(rw.VOICES, wt.VOICES)
        self.assertEqual(rw.DETAILS, ("starts with a bit of background", "includes one irrelevant aside",
                                      "refers to something that happened earlier", "gives no specifics"))
        self.assertTrue(set(rw.DETAILS) < set(wt.DETAILS))
        self.assertEqual(rw.REGISTERS, ("plain everyday wording", "very informal, like a quick text message", "stiff and bureaucratic",
                                        "workplace shorthand", "long-winded, with run-on sentences"))

    def test_every_draw_differs_from_the_source_brief_on_two_or_more_axes(self):
        briefs = [{"length": l, "voice": v, "detail": d} for l in wt.LENGTHS for v in ("polite", "curt") for d in wt.DETAILS]
        for ns in rw.NAMESPACES:
            for i, brief in enumerate(briefs):
                for round_no in range(3):
                    d = rw.draw(ns, source(f"k{i}", "x" * 20, brief=brief), round_no)
                    got = [k for k in ("length", "voice", "detail") if d["axes"][k] != brief[k]]
                    self.assertGreaterEqual(len(got), 2, (ns, brief, round_no))
                    self.assertEqual(d["differs"], got)
                    self.assertIn(d["axes"]["length"], wt.LENGTHS)
                    self.assertIn(d["axes"]["voice"], wt.VOICES)
                    self.assertIn(d["axes"]["detail"], rw.DETAILS)
                    self.assertIn(d["axes"]["register"], rw.REGISTERS)

    def test_the_draw_is_replayable_and_is_the_pinned_sequence(self):
        brief = CLEAR["brief"]
        for ns, key, r in (("writer-mix-v1", "item-c1", 0), ("writer-mix-v1", "item-c1", 3), ("style-precheck-v1", "ab" * 32, 1)):
            want = pinned_draw(ns, key, r, brief)
            got = rw.draw(ns, {**CLEAR, "key": key}, r)
            self.assertEqual(got, rw.draw(ns, {**CLEAR, "key": key}, r))
            self.assertEqual((got["seed"], got["axes"], got["differs"], got["redraws"]), want)

    def test_a_draw_too_close_to_the_brief_is_redrawn(self):
        rng = random.Random("writer-mix-v1|item-c1|0")
        rng.randrange(1, 2**31)
        first = {"length": rng.choice(wt.LENGTHS), "voice": rng.choice(wt.VOICES), "detail": rng.choice(rw.DETAILS)}
        got = rw.draw("writer-mix-v1", {**CLEAR, "brief": first}, 0)
        self.assertGreaterEqual(got["redraws"], 1)
        self.assertGreaterEqual(sum(got["axes"][k] != first[k] for k in first), 2)

    def test_rounds_and_keys_draw_differently(self):
        a = rw.draw("writer-mix-v1", CLEAR, 0)
        self.assertNotEqual(a["seed"], rw.draw("writer-mix-v1", CLEAR, 1)["seed"])
        self.assertNotEqual(a["seed"], rw.draw("writer-mix-v1", {**CLEAR, "key": "item-c2"}, 0)["seed"])

    def test_the_job_records_the_draw(self):
        e = self.job(CLEAR, Broker())
        d = rw.draw("writer-mix-v1", CLEAR, 0)
        self.assertEqual((e["seed"], e["axes"], e["differs"], e["redraws"]), (d["seed"], d["axes"], d["differs"], d["redraws"]))
        self.assertEqual(e["job"], "writer-mix-v1|item-c1|0")


# ----------------------------------------------------------------------------------------------- the requests

class Requests(Guarded):
    def test_the_instruction_is_pinned_verbatim(self):
        self.assertEqual(rw.INSTRUCTION, 'Rewrite the message below so it says the same things and leaves the same things unsaid, in a '
                                         'different style: length {length}; voice {voice}; register {register}; {detail}. Do not add or '
                                         'remove any fact that bears on the question. Reply as JSON: {"text": ...}.')

    def test_the_prompt_carries_only_the_source_text_question_options_and_axes(self):
        axes = {"length": "two sentences", "voice": "dry", "detail": "gives no specifics", "register": "workplace shorthand"}
        want = ("Question: What is the note about?\nAnswers:\n- refund: The customer wants their money back.\n"
                "- swap: The customer wants another item.\n- other: Anything else.\n\n"
                "Rewrite the message below so it says the same things and leaves the same things unsaid, in a different style: "
                "length two sentences; voice dry; register workplace shorthand; gives no specifics. Do not add or remove any fact "
                'that bears on the question. Reply as JSON: {"text": ...}.\n\nMessage:\n' + CLEAR["text"])
        self.assertEqual(rw.write_prompt(SPEC, CLEAR["text"], axes), want)
        for t in bank.eval_texts(SPEC):
            self.assertNotIn(t, want)

    def test_each_call_kind_has_the_ruled_thinking_mode_on_the_jobs_seed(self):
        """Lead ruling 12-06: write thinking off; blind exactly the bank writer's blind call (write_train_texts.chat,
        thinking at its default, no chat_template_kwargs); pair check thinking off, T0, max 64, as HA."""
        broker = Broker(blind_default="unclear")
        e = self.job(AMBIG, broker)
        self.assertEqual(broker.kinds(), ["write", "blind", "pair", "pair"])
        write, blind, ab, ba = broker.bodies
        seed = e["seed"]
        self.assertEqual(write, {"model": rw.TEACHER, "messages": [{"role": "user", "content": rw.write_prompt(SPEC, AMBIG["text"], e["axes"])}],
                                 "temperature": 1.0, "max_tokens": rw.WRITE_MAX_TOKENS, "seed": seed, "chat_template_kwargs": {"thinking": False}})
        self.assertEqual(blind, {"model": rw.TEACHER, "messages": [{"role": "user", "content": wt.blind_prompt(SPEC["question"], SPEC["options"], e["text"])}],
                                 "temperature": 0.0, "max_tokens": 6000, "seed": seed})
        self.assertNotIn("chat_template_kwargs", blind)
        for body, (first, second) in ((ab, ("refund", "swap")), (ba, ("swap", "refund"))):
            self.assertEqual(body, {"model": rw.TEACHER, "messages": [{"role": "user", "content": rw.pair_prompt(SPEC, e["text"], first, second)}],
                                    "temperature": 0.0, "max_tokens": 64, "seed": seed, "chat_template_kwargs": {"thinking": False}})
        self.assertEqual(rw.NO_THINK, {"chat_template_kwargs": {"thinking": False}})
        self.assertEqual(e["thinking"], {"write": "off", "blind": "default", "pair": "off"})
        self.assertEqual(e["prompt_hash"], hashlib.sha256(rw.write_prompt(SPEC, AMBIG["text"], e["axes"]).encode()).hexdigest()[:16])
        self.assertEqual(e["source_sha256"], hashlib.sha256(AMBIG["text"].encode()).hexdigest())
        self.assertEqual(e["calls"], 4)

    def test_the_blind_body_is_the_bank_writers_blind_body(self):
        broker = Broker()
        e = self.job(CLEAR, broker)
        sent = []

        class Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return json.dumps(reply(json.dumps({"answer": "refund"}))).encode()

        def urlopen(req, timeout):
            sent.append(json.loads(req.data))
            return Resp()

        args = mock.Mock(model=rw.TEACHER, base_url=rw.BROKER, timeout=10)
        with mock.patch.object(wt.urllib.request, "urlopen", urlopen):  # a fake, not the network
            wt.blind(args, SPEC, e["text"], e["seed"])
        self.assertEqual(broker.bodies[1], sent[0])
        self.assertEqual(e["thinking"], {"write": "off", "blind": "default", "pair": "off"})

    def test_a_clear_job_makes_two_calls_and_a_filtered_one_makes_one(self):
        broker = Broker()
        self.assertEqual(self.job(CLEAR, broker)["calls"], 2)
        self.assertEqual(broker.kinds(), ["write", "blind"])
        broker = Broker(rewrites={CLEAR["text"]: [BANK_ROWS[0]["text"]]})
        e = self.job(CLEAR, broker)
        self.assertEqual((e["filtered"], e["calls"], broker.kinds()), ("duplicate", 1, ["write"]))

    def test_the_target_is_1017_on_the_broker_only(self):
        src, rs = self.files([CLEAR])
        for extra in (["--model", "deepseek-ai/DeepSeek-V4.1-Flash"], ["--base_url", "http://127.0.0.1:9422/v1"],
                      ["--base_url", "https://api.example.com/v1"]):
            broker = Broker()
            with mock.patch.object(rw, "http_post", broker), self.assertRaises(rw.Refused):
                rw.main(["run", *src, *rs, "--drafts", str(self.tmp / "d.jsonl"), *extra])
            self.assertEqual(broker.bodies, [])

    def test_a_reply_from_another_model_stops_the_run(self):
        src, rs = self.files([CLEAR, {**CLEAR, "key": "item-c2"}])
        broker = Broker(model="Qwen/Qwen3.8-27B")
        with mock.patch.object(rw, "http_post", broker), self.assertRaises(rw.Refused):
            rw.main(["run", *src, *rs, "--drafts", str(self.tmp / "d.jsonl"), "--jobs", "1"])
        self.assertEqual(len(broker.bodies), 1)
        self.assertEqual(self.logged(self.tmp / "d.jsonl"), [])


# ----------------------------------------------------------------------------------------------- draft test 6: admission

class Admission(Guarded):
    def decide(self, src, broker):
        e = self.job(src, broker)
        admitted, decisions = rw.admit([e])
        self.assertEqual(len(decisions), 1)
        return e, admitted, decisions[0]

    def test_clear_is_admitted_iff_the_blind_answer_is_the_label(self):
        t = "We got charged for a kettle that never came, so put the cash back on the card."
        for blind, want in (("refund", "admitted"), ("swap", "blind_not_label"), ("unclear", "blind_not_label"),
                            ("other", "blind_not_label"), (("raw", "no idea"), "blind_unreadable"), (("raw", '{"answer": 3}'), "blind_unreadable")):
            e, admitted, d = self.decide(CLEAR, Broker(rewrites={CLEAR["text"]: [t]}, blind={t: blind}))
            self.assertEqual(d["reason"], want, blind)
            self.assertEqual(d["admitted"], want == "admitted")
            self.assertEqual(len(admitted), int(want == "admitted"))
            self.assertIsNone(e["pair_check"])

    def test_ambiguous_needs_blind_unclear_and_no_in_both_orders(self):
        t = "That kettle drips from underneath now and I have not decided what I want."
        cases = (
            ({}, "unclear", "admitted"),
            ({(t, "refund"): "yes"}, "unclear", "pair_not_no"),
            ({(t, "swap"): "yes"}, "unclear", "pair_not_no"),
            ({(t, "swap"): ("raw", "maybe")}, "unclear", "pair_not_no"),
            ({(t, "refund"): ("raw", "")}, "unclear", "pair_not_no"),
            ({}, "refund", "blind_not_unclear"),
            ({}, "swap", "blind_not_unclear"),
            ({}, ("raw", "not json"), "blind_unreadable"),
        )
        for pair, blind, want in cases:
            broker = Broker(rewrites={AMBIG["text"]: [t]}, blind={t: blind}, pair=pair)
            e, admitted, d = self.decide(AMBIG, broker)
            self.assertEqual(d["reason"], want, (pair, blind))
            self.assertEqual(len(admitted), int(want == "admitted"))
            if want in ("blind_not_unclear", "blind_unreadable"):
                self.assertNotIn("pair", broker.kinds())  # a definite or unreadable blind answer is never pair-checked
            else:
                self.assertEqual(broker.kinds().count("pair"), 2)

    def test_an_unreadable_write_is_a_failed_candidate(self):
        for raw in ("not json", '{"words": "x"}', '["a list"]', json.dumps({"text": "short"}), json.dumps({"text": "a {brace} text here"})):
            broker = Broker(rewrites={CLEAR["text"]: [("raw", raw)]})
            e, admitted, d = self.decide(CLEAR, broker)
            self.assertEqual(d["reason"], "write_failed", raw)
            self.assertEqual(broker.kinds(), ["write"])
            self.assertEqual(admitted, [])

    def test_the_admitted_row_carries_its_provenance(self):
        t = "Money back on the card for the kettle please, it never turned up at all."
        e, admitted, d = self.decide(CLEAR, Broker(rewrites={CLEAR["text"]: [t]}))
        row = admitted[0]
        self.assertEqual(row["text"], t)
        self.assertEqual(row["key"], "item-c1")
        self.assertEqual(row["source_sha256"], hashlib.sha256(CLEAR["text"].encode()).hexdigest())
        self.assertEqual((row["axes"], row["differs"], row["jaccard"], row["seed"]), (e["axes"], e["differs"], e["jaccard"], e["seed"]))
        self.assertEqual((row["version"], row["model"], row["intended"]), ("writer-mix-v1", rw.TEACHER, "refund"))

    def test_admit_replays_in_round_and_key_order_and_drops_a_later_duplicate(self):
        t = "Same words from two jobs: the kettle never arrived and I want my money back now."
        b = {**CLEAR, "key": "item-c0", "text": "Kettle order 77 never came, refund the card used for it."}
        e1 = self.job(CLEAR, Broker(rewrites={CLEAR["text"]: [t]}))
        e2 = self.job(b, Broker(rewrites={b["text"]: [t]}))
        for order in ([e1, e2], [e2, e1]):
            admitted, decisions = rw.admit(order)
            self.assertEqual([(d["key"], d["reason"]) for d in decisions], [("item-c0", "admitted"), ("item-c1", "duplicate")])
            self.assertEqual([r["key"] for r in admitted], ["item-c0"])

    def test_admission_uses_the_recorded_replies_only(self):
        t = "Refund the card for the kettle, it was never delivered to the house."
        e = self.job(CLEAR, Broker(rewrites={CLEAR["text"]: [t]}))
        flipped = json.loads(json.dumps(e))
        flipped["blind"]["answer"] = "swap"
        self.assertEqual(rw.admit([flipped])[1][0]["reason"], "blind_not_label")
        with mock.patch.object(check, "judged_for_bank", _no_network), mock.patch.object(bank, "rows", _no_network):
            self.assertEqual(rw.admit([e])[1][0]["reason"], "admitted")  # admit reads no bank, no judged set, no network


# ----------------------------------------------------------------------------------------------- draft tests 4 and 7: filters

class Filters(Guarded):
    def reason(self, text, src=CLEAR, seen=frozenset()):
        e = self.job(src, Broker(rewrites={src["text"]: [text]}), seen=seen)
        return e["filtered"], e

    def test_a_candidate_sharing_a_fragment_with_a_planted_read_text_is_refused(self):
        cases = (
            ("We were told the lid was cracked when we finally opened it, so refund us.", "shared_with_judged"),  # dev, six-word run
            ("Refund please. The parcel came late and the lid was cracked when we finally opened it today.", "shared_with_judged"),
            ("Refund us, since the paper was billed twice in the same week again.", "shared_with_read_set"),  # train_composed run
            ("I want a refund. The courier left the crate by the back gate without ringing anyone at all.", "shared_with_read_set"),  # W0 sentence
            ("Refund us: the crate by the back door was left, nobody rang.", None),  # five words shared with W0, not six
        )
        for text, want in cases:
            self.assertEqual(self.reason(text)[0], want, text)

    def test_the_read_set_is_the_file_given(self):
        text = "Refund us, since the paper was billed twice in the same week again."
        e = self.job(CLEAR, Broker(rewrites={CLEAR["text"]: [text]}), read_texts=(W0,))
        self.assertIsNone(e["filtered"])

    def test_duplicates_and_hand_written_texts_are_refused(self):
        self.assertEqual(self.reason(BANK_ROWS[0]["text"])[0], "duplicate")
        self.assertEqual(self.reason("PLEASE send the money back for the broken lamp!")[0], "duplicate")  # bank.norm
        kept = "An earlier kept rewrite about a kettle that never came to us."
        self.assertEqual(self.reason(kept, seen=frozenset({bank.norm(kept)}))[0], "duplicate")
        self.assertEqual(self.reason("Hand-written refund text, please.")[0], "hand_written")
        self.assertEqual(self.reason("Well. Hand-written refund text, please. Thanks for that.")[0], "hand_written")

    def test_the_jaccard_bar_is_0_30_inclusive(self):
        words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november".split()
        src = {**CLEAR, "text": " ".join(words[:7]) + "."}  # 3 shingles
        at = " ".join(words[:14]) + "."  # 10 shingles, 3 shared: 0.30
        over = " ".join(words[:13]) + "."  # 9 shingles, 3 shared: 0.333
        under = " ".join(words[:15] + ["oscar"]) + "."
        self.assertEqual(rw.JACCARD_MAX, 0.30)
        f, e = self.reason(at, src)
        self.assertEqual((f, e["jaccard"]), (None, 0.3))
        f, e = self.reason(over, src)
        self.assertEqual(f, "too_close")
        self.assertAlmostEqual(e["jaccard"], 3 / 9)
        self.assertIsNone(self.reason(under, src)[0])

    def test_a_rewrite_equal_to_its_source_up_to_norm_is_too_close_even_when_short(self):
        src = {**CLEAR, "text": "Refund the kettle now."}
        f, e = self.reason("refund the KETTLE, now!", src)
        self.assertEqual((f, e["jaccard"]), ("too_close", 1.0))  # decontam: a text under five words is one shingle
        self.assertIsNone(self.reason("Money back for it, please.", src)[0])

    def test_the_jaccard_is_decontams_5_shingle_score(self):
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "halo_env"))
        from halo_env import decontam
        t = "I paid for the blue kettle and want the money returned to my card today."
        f, e = self.reason(t)
        self.assertEqual(e["jaccard"], decontam.shingle_jaccard(t, CLEAR["text"], n=5))
        self.assertGreater(e["jaccard"], 0.30)
        self.assertEqual(f, "too_close")


# ----------------------------------------------------------------------------------------------- draft test 8: replies alone

class RepliesAlone(Guarded):
    def test_planted_served_outputs_next_to_the_drafts_change_no_decision(self):
        sources = [CLEAR, AMBIG, {**CLEAR, "key": "item-c2", "text": "The toaster never arrived so return the money to me."}]
        broker = Broker(blind={}, blind_default="refund")
        (rows_a, stats_a), logged = self.run_cli(broker, sources, expect_rc=4)
        out = self.root / "toy" / rw.OUT_FILES["writer-mix-v1"]
        before = (out.read_bytes(), out.with_suffix(".stats.json").read_bytes())
        planted = self.tmp / "planted"
        planted.mkdir()
        shutil.copy(self.tmp / "drafts.jsonl", planted / "drafts.jsonl")
        verdict = {s["key"]: ("unclear" if s["intended"] != "unclear" else "refund") for s in sources}
        for name in ("dose3_served.jsonl", "ba4_outputs.jsonl", "predictions.jsonl", "served_outputs.json"):
            (planted / name).write_text("".join(json.dumps({"key": k, "id": k, "answer": v, "admitted": True}) + "\n" for k, v in verdict.items()))
        out.unlink()
        out.with_suffix(".stats.json").unlink()
        src, _ = self.files(sources)
        self.assertEqual(rw.main(["admit", *src, "--drafts", str(planted / "drafts.jsonl")]), 0)
        self.assertEqual((out.read_bytes(), out.with_suffix(".stats.json").read_bytes()), before)
        quiet = Broker(fail=NetworkForbidden("a resumed run must send nothing here"))
        _, rs = self.files(sources)
        with mock.patch.object(rw, "http_post", quiet):
            self.assertEqual(rw.main(["run", *src, *rs, "--drafts", str(planted / "drafts.jsonl"), "--jobs", "1"]), 4)
        self.assertEqual(quiet.bodies, [])
        self.assertEqual((out.read_bytes(), out.with_suffix(".stats.json").read_bytes()), before)


# ----------------------------------------------------------------------------------------------- draft test 9: namespaces

class Namespaces(Guarded):
    def test_the_two_namespaces_and_their_seed_strings(self):
        self.assertEqual(rw.NAMESPACES, ("writer-mix-v1", "style-precheck-v1"))
        self.assertEqual(rw.seed_string("writer-mix-v1", "item-c1", 2), "writer-mix-v1|item-c1|2")
        others = ("hard-ambig-v1", "hard-clear-v1")
        for ns in rw.NAMESPACES:
            self.assertNotIn(ns, others)
            self.assertNotIn(".", ns)  # a bank seed starts with a question id, which always has a dot
        self.assertTrue(REAL_SPEC_IDS and all("." in q for q in REAL_SPEC_IDS))
        for q in REAL_SPEC_IDS:
            for ns in (*rw.NAMESPACES, *others):
                self.assertFalse(f"{q}|".startswith(f"{ns}|"), (q, ns))

    def test_the_namespaces_draw_apart_and_an_unknown_one_is_refused(self):
        key = hashlib.sha256(CLEAR["text"].encode()).hexdigest()
        a = rw.draw("writer-mix-v1", {**CLEAR, "key": key}, 0)
        b = rw.draw("style-precheck-v1", {**CLEAR, "key": key}, 0)
        self.assertNotEqual(a["seed"], b["seed"])
        for ns in ("hard-ambig-v1", "hard-clear-v1", "writer-mix-v2", ""):
            with self.assertRaises(rw.Refused):
                rw.draw(ns, CLEAR, 0)

    def test_style_precheck_keys_are_text_sha256(self):
        ok = sp_source(CLEAR["text"])
        rw.check_source("style-precheck-v1", ok, SPEC)
        with self.assertRaises(rw.Refused):
            rw.check_source("style-precheck-v1", {**ok, "key": "item-c1"}, SPEC)
        rw.check_source("writer-mix-v1", CLEAR, SPEC)


# ----------------------------------------------------------------------------------------------- sources and read set

class Inputs(Guarded):
    def refused(self, sources, ns="writer-mix-v1", fix=lambda a: a, spec=SPEC):
        src, rs = self.files(sources, ns)
        with mock.patch.object(bank, "SPECS", {"toy.kind": spec}), mock.patch.object(rw, "http_post", Broker()), self.assertRaises(rw.Refused):
            rw.main(fix(["run", *src, *rs, "--drafts", str(self.tmp / "d.jsonl")]))

    def test_the_input_files_are_pinned_by_sha(self):
        def bad(i):
            return lambda a: [x if j != i else "0" * 64 for j, x in enumerate(a)]
        self.refused([CLEAR], fix=bad(6))  # --sources-sha
        self.refused([CLEAR], fix=bad(10))  # --read-config-sha

    def test_the_sources_file_names_its_namespace(self):
        src, rs = self.files([CLEAR], "writer-mix-v1")
        with mock.patch.object(rw, "http_post", Broker()), self.assertRaises(rw.Refused):
            rw.main(["run", "--namespace", "style-precheck-v1", *src[2:], *rs, "--drafts", str(self.tmp / "d.jsonl")])

    def test_unwritable_sources_are_refused(self):
        self.refused([{**CLEAR, "brief": {"length": "one sentence", "voice": "polite"}}])
        self.refused([{k: v for k, v in CLEAR.items() if k != "brief"}])
        self.refused([{**AMBIG, "between": None}])
        self.refused([{**AMBIG, "between": ["refund", "refund"]}])
        self.refused([{**CLEAR, "intended": "nonsense"}])
        self.refused([{**CLEAR, "question": "toy.missing"}])
        self.refused([CLEAR, CLEAR])  # a key twice
        self.refused([CLEAR], spec={**SPEC, "slots": {"item": "kettle"}})
        for axis in ("lengths", "voices", "details"):
            self.refused([CLEAR], spec={**SPEC, axis: ("one",)})
        self.refused([CLEAR], ns="style-precheck-v1")  # its key is not the text's sha256
        self.assertIsNone(rw.writable(SPEC, CLEAR))
        self.assertEqual(rw.writable({**SPEC, "slots": {"item": "x"}}, CLEAR), "template question")


# ----------------------------------------------------------------------------------------------- rounds, caps, drafts, files

class Mechanics(Guarded):
    def test_a_source_gets_at_most_four_candidates(self):
        broker = Broker(blind_default="swap")
        (rows, stats), logged = self.run_cli(broker, [CLEAR], expect_rc=4)
        self.assertEqual(rw.CANDIDATES, 4)
        self.assertEqual([e["round"] for e in logged], [0, 1, 2, 3])
        self.assertEqual(broker.kinds(), ["write", "blind"] * 4)
        self.assertEqual(rows, [])
        self.assertEqual(stats["unadmitted"], ["item-c1"])

    def test_an_admitted_source_opens_no_later_round(self):
        b = {**CLEAR, "key": "item-c2", "text": "The toaster never arrived so return the money to me."}
        broker = Broker(blind={}, blind_default="refund")
        t_bad = "Swap this rewrite: the toaster is missing and we would like it sorted."
        broker.blind[t_bad] = "swap"
        broker.rewrites[b["text"]] = iter([t_bad])
        (rows, stats), logged = self.run_cli(broker, [CLEAR, b])
        self.assertEqual([(e["key"], e["round"]) for e in logged], [("item-c1", 0), ("item-c2", 0), ("item-c2", 1)])
        self.assertEqual(sorted(r["key"] for r in rows), ["item-c1", "item-c2"])

    def test_rounds_run_sixteen_jobs_at_a_time_by_default(self):
        made = []
        real = rw.ThreadPoolExecutor

        class Recording(real):
            def __init__(self, n, *a, **k):
                made.append(n)
                super().__init__(n, *a, **k)

        sources = [{**CLEAR, "key": f"item-{i:02d}", "text": f"Order {i} never arrived, so put the money back please, number {i}."} for i in range(20)]
        src, rs = self.files(sources)
        with mock.patch.object(rw, "ThreadPoolExecutor", Recording), mock.patch.object(rw, "http_post", Broker()):
            self.assertEqual(rw.main(["run", *src, *rs, "--drafts", str(self.tmp / "d.jsonl")]), 0)
        self.assertEqual(rw.JOBS, 16)
        self.assertEqual(made, [16])
        self.assertEqual(len(self.logged(self.tmp / "d.jsonl")), 20)

    def test_the_call_cap_stops_with_rc_3_and_a_resume_sends_no_job_twice(self):
        b = {**CLEAR, "key": "item-c2", "text": "The toaster never arrived so return the money to me."}
        broker = Broker()
        (rows, stats), logged = self.run_cli(broker, [CLEAR, b], extra=["--call-cap", "3"], expect_rc=3)
        self.assertEqual(len(broker.bodies), 3)
        self.assertEqual([e["key"] for e in logged], ["item-c1"])  # the capped job is not recorded
        self.assertEqual(stats["calls"], 2)
        first = list(broker.bodies)
        broker2 = Broker()
        broker2.made = itertools.count(1)  # the made-up texts continue as one uninterrupted broker's would
        self.run_cli(broker2, [CLEAR, b])
        self.assertEqual(broker2.kinds(), ["write", "blind"])
        self.assertNotIn(first[0], broker2.bodies)
        resumed = self.outputs()
        whole = self.tmp / "whole"
        whole.mkdir()
        (self.root / "toy" / rw.OUT_FILES["writer-mix-v1"]).unlink()
        (self.root / "toy" / rw.OUT_FILES["writer-mix-v1"]).with_suffix(".stats.json").unlink()
        self.run_cli(Broker(), [CLEAR, b], drafts=whole / "drafts.jsonl")
        self.assertEqual(resumed[0], self.outputs()[0])

    def test_the_default_call_caps(self):
        self.assertEqual(rw.CALL_CAPS, {"writer-mix-v1": 2500, "style-precheck-v1": 2000})

    def test_admit_rebuilds_the_outputs_from_the_drafts_with_no_call(self):
        self.run_cli(Broker(blind_default="unclear"), [CLEAR, AMBIG], expect_rc=4)
        out = self.root / "toy" / rw.OUT_FILES["writer-mix-v1"]
        before = (out.read_bytes(), out.with_suffix(".stats.json").read_bytes())
        out.unlink()
        src, _ = self.files([CLEAR, AMBIG])
        self.assertEqual(rw.main(["admit", *src, "--drafts", str(self.tmp / "drafts.jsonl")]), 0)
        self.assertEqual((out.read_bytes(), out.with_suffix(".stats.json").read_bytes()), before)

    def test_writer_mix_writes_its_own_banks_file_and_nothing_shared(self):
        self.assertEqual(rw.OUT_FILES, {"writer-mix-v1": "train_texts_1017_rewrite.jsonl"})
        self.assertNotIn(rw.OUT_FILES["writer-mix-v1"], (bank.FILE, "train_texts_1017_hard.jsonl", "train_texts_1017_hard_clear.jsonl"))
        self.run_cli(Broker(), [CLEAR])
        self.assertEqual(sorted(p.name for p in (self.root / "toy").iterdir()),
                         sorted([bank.FILE, "train_texts_1017_rewrite.jsonl", "train_texts_1017_rewrite.stats.json"]))
        self.assertEqual((self.root / "toy" / bank.FILE).read_text(), self.shared)

    def test_style_precheck_writes_nothing_under_banks_only_its_out_files(self):
        sp = sp_source(CLEAR["text"])
        out = rw.SP_OUT_DIR / "sp" / "rewrites.jsonl"
        self.run_cli(Broker(), [sp], ns="style-precheck-v1", drafts=self.tmp / "sp.jsonl", extra=["--out", str(out)])
        self.assertEqual(sorted(p.name for p in (self.root / "toy").iterdir()), [bank.FILE])
        self.assertEqual((self.root / "toy" / bank.FILE).read_text(), self.shared)
        self.assertEqual(sorted(p.name for p in out.parent.iterdir()),
                         ["rewrites.decisions.jsonl", "rewrites.jsonl", "rewrites.stats.json"])
        row = json.loads(out.read_text())
        self.assertEqual(row["version"], "style-precheck-v1")
        for k in ("key", "text", "round", "axes", "differs", "jaccard", "source_sha256"):
            self.assertIn(k, row)
        d = json.loads(out.with_suffix(".decisions.jsonl").read_text())
        self.assertEqual({k: d[k] for k in ("job", "key", "round", "admitted", "reason")},
                         {"job": f"style-precheck-v1|{sp['key']}|0", "key": sp["key"], "round": 0, "admitted": True, "reason": "admitted"})
        src, rs = self.files([sp], "style-precheck-v1")
        for bad in ([], ["--out", str(self.root / "toy" / "x.jsonl")]):  # --out is required and never under banks/
            with mock.patch.object(rw, "http_post", Broker()), self.assertRaises(rw.Refused):
                rw.main(["run", *src, *rs, "--drafts", str(self.tmp / "sp2.jsonl"), *bad])

    def test_outputs_with_no_drafts_behind_them_are_refused(self):
        (self.root / "toy" / rw.OUT_FILES["writer-mix-v1"]).write_text("")
        src, rs = self.files([CLEAR])
        with mock.patch.object(rw, "http_post", Broker()), self.assertRaises(rw.Refused):
            rw.main(["run", *src, *rs, "--drafts", str(self.tmp / "none.jsonl")])

    def test_the_stats_record_the_admitted_jaccard_distribution_and_reasons(self):
        sources = [CLEAR, AMBIG, {**CLEAR, "key": "item-c2", "text": "The toaster never arrived so return the money to me."}]
        (rows, stats), logged = self.run_cli(Broker(blind_default="refund"), sources, expect_rc=4)
        self.assertEqual(stats["jaccard_admitted"], sorted(r["jaccard"] for r in rows))
        self.assertEqual(stats["by_class"]["clear"]["admitted"], 2)
        self.assertEqual(stats["by_class"]["unclear"]["admitted"], 0)
        self.assertEqual(stats["by_class"]["unclear"]["reasons"], {"blind_not_unclear": 4})
        self.assertEqual(stats["calls"], sum(e["calls"] for e in logged))
        self.assertEqual(stats["namespace"], "writer-mix-v1")


# ----------------------------------------------------------------------------------------------- STYLE-PRECHECK's walk

def cand(i: int, cls: str, rank: int, fail: bool = False) -> dict:
    """A line of e3-launcher's candidates file: the six source fields plus its extras."""
    text = f"Candidate {cls} {i}: {'BAD ' if fail else ''}the kettle we got is not the one we asked for, number {i}."
    row = sp_source(text, **({"intended": "unclear", "between": ["refund", "swap"]} if cls == "ambiguous" else {}))
    return {**row, "class": cls, "rank": rank, "text_sha256": row["key"], "options": ["refund", "swap", "other", "unclear"],
            "prompt_hash": "p" * 16, "host_id": f"host-{i}", "label": row["intended"]}


class WalkBroker(Broker):
    """Admits every rewrite of a source except those whose source text has BAD in it, for both classes."""

    def __call__(self, base_url, payload, timeout):
        user = payload["messages"][0]["content"]
        if "Rewrite the message below" in user:
            src = user.split("\nMessage:\n", 1)[1]
            with self.lock:
                n = next(self.made)
            tag = "BAD" if "BAD" in src else "OK"
            unclear = "Candidate ambiguous" in src
            text = f"Rewrite {n} {tag} {'U' if unclear else 'C'}: our order went wrong somewhere and someone has to look into it."
            with self.lock:
                self.bodies.append(payload)
            return reply(json.dumps({"text": text}))
        text = user.split("Text:\n", 1)[1].split("\n\n", 1)[0]
        bad, unclear = " BAD " in text, " U:" in text
        with self.lock:
            self.bodies.append(payload)
        if rw.PAIR_QUESTION in user:
            return reply(json.dumps({"answer": "no"}))
        return reply(json.dumps({"answer": "swap" if bad else ("unclear" if unclear else "refund")}))


class Walk(Guarded):
    def candidates_file(self, lines):
        f = self.tmp / "candidates.jsonl"
        f.write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in lines))
        return ["--candidates", str(f), "--candidates-sha", hashlib.sha256(f.read_bytes()).hexdigest()]

    def walk(self, lines, want, extra=(), expect_rc=0, broker=None):
        _, rs = self.files([], "style-precheck-v1")
        broker = broker or WalkBroker()
        drafts, out = self.tmp / "walk.jsonl", rw.SP_OUT_DIR / "out" / "rw.jsonl"
        with mock.patch.object(rw, "http_post", broker):
            rc = rw.main(["run", "--namespace", "style-precheck-v1", *self.candidates_file(lines), *rs, "--drafts", str(drafts),
                          "--out", str(out), "--want", want, "--jobs", "1", *extra])
        self.assertEqual(rc, expect_rc)
        logged = self.logged(drafts)
        stats = json.loads(out.with_suffix(".stats.json").read_text())
        return logged, stats, broker

    def test_the_walk_opens_only_what_the_want_needs_and_resolves_the_prefix(self):
        lines = [cand(0, "clear", 0, fail=True), cand(1, "clear", 1), cand(2, "clear", 2), cand(3, "clear", 3), cand(4, "clear", 4)]
        logged, stats, _ = self.walk(list(reversed(lines)), "clear=2")  # file order is not walk order: rank is
        keys = [l["key"] for l in lines]
        tried = {k: sum(e["key"] == k for e in logged) for k in keys}
        self.assertEqual(tried, {keys[0]: 4, keys[1]: 1, keys[2]: 1, keys[3]: 0, keys[4]: 0})
        w = stats["walk"]["clear"]
        self.assertEqual((w["want"], w["kept"], w["overshoot"], w["reached"]), (2, keys[1:3], [], True))

    def test_both_classes_walk_apart_and_a_short_file_is_rc_4(self):
        lines = [cand(0, "clear", 0), cand(1, "clear", 1), cand(2, "ambiguous", 0), cand(3, "ambiguous", 1, fail=True)]
        logged, stats, _ = self.walk(lines, "clear=1,unclear=2", expect_rc=4)
        self.assertEqual(stats["walk"]["clear"]["kept"], [lines[0]["key"]])
        self.assertEqual(sum(e["key"] == lines[1]["key"] for e in logged), 0)
        self.assertEqual(stats["walk"]["unclear"]["kept"], [lines[2]["key"]])
        self.assertFalse(stats["walk"]["unclear"]["reached"])
        self.assertEqual(sum(e["key"] == lines[3]["key"] for e in logged), 4)

    def test_a_key_admitted_after_failing_stays_in_the_prefix_and_nothing_overshoots(self):
        class Flaky(WalkBroker):
            """The first rewrite of rank 0 is read as swap, later ones as refund."""
            def __call__(self, base_url, payload, timeout):
                user = payload["messages"][0]["content"]
                if "Rewrite the message below" not in user and rw.PAIR_QUESTION not in user and "Rewrite 0 " in user:
                    with self.lock:
                        self.bodies.append(payload)
                    return reply(json.dumps({"answer": "swap"}))
                return super().__call__(base_url, payload, timeout)

        lines = [cand(i, "clear", i) for i in range(4)]
        logged, stats, _ = self.walk(lines, "clear=2", broker=Flaky())
        keys = [l["key"] for l in lines]
        self.assertEqual([(e["key"], e["round"]) for e in sorted(logged, key=lambda e: (e["round"], keys.index(e["key"])))],
                         [(keys[0], 0), (keys[1], 0), (keys[0], 1)])
        w = stats["walk"]["clear"]
        self.assertEqual((w["kept"], w["overshoot"], w["reached"]), (keys[:2], [], True))

    def test_reached_needs_every_key_before_the_last_kept_one_resolved(self):
        order = {"clear": ["k0", "k1", "k2", "k3"]}
        w = rw.walk_stats(order, {"clear": 2}, {"k1", "k2", "k3"}, {"k0": 1, "k1": 1, "k2": 1, "k3": 1})
        self.assertEqual((w["clear"]["kept"], w["clear"]["unresolved_before"], w["clear"]["reached"], w["clear"]["overshoot"]),
                         (["k1", "k2"], ["k0"], False, ["k3"]))
        w = rw.walk_stats(order, {"clear": 2}, {"k1", "k2"}, {"k0": 4, "k1": 1, "k2": 1})
        self.assertEqual((w["clear"]["unresolved_before"], w["clear"]["reached"]), ([], True))

    def test_the_cap_stops_the_walk_with_rc_3(self):
        lines = [cand(i, "clear", i) for i in range(4)]
        logged, stats, broker = self.walk(lines, "clear=4", extra=["--call-cap", "5"], expect_rc=3)
        self.assertEqual(len(broker.bodies), 5)
        self.assertFalse(stats["walk"]["clear"]["reached"])

    def test_a_bad_candidates_file_is_refused(self):
        good = [cand(0, "clear", 0), cand(1, "clear", 1), cand(2, "ambiguous", 0)]
        for lines in ([good[0], {**good[1], "rank": 2}, good[2]],  # a gap in the ranks
                      [good[0], {**good[1], "rank": 0}, good[2]],  # a rank twice
                      [good[0], good[1], {**good[2], "class": "clear", "rank": 2}],  # class against intended
                      [good[0], {**good[1], "text_sha256": "0" * 64}, good[2]]):  # text_sha256 is not the key
            with self.assertRaises(rw.Refused):
                self.walk(lines, "clear=1")
        for want in ("ambiguous=1", "clear=0", "clear"):  # classes are clear / unclear, each wanting one or more
            with self.assertRaises(rw.Refused):
                self.walk(good, want)

# ----------------------------------------------------------------------------------------------- filter 4's read sets (lead 12-06)

class ReadSets(Guarded):
    PLANTED = {  # a rewrite sharing a six-word run with one source each
        "W0": "Refund it: the courier left the crate by the back gate again.",
        "transfer_sib": "Refund please, the second invoice for the garden hoses was wrong.",
        "train_composed (nested in a script state)": "Refund us, since the paper was billed twice in the same week again.",
        "dev (W2)": "Refund us now, the pallet of tiles was dropped twice by them.",
        "BA4 draw": "Refund the deposit, the depot gave our slot away to someone else.",
    }
    JUDGED_RUN = "Refund now, the lid was cracked when we finally opened it."

    def filtered(self, ns, text):
        cfg, sha = self.read_config(ns)
        texts = rw.load_read_set(cfg, sha, ns)
        src = sp_source(CLEAR["text"]) if ns == "style-precheck-v1" else CLEAR
        return self.job(src, Broker(rewrites={CLEAR["text"]: [text]}), ns=ns, read_texts=texts)["filtered"]

    def test_style_precheck_refuses_a_planted_text_from_each_source(self):
        for where, text in self.PLANTED.items():
            self.assertEqual(self.filtered("style-precheck-v1", text), "shared_with_read_set", where)
        self.assertEqual(self.filtered("style-precheck-v1", self.JUDGED_RUN), "shared_with_judged")  # judged_for_bank: filter 3

    def test_writer_mix_reads_train_composed_and_w0_only(self):
        want = {"W0": "shared_with_read_set", "train_composed (nested in a script state)": "shared_with_read_set",
                "transfer_sib": None, "dev (W2)": None, "BA4 draw": None}
        for where, text in self.PLANTED.items():
            self.assertEqual(self.filtered("writer-mix-v1", text), want[where], where)
        self.assertEqual(self.filtered("writer-mix-v1", self.JUDGED_RUN), "shared_with_judged")

    def test_the_slices_per_namespace(self):
        self.assertEqual(rw.READ_SLICES, {"writer-mix-v1": ("transfer", "train_composed"),
                                          "style-precheck-v1": ("transfer", "transfer_sib", "train_composed", "dev")})

    def test_the_real_pins_are_e624c872s_items_and_ba4s_inputs(self):
        real = rw.REAL_READ_PINS
        self.assertEqual(real["items"], {"sha256": "09d107815653c555cc58d23c7d7d948feb8d346f3652e6a7e5a2bc5cd3266d66",
                                         "counts": {"transfer": 450, "transfer_sib": 150, "train_composed": 493, "dev": 201}})
        self.assertEqual(real["ba4_rows"], {"sha256": "702de78b293c50b6a93d9e80d8fcbf8758aac2397acff8373b1539e4b2832e14"})
        self.assertEqual(real["judge_labels"], {"sha256": "e353aadf8fdc62b1a60f50278aa8aed6e03fbf995b77a6151d4ba9917f39eb71"})
        self.assertEqual(real["ba4_drawn_texts"], 649)

    def test_a_read_config_off_its_pins_is_refused(self):
        def refused(ns, **kw):
            cfg, sha = self.read_config(ns, **kw)
            with self.assertRaises(rw.Refused):
                rw.load_read_set(cfg, sha, ns)

        cfg, sha = self.read_config("writer-mix-v1")
        with self.assertRaises(rw.Refused):
            rw.load_read_set(cfg, "0" * 64, "writer-mix-v1")  # the config's own pin
        with self.assertRaises(rw.Refused):
            rw.load_read_set(cfg, sha, "style-precheck-v1")  # a config for another namespace
        refused("writer-mix-v1", mutate=lambda c: {**c, "items": {**c["items"], "sha256": "1" * 64}})  # not the pinned items sha
        refused("style-precheck-v1", ba4=False)  # style-precheck needs BA4's draws
        refused("writer-mix-v1", mutate=lambda c: {**c, "ba4_rows": {"path": "x", "sha256": "y"}})  # writer-mix reads no BA4 draws
        refused("style-precheck-v1", mutate=lambda c: {**c, "judge_labels": {**c["judge_labels"], "sha256": "2" * 64}})
        items = [{"id": "dev/1", "slice": "dev", "request": {"state": {"message": DEV_ITEM}, "questions": {}}}]
        cfg, sha = self.read_config("writer-mix-v1", items=items)
        with mock.patch.dict(rw.READ_PINS["items"], {"counts": {"dev": 1, "transfer": 1}}), self.assertRaises(rw.Refused):
            rw.load_read_set(cfg, sha, "writer-mix-v1")  # a slice count off its pin
        cfg, sha = self.read_config("style-precheck-v1")
        with mock.patch.dict(rw.READ_PINS, {"ba4_drawn_texts": 2}), self.assertRaises(rw.Refused):
            rw.load_read_set(cfg, sha, "style-precheck-v1")  # BA4's drawn-text count off its pin
        pathlib.Path(json.loads(cfg.read_text())["items"]["path"]).write_text("{}\n")
        with self.assertRaises(rw.Refused):
            rw.load_read_set(cfg, sha, "style-precheck-v1")  # the items file changed under its pin

    def test_a_self_consistent_file_that_is_not_the_pinned_one_is_refused(self):
        for name, ns in (("items", "writer-mix-v1"), ("ba4_rows", "style-precheck-v1"), ("judge_labels", "style-precheck-v1")):
            other = self.tmp / f"other-{name}.jsonl"

            def swap(c, name=name, other=other):
                src = pathlib.Path(c[name]["path"])
                other.write_bytes(src.read_bytes() + b"\n")  # same rows, other bytes: its own sha256, not the pin
                return {**c, name: {"path": str(other), "sha256": hashlib.sha256(other.read_bytes()).hexdigest()}}

            cfg, sha = self.read_config(ns, mutate=swap)
            with self.assertRaises(rw.Refused):
                rw.load_read_set(cfg, sha, ns)

    def test_a_ba4_draw_that_is_not_a_bank_text_is_refused(self):
        cfg, sha = self.read_config("style-precheck-v1")
        (self.root / "toy" / bank.FILE).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in BANK_ROWS[:2]))
        with mock.patch.object(bank, "_ROWS", None), self.assertRaises(rw.Refused):
            rw.load_read_set(cfg, sha, "style-precheck-v1")

    def test_run_takes_the_read_config(self):
        sp = sp_source(CLEAR["text"])
        out = rw.SP_OUT_DIR / "r.jsonl"
        _, logged = self.run_cli(Broker(rewrites={CLEAR["text"]: [self.PLANTED["BA4 draw"]]}), [sp], ns="style-precheck-v1",
                                 extra=["--out", str(out)])
        self.assertEqual([e["filtered"] for e in logged], ["shared_with_read_set", None])

    def test_style_precheck_out_must_be_under_results_style_precheck(self):
        self.assertEqual(rw.REAL_SP_OUT_DIR, pathlib.Path(rw.__file__).resolve().parents[2] / "results" / "style-precheck")
        sp = sp_source(CLEAR["text"])
        src, rs = self.files([sp], "style-precheck-v1")
        for out in (self.tmp / "elsewhere" / "r.jsonl", self.tmp / "results" / "r.jsonl",
                    self.tmp / "results" / "style-precheck-x" / "r.jsonl", rw.SP_OUT_DIR):
            with mock.patch.object(rw, "http_post", Broker()), self.assertRaises(rw.Refused):
                rw.main(["run", *src, *rs, "--drafts", str(self.tmp / "d.jsonl"), "--out", str(out)])
        with mock.patch.object(rw, "http_post", Broker()):
            self.assertEqual(rw.main(["run", *src, *rs, "--drafts", str(self.tmp / "d.jsonl"), "--out", str(rw.SP_OUT_DIR / "a" / "r.jsonl")]), 0)


if __name__ == "__main__":
    unittest.main()
