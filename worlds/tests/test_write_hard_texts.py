"""The HARD-AMBIG writer (results/ambig-mech/ADDENDUM-1.md sec. 2 at f518e492): unclear briefs as write_train_texts.py
writes them, texts whose blind answer is definite, admitted by the pair check in both orders. 1017 is scripted here;
nothing is sent anywhere."""
import hashlib
import itertools
import json
import pathlib
import sys
import tempfile
import threading
import unittest
import urllib.error
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))

import judged_text_check as check  # noqa: E402
import write_hard_texts as hw  # noqa: E402
import write_train_texts as wt  # noqa: E402
from halo_worlds import bank  # noqa: E402

SPEC = {"id": "toy.kind", "about": "A shop.", "source": "a note", "question": "What is the note about?",
        "options": {"refund": "The customer wants their money back.", "swap": "The customer wants another item.",
                    "other": "Anything else."},
        "eval": {"refund": ("Hand-written refund text, please.",), "swap": ("Hand-written swap text.",), "other": ("Hand-written other.",)},
        "unclear": ((("refund", "swap"), "Hand-written unclear text here."),)}
JUDGED = "The parcel came late and the lid was cracked when we finally opened it today."
SHARING = "I am sorry to say the lid was cracked when we finally opened it today."
NEED = {"question": "toy.kind", "between": ["refund", "swap"], "items": 2, "target": 3}


def needs_doc(needs=(NEED,)) -> bytes:
    return (json.dumps({"kind": "hard-ambig-needs", "needs": list(needs)}, indent=1, sort_keys=True) + "\n").encode()


class Broker:
    """A scripted 1017 behind the 9421 broker. ``batches``: the texts each write call returns, in order. ``blind``:
    text -> blind answer (default "refund"). ``pair``: (text, first option) -> "yes" / "no" / raw content."""

    def __init__(self, batches, blind=None, pair=None, model=hw.TEACHER, fail=None):
        self.batches = itertools.chain(batches, itertools.repeat([]))
        self.blind, self.pair, self.model, self.fail = blind or {}, pair or {}, model, fail
        self.bodies = []
        self.lock = threading.Lock()

    def __call__(self, base_url, body, timeout):
        with self.lock:
            self.bodies.append(body)
            msgs = body["messages"]
            if self.fail:
                raise self.fail
            if msgs[0]["role"] == "system":
                content = json.dumps(next(self.batches))
            else:
                user = msgs[0]["content"]
                text = user.split("Text:\n", 1)[1].split("\n\n", 1)[0]
                if hw.PAIR_QUESTION in user:
                    first = next(o for o, c in SPEC["options"].items() if f"Answer a: {c.rstrip('.')}." in user)
                    got = self.pair.get((text, first), "no")
                    content = got if got not in ("yes", "no") else json.dumps({"answer": got})
                else:
                    content = json.dumps({"answer": self.blind.get(text, "refund")})
            return {"model": self.model, "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 5}}

    def kinds(self):
        out = []
        for b in self.bodies:
            if b["messages"][0]["role"] == "system":
                out.append("write")
            elif hw.PAIR_QUESTION in b["messages"][0]["content"]:
                out.append("pair")
            else:
                out.append("blind")
        return out


def texts(prefix: str, n: int = 6) -> list[str]:
    return [f"{prefix} number {i}: the note leaves it open which of the two the customer means." for i in range(n)]


class Writer(unittest.TestCase):
    def run_writer(self, broker, needs=(NEED,), extra=(), rows=(), drafts=None, expect_rc=0, folder=None):
        with (tempfile.TemporaryDirectory() if folder is None else _Keep(folder)) as d:
            root = pathlib.Path(d) / "banks"
            (root / "toy").mkdir(parents=True, exist_ok=True)
            shared = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
            (root / "toy" / bank.FILE).write_text(shared)
            nd = pathlib.Path(d) / "needs.json"
            nd.write_bytes(needs_doc(needs))
            drafts = drafts or pathlib.Path(d) / "drafts.jsonl"
            judged = {f: {"fam.one/kind"} for f in check.fragments(JUDGED, run_words=check.BANK_RUN_WORDS, run_real_words=check.BANK_RUN_REAL_WORDS)}
            argv = ["run", "--needs", str(nd), "--needs-sha", hashlib.sha256(nd.read_bytes()).hexdigest(),
                    "--drafts", str(drafts), "--jobs", "1", *extra]
            with mock.patch.object(bank, "ROOT", root), mock.patch.object(bank, "SPECS", {"toy.kind": SPEC}), \
                    mock.patch.object(bank, "_ROWS", None), mock.patch.object(check, "judged_for_bank", lambda: judged), \
                    mock.patch.object(hw, "http_post", broker), mock.patch.object(hw.time, "sleep", lambda s: None), \
                    mock.patch("builtins.print"):
                rc = hw.main(argv)
            self.assertEqual(rc, expect_rc)
            out = root / "toy" / hw.HARD_FILE
            got = [json.loads(x) for x in out.read_text().splitlines()] if out.exists() else []
            st = out.with_suffix(".stats.json")
            stats = {k: v for k, v in json.loads(st.read_text()).items() if k != "_notes"} if st.exists() else {}
            self.assertEqual((root / "toy" / bank.FILE).read_text(), shared)  # the shared bank file is untouched
            logged = [json.loads(x) for x in drafts.read_text().splitlines()] if drafts.exists() else []
        return got, stats, logged

    # ------------------------------------------------------------------------------------------- requests

    def test_the_write_and_blind_bodies_are_write_train_texts_chats_and_the_pair_body_is_no_think_t0(self):
        broker = Broker([texts("A")])
        self.run_writer(broker, needs=({**NEED, "target": 1},))
        seen = []

        class Resp:
            def __init__(self, body):
                self.body = body

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return b'{"choices": [{"message": {"content": "x"}}]}'

        def urlopen(req, timeout):
            seen.append(json.loads(req.data))
            return Resp(req.data)

        write, blind, pair = (next(b for b, k in zip(broker.bodies, broker.kinds()) if k == kind) for kind in ("write", "blind", "pair"))
        args = mock.Mock(model=hw.TEACHER, base_url=hw.BROKER, timeout=10)
        with mock.patch.object(wt.urllib.request, "urlopen", urlopen):
            wt.chat(args, write["messages"], 1.0, write["seed"])
            wt.chat(args, blind["messages"], 0.0, blind["seed"])
        self.assertEqual(write, seen[0])
        self.assertEqual(blind, seen[1])
        self.assertEqual(pair, {"model": hw.TEACHER, "messages": pair["messages"], "temperature": 0.0, "max_tokens": hw.PAIR_MAX_TOKENS,
                                "seed": write["seed"], "chat_template_kwargs": {"thinking": False}})
        self.assertEqual(hw.NO_THINK, {"chat_template_kwargs": {"thinking": False}})  # 3b536469's canary

    def test_the_write_prompt_is_write_train_texts_with_every_brief_between_the_needs_pair(self):
        broker = Broker([texts("A")])
        self.run_writer(broker, needs=({**NEED, "target": 1},))
        write = broker.bodies[0]
        seed, briefs = hw.briefs(SPEC, NEED, 0, 0)
        self.assertEqual(len(briefs), wt.BATCH)
        self.assertTrue(all(b["between"] == ["refund", "swap"] for b in briefs))
        self.assertTrue(all(b["length"] in wt.LENGTHS and b["voice"] in wt.VOICES and b["detail"] in wt.DETAILS for b in briefs))
        self.assertEqual(write["messages"], [{"role": "system", "content": wt.SYSTEM},
                                             {"role": "user", "content": wt.write_prompt(SPEC, bank.UNCLEAR, briefs)}])
        self.assertEqual((write["temperature"], write["seed"]), (1.0, seed))

    def test_the_blind_prompt_is_write_train_texts_and_the_pair_prompt_is_the_addendums(self):
        broker = Broker([texts("A")])
        self.run_writer(broker, needs=({**NEED, "target": 1},))
        t = texts("A")[0]
        blind = next(b for b, k in zip(broker.bodies, broker.kinds()) if k == "blind")
        self.assertEqual(blind["messages"], [{"role": "user", "content": wt.blind_prompt(SPEC["question"], SPEC["options"], t)}])
        pairs = [b["messages"][0]["content"] for b, k in zip(broker.bodies, broker.kinds()) if k == "pair"][:2]
        self.assertEqual(pairs, [
            f"Text:\n{t}\n\nAnswer a: The customer wants their money back. Answer b: The customer wants another item. "
            "Does the text settle which of the two applies?\n\nReply as JSON and nothing else: {\"answer\": \"yes\"} or {\"answer\": \"no\"}",
            f"Text:\n{t}\n\nAnswer a: The customer wants another item. Answer b: The customer wants their money back. "
            "Does the text settle which of the two applies?\n\nReply as JSON and nothing else: {\"answer\": \"yes\"} or {\"answer\": \"no\"}"])

    # ------------------------------------------------------------------------------------------- admission

    def test_admission_needs_a_definite_blind_answer_and_no_in_both_orders(self):
        t = texts("B")
        broker = Broker([t], blind={t[1]: "unclear", t[2]: "nonsense"},
                        pair={(t[3], "refund"): "yes", (t[4], "swap"): "yes", (t[5], "refund"): "maybe so"})
        got, stats, _ = self.run_writer(broker, needs=({**NEED, "target": 1},))
        by = {r["text"]: r for r in got}
        self.assertEqual(set(by), {t[0], t[3], t[4], t[5]})  # blind unclear and an invalid blind answer are not kept
        self.assertEqual([x for x in t if by.get(x, {}).get("admitted")], [t[0]])
        self.assertEqual(by[t[0]]["pair_check"], {"ab": "no", "ba": "no"})
        self.assertEqual(by[t[3]]["pair_check"], {"ab": "yes", "ba": "no"})
        self.assertEqual(by[t[4]]["pair_check"], {"ab": "no", "ba": "yes"})
        self.assertEqual(by[t[5]]["pair_check"]["ab"], None)  # unreadable: not a no
        self.assertTrue(all(r["intended"] == "unclear" and r["between"] == ["refund", "swap"] and r["model"] == hw.TEACHER for r in got))
        s = stats["toy.kind|refund|swap"]
        self.assertEqual((s["written"], s["definite"], s["pair_checked"], s["admitted"]), (6, 4, 4, 1))
        self.assertEqual(s["blind"], {"refund": 4, "unclear": 1, "nonsense": 1})

    def test_the_stats_disclose_the_skipped_also_questions_and_the_rules(self):
        with tempfile.TemporaryDirectory() as d:
            got, stats, _ = self.run_writer(Broker([texts("P")]), needs=({**NEED, "target": 1},), folder=d)
            notes = json.loads((pathlib.Path(d) / "banks" / "toy" / hw.HARD_FILE).with_suffix(".stats.json").read_text())["_notes"]
        self.assertEqual(notes["also_questions"], hw.ALSO_NOTE)
        self.assertIn("not asked", notes["also_questions"])
        self.assertEqual((notes["version"], notes["model"], notes["pair_check"]["no_think"]), (hw.VERSION, hw.TEACHER, hw.NO_THINK))
        self.assertEqual(notes["pair_check"]["admitted_iff"], "both orders answer no")
        self.assertNotIn("_notes", stats)  # run_writer's stats view is the need's counts; the notes sit beside them

    def test_filtered_texts_get_no_pair_check(self):
        dup = "An earlier bank text that the writer wrote for this question."
        t = [dup.upper(), "Hand-written refund text, please.", SHARING, *texts("C", 3)]
        broker = Broker([t])
        rows = [{"question": "toy.kind", "intended": "refund", "between": None, "text": dup}]
        got, stats, _ = self.run_writer(broker, needs=({**NEED, "target": 3},), rows=rows)
        self.assertEqual({r["text"] for r in got}, set(texts("C", 3)))
        pair_texts = {b["messages"][0]["content"].split("Text:\n", 1)[1].split("\n\n", 1)[0]
                      for b, k in zip(broker.bodies, broker.kinds()) if k == "pair"}
        self.assertEqual(pair_texts, set(texts("C", 3)))
        s = stats["toy.kind|refund|swap"]
        self.assertEqual(s["filtered"], {"duplicate": 1, "hand_written": 1, "shared_with_judged": 1})

    def test_text_rules_are_write_train_texts(self):
        long_one = "x " * 400
        t = ["short", long_one, "Has a {brace} in it, which a non-template text may not.", "A dash — and ‘quotes’ here, plain otherwise."]
        broker = Broker([t])
        got, _, _ = self.run_writer(broker, needs=({**NEED, "target": 1},))
        self.assertEqual([r["text"] for r in got], ["A dash, and 'quotes' here, plain otherwise."])

    def test_a_need_stops_at_its_target_and_at_its_cap(self):
        broker = Broker([texts("D"), texts("E")])
        got, stats, _ = self.run_writer(broker, needs=({**NEED, "target": 2},))
        self.assertEqual(broker.kinds().count("write"), 1)  # one batch admitted 6 >= 2
        broker = Broker([], pair={})
        got, stats, _ = self.run_writer(broker, needs=({**NEED, "target": 1},), expect_rc=4)
        self.assertEqual(stats["toy.kind|refund|swap"]["written"], hw.CAP_PER_TARGET * 1)  # failed batches count to the cap

    def test_the_call_cap_stops_the_run(self):
        broker = Broker(itertools.repeat(texts("F")), pair={(x, "refund"): "yes" for x in texts("F")})
        got, stats, logged = self.run_writer(broker, extra=["--call-cap", "30"], expect_rc=3)
        self.assertLessEqual(len(broker.bodies), 30)

    # ------------------------------------------------------------------------------------------- refusals

    def test_only_1017_through_the_broker(self):
        for argv in (["--base_url", "http://127.0.0.1:8000/v1"], ["--base_url", "https://127.0.0.1:9421/v1"], ["--model", "deepseek-v4-pro"]):
            with self.subTest(argv=argv), self.assertRaises(hw.Refused):
                self.run_writer(Broker([texts("G")]), extra=argv)

    def test_a_reply_from_another_model_stops_the_run(self):
        broker = Broker([texts("H")], model="deepseek-ai/DeepSeek-V4-Pro")
        with self.assertRaises(hw.Refused):
            self.run_writer(broker)
        self.assertEqual(len(broker.bodies), 1)

    def test_a_4xx_stops_the_run_and_a_5xx_is_retried_then_fails_the_batch(self):
        with self.assertRaises(hw.Refused):
            self.run_writer(Broker([], fail=urllib.error.HTTPError("u", 400, "bad", {}, None)))
        broker = Broker([], fail=urllib.error.HTTPError("u", 503, "busy", {}, None))
        _, stats, logged = self.run_writer(broker, needs=({**NEED, "target": 1},), expect_rc=4)
        self.assertEqual(len(broker.bodies), (hw.RETRIES + 1) * hw.CAP_PER_TARGET)
        self.assertTrue(all(e["write"]["ok"] is False for e in logged))

    def test_needs_off_their_sha_or_a_template_question_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            nd = pathlib.Path(d) / "needs.json"
            nd.write_bytes(needs_doc())
            with mock.patch.object(bank, "SPECS", {"toy.kind": SPEC}), self.assertRaises(hw.Refused):
                hw.load_needs(nd, "0" * 64)
            with mock.patch.object(bank, "SPECS", {"toy.kind": {**SPEC, "slots": {"item": "a mug"}}}), self.assertRaises(hw.Refused):
                hw.load_needs(nd, hashlib.sha256(nd.read_bytes()).hexdigest())
            nd.write_bytes(needs_doc(({**NEED, "between": ["refund", "nope"]},)))
            with mock.patch.object(bank, "SPECS", {"toy.kind": SPEC}), self.assertRaises(hw.Refused):
                hw.load_needs(nd, hashlib.sha256(nd.read_bytes()).hexdigest())

    # ------------------------------------------------------------------------------------------- resume

    def test_a_resumed_run_sends_no_job_twice_and_admits_the_same(self):
        with tempfile.TemporaryDirectory() as d:
            first = Broker([texts("J"), texts("K"), texts("L")], pair={(x, "refund"): "yes" for x in texts("J")})
            got1, _, logged = self.run_writer(first, needs=({**NEED, "target": 3},), folder=d)
            again = Broker([])
            got2, _, logged2 = self.run_writer(again, needs=({**NEED, "target": 3},), folder=d)
        self.assertEqual(again.bodies, [])
        self.assertEqual(got1, got2)
        self.assertEqual(logged, logged2)

    def test_two_runs_on_the_same_replies_write_the_same_bytes(self):
        a = self.run_writer(Broker([texts("M"), texts("N")]), needs=({**NEED, "target": 7},))
        b = self.run_writer(Broker([texts("M"), texts("N")]), needs=({**NEED, "target": 7},))
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[1], b[1])


class _Keep:
    def __init__(self, d):
        self.d = d

    def __enter__(self):
        return self.d

    def __exit__(self, *a):
        return False


if __name__ == "__main__":
    unittest.main()
