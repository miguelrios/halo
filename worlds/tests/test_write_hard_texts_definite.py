"""HARD-CLEAR's writer (results/headroom/HARD-CLEAR.md sec. 1 at f5308c5b): write_hard_texts.py --side definite.
Definite briefs on the need's label with one decoy detail toward the other answer, kept iff 1017's blind answer is the
label, admitted iff the pair check answers yes in both orders; HARD-AMBIG's admitted texts are a dedupe filter only.
HARD-AMBIG's own side (the default, and --side ambiguous) must write the same bytes as before the definite side existed.
1017 is scripted here; nothing is sent anywhere."""
import hashlib
import json
import pathlib
import random
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import judged_text_check as check  # noqa: E402
import write_hard_texts as hw  # noqa: E402
import write_train_texts as wt  # noqa: E402
from halo_worlds import bank  # noqa: E402
from test_write_hard_texts import JUDGED, NEED, SPEC, Broker, needs_doc, texts  # noqa: E402

# the definite need: between[0] is the gold label, between[1] the decoy
DNEED = {"question": "toy.kind", "between": ["refund", "swap"], "items": 2, "target": 3}
HA_ADMITTED = "An admitted hard-ambig text that the clear writer must not take again for this question."
HA_REJECTED = "A hard-ambig text that was written but not admitted, which is no filter at all here."
HA_ROWS = [{"question": "toy.kind", "intended": "unclear", "between": ["refund", "swap"], "text": HA_ADMITTED, "admitted": True},
           {"question": "toy.kind", "intended": "unclear", "between": ["refund", "swap"], "text": HA_REJECTED, "admitted": False}]
HA_BYTES = "".join(json.dumps(r, sort_keys=True) + "\n" for r in HA_ROWS).encode()

# the brief, typed here from the committed text, not read from the module
BRIEF = ("For every text the answer is clearly 'refund' (The customer wants their money back.). Each text also includes one "
         "detail that, taken alone, would point toward 'swap' (The customer wants another item.), but the text's own facts "
         "rule 'swap' out or clearly outweigh it, so a careful reader settles on 'refund'. The writer is not arguing either "
         "way; they just wrote what was on their mind. Do not have the writer name or weigh the answers.")


def dneeds_doc(needs=(DNEED,), ha_sha=None) -> bytes:
    doc = {"kind": "hard-clear-needs", "needs": list(needs),
           "hard_ambig": {"file": "train_texts_1017_hard.jsonl", "sha256": {"toy": ha_sha or hashlib.sha256(HA_BYTES).hexdigest()}}}
    return (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode()


def run(broker, side=None, doc=None, ha=HA_BYTES, extra=(), folder=None, expect_rc=0, spec=SPEC):
    """The writer on a toy bank. Returns (output rows, stats, drafts, every output file's bytes by name)."""
    ctx = tempfile.TemporaryDirectory() if folder is None else _Keep(folder)
    with ctx as d:
        root = pathlib.Path(d) / "banks"
        (root / "toy").mkdir(parents=True, exist_ok=True)
        (root / "toy" / bank.FILE).write_text("")
        if ha is not None:
            (root / "toy" / hw.HARD_FILE).write_bytes(ha)
        nd = pathlib.Path(d) / "needs.json"
        nd.write_bytes(doc if doc is not None else (dneeds_doc() if side == "definite" else needs_doc()))
        drafts = pathlib.Path(d) / "drafts.jsonl"
        judged = {f: {"fam.one/kind"} for f in check.fragments(JUDGED, run_words=check.BANK_RUN_WORDS, run_real_words=check.BANK_RUN_REAL_WORDS)}
        argv = ["run", "--needs", str(nd), "--needs-sha", hashlib.sha256(nd.read_bytes()).hexdigest(), "--drafts", str(drafts),
                "--jobs", "1", *(["--side", side] if side else []), *extra]
        with mock.patch.object(bank, "ROOT", root), mock.patch.object(bank, "SPECS", {"toy.kind": spec}), \
                mock.patch.object(bank, "_ROWS", None), mock.patch.object(check, "judged_for_bank", lambda: judged), \
                mock.patch.object(hw, "http_post", broker), mock.patch.object(hw.time, "sleep", lambda s: None), \
                mock.patch("builtins.print"):
            rc = hw.main(argv)
        files = {p.name: p.read_bytes() for p in sorted((root / "toy").iterdir())}
        files["drafts.jsonl"] = drafts.read_bytes() if drafts.exists() else b""
    assert rc == expect_rc, rc
    name = "train_texts_1017_hard_clear.jsonl" if side == "definite" else hw.HARD_FILE
    rows = [json.loads(x) for x in files.get(name, b"").decode().splitlines()]
    st = files.get(name.replace(".jsonl", ".stats.json"))
    stats = {k: v for k, v in json.loads(st).items() if k != "_notes"} if st else {}
    notes = json.loads(st)["_notes"] if st else {}
    drafts = [json.loads(x) for x in files["drafts.jsonl"].decode().splitlines()]
    return rows, stats, drafts, files, notes


class _Keep:
    def __init__(self, d):
        self.d = d

    def __enter__(self):
        return self.d

    def __exit__(self, *a):
        return False


def ha_scenario():
    t = texts("Q")
    return Broker([t, texts("R")], blind={t[1]: "unclear", t[2]: "swap"},
                  pair={(t[3], "refund"): "yes", (t[4], "swap"): "maybe"})


# sha256 of HARD-AMBIG's outputs for ha_scenario() at c7f6f041 (write_hard_texts.py before the definite side existed):
# the hard file, its stats, the drafts, and every request body, in order
HA_GOLDEN = {"train_texts_1017_hard.jsonl": "fc5a87b8161a21f8953c33472bef38404ad4a57d46c66402f5f5ab90e6f7eed2",
             "train_texts_1017_hard.stats.json": "f8258a5903d783df8fc282f2efc2231e362f3c42d5681f03f77c96a8c59fc578",
             "drafts.jsonl": "121a7643bef276944269898e8e6422ca0a47e1ad9b5768145153bee071d87c6f",
             "bodies": "812b6e2205f2b6d6faf0034090ddcf59286d7bb05017e1d889ce7e874dc86d54"}


def ha_digest(side=None) -> dict:
    broker = ha_scenario()
    doc = needs_doc(({**NEED, "target": 3},))
    _, _, _, files, _ = run(broker, side=side, doc=doc, ha=None)
    out = {k: hashlib.sha256(files[k]).hexdigest() for k in ("train_texts_1017_hard.jsonl", "train_texts_1017_hard.stats.json", "drafts.jsonl")}
    out["bodies"] = hashlib.sha256(json.dumps(broker.bodies, sort_keys=True).encode()).hexdigest()
    return out


class HardAmbigUnchanged(unittest.TestCase):
    def test_the_default_side_writes_the_bytes_it_wrote_before(self):
        self.assertEqual(ha_digest(), HA_GOLDEN)

    def test_side_ambiguous_is_the_default(self):
        self.assertEqual(ha_digest("ambiguous"), HA_GOLDEN)

    def test_the_hard_ambig_constants_are_unchanged(self):
        self.assertEqual((hw.VERSION, hw.HARD_FILE, hw.CAP_PER_TARGET, hw.CALL_CAP, hw.PAIR_MAX_TOKENS),
                         ("hard-ambig-v1", "train_texts_1017_hard.jsonl", 10, 3000, 64))


class Definite(unittest.TestCase):
    def test_constants(self):
        self.assertEqual((hw.CLEAR_VERSION, hw.CLEAR_FILE), ("hard-clear-v1", "train_texts_1017_hard_clear.jsonl"))

    def test_the_write_prompt_is_write_train_texts_on_the_label_with_the_definite_brief(self):
        broker = Broker([texts("A")], pair={(x, o): "yes" for x in texts("A") for o in ("refund", "swap")})
        run(broker, side="definite", doc=dneeds_doc(({**DNEED, "target": 1},)))
        write = broker.bodies[0]
        rng = random.Random("hard-clear-v1|toy.kind|refund|swap|0|0")
        seed = rng.randrange(1, 2**31)
        briefs = [{"length": rng.choice(wt.LENGTHS), "voice": rng.choice(wt.VOICES), "detail": rng.choice(wt.DETAILS)} for _ in range(wt.BATCH)]
        plain = wt.write_prompt(SPEC, "refund", briefs)
        old = "For every text the answer is clearly 'refund' (The customer wants their money back.), and no other answer fits."
        self.assertEqual(plain.count(old), 1)
        self.assertEqual(write["messages"], [{"role": "system", "content": wt.SYSTEM},
                                             {"role": "user", "content": plain.replace(old, BRIEF)}])
        self.assertEqual((write["temperature"], write["seed"], write["max_tokens"]), (1.0, seed, 6000))
        self.assertNotIn("torn between", write["messages"][1]["content"])

    def test_seeds_never_meet_hard_ambigs(self):
        self.assertNotEqual(hw.briefs(SPEC, DNEED, 0, 0)[0], hw.briefs(SPEC, DNEED, 0, 0, version=hw.CLEAR_VERSION)[0])

    def test_kept_iff_the_blind_answer_is_the_label_and_admitted_iff_yes_in_both_orders(self):
        t = texts("B")
        broker = Broker([t], blind={t[1]: "swap", t[2]: "unclear", t[3]: "nonsense"},
                        pair={(t[0], "refund"): "yes", (t[0], "swap"): "yes", (t[4], "refund"): "yes", (t[4], "swap"): "no",
                              (t[5], "refund"): "maybe so", (t[5], "swap"): "yes"})
        rows, stats, _, _, notes = run(broker, side="definite", doc=dneeds_doc(({**DNEED, "target": 1},)))
        by = {r["text"]: r for r in rows}
        self.assertEqual(set(by), {t[0], t[4], t[5]})  # blind swap (definite, wrong), unclear and invalid are not kept
        self.assertEqual([x for x in t if by.get(x, {}).get("admitted")], [t[0]])
        self.assertEqual(by[t[0]]["pair_check"], {"ab": "yes", "ba": "yes"})
        self.assertEqual(by[t[4]]["pair_check"], {"ab": "yes", "ba": "no"})
        self.assertEqual(by[t[5]]["pair_check"], {"ab": None, "ba": "yes"})  # unreadable: not a yes
        self.assertTrue(all(r["intended"] == "refund" and r["between"] == ["refund", "swap"] and r["version"] == "hard-clear-v1"
                            and r["model"] == hw.TEACHER for r in rows))
        s = stats["toy.kind|refund|swap"]
        self.assertEqual((s["written"], s["definite"], s["pair_checked"], s["admitted"]), (6, 3, 3, 1))
        self.assertEqual(s["blind"], {"refund": 3, "swap": 1, "unclear": 1, "nonsense": 1})
        self.assertEqual(notes["pair_check"]["admitted_iff"], "both orders answer yes")
        self.assertEqual((notes["version"], notes["side"]), ("hard-clear-v1", "definite"))

    def test_hard_ambigs_admitted_texts_are_a_dedupe_filter_only(self):
        t = [HA_ADMITTED, HA_REJECTED, *texts("C", 4)]
        broker = Broker([t], pair={(x, o): "yes" for x in t for o in ("refund", "swap")})
        rows, stats, _, files, _ = run(broker, side="definite", doc=dneeds_doc(({**DNEED, "target": 3},)))
        self.assertEqual({r["text"] for r in rows}, {HA_REJECTED, *texts("C", 4)})
        self.assertEqual(stats["toy.kind|refund|swap"]["filtered"], {"hard_ambig": 1})
        pair_texts = {b["messages"][0]["content"].split("Text:\n", 1)[1].split("\n\n", 1)[0]
                      for b, k in zip(broker.bodies, broker.kinds()) if k == "pair"}
        self.assertNotIn(HA_ADMITTED, pair_texts)
        self.assertEqual(files[hw.HARD_FILE], HA_BYTES)  # HARD-AMBIG's file is read, never written

    def test_hard_ambigs_file_off_its_pinned_sha_is_refused(self):
        with self.assertRaises(hw.Refused):
            run(Broker([texts("D")]), side="definite", doc=dneeds_doc(ha_sha="0" * 64))

    def test_the_needs_kind_must_match_the_side(self):
        with self.assertRaises(hw.Refused):
            run(Broker([texts("E")]), side="definite", doc=needs_doc())
        bad = json.loads(dneeds_doc())
        bad["kind"] = "hard-ambig-needs"
        with self.assertRaises(hw.Refused):
            run(Broker([texts("E")]), side="definite", doc=(json.dumps(bad) + "\n").encode())

    def test_definite_needs_refusals(self):
        for need, spec in (({**DNEED, "between": ["refund", "refund"]}, SPEC), ({**DNEED, "between": ["refund", "nope"]}, SPEC),
                           (DNEED, {**SPEC, "slots": {"item": "a mug"}}),
                           (DNEED, {**SPEC, "extra": {"refund": {"as": "refund", "brief": "it names a date"}}}),
                           ({**DNEED, "target": 0}, SPEC)):
            with self.subTest(need=need, spec=sorted(spec)), self.assertRaises(hw.Refused):
                run(Broker([texts("F")]), side="definite", doc=dneeds_doc((need,)), spec=spec)

    def test_a_resumed_definite_run_sends_no_job_twice(self):
        with tempfile.TemporaryDirectory() as d:
            yes = {(x, o): "yes" for x in texts("G") for o in ("refund", "swap")}
            rows1, _, drafts1, _, _ = run(Broker([texts("G")], pair=yes), side="definite", folder=d)
            again = Broker([])
            rows2, _, drafts2, _, _ = run(again, side="definite", folder=d)
        self.assertEqual(again.bodies, [])
        self.assertEqual((rows1, drafts1), (rows2, drafts2))


if __name__ == "__main__":
    unittest.main()
