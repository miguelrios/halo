"""The clean recipe's guards: no training row may take text from a writer whose output may not train a released model
(the 1017 banks, served through Fireworks AI), and the 45 teacher items are re-worded with the generator's own spec."""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

RECIPE = Path(__file__).resolve().parents[1]
WORK = RECIPE.parent
for _p in (RECIPE, WORK / "worlds", WORK / "halo_env", WORK / "bridge", WORK / "modal_launch"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import clean_rows as C  # noqa: E402
from halo_worlds import bank  # noqa: E402

BRIER = WORK / "recipe/qwen3.8-27b/brier/v1.rows.jsonl"
DOSE3 = WORK / "recipe/qwen3.8-27b/data/dose3/messages.jsonl"
LABELS = WORK / "worlds/judge_rows/judge-labels.jsonl"
# BA4's own files, as they were before the clean rows landed in their place (d2d596a08), read from the work
# repository's history by sha256; the fork carries no history, so the tests that need them skip there.
BA4_FILES = {"recipe/qwen3.8-27b/brier/v1.rows.jsonl": "702de78b293c50b6a93d9e80d8fcbf8758aac2397acff8373b1539e4b2832e14",
             "worlds/judge_rows/judge-labels.jsonl": "fb538f6569c07b48aa66221709a158a52f72204f6725ca3ca414b23e7af8679e"}


def _ba4_rows(path: str) -> list[dict]:
    import hashlib

    got = subprocess.run(["git", "-C", str(WORK), "cat-file", "blob", f"d2d596a08:{path}"], capture_output=True)
    if got.returncode or hashlib.sha256(got.stdout).hexdigest() != BA4_FILES[path]:
        pytest.skip(f"BA4's {path} is not in this checkout's history")
    return [json.loads(line) for line in got.stdout.decode("utf-8").splitlines() if line.strip()]


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# The 1017 banks stay in the work repo and out of the fork (fork-paths excludes them): tests that read them skip there.
HAS_1017 = (bank.ROOT / "claims" / "train_texts_1017.jsonl").exists()
needs_1017 = pytest.mark.skipif(not HAS_1017, reason="the 1017 banks are not in this tree (the fork leaves them out)")
# The full clean label file (results/clean-step2/) holds the rows the Brier build left out; the fork does not ship it.
CLEAN_LABELS = WORK / "results/clean-step2/labels/judge-labels.jsonl"
needs_clean_labels = pytest.mark.skipif(not CLEAN_LABELS.is_file(), reason="the full clean labels are not in this tree (the fork)")


def _a_1017_text() -> str:
    """A 1017 bank text read at test time, so this file holds none verbatim: the first claims row of 12 words or more."""
    rows = (json.loads(x) for x in (bank.ROOT / "claims" / "train_texts_1017.jsonl").read_text().splitlines() if x.strip())
    return next(r["text"] for r in rows if len(r["text"].split()) >= 12 and "{" not in r["text"])


@pytest.fixture(scope="module")
def banktext():
    return C.BankText()


# ------------------------------------------------------------------------------------------- the bank switch


def test_the_1017_bank_is_refused_for_training_data(monkeypatch):
    monkeypatch.setenv("HALO_TEXT_BANK", "1017")
    assert bank.writer() == "1017" and bank.WRITERS["1017"]["model"] == "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    assert bank.WRITERS["1017"]["train"] is False
    with pytest.raises(bank.Untrainable, match="the 1017 bank .* may not train a released model"):
        bank.require_trainable("brier rows")
    monkeypatch.delenv("HALO_TEXT_BANK")  # the fork's default and its committed WRITER: the Qwen bank
    assert bank.DEFAULT_WRITER == "qwen38" and (bank.ROOT / "WRITER").read_text() == "qwen38\n" and bank.writer() == "qwen38"


def test_a_trainable_writer_is_accepted_and_reads_its_own_file(monkeypatch):
    monkeypatch.setenv("HALO_TEXT_BANK", "qwen38")
    assert bank.require_trainable("brier rows") == "qwen38"
    assert bank.file_name() == "train_texts_qwen38.jsonl"


def test_an_unknown_writer_is_refused(monkeypatch):
    monkeypatch.setenv("HALO_TEXT_BANK", "someone")
    with pytest.raises(SystemExit, match="names no known writer"):
        bank.writer()


class _Item:
    texts = "train"

    def __init__(self):
        self.notes = {}


def test_a_trainable_writer_never_falls_back_to_the_hand_written_texts(monkeypatch):
    monkeypatch.setenv("HALO_TEXT_BANK", "qwen38")
    monkeypatch.setattr(bank, "_ROWS", {})
    with pytest.raises(SystemExit, match="never falls back to the hand-written evaluation texts"):
        bank.draw(_Item(), random.Random(0), "q.none", "yes", ["a hand-written text"])
    with pytest.raises(SystemExit, match="never falls back to the hand-written evaluation texts"):
        bank.sample(_Item(), random.Random(0), "q.none", "yes", ["one", "two"], 1)


class _EvalItem(_Item):
    texts = "eval"


def test_any_training_world_draw_refuses_the_1017_bank_and_eval_draws_do_not(monkeypatch):
    """A training-world sample (a train family below the seed limit) draws through bank.draw/sample, locally or in a
    container that mounts the tree: it refuses an untrainable writer; an eval item takes its hand-written text."""
    monkeypatch.setenv("HALO_TEXT_BANK", "1017")
    monkeypatch.delenv("HALO_REPRODUCE_RECORD", raising=False)
    monkeypatch.setattr(bank, "ROOT", Path("/nonexistent-bank-root"))
    with pytest.raises(bank.Untrainable, match=r"a training-world draw \(claims.cause\): the 1017 bank"):
        bank.draw(_Item(), random.Random(0), "claims.cause", "theft", ["a hand-written text"])
    with pytest.raises(bank.Untrainable, match=r"a training-world draw \(claims.cause\): the 1017 bank"):
        bank.sample(_Item(), random.Random(0), "claims.cause", "theft", ["one", "two"], 1)
    assert bank.draw(_EvalItem(), random.Random(0), "claims.cause", "theft", ["a hand-written text"]) == "a hand-written text"


def test_the_recorded_writer_still_falls_back_as_it_did_when_reproducing_the_record(monkeypatch):
    monkeypatch.setenv("HALO_TEXT_BANK", "1017")
    monkeypatch.setenv("HALO_REPRODUCE_RECORD", "1")
    monkeypatch.setattr(bank, "_ROWS", {})
    item = _Item()
    assert bank.draw(item, random.Random(0), "q.none", "yes", ["a hand-written text"]) == "a hand-written text"
    assert item.notes["hand_written_texts"] == [("q.none", "yes")]


def test_a_bank_row_written_by_another_model_is_refused(monkeypatch, tmp_path):
    monkeypatch.setenv("HALO_TEXT_BANK", "1017")
    (tmp_path / "toy").mkdir()
    (tmp_path / "toy" / "train_texts_1017.jsonl").write_text(json.dumps(
        {"question": "toy.q", "intended": "yes", "between": None, "text": "a text", "model": "someone/else"}) + "\n")
    monkeypatch.setattr(bank, "ROOT", tmp_path)
    monkeypatch.setattr(bank, "_ROWS", None)  # first: teardown puts back the real cache, not this test's partial one
    with pytest.raises(SystemExit, match="a row written by someone/else, not deepseek-ai/DeepSeek-V4.1-Flash-1017"):
        bank.rows(reload=True)
    monkeypatch.setattr(bank, "_ROWS", None)


@pytest.mark.parametrize("writer_name, model, want", [
    ("qwen38", "deepseek-ai/DeepSeek-V4.1-Flash-1017", "is not the qwen38 bank's writer Qwen/Qwen3.8-27B"),
    ("1017", "Qwen/Qwen3.8-27B", "is not the 1017 bank's writer deepseek-ai/DeepSeek-V4.1-Flash-1017"),
])
def test_the_bank_writer_refuses_a_model_that_is_not_the_banks_writer(tmp_path, writer_name, model, want):
    env = {k: v for k, v in os.environ.items() if k not in ("HALO_TEXT_BANK", "PYTEST_ADDOPTS")}
    if writer_name:
        env["HALO_TEXT_BANK"] = writer_name
    env["PYTHONPATH"] = os.pathsep.join(str(WORK / d) for d in ("worlds", "halo_env", "bridge"))
    run = subprocess.run([sys.executable, str(WORK / "worlds/tools/write_train_texts.py"), "--base_url", "http://127.0.0.1:9/v1",
                          "--model", model], capture_output=True, text=True, env=env, cwd=tmp_path, timeout=120)  # fmt: skip
    assert run.returncode != 0
    assert want in run.stderr


# ------------------------------------------------------------------------------------------- the row check


@needs_1017
def test_a_re_cased_padded_bank_text_is_refused_and_a_plain_one_passes(banktext):
    text = _a_1017_text()
    assert banktext.holds(f"hi team, {text.lower()} hope you're having a good week. thx")
    assert not banktext.holds("The parcel arrived today and the lamp works as described, thank you for the quick help.")


def _item(question: str, options: list[tuple[str, str]], record: str, iid: str = "judge/composed/x/0/400000/q") -> dict:
    letters = "ABCDE"[:len(options)]
    user = (f"Record:\n{json.dumps({'message': record}, indent=1)}\n\nQuestion: {question}\nOptions:\n"
            + "".join(f"{lab}. {o}: {c}\n" for lab, (o, c) in zip(letters, options))
            + f"Answer with exactly one of: {', '.join(letters)}.")
    return {"kind": "item", "id": iid, "rows": [{"prompt": [{"role": "system", "content": "s"}, {"role": "user", "content": user}]}]}


def test_the_check_refuses_teacher_items_and_wording_that_is_not_the_specs(banktext):
    spec = bank.SPECS["orders.complaint"]
    opts = [(o, c) for o, c in spec["options"].items()] + [("unclear", C.UNCLEAR_TEXT)]
    clean = "The parcel arrived today and the lamp works as described, thank you for the quick help."
    assert C.check_rows([_item(spec["question"], opts, clean)], banktext) == {}
    teacher = _item(spec["question"], opts, clean, iid="judge/teacher/orders.complaint_triage/0/400000/category")
    assert C.check_rows([teacher], banktext) == {teacher["id"]: ["teacher item"]}
    other_q = _item("Read the customer's message and decide what it is mainly about.", opts, clean)
    assert C.check_rows([other_q], banktext) == {other_q["id"]: ["question not the generator's"]}
    other_opts = _item(spec["question"], [(o, c + " Really.") for o, c in opts], clean)
    assert C.check_rows([other_opts], banktext) == {other_opts["id"]: ["options not the spec's"]}


@needs_1017
def test_the_committed_clean_brier_rows_pass_the_check(banktext):
    rows = _jsonl(BRIER)
    assert C.check_rows(rows, banktext) == {}
    assert sum(r.get("kind") == "item" for r in rows) == 594 and sum(r.get("kind") == "retention" for r in rows) == 277


@needs_1017
def test_the_check_refuses_ba4s_brier_rows(banktext):
    rows = _ba4_rows("recipe/qwen3.8-27b/brier/v1.rows.jsonl")
    refused = C.check_rows(rows, banktext)
    items = [r for r in rows if r.get("kind") == "item"]
    teacher = [r for r in items if "/teacher/" in r["id"]]
    assert len(items) == 605 and len(teacher) == 45
    assert all({"teacher item", "question not the generator's"} <= set(refused[r["id"]]) for r in teacher)
    composed_flagged = [r for r in items if "/composed/" in r["id"] and "untrainable bank text" in refused.get(r["id"], [])]
    assert len(composed_flagged) == 537  # of 560; the text check is not the guarantee (see clean_rows' notes)


@needs_1017
def test_the_clean_dose3s_replay_rows_pass_and_four_gated_rows_share_a_stock_run(banktext):
    # the clean DOSE3 v2 (acef93df): Qwen bank text and stock Qwen replies; 4 of its 76 gated rows share a stock
    # eight-word run with some 1017 text, at most 1.3% of a message's runs (v1's 3372c052: 6 of 139; BA4's: 56 of 103)
    rows = _jsonl(DOSE3)
    refused = C.check_rows(rows, banktext)
    assert sum(r["source"] == "self-replay" and r["id"] in refused for r in rows) == 0
    assert sum(r["source"] == "bmin-self-gated" and r["id"] in refused for r in rows) == 4  # of 76


def test_the_teacher_items_are_re_worded_with_the_spec_and_keep_record_order_and_letter(banktext):
    import calib_rows

    rows = _ba4_rows("worlds/judge_rows/judge-labels.jsonl")
    out = [C.teacher_to_spec(r, calib_rows.Renderer()) for r in rows]
    dropped = [r for r, o in zip(rows, out) if o is None]
    assert len(dropped) == 6 and all("/teacher/" in r["id"] and json.loads(r["provenance"])["question_type"] != "choice" for r in dropped)
    out = [o for o in out if o is not None]
    reworded = [r for r in out if "reworded_from" in r]
    assert len(reworded) == 45
    assert sorted({r["family_id"] for r in reworded}) == ["orders.complaint_triage", "support.route_ticket"]
    by_id = {r["id"]: r for r in rows}
    specs = C._spec_by_question()
    for new in reworded:
        old = by_id[new["reworded_from"]]
        assert new["id"] == old["id"].replace("judge/teacher/", "judge/spec/", 1)
        assert new["messages"][2] == old["messages"][2] and new["messages"][0] == old["messages"][0]
        (state_old, _, opts_old), (state_new, q_new, opts_new) = (C._request(old["messages"][1]["content"]),
                                                                    C._request(new["messages"][1]["content"]))
        assert state_new == state_old and [o for o, _ in opts_new] == [o for o, _ in opts_old]
        assert q_new in specs and C.refusals_of_request(new["messages"][1]["content"], specs) == []
    kept = [r for r in rows if "/teacher/" not in r["id"]]
    assert [o for o in out if "reworded_from" not in o] == kept and len(out) == len(rows) - 6
    assert not any("/teacher/" in o["id"] for o in out)


# ------------------------------------------------------------------------------------------- the writer's examples


def _writer():
    import importlib.util

    spec = importlib.util.spec_from_file_location("clean_test_write_train_texts", WORK / "worlds/tools/write_train_texts.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_writer_keeps_only_its_own_rows_and_examples():
    w = _writer()
    own = {"model": "Qwen/Qwen3.8-27B", "text": "a"}
    assert w.own_rows([own, {**own, "examples": {"written_by": "Qwen/Qwen3.8-27B", "shown": 3}}], "Qwen/Qwen3.8-27B", "f")
    with pytest.raises(SystemExit, match=r"1 rows were not written by Qwen/Qwen3.8-27B alone \(first: 'deepseek-ai/DeepSeek-V4.1-Flash-1017'"):
        w.own_rows([own, {"model": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "text": "b"}], "Qwen/Qwen3.8-27B", "f")
    with pytest.raises(SystemExit, match="examples by 'deepseek-ai/DeepSeek-V4.1-Flash-1017'"):
        w.own_rows([{**own, "examples": {"written_by": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "shown": 5}}], "Qwen/Qwen3.8-27B", "f")


def test_a_rewrite_refuses_a_bank_file_holding_1017_texts_before_any_call(monkeypatch, tmp_path):
    """The 1017 top-up showed the writer kept 1017 texts as examples: a Qwen rewrite whose file holds one stops at load,
    before it sends anything (the base URL is a closed port)."""
    w = _writer()
    monkeypatch.setenv("HALO_TEXT_BANK", "qwen38")
    monkeypatch.setattr(bank, "ROOT", tmp_path)
    (tmp_path / "billing").mkdir()
    row = {"between": None, "intended": "meals", "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "question": "billing.expense",
           "text": "Client lunch mtg"}
    (tmp_path / "billing" / "train_texts_qwen38.jsonl").write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(sys, "argv", ["write_train_texts.py", "--base_url", "http://127.0.0.1:9/v1", "--model", "Qwen/Qwen3.8-27B",
                                      "--only", "billing", "--examples", "3", "--rounds", "1"])
    monkeypatch.setattr(w.urllib.request, "urlopen", lambda *a, **k: pytest.fail("the writer sent a request"))
    with pytest.raises(SystemExit, match="not written by Qwen/Qwen3.8-27B alone"):
        w.main()


# ------------------------------------------------------------------------------------------- the clean builds


def test_judge_rows_build_refuses_the_1017_bank_unless_reproducing_the_record(monkeypatch, tmp_path):
    import importlib.util

    monkeypatch.setenv("HALO_TEXT_BANK", "1017")
    # build --reproduce_record writes os.environ itself: setting then deleting here records the variable as absent, so
    # the teardown removes what the build set and no later test runs with the flag on
    monkeypatch.setenv("HALO_REPRODUCE_RECORD", "")
    monkeypatch.delenv("HALO_REPRODUCE_RECORD")
    spec = importlib.util.spec_from_file_location("clean_test_judge_rows", WORK / "worlds/tools/judge_rows.py")
    jr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(jr)
    with pytest.raises(bank.Untrainable, match="judge_rows build: the 1017 bank"):
        jr.main(["build", "--rows", str(tmp_path / "none.jsonl"), "--out", str(tmp_path / "out")])
    with pytest.raises(FileNotFoundError):  # past the writer check: the reproduction reads its rows
        jr.main(["build", "--rows", str(tmp_path / "none.jsonl"), "--out", str(tmp_path / "out"), "--reproduce_record"])


def _write(path: Path, rows: list[dict]) -> str:
    import hashlib

    raw = "".join(json.dumps(r) + "\n" for r in rows).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def test_the_clean_build_refuses_the_1017_bank_a_teacher_row_and_a_wrong_pin(monkeypatch, tmp_path):
    labels, dose = tmp_path / "labels.jsonl", tmp_path / "dose.jsonl"
    lsha = _write(labels, [{"id": "judge/teacher/orders.complaint_triage/0/400000/category"}])
    dsha = _write(dose, [{"id": "replay/0", "source": "self-replay", "messages": []}])
    monkeypatch.setenv("HALO_TEXT_BANK", "1017")
    with pytest.raises(bank.Untrainable, match="clean Brier rows: the 1017 bank"):
        C.build(labels, lsha, dose, dsha, tmp_path / "out")
    monkeypatch.setenv("HALO_TEXT_BANK", "qwen38")
    with pytest.raises(C.Refused, match="is not sha256 0000"):
        C.build(labels, "0000", dose, dsha, tmp_path / "out")
    with pytest.raises(C.Refused, match="teacher rows left; run `labels` first"):
        C.build(labels, lsha, dose, dsha, tmp_path / "out")


@needs_1017
def test_the_clean_build_checks_what_the_builder_wrote_and_writes_nothing_on_a_refusal(monkeypatch, tmp_path, banktext):
    import brier_rows as br

    monkeypatch.setenv("HALO_TEXT_BANK", "qwen38")
    labels, dose = tmp_path / "labels.jsonl", tmp_path / "dose.jsonl"
    lsha = _write(labels, [{"id": "judge/composed/x/0/400000/q"}])
    dsha = _write(dose, [{"id": "replay/0", "source": "self-replay", "messages": []}])
    spec = bank.SPECS["orders.complaint"]
    opts = [(o, c) for o, c in spec["options"].items()] + [("unclear", C.UNCLEAR_TEXT)]
    seen = {}

    def fake_build(data_rows):
        def build(guards=None, renderer=None):
            seen["pins"] = (br.SOURCE, br.RETENTION)
            data = "".join(json.dumps(r) + "\n" for r in data_rows).encode()
            return data, {"rows_sha256": "f" * 64, "items": {"kept": 1}, "retention": {"kept": 1}}
        return build

    dirty = _item(spec["question"], opts, f"Hi team, {_a_1017_text()} thx")
    monkeypatch.setattr(br, "build", fake_build([dirty]))
    with pytest.raises(C.Refused, match=r"check refuses 1 built rows: \{'untrainable bank text': 1\}"):
        C.build(labels, lsha, dose, dsha, tmp_path / "out", banktext=banktext)
    assert not (tmp_path / "out").exists()
    assert seen["pins"][0]["sha256"] == lsha and seen["pins"][1] == {"path": str(dose.resolve()), "sha256": dsha, "rows": 1,
                                                                     "sources": {"self-replay": 1}}
    assert br.SOURCE["sha256"] == "da9ff6aee2b1006665fc0ff44849ac51d5c7b1101808178ca3647048856c118f"  # the pins are put back
    clean = _item(spec["question"], opts, "The parcel arrived today and the lamp works as described, thank you for the quick help.")
    monkeypatch.setattr(br, "build", fake_build([clean]))
    receipt = C.build(labels, lsha, dose, dsha, tmp_path / "out", banktext=banktext)
    assert receipt["writer"] == {"bank": "qwen38", "model": "Qwen/Qwen3.8-27B", "file": "train_texts_qwen38.jsonl"}
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["receipt.json", "v1.rows-manifest.json", "v1.rows.jsonl"]


def test_the_committed_writer_file_picks_the_bank_and_the_environment_overrides_it(monkeypatch, tmp_path):
    monkeypatch.delenv("HALO_TEXT_BANK", raising=False)
    monkeypatch.setattr(bank, "ROOT", tmp_path)
    assert bank.writer() == "qwen38"  # no WRITER file: the fork's default
    (tmp_path / "WRITER").write_text("1017\n")
    assert bank.writer() == "1017" and bank.path("claims") == tmp_path / "claims" / "train_texts_1017.jsonl"
    monkeypatch.setenv("HALO_TEXT_BANK", "qwen38")
    assert bank.writer() == "qwen38" and bank.path("claims") == tmp_path / "claims" / "train_texts_qwen38.jsonl"


def test_the_harvest_pool_builder_refuses_the_1017_bank_for_a_clean_pool(monkeypatch, tmp_path):
    import importlib.util

    monkeypatch.setenv("HALO_TEXT_BANK", "1017")
    spec = importlib.util.spec_from_file_location("clean_test_build_r4harvest", WORK / "results/r4harvest/build_r4harvest.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with pytest.raises(bank.Untrainable, match="r4harvest build --out: the 1017 bank"):
        mod.main(["build", "--out", str(tmp_path / "pool")])
    assert not (tmp_path / "pool").exists()


# ------------------------------------------------------------------------------------------- the overlap rule


def test_the_overlap_rule_drops_copies_and_keeps_stock_phrases():
    import bank_overlap as O

    same = {O._norm("Withdraw the claim.")}
    runs = set(O._runs("sorry for the delay in getting back to you about the parcel that never came"))
    assert O.judge("withdraw the CLAIM", same, runs)[0]  # identical after norm
    copied = "sorry for the delay in getting back to you about the parcel"
    assert O.judge(copied, same, runs)[0] and O.judge(copied, same, runs)[1] > O.SHARE
    stock = "Hi, sorry for the delay in getting back to you, but the invoice for March still shows the old address and the wrong rate"
    drop, share, shared = O.judge(stock, same, runs)
    assert not drop and 0 < share <= O.SHARE and shared


@needs_1017
def test_the_committed_qwen_bank_satisfies_the_overlap_rule_and_its_report():
    import bank_overlap as O

    report = json.loads((bank.ROOT / "overlap-qwen38-vs-1017.json").read_text())
    assert report["rule"] == {"identical_after_norm": True, "share_over": 0.5, "run_words": 8}
    assert len(report["dropped"]) == 5
    same, runs = O.reference()
    for app, f in report["files"].items():
        path = bank.ROOT / app / "train_texts_qwen38.jsonl"
        assert __import__("hashlib").sha256(path.read_bytes()).hexdigest() == f["after"]["sha256"]
        assert not any(O.judge(json.loads(x)["text"], same, runs)[0] for x in path.read_text().splitlines() if x.strip())


# ------------------------------------------------------------------------------------------- task paraphrases


def test_the_paraphrased_view_refuses_an_untrainable_writers_paraphrases(monkeypatch):
    """The harvest's worlds (composed_worlds:judged) serve compose.paraphrased: a 1017 paraphrase may not reach a
    training world; a trainable writer's may; reproducing a record may read the 1017 set."""
    from halo_worlds.compose import paraphrase, paraphrased

    monkeypatch.delenv("HALO_REPRODUCE_RECORD", raising=False)
    fams = [f for f in __import__("halo_worlds.compose", fromlist=["composed"]).composed()][:2]
    rows = {f.id: {"text": f"reworded {i}", "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                   "template": paraphrase.digest(f.task)} for i, f in enumerate(fams)}
    monkeypatch.setattr(paraphrase, "_CACHE", rows)
    with pytest.raises(bank.Untrainable, match=r"paraphrased families: task paraphrases written by \['deepseek-ai/DeepSeek-V4.1-Flash-1017'\]"):
        paraphrased.families()
    monkeypatch.setenv("HALO_REPRODUCE_RECORD", "1")
    assert [f.task for f in paraphrased.families()] == ["reworded 0", "reworded 1"]
    monkeypatch.delenv("HALO_REPRODUCE_RECORD")
    monkeypatch.setattr(paraphrase, "_CACHE", {k: {**v, "model": "Qwen/Qwen3.8-27B"} for k, v in rows.items()})
    assert [f.task for f in paraphrased.families()] == ["reworded 0", "reworded 1"]
    monkeypatch.setattr(paraphrase, "_CACHE", {k: {**v, "model": "someone/else"} for k, v in rows.items()})
    with pytest.raises(bank.Untrainable, match="someone/else"):
        paraphrased.families()


def test_the_paraphrase_writer_keeps_one_writer_per_file(monkeypatch, tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("clean_test_paraphrase_composed", WORK / "worlds/tools/paraphrase_composed.py")
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    out = tmp_path / "paraphrases.json"
    out.write_text(json.dumps({"x": {"text": "t", "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "template": "0"}}))
    monkeypatch.setattr(w.urllib.request, "urlopen", lambda *a, **k: pytest.fail("the writer sent a request"))
    monkeypatch.setattr(sys, "argv", ["paraphrase_composed.py", "--base_url", "http://127.0.0.1:9/v1", "--model", "Qwen/Qwen3.8-27B",
                                      "--out", str(out), "--limit", "1"])
    with pytest.raises(SystemExit, match=r"holds paraphrases by \['deepseek-ai/DeepSeek-V4.1-Flash-1017'\], not Qwen/Qwen3.8-27B"):
        w.main()


# ------------------------------------------------------------------------------------------- labels without teacher scripts


def _judge_rows():
    import importlib.util

    spec = importlib.util.spec_from_file_location("clean_test_judge_rows_g", WORK / "worlds/tools/judge_rows.py")
    jr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(jr)
    return jr


SFT = WORK / "halo_env/data/sft-q3b-js-train6h/messages.jsonl"


@pytest.mark.skipif(not SFT.exists(), reason="the SFT build is not in this tree (the fork leaves it out)")
def test_the_composer_writes_the_sft_builds_composed_scripts_byte_for_byte():
    jr = _judge_rows()
    from_file = [e for e in jr.scripts_of(SFT, jr.BUILD_SHA256) if e["source"] == "composed"]
    composer = jr.scripts_of_composer()
    assert [(e["family_id"], e["script"]) for e in composer] == [(e["family_id"], e["script"]) for e in from_file]
    assert len(composer) == 108


def test_the_generator_items_are_the_worlds_own_labels_in_the_specs_wording(monkeypatch):
    monkeypatch.setenv("HALO_TEXT_BANK", "qwen38")
    jr = _judge_rows()
    jr.listen()
    capture = jr.Capture()
    try:
        first = jr.generator_candidates("orders.complaint_triage", list(range(400000, 400012)), capture)
        again = jr.generator_candidates("orders.complaint_triage", list(range(400000, 400012)), capture)
    finally:
        capture.close()
    import halo_worlds

    assert first and [c["messages"] for c in first] == [c["messages"] for c in again]
    spec = bank.SPECS["orders.complaint"]
    for c in first:
        assert c["source"] == "generator" and c["request"]["questions"]["category"]["instructions"] == spec["question"]
        crit = c["request"]["questions"]["category"]["criteria"]
        assert crit == {**spec["options"], "unclear": C.UNCLEAR_TEXT}
        lab = next(x for x in halo_worlds.get(c["family_id"]).sample(c["seed"]).labels if x["question"] == spec["question"])
        assert c["option"] == ("unclear" if lab["answer"] == halo_worlds.UNSURE else lab["answer"])
        assert c["draws"] and all(d["source"] == "bank" for d in c["draws"])
    quota = {"damaged": 1, "other": 1}
    picked = jr.pick_quota(first, quota, set())
    assert sorted(c["option"] for c in picked) == ["damaged", "other"]
    with pytest.raises(SystemExit, match="the generator gave too few items"):
        jr.pick_quota(first, {"damaged": 99}, set())


def test_the_clean_label_build_reads_no_sft_file_and_runs_no_teacher_script(monkeypatch, tmp_path):
    """--scripts composer with the generator items: no path of the SFT build (0823e283) is opened, no entry is a
    teacher's, and every row is composed or generator."""
    import shutil

    if not shutil.which("node") and not os.environ.get("HALO_NODE"):
        pytest.skip("needs node for the composed scripts")
    monkeypatch.setenv("HALO_TEXT_BANK", "qwen38")
    jr = _judge_rows()
    opened = []
    sys.addaudithook(lambda ev, args: opened.append(str(args[0])) if ev == "open" and args and isinstance(args[0], (str, os.PathLike)) else None)
    quota = tmp_path / "quota.json"
    quota.write_text(json.dumps({"quota": {"orders.complaint_triage": {"damaged": 1}}}))
    jr.main(["build", "--scripts", "composer", "--out", str(tmp_path / "out"), "--seeds", "2", "--limit_scripts", "2",
             "--rows_n", "3", "--workers", "2", "--generator_items", str(quota)])
    assert not [p for p in opened if "sft-q3b-js-train6h" in p]
    rows = [json.loads(x) for x in (tmp_path / "out" / "judge-labels.jsonl").read_text().splitlines()]
    assert rows and {json.loads(r["provenance"])["script_source"] for r in rows} <= {"composed", "generator"}
    assert all(r["teacher_model"] is None and "/teacher/" not in r["id"] for r in rows)
    assert {json.loads(r["provenance"])["text_by"] for r in rows} == {"Qwen/Qwen3.8-27B"}


def test_the_generator_items_spec_names_its_own_seed_range():
    spec = json.loads((WORK / "recipe/qwen3.8-27b/clean/generator-items.json").read_text())
    assert spec["seeds"] == {"start": 400000, "count": 300}
    assert sum(sum(q.values()) for q in spec["quota"].values()) == 45


def test_the_generator_items_find_a_record_held_in_a_world_table(monkeypatch):
    """support.route_ticket's text is the ticket's body in the world's tickets table, not an input: the generator item's
    record is that field (the 14:59 rerun found none and named the family "?")."""
    monkeypatch.setenv("HALO_TEXT_BANK", "qwen38")
    jr = _judge_rows()
    jr.listen()
    capture = jr.Capture()
    try:
        got = jr.generator_candidates("support.route_ticket", list(range(400000, 400012)), capture)
    finally:
        capture.close()
    assert len(got) == 12 and all(list(c["request"]["state"]) == ["body"] for c in got)
    with pytest.raises(SystemExit, match="support.route_ticket: the generator gave too few items"):
        jr.pick_quota([], {"billing": 1}, set(), family_id="support.route_ticket")


OTHER = "A question or request about something else, not the item's condition, identity or delivery date."


def test_the_generator_items_spec_overrides_only_complaint_triages_other_criterion():
    spec = json.loads((WORK / "recipe/qwen3.8-27b/clean/generator-items.json").read_text())
    assert spec["criteria_override"] == {"orders.complaint_triage": {"other": OTHER}}


def test_the_other_override_is_the_only_wording_change_and_reads_as_no_catch_all(monkeypatch):
    monkeypatch.setenv("HALO_TEXT_BANK", "qwen38")
    jr = _judge_rows()
    assert not jr.CATCH_ALL.search(OTHER)
    assert jr.CATCH_ALL.search(bank.SPECS["orders.complaint"]["options"]["other"])  # why the override exists
    jr.listen()
    capture = jr.Capture()
    try:
        got = jr.generator_candidates("orders.complaint_triage", list(range(400000, 400006)), capture, {"other": OTHER})
        with pytest.raises(SystemExit, match="reads as a catch-all"):
            jr.generator_candidates("orders.complaint_triage", [400000], capture, {"other": "Anything else."})
    finally:
        capture.close()
    want = {**bank.SPECS["orders.complaint"]["options"], "unclear": C.UNCLEAR_TEXT, "other": OTHER}
    assert got and all(c["request"]["questions"]["category"]["criteria"] == want for c in got)
    assert bank.SPECS["orders.complaint"]["options"]["other"] != OTHER  # the bank spec itself is untouched


def test_the_check_takes_the_recorded_override_on_that_familys_generator_items_only(banktext):
    spec = bank.SPECS["orders.complaint"]
    opts = [(o, OTHER if o == "other" else c) for o, c in spec["options"].items()] + [("unclear", C.UNCLEAR_TEXT)]
    clean = "The parcel arrived today and the lamp works as described, thank you for the quick help."
    gen = _item(spec["question"], opts, clean, iid="judge/generator/orders.complaint_triage/857c4580f57e6591/400000/category")
    assert C.check_rows([gen], banktext) == {}
    for iid in ("judge/composed/orders.complaint_triage/0/400000/category",
                "judge/generator/orders.other_family/0/400000/category"):
        assert C.check_rows([_item(spec["question"], opts, clean, iid=iid)], banktext) == {iid: ["options not the spec's"]}
    worded = _item(spec["question"], [(o, c + " Really.") if o == "other" else (o, c) for o, c in opts], clean, iid=gen["id"])
    assert C.check_rows([worded], banktext) == {gen["id"]: ["options not the spec's"]}


# ---------------------------------------------------------- the composer's own wording; bank-text items left out


@needs_1017
def test_the_composers_own_fact_strings_are_not_1017_text(banktext):
    # compose/apps/repairs.py and rentals.py wrote these (c2ea29c1e, before the 1017 bank landed); some 1017 texts reuse them
    for ours in ("The part has been sent and is on its way.",
                 "The unit is in good order: normal wear only, nothing to clean or repair."):
        assert not banktext.holds(f"Record: {ours}")
    assert banktext.template_runs_exempt == 28  # the 26 of today's composer, plus 2 of a panel line since re-worded
    assert banktext.holds(f"hi team, {_a_1017_text()} thx")  # 1017's own wording is still found


@needs_1017
def test_the_exemption_is_the_composer_source_read_by_git_at_an_ancestor_of_the_1017_bank_landing(monkeypatch):
    src = C.COMPOSER_SOURCE
    assert src == {"commit": "c2ea29c1e107a68fd535b9437081c61385d4eb40", "dir": "worlds/halo_worlds/compose/apps/",
                   "before": "629bc29b5bbb0b0a952cc6dc27c87e007413f5bb"}
    files = C.composer_source()
    assert sorted(files) == [f"worlds/halo_worlds/compose/apps/{n}.py" for n in
                             ("__init__", "_dsl", "claims", "fleet", "grants", "library", "rentals", "repairs")]
    runs = C.composer_runs(files)
    assert "the part has been sent and is on" in runs and "has been sent and is on its way" in runs
    w = bank.norm(_a_1017_text()).split()
    assert " ".join(w[:C.RUN]) not in runs  # a run found only in 1017 text is not exempt
    monkeypatch.setitem(C.COMPOSER_SOURCE, "commit", src["before"])  # a later commit is no ancestor of an earlier one
    monkeypatch.setitem(C.COMPOSER_SOURCE, "before", "c2ea29c1e107a68fd535b9437081c61385d4eb40")
    with pytest.raises(C.Refused, match="is not an ancestor of"):
        C.composer_source()


def test_an_item_holding_1017_text_is_a_guard_conflict_and_is_left_out_like_one(banktext):
    class Base:
        def conflicts(self, rows, path=None):
            return {"r4bank_guard": [], "r5bank_guard": [], "train_fence": []}

        def record(self):
            return {"r4bank_manifest_sha256": "x"}

    spec = bank.SPECS["orders.complaint"]
    opts = [(o, c) for o, c in spec["options"].items()] + [("unclear", C.UNCLEAR_TEXT)]
    clean = _item(spec["question"], opts, "The parcel arrived today and the lamp works as described, thank you for the quick help.")
    clean_row = {"id": clean["id"], "messages": clean["rows"][0]["prompt"]}
    g = C.BankTextGuard(Base(), banktext)
    assert g.conflicts([clean_row]) == {"r4bank_guard": [], "r5bank_guard": [], "train_fence": [], "untrainable_bank_text": []}
    if HAS_1017:
        dirty = {"id": "judge/composed/x/1/400001/q/r2",
                 "messages": [{"role": "user", "content": f"Record:\n{{\"message\": \"hi team, {_a_1017_text()} thx\"}}"}]}
        assert g.conflicts([clean_row, dirty])["untrainable_bank_text"] == [dirty["id"]]
    rec = g.record()
    assert rec["r4bank_manifest_sha256"] == "x"
    assert rec["untrainable_bank_text"] == {"run_words": C.RUN, "bank_rows": banktext.rows,
                                            "template_runs_exempt": banktext.template_runs_exempt,
                                            "exempt_source": banktext.exempt_source,
                                            "left_out_ids": ["judge/composed/x/1/400001/q"] if HAS_1017 else [],
                                            "retention_rule": "identical, or more than 50% of a text's runs shared",
                                            "retention_kept_with_shared": {}}


def test_the_clean_build_hands_the_builder_the_defect_and_bank_text_guards(monkeypatch, tmp_path, banktext):
    import brier_rows as br

    monkeypatch.setenv("HALO_TEXT_BANK", "qwen38")
    labels, dose = tmp_path / "labels.jsonl", tmp_path / "dose.jsonl"
    lsha = _write(labels, [{"id": "judge/composed/x/0/400000/q"}])
    dsha = _write(dose, [{"id": "replay/0", "source": "self-replay", "messages": []}])
    seen = {}

    class Base:
        def conflicts(self, rows, path=None):
            return {}

        def record(self):
            return {}

    def build(guards=None, renderer=None):
        seen["guards"] = guards
        raise br.RowsRefused("stop here")

    monkeypatch.setattr(br, "build", build)
    with pytest.raises(br.RowsRefused):
        C.build(labels, lsha, dose, dsha, tmp_path / "out", guards=Base(), banktext=banktext)
    g = seen["guards"]  # the defect guard over the bank-text guard over the live guards
    assert isinstance(g, C.DefectGuard) and isinstance(g.base, C.BankTextGuard) and isinstance(g.base.base, Base)
    assert g.base.banktext is banktext and g.listed == C.listed_defects()


# ------------------------------------------------- retention rows: the landing rule's threshold (ruling R1, pending)

FILLER = ("the tenant wrote again on tuesday asking whether the office had received the signed form and whether anyone "
          "could confirm the date the keys should be returned to the front desk before noon")


def _ret(rid: str, text: str) -> dict:
    return {"kind": "retention", "id": rid, "source": "bmin-self-gated",
            "messages": [{"role": "user", "content": text}, {"role": "assistant", "content": "ok"}]}


@needs_1017
def test_a_retention_row_is_judged_by_the_landing_threshold_and_an_item_by_any_run(banktext):
    w = bank.norm(_a_1017_text()).split()
    stock = _ret("ret/stock", f"{' '.join(w[:C.RUN])} {FILLER}")  # one shared run among many: kept, and listed
    whole = _ret("ret/whole", _a_1017_text())  # a 1017 text as it is: identical after normalisation
    most = _ret("ret/most", f"{_a_1017_text()} thanks")  # more than half of its runs shared

    class Base:
        def conflicts(self, rows, path=None):
            return {}

        def record(self):
            return {}

    g = C.BankTextGuard(Base(), banktext, retention_path="recipe/x/dose3/messages.jsonl")
    got = g.conflicts([stock, whole, most], "recipe/x/dose3/messages.jsonl")
    assert got["untrainable_bank_text"] == ["ret/whole", "ret/most"]
    assert g.record()["untrainable_bank_text"]["retention_kept_with_shared"] == {"ret/stock": [" ".join(w[:C.RUN])]}
    assert g.conflicts([stock])["untrainable_bank_text"] == ["ret/stock"]  # the same text in an item: any run
    refused = C.check_rows([stock, whole, most], banktext)
    assert set(refused) == {"ret/whole", "ret/most"} and refused["ret/whole"] == ["untrainable bank text"]


# ------------------------------------------------------- rendering defects: left out like guard drops (amendment 7)


@pytest.mark.parametrize("text, rule", [
    ("I can't tell if I got the shampoo bar instead of the shampoo bar or if it was late.", "same_product_both_sides"),
    ("Regarding order #4592, it arrived late. Order number is ORD-5911.", "more_than_one_order_number"),
    ("Sorry for the short text, stuck in traffic. Sorry for the long message.", "apologizes_for_short_and_long"),
    ("It arrived on May 6th but it was a trekking poles instead of the USB-C dock.", "plural_product_singular_grammar"),
    ("The trail running shoes from my last order is broken.", "plural_product_singular_grammar"),
    ("I need to swap the hand cream for a wireless earbds before Friday.", "plural_product_singular_grammar"),
])
def test_each_defect_rule_finds_its_rendering(text, rule):
    assert C.defects([text]) == [rule]


@pytest.mark.parametrize("text", [
    "I got the desk lamp instead of the phone case.", "Order number is ORD-5911. Order number is ORD-5911.",
    "Sorry for the long message.", "The atlas is torn.", "The trekking poles are bent.", "Sorry for the short text.",
])
def test_a_clean_rendering_finds_no_defect(text):
    assert C.defects([text]) == []


def test_the_defect_guard_leaves_out_by_rule_and_by_listed_id_and_records_why():
    class Base:
        def conflicts(self, rows, path=None):
            return {}

        def record(self):
            return {}

    row = lambda rid, text: {"id": rid, "messages": [{"role": "user", "content": f"Record:\n{json.dumps({'message': text})}\n\nQuestion: q\nOptions:\nA. a: x\n"}]}
    listed = {"judge/x/2/q": "the bank text contradicts itself"}
    g = C.DefectGuard(Base(), listed)
    got = g.conflicts([row("judge/x/1/q", "a trekking poles arrived"), row("judge/x/1/q/r1", "a trekking poles arrived")])
    assert got == {"defect": ["judge/x/1/q", "judge/x/1/q/r1"]}
    assert g.conflicts([row("judge/x/2/q", "fine text")]) == {"defect": ["judge/x/2/q"]}
    assert g.conflicts([row("judge/x/3/q", "fine text")]) == {"defect": []}
    assert g.conflicts([row("judge/x/1/q", "a trekking poles arrived")], "some/retention.jsonl") == {"defect": []}
    assert g.record()["defect"] == {"by_rule": {"judge/x/1/q": ["plural_product_singular_grammar"]},
                                    "by_id": {"judge/x/2/q": "the bank text contradicts itself"}}


@needs_clean_labels
def test_the_listed_defects_are_two_items_of_the_clean_labels_with_their_causes():
    listed = C.listed_defects()
    assert set(listed) == {"judge/generator/orders.complaint_triage/857c4580f57e6591/400002/category",
                           "judge/composed/gen.library.claimed_return__found-search_again-value_cents/83b801bf7fec3248/400047/search_result"}
    labels = {r["id"] for r in _jsonl(WORK / "results/clean-step2/labels/judge-labels.jsonl")}
    assert set(listed) <= labels and all(listed.values())


@needs_clean_labels
def test_the_rules_find_these_items_of_the_clean_labels():
    rows = _jsonl(WORK / "results/clean-step2/labels/judge-labels.jsonl")
    found = {r["id"]: C.defects(C.record_strings(r)) for r in rows}
    found = {k: v for k, v in found.items() if v}
    g = "judge/generator/orders.complaint_triage/857c4580f57e6591/"
    assert found == {
        f"{g}400033/category": ["same_product_both_sides"],
        f"{g}400046/category": ["more_than_one_order_number", "plural_product_singular_grammar"],
        f"{g}400015/category": ["plural_product_singular_grammar"],
        f"{g}400021/category": ["plural_product_singular_grammar"],
        "judge/composed/gen.rentals.renewal_reply__short_notice-notice-renewed-unit/aa25e9417d6abd50/400072/intent":
            ["apologizes_for_short_and_long"],
    }


@needs_clean_labels
def test_the_clean_build_records_repo_relative_paths_for_inputs_in_the_work_tree(monkeypatch, tmp_path):
    import brier_rows as br

    monkeypatch.setenv("HALO_TEXT_BANK", "qwen38")
    labels = WORK / "results/clean-step2/labels/judge-labels.jsonl"
    dose = WORK / "recipe/qwen3.8-27b/data/dose3/messages.jsonl"
    seen = {}

    def build(guards=None, renderer=None):
        seen["pins"] = (dict(br.SOURCE), dict(br.RETENTION))
        raise br.RowsRefused("stop here")

    monkeypatch.setattr(br, "build", build)
    with pytest.raises(br.RowsRefused):
        C.build(labels, C.sha256_file(labels), dose, C.sha256_file(dose), tmp_path / "out", guards=object(), banktext=object())
    assert seen["pins"][0]["path"] == "results/clean-step2/labels/judge-labels.jsonl"
    assert seen["pins"][1]["path"] == "recipe/qwen3.8-27b/data/dose3/messages.jsonl"


# ------------------------------------------------------- R1 in check --sft (clean prereg part B amendments 2 and 4)


def _sft(rid: str, text: str) -> dict:
    """An SFT messages row as DOSE3 holds it: no ``kind`` field."""
    return {"id": rid, "source": "bmin-self-gated",
            "messages": [{"role": "user", "content": text}, {"role": "assistant", "content": "ok"}]}


@needs_1017
def test_check_sft_rows_use_the_landing_threshold(banktext):
    w = bank.norm(_a_1017_text()).split()
    stock = _sft("sft/stock", f"{' '.join(w[:C.RUN])} {FILLER}")  # one shared run: kept under the landing rule
    whole = _sft("sft/whole", _a_1017_text())
    most = _sft("sft/most", f"{_a_1017_text()} thanks")
    refused = C.check_rows([stock, whole, most], banktext, sft=True)
    assert set(refused) == {"sft/whole", "sft/most"}
    assert C.check_rows([stock], banktext) == {"sft/stock": ["untrainable bank text"]}  # a Brier row: any run


@needs_1017
def test_check_sft_passes_the_clean_dose3(banktext):
    rows = [json.loads(x) for x in (RECIPE / "qwen3.8-27b/data/dose3/messages.jsonl").read_text().splitlines() if x.strip()]
    assert C.check_rows(rows, banktext, sft=True) == {}
