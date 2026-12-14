"""The CW row index and practice draw: on synthetic rows, what the join refuses; on the committed files, that the index
and the packet are what the builder makes from the pinned inputs, and that the draw is the one pre-stated in the 05:40
handoff (87 replay and 13 script rows, ids sha256 a3ce6163...)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from halo_env import cw_rows as cr

WORK = Path(__file__).resolve().parents[2]
SYSTEM = {"role": "system", "content": "You write one JavaScript script."}


def _line(obj) -> bytes:
    return json.dumps(obj).encode() + b"\n"


def _blobs(**over):
    replay = [{"id": "replay320/math/000", "source": "self-replay", "messages": [{"role": "user", "content": "2+2?"},
               {"role": "assistant", "content": "4"}], "tools": "[]"},
              {"id": "replay320/tool_use/call/001", "source": "self-replay", "messages": [
                  {"role": "user", "content": "Call it."}, {"role": "assistant", "content": "Called."}], "tools": "[]"}]
    script = [{"id": "bmin/gen.fleet.trip/1003#2", "source": "bmin-self", "tools": None, "messages": [
        SYSTEM, {"role": "user", "content": "Close the trip."}, {"role": "assistant", "content": "```js\nreturn 1;\n```"}]}]
    prompts = [{"id": "replay320/math/000", "category": "math", "source_id": "math/train/7", "messages": [
                   {"role": "user", "content": "2+2?"}],
                "provenance": {"dataset": "d/one", "config": "c", "split": "train", "row_idx": 7, "license": "MIT"}},
               {"id": "replay320/tool_use/call/001", "category": "tool_use", "source_id": "tc/train/9", "messages": [
                   {"role": "user", "content": "Call it."}],
                "provenance": {"dataset": "d/two", "config": "tc", "split": "train", "row_idx": 9, "license": "CC-BY-4.0"}}]
    reply = "```js\nreturn 1;\n```"
    targets = [{"prompt_id": "gen.fleet.trip/1003", "family_id": "gen.fleet.trip", "procedure": "fleet.trip", "app": "fleet",
                "prompt_seed": 1003, "subseed": 2, "messages": [SYSTEM, {"role": "user", "content": "Close the trip."}],
                "reply": reply, "reply_sha256": hashlib.sha256(reply.encode()).hexdigest(), "script_sha256": "s" * 64,
                "record_sha256": "r" * 64}]
    b = {"replay_rows": b"".join(map(_line, replay)), "kept_scripts": b"".join(map(_line, script)),
         "prompts": b"".join(map(_line, prompts)), "targets": b"".join(map(_line, targets)),
         "replay_receipt": json.dumps({"model": "Q/base", "revision": "abc"}).encode(),
         "selection": json.dumps({"serving": {"weights": "Q/base@abc"}}).encode(),
         "sft": json.dumps({"split": {"train_rows": 2, "test_rows": 1, "test_ids": ["replay320/tool_use/call/001"]}}).encode()}
    b["rows"] = b["replay_rows"] + b["kept_scripts"]
    b.update(over)
    return b


def test_every_row_is_indexed_in_file_order_with_its_origin_and_side():
    b = _blobs()
    idx = cr.build_index(b)
    assert idx["counts"] == {"rows": 3, "replay": 2, "script": 1, "train": 2, "test": 1}
    rows = idx["rows"]
    assert [r["id"] for r in rows] == ["replay320/math/000", "replay320/tool_use/call/001", "bmin/gen.fleet.trip/1003#2"]
    assert [r["side"] for r in rows] == ["train", "test", "train"]
    assert [r["row_sha256"] for r in rows] == [hashlib.sha256(x).hexdigest() for x in b["rows"].splitlines()]
    assert rows[0]["origin"] == {"dataset": "d/one", "config": "c", "split": "train", "row_idx": 7, "license": "MIT",
                                 "category": "math", "source_id": "math/train/7"}
    assert rows[0]["assistant_by"] == "Q/base@abc" and rows[2]["assistant_by"] == "Q/base@abc"
    assert rows[2]["origin"] == {"family": "gen.fleet.trip", "prompt_seed": 1003, "subseed": 2, "procedure": "fleet.trip",
                                 "app": "fleet", "target_record_sha256": "r" * 64, "script_sha256": "s" * 64}
    assert rows[2]["assistant_sha256"] == hashlib.sha256(b"```js\nreturn 1;\n```").hexdigest()
    assert "2+2?" not in json.dumps(idx) and "Close the trip." not in json.dumps(idx)  # hashes only, no row text


def _swap(blob: bytes, old: str, new: str) -> bytes:
    assert old.encode() in blob
    return blob.replace(old.encode(), new.encode())


def _refusals():
    b = _blobs()
    edited_rows = _swap(b["kept_scripts"], "return 1;", "return 2;")
    return [
        ({"rows": b["replay_rows"]}, "not the replay rows followed by the kept scripts"),
        ({"rows": b["replay_rows"] + edited_rows, "kept_scripts": edited_rows}, "bmin/gen.fleet.trip/1003#2: the reply is not its target's"),
        ({"prompts": _swap(b["prompts"], '"2+2?"', '"3+3?"')}, "replay320/math/000: the user turn is not its source prompt's"),
        ({"targets": _swap(b["targets"], "Close the trip.", "Open the trip.")}, "the system and user turns are not its target's"),
        ({"targets": _swap(b["targets"], '"subseed": 2', '"subseed": 3')}, "bmin/gen.fleet.trip/1003#2: no b-min target"),
        ({"sft": _swap(b["sft"], "replay320/tool_use/call/001", "replay320/gone/002")}, "is not a split of these 3 rows"),
    ]


@pytest.mark.parametrize("over,why", _refusals())
def test_a_row_that_does_not_join_its_source_is_refused(over, why):
    with pytest.raises(SystemExit, match=why):
        cr.build_index(_blobs(**over))


def test_a_repeated_id_or_an_unknown_source_is_refused():
    b = _blobs()
    twice = b["replay_rows"] + b["replay_rows"].splitlines(keepends=True)[0]
    with pytest.raises(SystemExit, match="1 repeated ids"):
        cr.build_index(_blobs(replay_rows=twice, rows=twice + b["kept_scripts"]))
    odd = _swap(b["replay_rows"], '"self-replay"', '"web"')
    with pytest.raises(SystemExit, match="unknown source 'web'"):
        cr.build_index(_blobs(replay_rows=odd, rows=odd + b["kept_scripts"]))


def test_an_input_whose_bytes_are_not_its_pin_is_refused(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*git, "init", "-q"], check=True)
    (repo / "rows.jsonl").write_text("{}\n")
    subprocess.run([*git, "add", "rows.jsonl"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "c"], check=True)
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    good = hashlib.sha256(b"{}\n").hexdigest()
    assert cr.read_inputs(repo, {"rows": (head, "rows.jsonl", good)}) == {"rows": b"{}\n"}
    with pytest.raises(SystemExit, match=f"is sha256 {good}, not the pinned {'0' * 64}"):
        cr.read_inputs(repo, {"rows": (head, "rows.jsonl", "0" * 64)})


def test_the_practice_draw_orders_by_the_salted_hash_then_id():
    ids = [f"r{i}" for i in range(10)]
    key = {i: hashlib.sha256(f"cw-r0540-review-v1|{i}".encode()).hexdigest() for i in ids}
    assert cr.practice(ids, 4) == sorted(ids, key=lambda i: key[i])[:4]
    assert cr.ids_sha256(["a", "b"]) == hashlib.sha256(b"a\nb\n").hexdigest()


INDEX, PACKET = WORK / "competition/cw-rows.json", WORK / "competition/cw-practice-100.json"


@pytest.mark.skipif(not INDEX.exists(), reason="the row index is not in this tree")
def test_the_committed_packet_is_the_pre_stated_draw_of_the_committed_index():
    index = json.loads(INDEX.read_text())
    got = json.loads(PACKET.read_text())
    assert got == cr.packet(index)
    assert (got["n"], got["counts"]) == (100, {"replay": 87, "script": 13})
    assert got["ids_sha256"] == "a3ce61636eddbe128981bbcebd6f9908c79eae17bcddec56b1b34989edf9c64c"
    assert index["counts"] == {"rows": 311, "replay": 280, "script": 31, "train": 307, "test": 4}


def _history() -> bool:
    commit, path, _ = cr.INPUTS["targets"]
    return subprocess.run(["git", "-C", str(WORK), "cat-file", "-e", f"{commit}:{path}"], capture_output=True).returncode == 0


@pytest.mark.skipif(not INDEX.exists() or not _history(), reason="needs the index and the inputs' git history")
def test_the_committed_index_is_what_the_builder_makes_from_the_pinned_inputs():
    assert json.loads(INDEX.read_text()) == cr.build_index(cr.read_inputs(WORK))
