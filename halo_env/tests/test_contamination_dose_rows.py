"""The overlap loader on the CW training file (recipe/qwen3.8-27b/data/r4-dose/messages.jsonl): its 311 rows carry no
family_id, so the loader reads each by its source. The 280 replay rows answer external dataset prompts and have no
business-world family or seed; the 31 script rows take family and prompt seed from their ids. Every row enters the
text measures, and the training bytes are only read. The overlap cases use synthetic eval items only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from halo_env import contamination as c

WORK = Path(__file__).resolve().parents[2]
INPUTS = json.loads((WORK / "recipe/qwen3.8-27b/inputs.json").read_text())
DOSE = WORK / INPUTS["r4_dose_data"]["path"]
TARGETS = WORK / "results/r4harvest/bmin-harvest-select/targets.jsonl"  # 9b51bf0's selection; not in the fork overlay


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def test_every_shipped_row_is_read_by_kind_and_the_bytes_are_unchanged():
    pin = INPUTS["r4_dose_data"]["sha256"]
    assert _sha(DOSE) == pin
    raw = _jsonl(DOSE)
    rows = c.sft_rows(DOSE)
    assert _sha(DOSE) == pin
    assert len(rows) == INPUTS["r4_dose_data"]["rows"] == 311
    assert [r["id"] for r in rows] == [r["id"] for r in raw] and len({r["id"] for r in rows}) == 311
    assert [r["kind"] for r in rows] == ["replay"] * 280 + ["script"] * 31  # "replay rows, then script rows"
    for r, src in zip(rows, raw):
        user = [m["content"] for m in src["messages"] if m["role"] == "user"]
        assert len(user) == 1 and r["text"] == user[0] and r["text"].strip()
        if r["kind"] == "replay":
            assert r["family_id"] is None and r["prompt_seeds"] == []
        else:
            fam, rest = src["id"].removeprefix("bmin/").rsplit("/", 1)
            assert r["family_id"] == fam and r["prompt_seeds"] == [int(rest.split("#")[0])]
    rep = c.overlap(rows, [], {})
    assert rep["rows"] == 311 and rep["row_kinds"] == {"replay": 280, "script": 31}


@pytest.mark.skipif(not TARGETS.exists(), reason="the harvest selection is in the work repo, not the fork")
def test_each_script_rows_family_seed_and_prompt_are_its_harvest_targets():
    targets = {(t["family_id"], t["prompt_seed"], t["subseed"]): t for t in _jsonl(TARGETS)}
    scripts = [r for r in c.sft_rows(DOSE) if r["kind"] == "script"]
    assert len(scripts) == 31
    for r in scripts:
        t = targets[(r["family_id"], r["prompt_seeds"][0], int(r["id"].rsplit("#", 1)[1]))]
        assert r["text"] == next(m["content"] for m in t["messages"] if m["role"] == "user")


def _words(tag: str, n: int) -> str:
    return " ".join(f"{tag}{i}" for i in range(n))


PROC = {fam: _words(fam.replace(".", ""), 60) for fam in ("a.train", "h.held", "d.dev", "b.train")}
SPLIT = {"a.train": "train", "b.train": "train", "h.held": "heldout_family", "d.dev": "dev"}
FRAME = _words("frame", 15)  # template phrasing every eval prompt repeats


def _item(fam, seed, run):
    return {"id": f"curated:{fam}/{seed}", "eval": "curated", "family_id": fam, "prompt_seed": seed,
            "text": f"{FRAME} {PROC[fam]} input {_words(run, 2)}"}  # fmt: skip


EVALS = [_item("a.train", 1000000, "x"), _item("h.held", 1000000, "y"), _item("d.dev", 1000000, "z")]


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _replay(rid: str, text: str) -> dict:
    return {"id": f"replay320/instruction_following/{rid}", "source": "self-replay", "tools": "null",
            "messages": [{"role": "user", "content": text}, {"role": "assistant", "content": "an answer"}]}  # fmt: skip


def _script(fam: str, seed: int, sub: int, text: str) -> dict:
    return {"id": f"bmin/{fam}/{seed}#{sub}", "source": "bmin-self", "tools": "null",
            "messages": [{"role": "system", "content": "write a script"}, {"role": "user", "content": text},
                         {"role": "assistant", "content": "return 1;"}]}  # fmt: skip


def test_replay_and_script_rows_reach_every_measure_and_the_scored_findings(tmp_path):
    held = " ".join(PROC["h.held"].split()[:40])
    path = _write(tmp_path / "messages.jsonl", [
        _replay("000", EVALS[2]["text"]),                                   # a replay prompt that copies a dev item
        _replay("001", f"{FRAME} {_words('chat', 40)}"),                    # repeated template phrasing only
        _script("d.dev", 1000000, 0, "other words entirely"),               # a dev family's eval seed
        _script("b.train", 9, 1, f"{held} {PROC['b.train']}"),              # 40 words of a held-out procedure
    ])  # fmt: skip
    rows = c.sft_rows(path)
    assert [(r["kind"], r["family_id"], r["prompt_seeds"]) for r in rows] == [
        ("replay", None, []), ("replay", None, []), ("script", "d.dev", [1000000]), ("script", "b.train", [9])]
    rep = c.overlap(rows, EVALS, SPLIT)
    copy, frame, seed, run = (r["id"] for r in rows)
    assert rep["row_kinds"] == {"replay": 2, "script": 2}
    assert rep["exact"] == [{"row": copy, "set": "sft", "eval": ["curated:d.dev/1000000"]}]
    assert rep["seed"] == [{"row": seed, "set": "sft", "eval": ["curated:d.dev/1000000"]}]
    dev = rep["near_duplicate"]["0.8"]["other dev family"]
    assert dev["rows"] == 1 and dev["max"] == 1.0 and dev["top_pairs"] == {"(replay) -> d.dev": 1}
    assert rep["longest_run"]["other dev family"]["top_pairs"]["(replay) -> d.dev"]["row"] == copy
    assert rep["longest_run"]["other held-out family"]["top_pairs"]["b.train -> h.held"] == {
        "words": 40, "row": run, "text": " ".join(PROC["h.held"].split()[:40])}
    assert rep["ngram13"]["other train family"]["top_pairs"]["(replay) -> a.train"] == 2  # both replay rows
    assert c.scored(rep) == {"exact": 1, "seed": 1,
                             "near>=0.5 other dev family": 1, "near>=0.5 other held-out family": 0,
                             "run>=25 words other dev family": 1, "run>=25 words other held-out family": 1}  # fmt: skip


def test_a_row_without_family_id_and_with_an_unknown_source_or_id_is_refused(tmp_path):
    with pytest.raises(ValueError, match="source 'teacher'"):
        c.sft_rows(_write(tmp_path / "a.jsonl", [{**_replay("000", "x"), "source": "teacher"}]))
    with pytest.raises(ValueError, match="is not bmin/<family>/<prompt seed>#<subseed>"):
        c.sft_rows(_write(tmp_path / "b.jsonl", [{**_script("d.dev", 1, 0, "x"), "id": "bmin/d.dev/1"}]))
