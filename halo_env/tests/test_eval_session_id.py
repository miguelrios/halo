"""``--session_id`` (halo_modal.session passes its launch's id to every eval step): an additive meta field. With it,
the summary's meta, the trajectories' meta line and every lite trajectory row carry the id; without it nothing changes."""

from __future__ import annotations

import json

import pytest

from halo_env import eval as halo_eval, lite_eval
from halo_env.fake_openai import FakeChatClient

FAKE_ARGS = [
    "--base_url", "http://fake.invalid/v1", "--model", "scripted", "--engine", "lite",
    "--splits", "train", "dev", "--n", "3", "--worlds", "halo_env.fakes",
    "--runner", "halo_env.fakes:FakeRunner", "--node_adapters", "halo_env.fakes:scripted_adapters",
    "--mode", "emit", "--tag", "t",
]  # fmt: skip
SID = "0123456789abcdef0123456789abcdef"
REAL_RUN = lite_eval.run


def run(tmp_path, monkeypatch, extra=()):
    monkeypatch.setattr(lite_eval, "run", lambda args: REAL_RUN(args, client=FakeChatClient()))
    halo_eval.main([*FAKE_ARGS, "--out", str(tmp_path), *extra])
    body = json.loads((tmp_path / "t.json").read_text())
    lines = [json.loads(x) for x in (tmp_path / "t.trajectories.jsonl").read_text().splitlines()]
    return body, lines


def test_the_session_id_is_in_the_summary_meta_the_trajectory_meta_and_every_row(tmp_path, monkeypatch):
    body, lines = run(tmp_path, monkeypatch, ["--session_id", SID])
    assert body["meta"]["session_id"] == SID and lines[0]["meta"]["session_id"] == SID
    assert len(lines) == 7 and all(x["session_id"] == SID for x in lines[1:])


def test_without_a_session_id_the_outputs_are_unchanged(tmp_path, monkeypatch):
    plain, plain_lines = run(tmp_path / "a", monkeypatch)
    tagged, tagged_lines = run(tmp_path / "b", monkeypatch, ["--session_id", SID])
    assert "session_id" not in plain["meta"] and "session_id" not in plain_lines[0]["meta"]
    assert not any("session_id" in x for x in plain_lines[1:])
    assert untimed(plain["meta"]) == untimed({k: v for k, v in tagged["meta"].items() if k != "session_id"})
    # the rows themselves may differ run to run (the fake run's timings); their ids, order and fields may not
    assert [(e["id"], sorted(e)) for e in plain["episodes"]] == [(e["id"], sorted(e)) for e in tagged["episodes"]]
    assert [(x["id"], sorted(x)) for x in plain_lines[1:]] == [(x["id"], sorted(set(x) - {"session_id"})) for x in tagged_lines[1:]]


def untimed(x):
    """``x`` without its wall-clock fields (``wall_s``, ``wall_ms``), which differ between any two runs."""
    if isinstance(x, dict):
        return {k: untimed(v) for k, v in x.items() if k not in ("wall_s", "wall_ms")}
    if isinstance(x, list):
        return [untimed(v) for v in x]
    return x


@pytest.mark.parametrize("bad", ["", "x" * 32, SID[:-1], SID.upper(), SID + "0"])
def test_a_malformed_session_id_is_refused_before_the_run(tmp_path, monkeypatch, bad):
    called = []
    monkeypatch.setattr(lite_eval, "run", lambda args: called.append(1))
    with pytest.raises(SystemExit, match="session id"):
        halo_eval.main([*FAKE_ARGS, "--out", str(tmp_path), "--session_id", bad])
    assert not called and not (tmp_path / "t.json").exists()
