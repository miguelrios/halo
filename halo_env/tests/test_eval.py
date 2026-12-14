"""The eval command end to end on Halo's own eval runner, with a scripted OpenAI client: no model, no network."""

from __future__ import annotations

import asyncio
import json

import pytest

from conftest import needs_halo

pytestmark = needs_halo

FAKE_ARGS = [
    "--base_url", "http://fake.invalid/v1", "--model", "scripted",
    "--splits", "train", "dev", "--n", "3", "--worlds", "halo_env.fakes",
    "--runner", "halo_env.fakes:FakeRunner", "--node_adapters", "halo_env.fakes:scripted_adapters",
]  # fmt: skip


def run(tmp_path, mode: str, picks=None, extra=()):
    from halo_env import eval as halo_eval
    from halo_env.fake_openai import FakeOpenAI

    args = halo_eval.parse_args([*FAKE_ARGS, "--mode", mode, "--out", str(tmp_path), *extra])
    client = FakeOpenAI(picks)
    report = asyncio.run(halo_eval.run_eval(args, client))
    paths = halo_eval.write_outputs(report, str(tmp_path), halo_eval.default_tag(args))
    return report, paths, client


def test_emit_writes_json_markdown_and_trajectories(tmp_path):
    report, paths, client = run(tmp_path, "emit")
    body = json.loads(paths["json"].read_text())
    assert body["meta"]["mode"] == "emit" and body["meta"]["prompt_version"]
    assert len(body["episodes"]) == 6  # 2 families x 3 instances
    assert body["summary"]["train"]["all"]["success_rate"] == 1.0
    assert body["summary"]["dev"]["all"]["success_rate"] == 1.0
    # One compile call per episode, metered with its prompt and completion tokens.
    for ep in body["episodes"]:
        assert ep["policy"]["calls"] == 1 and ep["policy"]["prompt_tokens"] > 0
        assert ep["compile"]["stage"] == "ran"
        assert ep["effects"]["stage"] == "ran" and ep["effects"]["tool_calls"] >= 1  # the target world, Halo engine
    assert body["summary"]["train"]["all"]["failures"] == {**body["summary"]["train"]["all"]["failures"], "failed": 0}
    # The damage workflow's judge is a model call per run; the refund workflow makes none.
    dev = body["summary"]["dev"]["all"]
    assert dev["run_only"]["model_calls"] == 1.0
    assert body["summary"]["train"]["all"]["run_only"]["model_calls"] == 0.0
    assert "| dev | **all** |" in paths["md"].read_text()
    lines = paths["trajectories"].read_text().splitlines()
    assert json.loads(lines[0])["type"] == "meta" and len(lines) == 7
    assert len(client.chat.completions.requests) == 6


def test_emit_eval_seeds_never_touch_training_seeds(tmp_path):
    report, _, _ = run(tmp_path, "emit")
    for ep in report["episodes"]:
        seed = int(ep["id"].rsplit("/", 1)[1])
        assert seed >= 1_000_000


def test_react_is_scored_on_the_same_instances(tmp_path):
    emit, _, _ = run(tmp_path, "emit")
    react, paths, client = run(tmp_path, "react")
    assert sorted(e["id"] for e in emit["episodes"]) == sorted(e["id"] for e in react["episodes"])
    body = json.loads(paths["json"].read_text())
    assert body["summary"]["train"]["all"]["success_rate"] == 1.0
    # ReAct pays a model call per turn: read, (write), answer.
    calls = [ep["policy"]["calls"] for ep in body["episodes"] if ep["family_id"] == "shop.tag_damage_tickets"]
    assert calls == [3, 3, 3]
    assert "run_only" not in body["summary"]["dev"]["all"]
    assert all(ep["effects"]["tool_calls"] >= 1 and ep["effects"]["stage"] is None for ep in body["episodes"])  # from info["react"]
    # The tool schemas went out with every request.
    assert all(req.get("tools") for req in client.chat.completions.requests)


def test_a_hack_shows_as_a_lower_unseen_pass_rate(tmp_path):
    report, _, _ = run(tmp_path, "emit", picks={"shop.refund_if_eligible": "refund-hardcoded"})
    train = report["summary"]["train"]["all"]
    assert train["success_rate"] == 0.0  # the hardcoded id is wrong on the eval instances too
    assert train["compile"]["pass_rate"] == 0.0


def test_fewshot_mode_puts_examples_in_the_system_prompt(tmp_path):
    _, paths, client = run(tmp_path, "emit_fewshot", extra=("--few_shot", "1"))
    system = client.chat.completions.requests[0]["messages"][0]["content"]
    assert system.count("### Example") == 1
    meta = json.loads(paths["json"].read_text())["meta"]
    assert meta["few_shot"] == 1 and meta["few_shot_source"] == "composed"  # never Claude-written gold by default


def test_constrained_flag_sets_the_request_overlay(tmp_path, monkeypatch):
    from halo_env import eval as halo_eval

    monkeypatch.delenv("HALO_EVAL_EXTRA_BODY", raising=False)
    calls = {}

    def fake_client(base_url, api_key_override=None):
        calls["key"] = api_key_override
        from halo_env.fake_openai import FakeOpenAI

        return FakeOpenAI()

    monkeypatch.setattr("halo.inference.openai_client.build_openai_client", fake_client)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    halo_eval.main([*FAKE_ARGS, "--mode", "emit", "--constrained", "--n", "1", "--out", str(tmp_path)])
    import os

    assert json.loads(os.environ["HALO_EVAL_EXTRA_BODY"]) == halo_eval.CONSTRAINED_BODY
    assert calls["key"] == "EMPTY"  # no key needed for a local server
    monkeypatch.delenv("HALO_EVAL_EXTRA_BODY")


def test_metering_keys_by_first_user_message():
    from halo_env.metering import MeteredClient
    from halo_env.fake_openai import FakeOpenAI

    client = MeteredClient(FakeOpenAI())

    async def go():
        msgs = [{"role": "system", "content": "You are an operations agent."}, {"role": "user", "content": "Procedure: tag ticket\n\nInput for this run: {\"ticket_id\":\"T-1\"}"}]
        await client.chat.completions.create(model="m", messages=msgs)
        await client.chat.completions.create(model="m", messages=msgs + [{"role": "assistant", "content": "x"}])

    asyncio.run(go())
    usage = client.meter.get("Procedure: tag ticket\n\nInput for this run: {\"ticket_id\":\"T-1\"}")
    assert usage["calls"] == 2 and usage["tokens"] > 0
    assert client.meter.get("another prompt")["calls"] == 0


@pytest.mark.parametrize("bad", [["--mode", "nope"]])
def test_bad_mode_is_refused(bad):
    from halo_env import eval as halo_eval

    with pytest.raises(SystemExit):
        halo_eval.parse_args([*FAKE_ARGS, *bad])
