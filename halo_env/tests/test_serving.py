"""Serving facts: what vLLM served an eval with (weights, name, dtype, context, version, chat template, sampling
defaults, answer-changing launch flags), recorded in the eval's meta so two evals are compared by code, not by hand."""
from __future__ import annotations

import json

import pytest

from halo_env import serving

LAUNCH = ["vllm", "serve", "/cache/merged/rung1", "--served-model-name", "Qwen/Qwen3.8-27B", "--host", "0.0.0.0",
          "--port", "8000", "--api-key", "k", "--max-model-len", "32768", "--gpu-memory-utilization", "0.9",
          "--enable-prefix-caching", "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs",
          "--default-chat-template-kwargs", '{"enable_thinking": false}', "--enable-auto-tool-choice",
          "--tool-call-parser", "qwen3_xml", "--reasoning-parser", "qwen3", "--chat-template", "/t/q.jinja",
          "--max-num-seqs", "256"]  # fmt: skip


def facts(**over):
    base = {"weights": "sha256:" + "a" * 64, "served_model_name": "Qwen/Qwen3.8-27B", "dtype": "bfloat16",
            "max_model_len": 32768, "vllm_version": "0.32.0", "chat_template_sha256": "c" * 64,
            "sampling_defaults": {"temperature": 1.0, "top_k": 20, "top_p": 0.95}, "launch_args": LAUNCH}
    return {**base, **over}


def test_launch_args_keep_only_the_flags_that_change_answers_in_any_order():
    got = serving.normalize_args(LAUNCH)
    assert got == {"--default-chat-template-kwargs": {"enable_thinking": False}, "--enable-auto-tool-choice": True,
                   "--enable-prefix-caching": True, "--logprobs-mode": "processed_logprobs", "--max-num-seqs": "256",
                   "--reasoning-parser": "qwen3", "--return-tokens-as-token-ids": True,
                   "--tool-call-parser": "qwen3_xml"}  # fmt: skip
    shuffled = ["vllm", "serve", "Qwen/Qwen3.8-27B", "--max-num-seqs=256", "--tool-call-parser", "qwen3_xml",
                "--reasoning-parser", "qwen3", "--enable-auto-tool-choice", "--default-chat-template-kwargs",
                '{"enable_thinking":false}', "--logprobs-mode", "processed_logprobs", "--return-tokens-as-token-ids",
                "--enable-prefix-caching", "--port", "9000", "--chat-template", "/elsewhere.jinja"]  # fmt: skip
    assert serving.normalize_args(shuffled) == got
    assert serving.normalize_args(got) == got  # already normalized


def test_parse_takes_json_or_a_file_and_refuses_a_missing_or_unknown_field(tmp_path):
    got = serving.parse(json.dumps(facts()))
    assert got["launch_args"] == serving.normalize_args(LAUNCH) and got["max_model_len"] == 32768
    (tmp_path / "s.json").write_text(json.dumps(facts()))
    assert serving.parse(f"@{tmp_path / 's.json'}") == got
    missing = facts()
    del missing["dtype"]
    with pytest.raises(ValueError, match="dtype"):
        serving.parse(json.dumps(missing))
    with pytest.raises(ValueError, match="gpu"):
        serving.parse(json.dumps(facts(gpu="H100")))
    with pytest.raises(ValueError, match="weights"):
        serving.parse(json.dumps(facts(weights="")))
    with pytest.raises(ValueError, match="max_model_len"):
        serving.parse(json.dumps(facts(max_model_len="32768")))


def test_differences_name_every_mismatched_field_but_the_weights():
    pinned = serving.parse(json.dumps(facts()))
    assert serving.differences(serving.parse(json.dumps(facts(weights="sha256:" + "b" * 64))), pinned) == []
    assert serving.differences(serving.parse(json.dumps(facts(dtype="float16"))), pinned) == ["dtype"]
    other_launch = LAUNCH[:-1] + ["128"]
    assert serving.differences(serving.parse(json.dumps(facts(launch_args=other_launch, max_model_len=8192))),
                               pinned) == ["max_model_len", "launch_args"]  # fmt: skip
    assert serving.differences(None, pinned) == ["serving facts missing"]


def fake_get(models=("Qwen/Qwen3.8-27B",), max_model_len=32768, version="0.32.0"):
    seen = []

    def get(url):
        seen.append(url)
        if url.endswith("/v1/models"):
            return {"data": [{"id": m, "max_model_len": max_model_len, "root": "/cache/x"} for m in models]}
        if url.endswith("/version"):
            return {"version": version}
        raise AssertionError(url)

    return get, seen


def test_the_server_must_report_what_the_facts_say():
    f = serving.parse(json.dumps(facts()))
    get, seen = fake_get()
    assert serving.check_server(f, "http://h:8000/v1", get=get) == {
        "model_ids": ["Qwen/Qwen3.8-27B"], "max_model_len": 32768, "vllm_version": "0.32.0"}
    assert seen == ["http://h:8000/v1/models", "http://h:8000/version"]
    for kwargs, field in (({"models": ("other",)}, "served_model_name"), ({"max_model_len": 8192}, "max_model_len"),
                          ({"version": "0.31.1"}, "vllm_version")):  # fmt: skip
        with pytest.raises(ValueError, match=field):
            serving.check_server(f, "http://h:8000/v1", get=fake_get(**kwargs)[0])


def test_eval_records_the_facts_only_when_given():
    from halo_env import eval as halo_eval

    args = halo_eval.parse_args(["--base_url", "http://h:8000/v1", "--model", "Qwen/Qwen3.8-27B",
                                 "--serving", json.dumps(facts())])  # fmt: skip
    meta = {}
    halo_eval.add_serving(meta, args, get=fake_get()[0])
    assert meta["serving"] == serving.parse(json.dumps(facts())) and meta["serving_reported"]["vllm_version"] == "0.32.0"
    with pytest.raises(SystemExit, match="max_model_len"):
        halo_eval.add_serving({}, args, get=fake_get(max_model_len=8192)[0])
    plain = halo_eval.parse_args(["--base_url", "http://h:8000/v1", "--model", "m"])
    meta = {}
    halo_eval.add_serving(meta, plain, get=None)
    assert meta == {}  # no key, so the baseline's replay meta is unchanged
    with pytest.raises(SystemExit, match="served_model_name"):
        halo_eval.add_serving({}, halo_eval.parse_args(["--base_url", "http://h:8000/v1", "--model", "other",
                                                        "--serving", json.dumps(facts())]), get=fake_get()[0])  # fmt: skip
