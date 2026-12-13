"""Serving facts: what the vLLM server answered an eval with, recorded in the eval's meta (``eval --serving``).

The judge is the model under test and every policy and node call goes through one server, so two evals compare only
when they were served alike. The facts are the weights id, the served model name, the resolved dtype, the context
length, the vLLM version, the chat template's sha256, the sampling defaults vLLM takes from the weights'
generation_config, and the launch flags that change answers (``launch_args``: parsers, logprobs mode, token ids,
default chat-template kwargs, batch size and the rest). ``eval`` also asks the server itself (``/v1/models``,
``/version``) and refuses facts it contradicts. ``cards/eval-q3b/evalspec.py`` refuses an eval whose facts differ from
the pinned baseline's in anything but the weights, which a checkpoint changes by design.
"""
from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

FIELDS = ("weights", "served_model_name", "dtype", "max_model_len", "vllm_version", "chat_template_sha256",
          "sampling_defaults", "launch_args")  # fmt: skip
EXEMPT = ("weights",)  # must be present; a checkpoint changes it
# Flags that don't change an answer (where and how the server listens, memory headroom), and flags other fields hold.
DROPPED = frozenset({"--host", "--port", "--api-key", "--gpu-memory-utilization", "--served-model-name",
                     "--max-model-len", "--dtype", "--chat-template"})  # fmt: skip


def normalize_args(argv: Sequence[str] | Mapping[str, Any]) -> dict[str, Any]:
    """``vllm serve`` argv as ``{flag: value}`` (True for a bare flag; a JSON value parsed), sorted, without the
    positional weights path and the :data:`DROPPED` flags. A mapping is taken as already normalized."""
    if isinstance(argv, Mapping):
        return {k: argv[k] for k in sorted(argv) if k not in DROPPED}
    tokens = list(argv)
    if tokens[:2] == ["vllm", "serve"]:
        tokens = tokens[2:]
    out: dict[str, Any] = {}
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        i += 1
        if not tok.startswith("--"):
            continue  # the positional weights path
        flag, eq, value = tok.partition("=")
        if not eq:
            if i < len(tokens) and not tokens[i].startswith("--"):
                value = tokens[i]
                i += 1
            else:
                value = True  # type: ignore[assignment]
        if isinstance(value, str) and value[:1] in "{[":
            value = json.loads(value)
        out[flag] = value
    return {k: out[k] for k in sorted(out) if k not in DROPPED}


def parse(text: str) -> dict[str, Any]:
    """The facts from JSON text, or ``@path`` to a JSON file: exactly :data:`FIELDS`, ``launch_args`` normalized."""
    raw = Path(text[1:]).read_text() if text.startswith("@") else text
    facts = json.loads(raw)
    if not isinstance(facts, dict):
        raise ValueError("serving facts must be a JSON object")
    missing = [f for f in FIELDS if f not in facts]
    unknown = sorted(set(facts) - set(FIELDS))
    if missing or unknown:
        raise ValueError(f"serving facts: missing {missing}, unknown {unknown}; the fields are {list(FIELDS)}")
    for f in ("weights", "served_model_name", "dtype", "vllm_version", "chat_template_sha256"):
        if not isinstance(facts[f], str) or not facts[f]:
            raise ValueError(f"serving facts: {f} must be a non-empty string")
    if not isinstance(facts["max_model_len"], int) or isinstance(facts["max_model_len"], bool):
        raise ValueError("serving facts: max_model_len must be an integer")
    if not isinstance(facts["sampling_defaults"], dict):
        raise ValueError("serving facts: sampling_defaults must be an object (vLLM's defaults from generation_config)")
    return {**{f: facts[f] for f in FIELDS}, "launch_args": normalize_args(facts["launch_args"])}


def differences(facts: Mapping[str, Any] | None, pinned: Mapping[str, Any]) -> list[str]:
    """The fields where ``facts`` differ from ``pinned``, the weights aside (they must only be present)."""
    if facts is None:
        return ["serving facts missing"]
    out = [f for f in FIELDS if f not in EXEMPT and facts.get(f) != pinned.get(f)]
    return out + [f for f in EXEMPT if not facts.get(f)]


def _get(url: str) -> Any:
    request = urllib.request.Request(url)
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        request.add_header("Authorization", f"Bearer {key}")
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def check_server(facts: Mapping[str, Any], base_url: str, *, get: Callable[[str], Any] | None = None) -> dict[str, Any]:
    """What the server reports (``/v1/models``, ``/version``); raises ValueError where it contradicts ``facts``."""
    get = get or _get
    base = base_url.rstrip("/")
    models = get(f"{base}/models")["data"]
    root = base[: -len("/v1")] if base.endswith("/v1") else base
    version = get(f"{root}/version").get("version")
    ids = [m["id"] for m in models]
    served = next((m for m in models if m["id"] == facts["served_model_name"]), None)
    reported = {"model_ids": ids, "max_model_len": served.get("max_model_len") if served else None,
                "vllm_version": version}  # fmt: skip
    bad = []
    if served is None:
        bad.append(f"served_model_name {facts['served_model_name']!r} not among {ids}")
    elif reported["max_model_len"] != facts["max_model_len"]:
        bad.append(f"max_model_len {facts['max_model_len']} but the server reports {reported['max_model_len']}")
    if version != facts["vllm_version"]:
        bad.append(f"vllm_version {facts['vllm_version']!r} but the server reports {version!r}")
    if bad:
        raise ValueError("serving facts contradict the server: " + "; ".join(bad))
    return reported
