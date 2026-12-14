"""The training configs parse with Halo's own parser and dataclasses, and each GRPO config builds its environment."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

from conftest import PACKAGE_ROOT, has_module, needs_halo

pytestmark = [needs_halo, pytest.mark.skipif(not has_module("trl"), reason="trl not importable")]

CONFIGS = sorted((PACKAGE_ROOT / "configs").glob("*.yaml"))


def _checker():
    spec = importlib.util.spec_from_file_location("check_configs", PACKAGE_ROOT / "scripts" / "check_configs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_there_is_an_sft_and_a_grpo_config_per_model():
    names = {c.name for c in CONFIGS}
    for model in ("qwen3-8b", "gptoss-20b"):
        assert any(n.startswith("sft-") and model in n for n in names), model
        assert any(n.startswith("grpo-") and model in n for n in names), model


@pytest.mark.parametrize("config", CONFIGS, ids=lambda p: p.name)
def test_config_parses_and_builds(config):
    checker = _checker()
    kind = checker.check_grpo if config.name.startswith("grpo-") else checker.check_sft
    assert kind(config)


def test_grpo_configs_name_the_context_the_env_needs():
    import yaml

    for config in CONFIGS:
        if not config.name.startswith("grpo-"):
            continue
        body = yaml.safe_load(config.read_text())
        assert body["environment_type"] == "agentrun_compile"
        assert {"family_id", "prompt_seed", "unseen_seeds"} <= set(body["context_fields"])
        assert body["rewards"][0] == {"source": "environment"}
        # Keys come from the launch environment only: no key, token or secret field in any config.
        assert not re.search(r"(?mi)^\s*#?\s*-?\s*[\w-]*(api_key|access_token|auth_token|secret|password)\s*:", config.read_text()), config.name
