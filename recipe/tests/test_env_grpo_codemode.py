"""The E2 pair's two configs differ in ``environment_type`` and in ``output_dir``. Everything a GRPO arm could differ by (weights,
prompts, steps, learning rate, seed, rollout sampling, dataset, the env's own arguments) is equal by copy.

    HALO_ROOT=<Halo checkout at the pinned commit> python -m pytest -q recipe/tests
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest
import yaml

RECIPE = Path(__file__).resolve().parents[1]
WORK = RECIPE.parent
OUT = RECIPE / "qwen3.8-27b"
COMPILE, CODEMODE = OUT / "env_grpo.yaml", OUT / "env_grpo_codemode.yaml"


def body(path: Path) -> str:
    return "".join(line for line in path.read_text().splitlines(keepends=True) if not line.startswith("#"))


def test_environment_type_and_output_dir_are_the_only_keys_that_differ():
    a, b = yaml.safe_load(COMPILE.read_text()), yaml.safe_load(CODEMODE.read_text())
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {"environment_type", "output_dir"}
    assert (a["environment_type"], b["environment_type"]) == ("agentrun_compile", "agentrun_codemode")
    assert list(a) == list(b)  # the same keys in the same order


def test_output_dir_is_the_only_difference_that_changes_no_behaviour():
    """Where the checkpoints land, and nothing a rollout or a gradient step reads: the arms must not overwrite each
    other. No other field of either config names the directory."""
    a, b = yaml.safe_load(COMPILE.read_text()), yaml.safe_load(CODEMODE.read_text())
    assert (a["output_dir"], b["output_dir"]) == ("checkpoints/qwen3.8-27b/env-grpo", "checkpoints/qwen3.8-27b/env-grpo-codemode")
    for cfg in (a, b):
        assert [k for k, v in cfg.items() if k != "output_dir" and "env-grpo" in str(v) and "checkpoints" in str(v)] == []


def test_the_codemode_config_is_a_copy_with_two_lines_changed():
    """Text, not only parsed values: a YAML anchor, a duplicate key or a type-changing quote would pass the parsed
    comparison and still be another difference."""
    a, b = body(COMPILE).splitlines(), body(CODEMODE).splitlines()
    assert len(a) == len(b)
    assert [(x, y) for x, y in zip(a, b) if x != y] == [
        ("environment_type: agentrun_compile", "environment_type: agentrun_codemode"),
        ("output_dir: checkpoints/qwen3.8-27b/env-grpo", "output_dir: checkpoints/qwen3.8-27b/env-grpo-codemode"),
    ]


@pytest.mark.skipif(not os.environ.get("HALO_ROOT"), reason="set HALO_ROOT to a Halo checkout at the pinned commit")
def test_the_codemode_config_parses_and_builds_its_environment():
    """Halo's own loader, then the registry: the compile env's environment_kwargs build the codemode env unchanged."""
    spec = importlib.util.spec_from_file_location("check_configs", WORK / "halo_env" / "scripts" / "check_configs.py")
    check_configs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check_configs)
    line = check_configs.check_grpo(CODEMODE)
    assert line.startswith("grpo env=agentrun_codemode max_turns=2 k_unseen=4")
    assert line.split(" ", 2)[2] == check_configs.check_grpo(COMPILE).split(" ", 2)[2]
