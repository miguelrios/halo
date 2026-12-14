#!/usr/bin/env python
"""Parse every training config with Halo's own argument parser and dataclasses, on CPU, without launching anything.

    HALO_ROOT=<halo checkout> python halo_env/scripts/check_configs.py [config.yaml ...]

An SFT config parses into the SFT script's dataclasses; a GRPO config into the environmental GRPO script's, and its
environment is then built through Halo's registry from ``environment_type`` and ``environment_kwargs``, as the training
script's startup probe builds it (the interpreter and the model endpoint are not touched: both are built on first use).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIGS = HERE.parent / "configs"
for path in (HERE.parent, HERE.parent.parent / "worlds", HERE.parent.parent / "bridge", os.environ.get("HALO_ROOT")):
    if path and Path(path).is_dir() and str(path) not in sys.path:
        sys.path.insert(0, str(path))


def _has_gpu() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def parse(config: Path, dataclass_types) -> tuple:
    from halo.configs.parser import HaloArgumentParser

    parser = HaloArgumentParser(dataclass_types)
    cwd = os.getcwd()
    try:
        os.chdir(config.parent)  # relative paths in a config resolve from the launch directory; parse only
        values = parser.load_values([str(config)])
    finally:
        os.chdir(cwd)
    values["output_dir"] = str(Path(os.environ.get("TMPDIR", "/tmp")) / "halo-env-check" / config.stem)
    if not _has_gpu():
        values["use_cpu"] = True  # TrainingArguments refuses bf16 without a GPU; this check builds no model
    return parser.parse_dict(values)


def check_sft(config: Path) -> str:
    from trl import SFTConfig

    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.script_arguments import ModelArguments
    from halo.configs.sft import SFTScriptArguments

    args, sft, model, dist = parse(config, (SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))
    return f"sft model={model.model_name_or_path} lora_r={model.lora_r} max_length={sft.max_length}"


def check_grpo(config: Path) -> str:
    from trl import GRPOConfig

    import halo_env.register  # noqa: F401
    from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentalGRPOScriptArguments, EnvironmentConfig
    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.script_arguments import ModelArguments
    from halo.environments.registry import build_environment

    args, env_config, rollout, grpo, model, dist = parse(
        config,
        (EnvironmentalGRPOScriptArguments, EnvironmentConfig, AsyncRolloutConfig, GRPOConfig, ModelArguments, ParallelismArguments),
    )
    env = build_environment(env_config.environment_type, env_config.to_env_config())
    if not rollout.rollout_thinking:
        env.reject_settings_without_thinking()
    fields = set(args.context_fields or ())
    missing = {"family_id", "prompt_seed", "unseen_seeds"} - fields
    if missing:
        raise ValueError(f"context_fields lacks {sorted(missing)}")
    return (
        f"grpo env={env_config.environment_type} max_turns={env.max_turns} k_unseen={env.k_unseen} "
        f"generations={grpo.num_generations} model={model.model_name_or_path}"
    )


def main(argv: list[str]) -> int:
    configs = [Path(a).resolve() for a in argv] or sorted(CONFIGS.glob("*.yaml"))
    failed = 0
    for config in configs:
        kind = check_grpo if config.name.startswith("grpo-") else check_sft
        try:
            print(f"ok   {config.name}: {kind(config)}")
        except Exception as exc:  # report every config, then fail
            failed += 1
            print(f"FAIL {config.name}: {type(exc).__name__}: {exc}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
