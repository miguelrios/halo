"""Registers the environments with Halo's registry. Import this module before Halo resolves ``environment_type``
(``scripts/train_compile_grpo.py`` does). The factories are cloudpickled to the Ray actors, which import
``halo_env`` by name: put this package's directory on PYTHONPATH on every node."""

from __future__ import annotations

from halo.environments.registry import get_registered_environments, register_environment

COMPILE_ENV = "agentrun_compile"
CODEMODE_ENV = "agentrun_codemode"
REACT_ENV = "agentrun_react"


def _build_compile(config):
    from halo_env.compile_env import AgentRunCompileEnv

    return AgentRunCompileEnv(**config)


def _build_codemode(config):
    from halo_env.codemode_env import AgentRunCodemodeEnv

    return AgentRunCodemodeEnv(**config)


def _build_react(config):
    from halo_env.react_env import AgentRunReactEnv

    return AgentRunReactEnv(**config)


def register() -> None:
    known = set(get_registered_environments())
    if COMPILE_ENV not in known:
        register_environment(COMPILE_ENV, _build_compile)
    if CODEMODE_ENV not in known:
        register_environment(CODEMODE_ENV, _build_codemode)
    if REACT_ENV not in known:
        register_environment(REACT_ENV, _build_react)


register()
