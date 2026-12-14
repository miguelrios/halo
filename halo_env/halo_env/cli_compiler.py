"""``Runner.compile`` through the pinned ``agentrun-dsl`` CLI, until the bridge's stdio ``compile`` lands.

``--runner halo_env.cli_compiler:CliCompileRunner`` is the bridge's :class:`agentrun_bridge.Runner` plus
``compile(source, tools)``: one ``node cli.mjs compile-script - --tools <file>`` per call, returning the CLI's own
result, ``{ok, workflow, diagnostics, facts}``, unchanged. That is the shape the stdio ``compile`` returns, so swapping
the runner spec back is a no-op for :mod:`halo_env.js_format`.

The CLI comes from the environment, never from a file in the repo: ``HALO_COMPILER_CLI`` (``.../<pin>/dist/cli.mjs``)
and ``HALO_COMPILER_NODE`` (the CLI needs Node 24; default ``node`` on PATH). The pin is the build directory's name and
must equal :data:`PIN` unless ``HALO_COMPILER_PIN`` names another one. :meth:`CliCompileRunner.compiler_meta` (CLI
path from its builds directory down, pin, the file's sha256, Node version) goes in run meta.

CLI exit codes: 0 compiled, 1 diagnostics (the result is still on stdout), anything else a compiler fault, raised as
:class:`CompilerFault` (the episode is a host failure, never the model's).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from functools import cached_property
from pathlib import Path
from typing import Any

from agentrun_bridge import Runner

PIN = "842ec2db70"  # the compiler build, lead C5b 12-01
TIMEOUT_S = 60.0


class CompilerFault(RuntimeError):
    """The CLI failed (exit code not 0 or 1, or no JSON result): the compiler's failure, not the script's."""


def pin_of(cli: str | Path) -> str:
    parts = Path(cli).parts
    return parts[-3] if len(parts) >= 3 and parts[-2] == "dist" else ""


def _shown(path: Path) -> str:
    """The CLI as recorded: ``<builds>/<pin>/dist/cli.mjs``, never the machine path above it."""
    return "/".join(Path(path).parts[-4:])


class CliCompiler:
    """The pinned CLI as a ``compile(source, tools)`` callable."""

    def __init__(self, cli: str | None = None, node: str | None = None, *, pin: str | None = None, timeout_s: float = TIMEOUT_S):
        cli = cli or os.environ.get("HALO_COMPILER_CLI")
        if not cli:
            raise CompilerFault("set HALO_COMPILER_CLI to the pinned agentrun-dsl cli.mjs")
        self.cli = Path(cli)
        if not self.cli.is_file():
            raise CompilerFault(f"no compiler CLI at {_shown(self.cli)}")
        self.pin = pin or os.environ.get("HALO_COMPILER_PIN") or PIN
        if pin_of(self.cli) != self.pin:
            raise CompilerFault(f"compiler CLI is build {pin_of(self.cli) or '?'}, the pin is {self.pin}")
        self.node = node or os.environ.get("HALO_COMPILER_NODE") or "node"
        self.timeout_s = timeout_s

    @cached_property
    def meta(self) -> dict[str, Any]:
        version = subprocess.run([self.node, "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
        return {"via": "cli", "cli": _shown(self.cli), "pin": self.pin,
                "sha256": hashlib.sha256(self.cli.read_bytes()).hexdigest(), "node": version}  # fmt: skip

    def __call__(self, source: str, tools: list[dict[str, Any]]) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="halo-compile-") as tmp:
            tools_file = Path(tmp) / "tools.json"
            tools_file.write_text(json.dumps(tools), encoding="utf-8")
            try:
                proc = subprocess.run([self.node, str(self.cli), "compile-script", "-", "--tools", str(tools_file)], input=source,
                                      capture_output=True, text=True, timeout=self.timeout_s)  # fmt: skip
            except subprocess.TimeoutExpired as exc:
                raise CompilerFault(f"compile-script timed out after {self.timeout_s:.0f}s") from exc
        if proc.returncode not in (0, 1):
            raise CompilerFault(f"compile-script exited {proc.returncode}: {proc.stderr.strip()[-500:]}")
        try:
            result = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise CompilerFault(f"compile-script printed no JSON result (exit {proc.returncode})") from exc
        if not isinstance(result, dict) or "ok" not in result:
            raise CompilerFault("compile-script result has no 'ok'")
        return result


class CliCompileRunner(Runner):
    """The bridge Runner with ``compile`` from the pinned CLI (see the module docstring)."""

    def __init__(self, *args: Any, compiler: CliCompiler | None = None, **kwargs: Any):
        self._compiler = compiler or CliCompiler()
        super().__init__(*args, **kwargs)

    def compile(self, source: str, tools: list[dict[str, Any]]) -> dict[str, Any]:
        return self._compiler(source, tools)

    def compiler_meta(self) -> dict[str, Any]:
        return self._compiler.meta
