"""Emission formats: how the compiler writes a workflow down, and how its reply becomes a workflow document.

A format is three things the episode needs, plus an encoder for its own examples and training targets:

- ``system_prompt(base)``: the compile system prompt with the format's reply section (``base`` is the JSON one).
- ``parse(text) -> (workflow, None) | (None, why)``: the reply as an ordinary workflow dict, or a parse error written
  for the model's repair turn. Everything after it (result schemas, validator, dry run, interpreter) is unchanged.
- ``repair_footer``: the last line of a repair message, asking for the corrected reply in this format.
- ``encode(workflow) -> str``: the inverse of ``parse``, used for few-shot replies and SFT targets.

``reply_noun`` names what the model sends back ("workflow JSON"), for the cut-off and empty-reply nudges, and
``json_object`` says whether a reply is one JSON object (so ``response_format: json_object`` may constrain it).

A format may also replace the user turn (``user_prompt(task)``) and decode in context (``compile(reply, context)``),
when its reply is not a workflow but a program a compiler lowers to one. ``js`` (:mod:`halo_env.js_format`) is such a
format: the user turn is Pi codemode's, and the reply is a script the bridge's ``Runner.compile`` lowers. A format with
no ``encode`` has no few-shot replies and no SFT targets.

``json`` is built in. Another format is a module under ``formats/`` (or any import path) following the module
convention: ``NAME``, ``decode(text) -> dict`` raising ``FormatError`` (a ValueError), ``encode(workflow) -> str``,
``system_prompt(base) -> str``, ``REPAIR_FOOTER`` and, optionally, ``REPLY_NOUN`` and ``JSON_OBJECT``.
:func:`get_format` takes ``json``, a registered name, ``formats.<name>`` by short name, or ``package.module`` /
``package.module:attr``.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import ModuleType
from typing import Any

from halo_env.prompt import REPAIR_FOOTER, REPAIR_HEADER, compact_json
from halo_env.reward import parse_workflow

DEFAULT_FORMAT = "json"


@dataclass(frozen=True)
class EmissionFormat:
    name: str
    system_prompt: Callable[[str], str]
    parse: Callable[[str], tuple[dict[str, Any] | None, str | None]]
    encode: Callable[[Mapping[str, Any]], str] | None
    repair_footer: str
    reply_noun: str = "workflow JSON"
    json_object: bool = False
    repair_header: str = REPAIR_HEADER
    empty_noun: str = "workflow"
    # The user turn for a task (a prompt.TaskSpec); None keeps prompt.render_compile_user_prompt. ``prompt_version``
    # replaces prompt.PROMPT_VERSION in rows and run meta when the format has its own prompt.
    user_prompt: Callable[[Any], str] | None = None
    prompt_version: str | None = None
    # Decoding in context, replacing ``parse``: ``compile(reply, {runner, family, inputs})`` returns
    # ``{stage: unparseable | invalid | ran, errors, workflow?, script?, facts?}`` and raises when the compiler fails.
    compile: Callable[[str, Mapping[str, Any]], dict[str, Any]] | None = None

    def length_nudge(self) -> str:
        return (
            f"Your previous reply was cut off before the {self.reply_noun} was complete, so nothing was recorded. "
            f"Reply with the complete {self.reply_noun} now."
        )

    def empty_nudge(self, *, reasoning_note: bool = False) -> str:
        note = " (text inside your reasoning is not read)" if reasoning_note else ""
        return f"Your previous reply contained no {self.empty_noun}{note}, so nothing was recorded. Reply with the complete {self.reply_noun} now."


JSON = EmissionFormat(
    name="json",
    system_prompt=lambda base: base,
    parse=parse_workflow,
    encode=compact_json,
    repair_footer=REPAIR_FOOTER,
    reply_noun="workflow JSON",
    json_object=True,
)

_REGISTRY: dict[str, EmissionFormat] = {JSON.name: JSON}
# Formats that live in halo_env rather than formats/, imported on first use.
_BUILT_IN_MODULES = {"js": "halo_env.js_format:FORMAT"}


def register(fmt: EmissionFormat) -> EmissionFormat:
    _REGISTRY[fmt.name] = fmt
    return fmt


def from_module(module: ModuleType | Any) -> EmissionFormat:
    """Wrap a module (or object) that follows the module convention in the module docstring."""
    error_type = getattr(module, "FormatError", ValueError)
    decode = module.decode

    def parse(text: str) -> tuple[dict[str, Any] | None, str | None]:
        try:
            workflow = decode(text)
        except error_type as exc:
            return None, str(exc) or type(exc).__name__
        if not isinstance(workflow, dict):
            return None, "the reply did not decode to a workflow object"
        return workflow, None

    return EmissionFormat(
        name=str(module.NAME),
        system_prompt=module.system_prompt,
        parse=parse,
        encode=module.encode,
        repair_footer=str(module.REPAIR_FOOTER),
        reply_noun=str(getattr(module, "REPLY_NOUN", "workflow in the reply format")),
        json_object=bool(getattr(module, "JSON_OBJECT", False)),
    )


def get_format(spec: str | EmissionFormat | None = None) -> EmissionFormat:
    """Resolve ``spec`` (see the module docstring). Module formats are imported on first use and cached."""
    if spec is None:
        spec = DEFAULT_FORMAT
    if isinstance(spec, EmissionFormat):
        return spec
    if spec in _REGISTRY:
        return _REGISTRY[spec]
    if spec in _BUILT_IN_MODULES:
        fmt = get_format(_BUILT_IN_MODULES[spec])
        _REGISTRY[spec] = fmt
        return fmt
    module_name, _, attr = spec.partition(":")
    candidates = [module_name] if "." in module_name else [f"formats.{module_name}", module_name]
    errors = []
    for candidate in candidates:
        try:
            module = importlib.import_module(candidate)
        except ModuleNotFoundError as exc:
            missing = exc.name or ""
            if not (candidate == missing or candidate.startswith(missing + ".")):
                raise  # the format module exists but one of its own imports is missing
            errors.append(f"{candidate}: {exc}")
            continue
        target = getattr(module, attr) if attr else module
        fmt = target if isinstance(target, EmissionFormat) else from_module(target)
        _REGISTRY[spec] = fmt
        if fmt.name not in _REGISTRY:
            _REGISTRY[fmt.name] = fmt
        return fmt
    raise ValueError(f"unknown emission format {spec!r} (built in: {sorted(_REGISTRY)}; tried {'; '.join(errors)})")


def available() -> list[str]:
    """Registered names plus the modules under ``formats/`` that follow the convention."""
    names = set(_REGISTRY) | set(_BUILT_IN_MODULES)
    try:
        package = importlib.import_module("formats")
    except ModuleNotFoundError:
        return sorted(names)
    import pkgutil

    for info in pkgutil.iter_modules(getattr(package, "__path__", [])):
        try:
            module = importlib.import_module(f"formats.{info.name}")
        except Exception:  # noqa: BLE001 - a broken sibling module must not hide the others
            continue
        if all(hasattr(module, a) for a in ("NAME", "decode", "encode", "system_prompt", "REPAIR_FOOTER")):
            names.add(str(module.NAME))
    return sorted(names)
