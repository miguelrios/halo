"""``--format js``: the model writes a Pi codemode script, and the bridge's ``Runner.compile`` lowers it to a workflow
(WORKFLOW-MODE.md). Everything after the compile (result schemas, validator, dry run, interpreter, grading) is the
compile episode's, unchanged.

The prompt is :mod:`halo_env.js_surface`'s, the same one ``--mode codemode`` shows: the static system prompt and the
user turn with Pi's tool sections. The reply is read by the same ``extract_script``, and the script is kept in the
record (``record["script"]``) as codemode keeps it, so a script from either arm can be replayed through the other.

Stages. No script in the reply: unparseable. A compile error (a script outside the dialect, a syntax error): invalid,
and the compiler's errors are the repair turn's message. A compiled workflow the validator then refuses is the
compiler's fault, not the model's: the episode is a host failure (no signal), recorded with the script for the
compiler's owner. A runner with no ``compile`` fails before the first request (:func:`require_compiler`).

The compile call is provisional until the compiler lands: ``runner.compile(script, tools)`` with ``tools`` a list of
``{name, description, parameters, returns}`` (the family's tools, then the host tools), returning ``{ok, workflow,
errors, facts}``; each error a string or ``{line, col, message, rewrite?}`` with lines counted in the script.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from halo_env import js_surface
from halo_env.emission import EmissionFormat
from halo_env.reward import STAGE_INVALID, STAGE_RAN, STAGE_UNPARSEABLE

NAME = "js"


class CompilerUnavailable(RuntimeError):
    """The runner has no ``compile`` method (the bridge predates the compiler)."""


def require_compiler(runner: Any) -> None:
    if not callable(getattr(runner, "compile", None)):
        raise CompilerUnavailable("--format js needs a Runner with compile(source, tools); this bridge has none")


# The compiler never infers a hand-over; these are the worlds' hand-over tools (as compiler/compile.py lists them).
HANDOVER_TOOLS = frozenset({"escalate", "escalate_ticket"})


def handover_tools(family: Any) -> frozenset[str]:
    """The tools ``family`` hands work over with: :data:`HANDOVER_TOOLS`, plus for a composed family (``gen.*``) the
    tool its plan sends an unclear text to (``plan.topic["unclear_call"]``, e.g. ``refer_claim``). A hand-written
    family has no plan, so its set is :data:`HANDOVER_TOOLS` alone. The flag reaches only the compiler's
    ``facts.handovers``; no score reads it."""
    topic = getattr(getattr(family, "plan", None), "topic", None)
    unclear = topic.get("unclear_call") if isinstance(topic, dict) else None
    return HANDOVER_TOOLS | {unclear[0]} if unclear else HANDOVER_TOOLS


def compile_tools(family: Any) -> list[dict[str, Any]]:
    """What the compiler is told about the tools: the family's, with ``effect`` (a tool without one counts as a write)
    and ``handover`` (:func:`handover_tools`). The host tools the prompt lists are left out: the compiler has
    ``extract_fields`` built in and lowers it to an ``extract`` node only when the tool list does not name it (the compiler
    0fc9ad1f4e); listed, it became a plain ``call`` the world refuses."""
    handover = handover_tools(family)
    out = [{"name": t.name, "description": getattr(t, "description", "") or "", "parameters": getattr(t, "parameters", None),
            "returns": getattr(t, "returns", None), "effect": "write" if getattr(t, "effect", "write") != "read" else "read",
            "handover": t.name in handover} for t in family.tools]  # fmt: skip
    return out


def render_compile_error(error: Any) -> str:
    """One compile error as a repair-turn line: ``line L:C: reason`` plus the suggested rewrite when there is one."""
    if isinstance(error, str):
        return error
    if not isinstance(error, Mapping):
        return str(error)
    line, col = error.get("line"), error.get("col", error.get("column"))
    where = f"line {line}:{col}: " if isinstance(line, int) and isinstance(col, int) else f"line {line}: " if isinstance(line, int) else ""
    text = f"{where}{error.get('message') or error.get('reason') or 'compile error'}"
    rewrite = error.get("rewrite") or error.get("hint")
    return f"{text} (rewrite: {rewrite})" if rewrite else text


def compile_reply(reply: str, context: Mapping[str, Any]) -> dict[str, Any]:
    """The format's in-context decode (see :class:`halo_env.emission.EmissionFormat`). ``context``: ``runner`` and
    ``family``. Raises when the compiler itself fails."""
    script, why = js_surface.extract_script(reply)
    if script is None:
        return {"stage": STAGE_UNPARSEABLE, "errors": [why], "script": None}
    runner = context["runner"]
    require_compiler(runner)
    result = runner.compile(script, compile_tools(context["family"]))
    facts = result.get("facts")
    if not result.get("ok"):
        # The compiler's compile-script reports ``diagnostics`` ({line, column, code, reason, rewrite}); older fakes ``errors``.
        errors: Sequence[Any] = result.get("diagnostics") or result.get("errors") or ["the script does not compile"]
        return {"stage": STAGE_INVALID, "errors": [render_compile_error(e) for e in errors], "script": script, "facts": facts}
    workflow = result.get("workflow")
    if not isinstance(workflow, dict):
        raise RuntimeError(f"compile reported ok without a workflow object: {type(workflow).__name__}")
    return {"stage": STAGE_RAN, "errors": [], "workflow": workflow, "script": script, "facts": facts}


def _parse(text: str) -> tuple[None, str]:
    return None, "the js format decodes through Runner.compile (EmissionFormat.compile), not parse"


FORMAT = EmissionFormat(
    name=NAME,
    system_prompt=lambda base: js_surface.JS_SYSTEM_PROMPT,
    parse=_parse,
    encode=None,
    repair_footer=js_surface.REPAIR_FOOTER,
    repair_header=js_surface.REPAIR_HEADER,
    reply_noun="script",
    empty_noun="script",
    json_object=False,
    user_prompt=js_surface.render_js_user_prompt,
    prompt_version=js_surface.JS_SURFACE_VERSION,
    compile=compile_reply,
)
