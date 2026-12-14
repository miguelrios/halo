"""Run the eval command with teacher-side options, without touching ``halo_env``.

    python -m formats.eval_format --format fenced --feedback dry_run --notes \
        --base_url ... --model M --mode emit --max_turns 3 --splits train dev --n 2

Every other argument is ``halo_env.eval``'s, and the episode is the lite engine's. The options:

- ``--format fenced``: the system prompt describes the format and the reply is converted to workflow JSON before the
  ordinary check; few-shot examples are shown in the format too. ``json`` (default) changes nothing.
- ``--feedback``: what a repair turn may answer. ``validator`` (default) is the eval's own rule: parse and validation
  errors. ``dry_run`` adds the dry run's errors. ``runtime`` also runs the workflow on the instance shown in the
  prompt and reports the interpreter's error. ``tests`` adds that run's failed checks. The last two are for teachers
  writing training data: the student never gets them, and a workflow is kept only if it passes on instances the
  teacher never saw.
- ``--notes``: appends :data:`NOTES`, the mistakes teachers make most often, to the system prompt.

(The formats proposal puts the format and the dry-run feedback as eval flags.)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from typing import Any

from formats import fenced

FORMATS = {"json": None, fenced.NAME: fenced}
FEEDBACK = ("validator", "dry_run", "runtime", "tests")

# The mistakes behind most failed teacher workflows in the pilot (results/teachers). Facts about the language, not
# about any task.
NOTES = """\

Notes on mistakes that are easy to make:
- A code node with "as":"x" stores its whole return value at x. Return the value itself, not {x: value}; a later node \
reads s.x.field. Without "as" the returned keys are merged into the state.
- A call node's result at "as" is the tool's whole returns object: after {"tool":"get_order","as":"order"} the order \
is at s.order.order when returns is {"order":{...}}.
- output.path names one state key whose value is the Output object. Every branch of a route must leave that key set, \
or build it in one code node after the route.
- A route by valuePath has no "state", "instructions" or "criteria"; the value must be a string equal to a branch \
name, so give every value the code can produce a branch (or set "otherwise" to a branch name, a string).
- A judge's answers at "as" are plain values (s.read.category); confidences are only at s['read$answers'].
- map needs "itemsPath" naming a state list (a code node builds it first); inside its body use {item.field}.
- Code runs on made-up data during a dry run: a find() over a tool result can return undefined, so guard it.\
"""


def make_core_class(fmt: Any = None, feedback: str = "validator", notes: bool = False):
    from halo_env import backends
    from halo_env.compile_core import CompileCore
    from halo_env.prompt import (
        COMPILE_SYSTEM_PROMPT, REPAIR_FOOTER, REPAIR_HEADER, FewShotExample, compact_json, render_compile_user_prompt, render_repair_feedback,
    )  # fmt: skip
    from halo_env.reward import STAGE_RAN, STAGE_UNPARSEABLE

    if feedback not in FEEDBACK:
        raise ValueError(f"feedback must be one of {FEEDBACK}, got {feedback!r}")

    class TeacherCore(CompileCore):
        def system_prompt(self, examples: Sequence[FewShotExample] = ()) -> str:
            base = fmt.system_prompt(COMPILE_SYSTEM_PROMPT) if fmt else COMPILE_SYSTEM_PROMPT
            parts = [base + (NOTES if notes else "")]
            if examples:
                parts += ["", "Examples of a request and the workflow to reply with:"]
                for i, ex in enumerate(examples, 1):
                    reply = fmt.encode(ex.workflow) if fmt else compact_json(ex.workflow)
                    parts += ["", f"### Example {i}", render_compile_user_prompt(ex.task), "Reply:", reply]
            return "\n".join(parts)

        def check(self, action: str, record: Mapping[str, Any]) -> dict[str, Any]:
            if fmt:
                try:
                    action = json.dumps(fmt.decode(action))
                except fmt.FormatError as exc:
                    return {"stage": STAGE_UNPARSEABLE, "errors": [str(exc)], "workflow": None, "dry_run": None}
            attempt = super().check(action, record)
            if attempt["stage"] != STAGE_RAN:
                return attempt
            problems: list[Any] = []
            if feedback != "validator" and attempt.get("dry_run") is False:
                problems += [{"code": "DRY_RUN", "path": e.get("path"), "message": e.get("message")} if isinstance(e, Mapping) else str(e)
                             for e in attempt.get("dry_run_errors") or ["the dry run failed"]]
            if feedback in ("runtime", "tests"):
                problems += self._shown_run_problems(attempt["workflow"], record)
            if problems:
                attempt["feedback"] = problems
            return attempt

        def _shown_run_problems(self, workflow: dict, record: Mapping[str, Any]) -> list[Any]:
            """What went wrong running the workflow on the instance the prompt shows (a fresh world, discarded)."""
            family = self.worlds.get(record["family_id"])
            run_node, run_judge = self.adapters
            run = backends.run_on_instance(
                self.runner, workflow, family, record["prompt_seed"], role="shown", run_node=run_node, run_judge=run_judge, limits=self.run_limits
            )
            if run.status == "infra_error" or run.passed:
                return []
            if run.status != "complete":
                error = run.error or {}
                return [{"code": "RUN_FAILED", "path": error.get("stage") or "", "message": f"on this run's input the workflow stopped: {error.get('message')}"}]
            if feedback != "tests":
                return []
            return [{"code": "CHECK_FAILED", "path": t.get("name"), "message": f"on this run's input: {t.get('detail')}"} for t in run.tests if not t.get("passed")]

        def wants_repair(self, attempt: Mapping[str, Any]) -> bool:
            return super().wants_repair(attempt) or bool(attempt.get("feedback"))

        def repair_message(self, attempt: Mapping[str, Any]) -> str:
            if attempt.get("feedback"):
                text = render_repair_feedback(attempt["feedback"], max_errors=self.max_feedback_errors)
                text = text.replace(
                    REPAIR_HEADER,
                    "The workflow you returned is valid but does not work (the dry run executes it on made-up data that fits the schemas):",
                )
            else:
                text = render_repair_feedback(attempt["errors"], max_errors=self.max_feedback_errors)
            if fmt:
                head, footer = text.rsplit("\n", 1)
                assert footer == REPAIR_FOOTER
                text = head + "\n" + fmt.REPAIR_FOOTER
            return text

    return TeacherCore


def split_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    """This command's own options, and the rest for ``halo_env.eval``."""
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)  # or "--n 2" is read as "--notes"
    pre.add_argument("--format", choices=sorted(FORMATS), default="json")
    pre.add_argument("--feedback", choices=FEEDBACK, default="validator")
    pre.add_argument("--notes", action="store_true")
    return pre.parse_known_args(argv)


def main(argv: list[str] | None = None) -> None:
    known, rest = split_args(argv)
    fmt = FORMATS[known.format]

    from halo_env import eval as halo_eval
    from halo_env import lite_eval

    args = halo_eval.parse_args(rest)
    if args.mode not in ("emit", "emit_fewshot"):
        raise SystemExit("--format applies to the emit modes")
    if args.constrained and fmt:
        raise SystemExit("--constrained asks for one JSON object; it cannot be combined with --format")
    core_class = make_core_class(fmt, known.feedback, known.notes)
    original = lite_eval.build_core

    def build_core(a, few_shot):
        plain = original(a, few_shot)
        core = core_class.__new__(core_class)
        core.__dict__.update(plain.__dict__)
        return core

    lite_eval.build_core = build_core
    report = lite_eval.run(args)
    report["meta"].update(format=known.format, feedback=known.feedback, notes=known.notes)
    tag = args.tag or f"{halo_eval.default_tag(args)}__{known.format}-{known.feedback}{'-notes' if known.notes else ''}"
    paths = lite_eval.write_outputs(report, args.out, tag)
    print(open(paths["md"]).read())
    print("\n".join(f"{k}: {v}" for k, v in paths.items()), file=sys.stdout)


if __name__ == "__main__":
    main()
