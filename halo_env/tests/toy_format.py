"""A minimal emission format module for the tests, following the convention in halo_env.emission: the workflow JSON
between BEGIN WORKFLOW and END WORKFLOW lines."""

import json

NAME = "toy"
REPAIR_FOOTER = "Reply with the corrected workflow between BEGIN WORKFLOW and END WORKFLOW."
REPLY_NOUN = "workflow block"
SECTION = "\n\nReply format: a line BEGIN WORKFLOW, the workflow JSON, a line END WORKFLOW."


class FormatError(ValueError):
    pass


def system_prompt(base: str) -> str:
    return base + SECTION


def encode(workflow) -> str:
    return "BEGIN WORKFLOW\n" + json.dumps(workflow, indent=1) + "\nEND WORKFLOW"


def decode(text: str) -> dict:
    lines = (text or "").strip().splitlines()
    if len(lines) < 3 or lines[0].strip() != "BEGIN WORKFLOW" or lines[-1].strip() != "END WORKFLOW":
        raise FormatError("the reply must start with a line BEGIN WORKFLOW and end with a line END WORKFLOW")
    try:
        return json.loads("\n".join(lines[1:-1]))
    except json.JSONDecodeError as exc:
        raise FormatError(f"the workflow block is not JSON: {exc.msg} at line {exc.lineno + 1}") from None
