"""The twin rule's machine-readable block (``## twin-constants`` in ``recipe/qwen3.8-27b/twin/v2.rule.md``): the one
place the loss, trainer, driver and verdict take their numbers from. Stdlib only."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

RULE_REL = "recipe/qwen3.8-27b/twin/v2.rule.md"
RULE = Path(__file__).resolve().parent.parent / RULE_REL
_BLOCK = re.compile(r"^## twin-constants\n\n```json\n(.*?)\n```", re.S | re.M)


class RuleRefused(ValueError):
    pass


def constants(text: str | None = None) -> dict:
    """The parsed block; exactly one block must exist."""
    text = RULE.read_text() if text is None else text
    found = _BLOCK.findall(text)
    if len(found) != 1:
        raise RuleRefused(f"{len(found)} twin-constants blocks in the rule, not 1")
    return json.loads(found[0])


def reservation(ttls_s: list[int], gpus: int = 1, stop_margin_s: int = 17, factor: float = 1.05) -> int:
    """Item 6: ceil(1.05 x sum over slots of GPUs x (TTL + 17)) H100-s."""
    return math.ceil(factor * sum(gpus * (t + stop_margin_s) for t in ttls_s))
