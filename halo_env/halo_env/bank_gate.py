"""The v2 gate on hand-written bank texts (12-01): no SFT row may contain one.

Every text a judge is asked about in the worlds was written by a Claude agent and is eval / test only. Training items
draw model-written texts instead (``halo_worlds.bank``, ``train_texts_1017.jsonl``); a row that still carries a
hand-written text (an eval seed, or a train draw that fell back because no train text existed) fails the build.

The texts are read from code, never from a copied list:

- every registered question's hand-written texts (``bank.SPECS``, ``bank.eval_texts``), the composed apps included;
- every string inside a private module-level tuple, list or dict of the hand-written app modules
  (``halo_worlds.apps.*``): the curated apps keep their texts in tuples such as ``_CHURN_YES``. Public constants (tool
  declarations, enum values) and bare module-level strings (a rule, a question) are shown by prompts by design and
  are not collected. The composed apps register every text they judge, so ``bank.SPECS`` covers them.

A text matches by its first :data:`PREFIX` characters (for a template, the literal part before its first
placeholder), searched in the row as written and with JSON string escapes undone, since prompts carry inputs as JSON.
Keys shorter than :data:`MIN_KEY` characters (option names, short labels) are left out: they are not prose.
"""

from __future__ import annotations

import importlib
import pkgutil
import re
from collections.abc import Iterable, Mapping
from typing import Any

PREFIX = 50
MIN_KEY = 25
ANCHOR = 12
_PLACEHOLDER = re.compile(r"\{[A-Za-z_][A-Za-z0-9_]*\}")


class BankUnavailable(RuntimeError):
    """The worlds' banks could not be read, so the gate cannot be applied (it fails closed)."""


def _strings(value: Any, depth: int = 0) -> Iterable[str]:
    if depth > 6:
        return
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _strings(item, depth + 1)
    elif isinstance(value, list | tuple | set | frozenset):
        for item in value:
            yield from _strings(item, depth + 1)


def _app_modules(package: str) -> list[Any]:
    pkg = importlib.import_module(package)
    out = [pkg]
    for info in pkgutil.iter_modules(pkg.__path__):
        out.append(importlib.import_module(f"{package}.{info.name}"))
    return out


def _is_bank_name(name: str) -> bool:
    """A private module-level constant (``_CHURN_YES``, ``_TOPIC_TEXT``). Public constants are the apps' declarations
    (tool descriptions, enum values, schemas) that prompts show by design."""
    return name.startswith("_") and not name.startswith("__") and name.lstrip("_")[:1].isupper()


def bank_texts() -> dict[str, str]:
    """``{text: where}`` for every hand-written bank text. Raises :class:`BankUnavailable` when the worlds or the
    composed apps do not import, or nothing is found."""
    try:
        importlib.import_module("halo_worlds")
        importlib.import_module("halo_worlds.compose")
        bank = importlib.import_module("halo_worlds.bank")
        modules = _app_modules("halo_worlds.apps")
    except ImportError as exc:
        raise BankUnavailable(f"cannot read the worlds' banks: {exc}") from exc
    texts: dict[str, str] = {}
    for spec_id, spec in sorted(bank.SPECS.items()):
        for text in bank.eval_texts(spec):
            texts.setdefault(text, f"bank:{spec_id}")
    for module in modules:
        for name, value in vars(module).items():
            if not _is_bank_name(name) or not isinstance(value, list | tuple | dict | set | frozenset):
                continue
            for text in _strings(value):
                texts.setdefault(text, f"{module.__name__}:{name}")
    if not texts:
        raise BankUnavailable("the worlds' banks are empty")
    return texts


def key(text: str) -> str | None:
    """The match key of one bank text: its first :data:`PREFIX` characters (a template's literal part before the
    first placeholder), or None when that is shorter than :data:`MIN_KEY`."""
    literal = _PLACEHOLDER.split(text, maxsplit=1)[0].strip()
    head = literal[:PREFIX]
    return head if len(head) >= MIN_KEY else None


def _unescape(text: str) -> str:
    return text.replace('\\"', '"').replace("\\n", "\n").replace("\\t", "\t").replace("\\\\", "\\")


class Gate:
    def __init__(self, texts: Mapping[str, str] | None = None):
        texts = bank_texts() if texts is None else texts
        self.keys: dict[str, str] = {}
        self.short = 0
        for text, where in texts.items():
            k = key(text)
            if k is None:
                self.short += 1
            else:
                self.keys.setdefault(k, where)
        if not self.keys:
            raise BankUnavailable("no bank text is long enough to match")
        # Keys by their first ANCHOR characters: a text is scanned once per distinct anchor, not once per key.
        self._by_anchor: dict[str, list[str]] = {}
        for k in self.keys:
            self._by_anchor.setdefault(k[:ANCHOR], []).append(k)

    def _find(self, text: str) -> set[str]:
        return {k for anchor, keys in self._by_anchor.items() if anchor in text for k in keys if k in text}

    def hits(self, text: str) -> list[str]:
        """The bank keys found in ``text`` (as written, and with JSON escapes undone)."""
        text = text or ""
        found = self._find(text)
        if "\\" in text:
            found |= self._find(_unescape(text))
        return sorted(found)

    def row_hits(self, row: Mapping[str, Any]) -> list[str]:
        """Bank keys in any message of a row (content and thinking)."""
        found: set[str] = set()
        for message in row.get("messages") or []:
            for field in ("content", "thinking"):
                value = message.get(field)
                if isinstance(value, str) and value:
                    found.update(self.hits(value))
        return sorted(found)

    def summary(self) -> dict[str, Any]:
        return {"texts": len(self.keys) + self.short, "keys": len(self.keys), "too_short_to_match": self.short,
                "prefix": PREFIX, "min_key": MIN_KEY}  # fmt: skip
