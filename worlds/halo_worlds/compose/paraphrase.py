"""One reworded task text per composed family, kept beside the template text.

`family.task` is always the template the engine renders (`family.text_template` is the same string). A paraphrase is a
second wording of the same procedure written by an open model (`tools/paraphrase_composed.py`) and stored in
`paraphrases.json` with the model's name and a hash of the template it was written from. It is served only while that
hash still matches, so a change to the engine or an app can never leave an old wording attached to a new procedure.

A model's rewording is accepted only if `problems()` finds nothing: every name the task depends on survives verbatim,
decisions keep their order, and the text is not a near copy. That is a structural check, not a proof of equal meaning.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

PATH = Path(__file__).with_name("paraphrases.json")
BANNED = ("honest", "smoking gun")
MIN_CHANGE = 0.55  # at least this share of the template's word 4-grams must be gone
QUOTED = re.compile(r"(?<![A-Za-z])'[^'\n]+'")


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def anchors(template: str) -> list[str]:
    """What a rewording must keep character for character: snake_case names, quoted values and numbers."""
    found = QUOTED.findall(template)
    found += re.findall(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b", template)
    found += re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])", re.sub(r"(?m)^\d+\. ", "", template))
    return list(dict.fromkeys(found))


def decisions(template: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"[Dd]ecision ('[^'\n]+')", template)))


def _grams(text: str, n: int = 4) -> set:
    words = re.findall(r"[a-z0-9_']+", text.lower())
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def clean(text: str) -> str:
    """Typographic quotes back to the plain ones the template uses, so quoted values compare equal."""
    return text.translate({0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"'}).strip()


def problems(template: str, text: str) -> list[str]:
    out = []
    for a in anchors(template):
        pattern = re.escape(a) if a.startswith("'") else rf"(?<![\w]){re.escape(a)}(?![\w])"
        if not re.search(pattern, text):
            out.append(f"missing {a}")
    at = 0  # the decisions must be findable one after another: a label may also be mentioned earlier, as an option's name
    for d in decisions(template):
        if d != "'needs_review'" and d in text:
            at = text.find(d, at)
            if at < 0:
                out.append("decisions out of order")
                break
            at += len(d)
    extra = [q for q in QUOTED.findall(text) if q not in template]
    if extra:
        out.append(f"new quoted value {extra[0]}")
    low = text.lower()
    out += [f"banned word {w}" for w in BANNED if w in low]
    if "```" in text or re.search(r"(?m)^#+ ", text) or "**" in text:
        out.append("markup")
    if "\u2014" in text or "\u2013" in text:
        out.append("dash used as punctuation")
    if not 0.6 <= len(text) / max(1, len(template)) <= 1.7:
        out.append("length")
    base = _grams(template)
    if base and len(base & _grams(text)) / len(base) > 1 - MIN_CHANGE:
        out.append("too close to the template")
    return out


def load() -> dict:
    return json.loads(PATH.read_text()) if PATH.exists() else {}


_CACHE: dict | None = None


def writer_of(family_id: str) -> str | None:
    """The model that wrote a family's stored paraphrase, or None when it has none."""
    global _CACHE
    if _CACHE is None:
        _CACHE = load()
    row = _CACHE.get(family_id)
    return row.get("model") if row else None


def lookup(family_id: str, template: str) -> str | None:
    """The stored paraphrase for a family, or None when there is none or the template has changed since."""
    global _CACHE
    if _CACHE is None:
        _CACHE = load()
    row = _CACHE.get(family_id)
    return row["text"] if row and row["template"] == digest(template) else None
