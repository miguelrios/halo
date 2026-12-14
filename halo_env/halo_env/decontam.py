"""Overlap checks between training rows and evaluation items, standard library only.

Two measures:

- :class:`NgramIndex`: word 13-gram containment, the usual benchmark-contamination test (any shared 13-gram of
  normalized text is a hit). Used for the general rows against the general-capability items and benchmark test sets.
- :func:`shingle_jaccard`: Jaccard similarity of word 5-gram shingles, for near-duplicate task descriptions (a
  composed or teacher family against the dev and held-out families).

Normalization lowercases, maps every run of non-alphanumerics to one space and drops nothing else, so formatting
differences (markdown, LaTeX spacing, punctuation) do not hide an overlap.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

_NON_WORD = re.compile(r"[^0-9a-z]+")


def normalize(text: str) -> list[str]:
    return _NON_WORD.sub(" ", (text or "").lower()).split()


def ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


class NgramIndex:
    """Every word n-gram of a reference set, with the id of one item that holds it."""

    def __init__(self, n: int = 13, min_short: int = 8):
        self.n = n
        self.min_short = min_short
        self._owner: dict[tuple[str, ...], str] = {}
        self._short: list[tuple[str, str]] = []
        self.items = 0

    def add(self, item_id: str, text: str) -> None:
        self.items += 1
        words = normalize(text)
        if len(words) < self.n:  # a short item is matched whole; one under min_short words is too generic to match
            if len(words) >= self.min_short:
                self._short.append((item_id, " ".join(words)))
            return
        for gram in ngrams(words, self.n):
            self._owner.setdefault(gram, item_id)

    def add_all(self, items: Iterable[tuple[str, str]]) -> NgramIndex:
        for item_id, text in items:
            self.add(item_id, text)
        return self

    def hits(self, text: str) -> list[str]:
        """Ids of the reference items sharing at least one n-gram with ``text``, in the order the text first hits
        them (then the short items, in the order they were added). Walks the text's n-grams by position, never a set,
        so the order doesn't depend on the string hash seed and a manifest's hit lists are the same every build."""
        seen: dict[str, None] = {}
        words = normalize(text)
        for i in range(len(words) - self.n + 1):
            owner = self._owner.get(tuple(words[i : i + self.n]))
            if owner is not None:
                seen.setdefault(owner, None)
        if self._short:
            padded = f" {' '.join(words)} "
            for item_id, short in self._short:
                if f" {short} " in padded:
                    seen.setdefault(item_id, None)
        return list(seen)

    def __len__(self) -> int:
        return len(self._owner)


def shingle_jaccard(a: str, b: str, n: int = 5) -> float:
    sa, sb = ngrams(normalize(a), n), ngrams(normalize(b), n)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)
