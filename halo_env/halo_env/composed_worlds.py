"""Worlds views over the composed families (``halo_worlds.compose``, ids ``gen.*``) for a base workflow-mode screen.

    --worlds halo_env.composed_worlds:judged --splits train --train_block 0

``halo_worlds.compose.paraphrased`` serves 288 families, each with its paraphrased task text: 108 judged ones (a
judgment over free text with the ``needs_review`` convention, 36 procedures in 3 variants) and 180 without a
judgment. ``judged`` serves the 108, judged as the eval records it (:func:`halo_env.backends.is_judged`). Composed
families are train split only, and :func:`halo_env.dataset.eval_rows` refuses them on eval seeds, so a screen runs
on training seeds (``--train_block``)."""
from __future__ import annotations

from typing import Any


class Judged:
    """``families``/``get`` over the judged families of ``halo_worlds.compose.paraphrased``. The list is built once:
    ``paraphrased.get`` rebuilds all 288 families on every call."""

    def __init__(self, source: Any = None):
        self._source = source
        self._by_id: dict[str, Any] | None = None

    def _families(self) -> dict[str, Any]:
        if self._by_id is None:
            from halo_env import backends

            source = self._source
            if source is None:
                from halo_worlds.compose import paraphrased as source
            self._by_id = {f.id: f for f in source.families("train") if backends.is_judged(f)}
        return self._by_id

    def families(self, split: str | None = None) -> list[Any]:
        return list(self._families().values()) if split in (None, "train") else []

    def get(self, family_id: str) -> Any:
        try:
            return self._families()[family_id]
        except KeyError:
            raise KeyError(f"{family_id!r} is not a judged composed family") from None


judged = Judged()
