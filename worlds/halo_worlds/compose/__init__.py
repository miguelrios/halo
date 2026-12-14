"""Composed train families: `composed()` lists them, `get(id)` finds one, `family.workflow()` emits its workflow.

Composed families have ids that start with "gen." and split "train". They are kept apart from the hand-written
families in `halo_worlds.families()`, which stay the curated evaluation set.
"""

from __future__ import annotations

import json
import pathlib

from .engine import ComposedFamily, Plan, Spec, family, variants
from .apps import DECLS

__all__ = ["ComposedFamily", "Plan", "Spec", "SPECS", "composed", "families", "get"]

CATALOG = pathlib.Path(__file__).with_name("catalog.json")
VETTED = set(json.loads(CATALOG.read_text(encoding="utf-8"))) if CATALOG.exists() else set()
SPECS = [Spec(decl) for decl in DECLS]
_FAMILIES: dict[str, ComposedFamily] = {}
for _spec in SPECS:
    for _proc in _spec.decl["procedures"]:
        for _plan in variants(_spec, _proc, _proc.get("limit", 3)):
            _fam = family(_plan)
            assert _fam.id not in _FAMILIES, _fam.id
            _FAMILIES[_fam.id] = _fam
            _spec.app.families.append(_fam)


def composed(app: str | None = None, vetted: bool = True) -> list[ComposedFamily]:
    """Composed families, optionally of one app. By default only the ones in catalog.json, which tools/vet_composed.py writes."""
    return [f for f in _FAMILIES.values() if (app is None or f.app == app) and (not vetted or f.id in VETTED)]


def get(family_id: str) -> ComposedFamily:
    try:
        return _FAMILIES[family_id]
    except KeyError:
        raise KeyError(f"unknown composed family {family_id!r}") from None


def families(split: str | None = None) -> list[ComposedFamily]:
    """The same call as `halo_worlds.families`, so this module can stand in as a worlds backend. Every family is train."""
    return composed() if split in (None, "train") else []

