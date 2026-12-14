"""halo_worlds: seeded back-office worlds and task families with state-based checks.

    import halo_worlds
    fam = halo_worlds.get("orders.return_refund")
    item = fam.sample(seed=7)
    world = item.fresh_world()
    output = fam.solve(world, item.inputs, item.oracle_judge)   # or your own agent / workflow
    result = item.check(world, output)
"""

from __future__ import annotations

from .core import UNSURE, App, CheckResult, Family, Instance, Tool, ToolError, Unordered, World, diff_snapshots
from .apps import APPS

__all__ = ["APPS", "UNSURE", "App", "CheckResult", "Family", "Instance", "Tool", "ToolError", "Unordered", "World", "diff_snapshots", "families", "get"]

_FAMILIES = {f.id: f for app in APPS for f in app.families}


def families(split: str | None = None) -> list[Family]:
    """All families, optionally only those of one split ("train", "dev", "heldout_family")."""
    return [f for f in _FAMILIES.values() if split is None or f.split == split]


def get(family_id: str) -> Family:
    if family_id.startswith("gen."):  # composed train families live in halo_worlds.compose
        from . import compose
        return compose.get(family_id)
    try:
        return _FAMILIES[family_id]
    except KeyError:
        raise KeyError(f"unknown family {family_id!r}; run `python -m halo_worlds list`") from None
