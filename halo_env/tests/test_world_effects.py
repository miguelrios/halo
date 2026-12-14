"""``backends.world_effects`` and ``is_ambiguous`` on real worlds instances: the facts behind the eval's failure
columns, checked against the generator's own reference solver and labels."""

from __future__ import annotations

import pytest

from conftest import has_module
from halo_env import backends

pytestmark = pytest.mark.skipif(not has_module("halo_worlds"), reason="halo_worlds not importable")


def _judged_family_with_an_ambiguous_item():
    import halo_worlds

    for family in halo_worlds.families("train"):
        for seed in range(400):
            instance = family.sample(seed)
            if backends.is_ambiguous(instance):
                return family, instance
    pytest.skip("no ambiguous item in the first 400 seeds of any train family")


def test_the_reference_solver_leaves_the_world_correct_and_doing_nothing_does_not():
    family, instance = _judged_family_with_an_ambiguous_item()
    assert instance.expected()["writes"], "an ambiguous item expects a hand-over write"

    untouched = backends.world_of(instance)
    before = untouched.snapshot()
    e = backends.world_effects(instance, untouched, before)
    assert e == {"tool_calls": 0, "changed": False, "state_correct": False, "ambiguous": True}

    solved = backends.world_of(instance)
    before = solved.snapshot()
    family.solve(solved, instance.inputs, instance.oracle_judge)
    e = backends.world_effects(instance, solved, before)
    assert e["changed"] is True and e["state_correct"] is True and e["tool_calls"] >= 1


def test_a_refused_write_is_no_change():
    import halo_worlds

    family = halo_worlds.families("train")[0]
    instance = family.sample(0)
    world = backends.world_of(instance)
    before = world.snapshot()
    write = next(t for t in family.tools if getattr(t, "effect", "read") == "write")
    with pytest.raises(Exception):
        world.call(write.name, {"no_such_argument": 1})
    e = backends.world_effects(instance, world, before)
    assert e["tool_calls"] == 1 and e["changed"] is False


def test_clear_items_are_not_ambiguous():
    import halo_worlds

    family = halo_worlds.families("train")[0]
    labelled = [family.sample(s) for s in range(50)]
    assert any(backends.is_ambiguous(i) is False for i in labelled)
