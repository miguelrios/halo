"""--sampling_seed: every policy request of a seeded eval carries its own vLLM ``seed``, a function of the eval's seed,
the item and the request's place in the episode, so two runs with one seed draw alike and two seeds draw apart."""
from __future__ import annotations

import pytest

from halo_env import eval as halo_eval
from halo_env import lite, lite_eval
from test_first_reply import ROW, Scripted, ToyCore


def bodies(seed, row=ROW, replies=(("bad", 5, "stop"), ("good", 6, "stop"))):
    client = Scripted(*replies)
    seen = []
    create = client.create
    client.create = lambda **body: (seen.append(body), create(**body))[1]
    lite.compile_episode(ToyCore(), client, lite.Sampling(model="m", seed=seed), row, max_turns=2)
    return seen


def test_unseeded_requests_carry_no_seed():
    assert all("seed" not in b for b in bodies(None))


def test_each_request_gets_its_own_seed_from_the_eval_seed_item_and_turn():
    a, b = bodies(7), bodies(7)
    assert [x["seed"] for x in a] == [x["seed"] for x in b]  # reproducible
    assert a[0]["seed"] != a[1]["seed"]  # the repair turn draws apart from the first reply
    assert [x["seed"] for x in bodies(8)] != [x["seed"] for x in a]
    other = bodies(7, row={**ROW, "id": "fam/1000001"})
    assert other[0]["seed"] != a[0]["seed"]
    assert all(0 <= x["seed"] < 2**31 for x in a)
    assert a[0]["seed"] == lite.request_seed(7, ROW["id"], 0)


def test_the_eval_records_its_sampling_seed():
    args = halo_eval.parse_args(["--base_url", "http://x.invalid/v1", "--model", "m", "--mode", "codemode", "--sampling_seed", "3"])
    assert args.sampling_seed == 3 and lite_eval.sampling(args, constrained=False).seed == 3
    assert halo_eval.parse_args(["--base_url", "http://x.invalid/v1", "--model", "m"]).sampling_seed is None


def test_the_halo_engine_refuses_a_sampling_seed():
    with pytest.raises(SystemExit, match="sampling_seed"):
        halo_eval.main(["--base_url", "http://x.invalid/v1", "--model", "m", "--engine", "halo", "--sampling_seed", "1"])
