"""The eval-q3b card (halo_env/cards/eval-q3b/evalspec.py): the first-reply rebuild for eval files written before lite
stored it, the climb/milestone modes and the paired comparison on stored runs."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from test_first_reply import SAMPLING, ROW, Scripted, ToyCore

from halo_env import lite

CARD = Path(__file__).resolve().parents[1] / "cards" / "eval-q3b" / "evalspec.py"
WORK = Path(__file__).resolve().parents[2]
Q = "results/bakeoff/Qwen-Qwen3.8-27B/codemode__Qwen-Qwen3.8-27B__seed0"
H = "results/bakeoff/Qwen-Qwen3.8-27B/codemode_heldout__Qwen-Qwen3.8-27B__seed0"


def _card():
    spec = importlib.util.spec_from_file_location("evalspec", CARD)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("replies", [
    [("bad", 30, "stop"), ("good", 50, "stop")],
    [("half", 40, "stop")],
    [("partial scr", 4096, "length"), ("good", 60, "stop")],
    [("", 3, "stop"), ("none", 20, "stop")],
    [("bad", 5, "stop"), ("bad", 6, "stop")],
    [("garbled", 5, "stop"), ("half", 6, "stop")],
])
def test_the_rebuilt_first_reply_is_what_the_eval_stores(replies):
    """An old file has no first_reply: rebuilt from its record and messages it must equal today's stored grade
    (tokens only when the first reply was the episode's one call)."""
    card = _card()
    core = ToyCore()
    rec, traj = lite.compile_episode(core, Scripted(*replies), SAMPLING, ROW, max_turns=2)
    stored = rec["first_reply"]
    old_ep = {k: v for k, v in rec.items() if k not in ("first_reply", "repair_turns", "nudges")}
    old_traj = {**traj, "record": {k: v for k, v in traj["record"].items() if k not in ("first_reply", "repair_turns", "nudges")}}
    rebuilt = card.first_reply_of(core, old_traj, old_ep)
    want = dict(stored, completion_tokens=stored["completion_tokens"] if rec["policy"]["calls"] == 1 else None)
    assert rebuilt == want
    assert card.turns_of(core, old_traj, old_ep) == {"repair_turns": rec["repair_turns"], "nudges": rec["nudges"]}
    assert card.first_reply_of(core, traj, rec) == stored  # a new file's own grade is used as stored


needs_results = pytest.mark.skipif(not (WORK / f"{Q}.json").exists(), reason="the bakeoff results are not in this tree")


@needs_results
def test_climb_takes_the_curated_and_dev_evals_only(capsys):
    card = _card()
    assert card.main(["cells", Q, H]) == 2
    assert "held-out is milestone only" in capsys.readouterr().out
    assert card.main(["cells", Q, Q]) == 2 and "one stem per eval" in capsys.readouterr().out


GOLD = "results/bakeoff/Qwen-Qwen3.8-27B/gold_probe__Qwen-Qwen3.8-27B__seed0.json"


def test_the_spec_keep_rule_is_item_level_with_guardrails():
    import json

    from halo_env import paired

    rule = json.loads((Path(_card().__file__).parent / "spec.json").read_text())["keep_rule"]
    assert rule["unit"].startswith("item") and rule["status"].startswith("decided")
    assert sorted(rule["guardrails"]) == sorted(paired.GUARDRAILS)
    assert rule["noise_band"] is None or rule["noise_band"]["unit"] == "item"


def test_band_records_stems_relative_to_the_work_tree(tmp_path):
    card = _card()
    assert card.rel(Q) == Q and card.rel(str(WORK / Q)) == Q
    with pytest.raises(SystemExit, match="inside the work tree"):
        card.rel(str(tmp_path / "eval"))


def _copy_eval(tmp_path, name, **meta_over):
    """The baseline climb eval under ``tmp_path/name`` with its meta changed (a key set to None is removed)."""
    import json

    src = WORK / Q
    j = json.loads(Path(f"{src}.json").read_text())
    j["meta"] = {k: v for k, v in {**j["meta"], **meta_over}.items() if v is not None}
    stem = tmp_path / name
    Path(f"{stem}.json").write_text(json.dumps(j))
    Path(f"{stem}.trajectories.jsonl").symlink_to(Path(f"{src}.trajectories.jsonl"))
    return str(stem)


BASE_WEIGHTS = "Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0"


@needs_results
def test_serving_facts_must_match_the_pinned_ones_but_the_weights(tmp_path):
    """Fail-first for the serving check: one mismatched field (dtype) makes the eval NOT COMPARABLE and the line names
    it; a copy that differs only in weights passes; an eval without facts, or any eval before a pin, does not. The
    baseline's own files predate the facts and pass by sha256."""
    import json

    from halo_env import backends

    card = _card()
    spec = json.loads(card.SPEC.read_text())
    worlds = backends.load_worlds("halo_worlds")
    facts = {**spec["serving"]["expected"], "weights": BASE_WEIGHTS}
    unpinned = {**spec, "serving": {**spec["serving"], "pinned": None}}
    pinned = {**spec, "serving": {**spec["serving"], "pinned": {"facts": facts, "from": "x", "file_sha256": "y"}}}
    ckpt = _copy_eval(tmp_path, "ckpt", serving={**facts, "weights": "sha256:" + "b" * 64}, serving_reported={})
    ok, line, _ = card.check_eval(pinned, "curated", ckpt, worlds)
    assert ok and "meta matches" in line and "serving matches (weights sha256:bbbb" in line
    ok, line, _ = card.check_eval(unpinned, "curated", ckpt, worlds)
    assert not ok and "serving: NOT PINNED" in line
    wrong = _copy_eval(tmp_path, "wrong", serving={**facts, "dtype": "float16"}, serving_reported={})
    ok, line, _ = card.check_eval(pinned, "curated", wrong, worlds)
    assert not ok and "meta matches" in line and "serving DIFFERS: dtype" in line
    bare = _copy_eval(tmp_path, "bare", sampling_seed=1)
    ok, line, _ = card.check_eval(pinned, "curated", bare, worlds)
    assert not ok and "serving DIFFERS: serving facts missing" in line
    for s in (pinned, unpinned):
        ok, line, _ = card.check_eval(s, "curated", Q, worlds)
        assert ok and "serving: the baseline's own file" in line


@needs_results
def test_pin_serving_takes_a_seeded_baseline_eval_whose_facts_match_the_session(tmp_path, monkeypatch, capsys):
    import json

    card = _card()
    spec_copy = tmp_path / "spec.json"
    spec = json.loads(card.SPEC.read_text())
    spec["serving"]["pinned"] = None
    spec_copy.write_text(json.dumps(spec))
    monkeypatch.setattr(card, "SPEC", spec_copy)
    facts = {**spec["serving"]["expected"], "weights": BASE_WEIGHTS}
    short = _copy_eval(tmp_path, "short", sampling_seed=1, serving={**facts, "max_model_len": 8192}, serving_reported={})
    assert card.main(["pin-serving", short]) == 1
    assert "refused: max_model_len: the eval says 8192, the baseline session 32768" in capsys.readouterr().out
    unseeded = _copy_eval(tmp_path, "unseeded", serving=facts, serving_reported={})
    assert card.main(["pin-serving", unseeded]) == 1 and "not a seeded eval" in capsys.readouterr().out
    merged = _copy_eval(tmp_path, "merged", sampling_seed=1, serving={**facts, "weights": "sha256:" + "b" * 64},
                        serving_reported={})  # fmt: skip
    assert card.main(["pin-serving", merged]) == 1 and "are not the base's" in capsys.readouterr().out
    good = _copy_eval(tmp_path, "good", sampling_seed=1, serving=facts, serving_reported={})
    with pytest.raises(SystemExit, match="inside the work tree"):  # the pin records a work-relative stem only
        card.main(["pin-serving", good])
    monkeypatch.setattr(card, "rel", lambda stem: "results/eval-q3b/good")
    assert card.main(["pin-serving", good]) == 0
    pin = json.loads(spec_copy.read_text())["serving"]["pinned"]
    assert pin["facts"] == facts and pin["from"] == "results/eval-q3b/good"
    other = _copy_eval(tmp_path, "other", sampling_seed=2, serving={**facts, "weights": BASE_WEIGHTS[:-1] + "1"},
                       serving_reported={})  # fmt: skip
    capsys.readouterr()
    assert card.main(["pin-serving", other]) == 1 and "already pinned" in capsys.readouterr().out


@needs_results
def test_the_band_takes_the_pinned_baseline_weights_only(tmp_path):
    import json

    card = _card()
    facts = {**json.loads(card.SPEC.read_text())["serving"]["expected"], "weights": "sha256:" + "b" * 64}
    zero = _copy_eval(tmp_path, "zero", sampling_seed=0, serving=facts, serving_reported={})
    one = _copy_eval(tmp_path, "one", sampling_seed=1, serving=facts, serving_reported={})
    two = _copy_eval(tmp_path, "two", sampling_seed=2, serving=facts, serving_reported={})
    with pytest.raises(SystemExit, match="baseline's weights only"):
        card.main(["band", zero, one, two])


def _pinned_session_copy(tmp_path, name, **meta_over):
    """The pinned spec (serving facts = spec.json's expected, at the base weights) and a copy of the baseline climb eval
    served like it but for the weights, with ``meta_over`` added to its meta."""
    import json

    card = _card()
    spec = json.loads(card.SPEC.read_text())
    facts = {**spec["serving"]["expected"], "weights": BASE_WEIGHTS}
    pinned = {**spec, "serving": {**spec["serving"], "pinned": {"facts": facts, "from": "x", "file_sha256": "y"}}}
    stem = _copy_eval(tmp_path, name, serving={**facts, "weights": "sha256:" + "b" * 64}, serving_reported={}, **meta_over)
    return card, pinned, stem


@needs_results
def test_a_session_id_is_variable_meta(tmp_path):
    """Fail-first for 9eccbfd2: halo_modal.session mints one session_id per launch and eval.py writes it into the
    eval's meta, so every session since then carries a key no spec meta_fixed holds. An eval whose meta is the
    baseline's plus session_id matches on meta, and check_eval accepts it."""
    from halo_env import backends

    card, pinned, stem = _pinned_session_copy(tmp_path, "sid", session_id="0123456789abcdef" * 2)
    ok, line, _ = card.check_eval(pinned, "curated", stem, backends.load_worlds("halo_worlds"))
    assert "meta matches" in line
    assert ok


@needs_results
def test_an_unknown_meta_key_still_differs_beside_a_session_id(tmp_path):
    """session_id is the only key the fix exempts: an unknown extra key ("foo") still makes the meta DIFFER, named
    alone, and check_eval refuses the eval."""
    from halo_env import backends

    card, pinned, stem = _pinned_session_copy(tmp_path, "foo", session_id="0123456789abcdef" * 2, foo="bar")
    ok, line, _ = card.check_eval(pinned, "curated", stem, backends.load_worlds("halo_worlds"))
    assert "meta DIFFERS: foo;" in line
    assert not ok
