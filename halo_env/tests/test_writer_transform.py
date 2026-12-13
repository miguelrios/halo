"""Prospective validation rule. Only a train family and local scripted replies."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import halo_worlds
from halo_env import eval_command, lite
from halo_env.compile_core import CompileCore, STAGE_INFRA, STAGE_INVALID, STAGE_RAN

ROW = dict(id="order-train", family_id="orders.order_status_lookup", split="train",
           prompt_seed=6000, unseen_seeds=[6001, 6002, 6003, 6004], prompt="Training example")
DUP = "const chosen = 1;\nconst chosen = 2;\nreturn chosen;"
STRICT = "function choose(a, a) { return a; }\nreturn choose(1, 1);"
NESTED = "let chosen = 1;\n{ let chosen = 2; }\nreturn chosen;"


@pytest.fixture(scope="module")
def core():
    assert halo_worlds.get(ROW["family_id"]).split == "train"
    c = CompileCore(format="js", k_unseen=4, run_target=True, adapters_for=lambda *_: (None, None))
    yield c
    c.runner.close()


def episode(core, role, replies):
    client = Mock()
    client.create.side_effect = [{"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}
                                 for text in replies]
    ep, tr = lite.compile_episode(core, client, lite.Sampling(model=role, seed=2), ROW, max_turns=3)
    assert client.create.call_count == len(replies)
    assert [m["content"] for m in tr["messages"] if m["role"] == "assistant"] == replies
    assert all(c.kwargs["model"] == role for c in client.create.call_args_list)
    tr.update(id=ROW["id"], split="train", family_id=ROW["family_id"])
    return ep, tr


def inject_transform(core, monkeypatch, body):
    # Acorn normally catches duplicate const before validation. Force this syntax through
    # the lowering boundary on the fixture only. The validator and its parser are real.
    base = core.runner.compile("return 1;", [])["workflow"]
    node = base["root"]["steps"][1]
    node["code"] = "(__s) => {\n" + body + "\n}"
    real = core.runner.compile
    monkeypatch.setattr(core.runner, "compile", lambda text, tools:
                        real(text, tools) if text.startswith(("!", "return 1;")) else dict(ok=True, workflow=base))


@pytest.mark.parametrize("role", ["adapter", "stock"])
@pytest.mark.parametrize("prefix", [[], ["!;"], [""], ["", "!;"]], ids=["first", "repair", "nudge", "nudge-repair"])
def test_terminal_duplicate(core, role, prefix, monkeypatch):
    es = eval_command._evalspec()
    inject_transform(core, monkeypatch, DUP)
    partner = "stock" if role == "adapter" else "adapter"
    # The two calls are separate. A rejection never drops the paired row.
    fingerprints = []
    for name in ["stock", "adapter"]:
        ep, tr = episode(core, name, prefix + [DUP] if name == role else ["return 1;"])
        turn = 1 + int(name == role and "!;" in prefix)
        assert ep["invalid"] is False and ep["solved"] is False and ep["error"] is None
        if name == partner:
            assert tr["record"]["final_stage"] == STAGE_RAN
            assert len(tr["record"]["runs"]) == 5
        else:
            assert ep["reward"] == ep["compile"]["pass_rate"] == 0
            rec = tr["record"]
            assert "runs" not in rec and len(rec["attempts"]) == turn
            end = rec["attempts"][-1]
            assert end["terminal_model_error"] == "transform_syntax" and end["checked_turn"] == turn
            assert end["errors"][0]["code"] == "CODE_INVALID" and "chosen" in end["errors"][0]["message"]
            assert end["errors"][0]["path"] == "/root/steps/1"
            assert end["writer_location"] == {"line": 2, "column": 7}
        eps, traj = {ROW["id"]: ep}, {ROW["id"]: tr}
        item, = es.stored_items(eps, traj, halo_worlds)
        assert all(item[k] == ROW[k] for k in ("family_id", "id", "split", "prompt_seed", "unseen_seeds"))
        assert item["user_prompt_sha256"] == es.sha256(ROW["prompt"].encode())
        fingerprints.append(es.sha256(es.canon(item)))
        assert eval_command.headline(es.cells(eps, traj, halo_worlds)) == (0, 4)
        ep["slice"] = "ambiguous"
        assert eval_command.headline(es.cells(eps, traj, halo_worlds)) == (0, 0)
    assert len(set(fingerprints)) == 1


def test_native_strict_duplicate(core):
    # Sloppy JS permits duplicate parameters. The native strict factory rejects them.
    ep, tr = episode(core, "adapter", [STRICT])
    assert not ep["invalid"] and tr["record"]["attempts"][0]["terminal_model_error"] == "transform_syntax"


def test_repairable_parse_failure(core):
    ep, tr = episode(core, "stock", [DUP, "return 1;"])
    assert not ep["invalid"] and tr["record"]["final_stage"] == STAGE_RAN
    assert [a["stage"] for a in tr["record"]["attempts"]] == [STAGE_INVALID, STAGE_RAN]


def test_normal_parse_and_valid_nested(core):
    first = core.check(DUP, ROW)
    assert first["stage"] == STAGE_INVALID and core.wants_repair(first)
    for script in ["return 1;", NESTED]:
        result = core.check(script, ROW)
        assert result["stage"] == STAGE_RAN and "terminal_model_error" not in result


@pytest.mark.parametrize("script,body", [
    (NESTED, DUP),
    ("return 2;", "let __s = 1;"),
    (STRICT, "function other(b, b) {return b;}"),
])
def test_lowering_or_wrapper_collision(core, script, body, monkeypatch):
    inject_transform(core, monkeypatch, body)
    result = core.check(script, ROW)
    assert result["stage"] == STAGE_INFRA and result["compiler_fault"]


@pytest.mark.parametrize("change", ["exception", "mixed", "missing", "path", "diagnostic", "replay", "source", "timeout"])
def test_fail_closed(core, monkeypatch, change):
    original = core.runner.validate

    def reject(*args, **kwargs):
        if change == "exception":
            raise RuntimeError("host failure")
        if change == "timeout":
            raise TimeoutError("host timed out")
        result = original(*args, **kwargs)
        if change == "mixed":
            result["errors"].append({"code": "STRUCTURE_INVALID", "message": "fixture"})
        if change == "missing":
            result["errors"] = []
        if change == "path":
            result["errors"][0]["path"] = "/root/steps/0"
        if change == "diagnostic":
            result["errors"][0]["message"] = "code transform failed to compile: missing attribution"
        if change == "source" and args[0]["root"]["steps"][1]["code"].startswith("async "):
            return {"ok": True, "errors": []}
        if change == "replay" and kwargs.get("execute_code") is False:
            return {"ok": True, "errors": []}
        return result

    monkeypatch.setattr(core.runner, "validate", reject)
    result = core.check(STRICT, ROW)
    assert "terminal_model_error" not in result
    assert result["stage"] == (STAGE_INVALID if change == "timeout" else STAGE_INFRA)


def test_missing_trajectory_still_invalid(monkeypatch):
    from halo_env import dataset

    monkeypatch.setattr(dataset, "_eval_block_ranges", lambda _: (range(0), range(0)))
    es = SimpleNamespace(load=lambda _: ({"seed": 0}, [], {"item": {"solved": False}}, {}),
                         VARIABLE_META=set(), SERVING_META=set(), serving_check=lambda *args: (True, "ok"))
    worlds = SimpleNamespace(families=lambda _: [])
    spec = {"evals": {"test": {"meta_fixed": {}}}}
    ok, why, _ = eval_command.check_fresh(spec, 0, "synthetic", worlds, es, name="test")
    assert not ok and "missing system message" in why
