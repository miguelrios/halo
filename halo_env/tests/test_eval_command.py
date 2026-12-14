"""The eval command (GRADERPATH gap 5): vLLM launched exactly as spec.json pins, the spec's eval argv per sampling seed,
each result checked by evalspec. vLLM, the eval runs and evalspec are replaced at their boundaries; no model, no GPU,
and never the held-out eval (it is milestone only)."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import pytest

from halo_env import eval_command as ec
from halo_env import serving

SPEC = ec.load_spec()


def test_the_server_is_launched_with_the_pinned_flags():
    argv = ec.server_argv(SPEC, "/w", Path("/t/qwen3.8.jinja"), port=8123, gpu_memory=0.9)
    facts = ec.pinned_facts(SPEC)
    assert argv[:3] == ["vllm", "serve", "/w"]
    assert serving.normalize_args(argv) == facts["launch_args"]
    assert argv[argv.index("--served-model-name") + 1] == facts["served_model_name"] == "Qwen/Qwen3.8-27B"
    assert argv[argv.index("--max-model-len") + 1] == str(facts["max_model_len"])
    assert argv[argv.index("--chat-template") + 1] == "/t/qwen3.8.jinja"


def test_the_chat_template_comes_from_the_halo_checkout_and_must_be_the_pinned_bytes(tmp_path):
    rel = SPEC["server"]["server_args"][SPEC["server"]["server_args"].index("--chat-template") + 1][len(ec.TEMPLATES_IN_IMAGE):]
    path = tmp_path / "jinja-templates" / rel
    path.parent.mkdir(parents=True)
    path.write_text("{{ not the pinned template }}")
    with pytest.raises(SystemExit, match="sha256"):
        ec.chat_template(SPEC, tmp_path)
    pinned = {**SPEC, "serving": {"pinned": {"facts": {**ec.pinned_facts(SPEC),
                                                       "chat_template_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}}}  # fmt: skip
    assert ec.chat_template(pinned, tmp_path) == path


def test_weights_are_identified_by_digest_or_by_the_snapshot_commit(tmp_path):
    d = tmp_path / "merged"
    d.mkdir()
    (d / "config.json").write_text("{}")
    source, wid = ec.resolve_weights(str(d))
    assert source == d and wid == f"merged@sha256:{ec.dir_digest(d)}"
    (d / "config.json").write_text('{"x": 1}')
    assert ec.resolve_weights(str(d))[1] != wid
    snap = tmp_path / "snapshots" / "37561816e66b"
    snap.mkdir(parents=True)
    asked = []
    source, wid = ec.resolve_weights("Qwen/Qwen3.8-27B@37561816e66b", download=lambda r, rev: asked.append((r, rev)) or snap)
    assert asked == [("Qwen/Qwen3.8-27B", "37561816e66b")] and wid == "Qwen/Qwen3.8-27B@37561816e66b"


def test_serving_facts_match_the_pin_for_the_base_weights(tmp_path):
    """The facts the command hands eval --serving: for weights configured like the base's, everything but the weights
    equals the pin, so evalspec's serving check compares them."""
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {"dtype": "bfloat16"}}))
    (tmp_path / "generation_config.json").write_text(json.dumps({"temperature": 1.0, "top_k": 20, "top_p": 0.95, "eos_token_id": 1}))
    template = tmp_path / "t.jinja"
    template.write_text("x")
    argv = ec.server_argv(SPEC, str(tmp_path), template, port=8000, gpu_memory=0.9)
    pinned = ec.pinned_facts(SPEC)
    facts = serving.parse(json.dumps(ec.serving_facts(SPEC, argv, "w@1", tmp_path, pinned["vllm_version"], template)))
    assert serving.differences(facts, pinned) == ["chat_template_sha256"]  # the stand-in template; the rest matches


def test_the_eval_argv_is_the_specs_at_one_sampling_seed(tmp_path):
    from halo_env import eval as halo_eval

    argv = ec.eval_argv(SPEC, "dev", base_url="http://h/v1", sampling_seed=2, serving=tmp_path / "s.json", out=tmp_path)
    a = halo_eval.parse_args(argv)
    want = halo_eval.parse_args(["--base_url", "http://h/v1", *SPEC["evals"]["dev"]["argv"]])
    assert (a.splits, a.n, a.seed, a.mode, a.max_turns, a.ambiguous_n) == (want.splits, want.n, want.seed, want.mode, want.max_turns, want.ambiguous_n)
    assert a.sampling_seed == 2 and a.engine == "lite" and a.tag == "dev__ss2" and a.out == str(tmp_path)
    assert a.serving == f"@{tmp_path / 's.json'}"


def _fake_server(tmp_path, body: str) -> list[str]:
    script = tmp_path / "fake_vllm.py"
    script.write_text(body)
    return [sys.executable, str(script)]


SPAWNS_A_CHILD = """
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
open(sys.argv[1], "w").write(str(child.pid))
print("starting", flush=True)
time.sleep(600)
"""


def _gone(pid: int) -> bool:
    for _ in range(50):
        if not ec._alive(pid):
            return True
        time.sleep(0.1)
    return False


def test_a_server_that_never_gets_healthy_is_killed_with_its_children(tmp_path):
    pid_file = tmp_path / "child.pid"
    server = ec.Server([*_fake_server(tmp_path, SPAWNS_A_CHILD), str(pid_file)], tmp_path / "vllm.log", port=1,
                       startup_timeout_s=1.5, poll_s=0.1, get=lambda url: (_ for _ in ()).throw(OSError("down")))  # fmt: skip
    with pytest.raises(SystemExit, match="not healthy after 2 s"):
        server.__enter__()
    assert server.proc.poll() is not None
    assert _gone(int(pid_file.read_text()))
    assert "starting" in server.tail()


def test_a_server_that_exits_early_reports_its_log(tmp_path):
    argv = _fake_server(tmp_path, "import sys; print('CUDA out of memory', flush=True); sys.exit(3)")
    with pytest.raises(SystemExit, match="vllm exited 3 before it was healthy:\nCUDA out of memory"):
        ec.Server(argv, tmp_path / "vllm.log", port=1, startup_timeout_s=30, poll_s=0.1,
                  get=lambda url: (_ for _ in ()).throw(OSError("down"))).__enter__()  # fmt: skip


def test_a_healthy_server_is_killed_with_its_children_on_exit(tmp_path):
    pid_file = tmp_path / "child.pid"
    seen = []
    with ec.Server([*_fake_server(tmp_path, SPAWNS_A_CHILD), str(pid_file)], tmp_path / "vllm.log", port=1,
                   startup_timeout_s=30, poll_s=0.1, get=lambda url: seen.append(url) or pid_file.read_text()) as server:  # fmt: skip
        child = int(pid_file.read_text())
        assert ec._alive(child) and seen[-1] == "http://127.0.0.1:1/health"
    assert server.proc.poll() is not None and _gone(child)


class _Checks:
    """evalspec at its boundary: check_eval's verdict and line, cells per stem."""

    def __init__(self, bad=()):
        self.bad, self.checked = set(bad), []

    def check_eval(self, spec, name, stem, worlds):
        self.checked.append((name, Path(stem).name))
        return Path(stem).name not in self.bad, f"{name} {Path(stem).name}: ok", ({}, {}, {})

    @staticmethod
    def cells(eps, traj, worlds):
        # evalspec's key shape; the headline is the two all| cells (42 / 80), the others re-count their worlds
        return {"all|dev|judged": {"unseen": 30, "unseen_n": 60, "solved": 7, "items": 15},
                "all|dev|plumbing": {"unseen": 12, "unseen_n": 20, "solved": 3, "items": 5},
                "unambiguous|dev|judged": {"unseen": 28, "unseen_n": 56, "solved": 7, "items": 14},
                "all|dev|judged|writes": {"unseen": 20, "unseen_n": 40, "solved": 5, "items": 10}}


class _Server:
    def __init__(self, argv, log_path, *, port, startup_timeout_s):
        self.argv, self.root_url = argv, f"http://127.0.0.1:{port}"
        _Server.last = self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stopped = True

    @staticmethod
    def get(url):
        return {"version": ec.pinned_facts(SPEC)["vllm_version"]}


@pytest.fixture()
def weights(tmp_path, monkeypatch):
    d = tmp_path / "merged"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"text_config": {"dtype": "bfloat16"}}))
    (d / "generation_config.json").write_text(json.dumps({"temperature": 1.0, "top_k": 20, "top_p": 0.95}))
    monkeypatch.setattr(ec, "chat_template", lambda spec, root: d / "config.json")
    monkeypatch.setattr(ec, "halo_root", lambda: tmp_path)
    monkeypatch.setattr(ec, "setup_node", lambda: {"HALO_NODE": "/n/node"})
    return d


@pytest.mark.parametrize("executor,name", [(None, "dev400_wf"), ("workflow", "dev400_wf"), ("code", "dev")])
def test_the_command_serves_runs_one_eval_per_sampling_seed_and_scores_them(weights, tmp_path, capsys, executor, name):
    """Workflow mode by default (the submitted eval); ``--executor code`` scores the comparison arm's spec eval."""
    from halo_env import eval as halo_eval

    runs = []
    checks = _Checks()
    rc = ec.main(["--weights", str(weights), "--eval", "dev", "--out", str(tmp_path / "out"),
                  *(["--executor", executor] if executor else [])],
                 run=lambda cmd, **kw: runs.append(cmd), server_cls=_Server, evalspec=checks)  # fmt: skip
    assert rc == 0 and _Server.last.stopped
    assert [c[c.index("--sampling_seed") + 1] for c in runs] == ["0", "1", "2"]
    assert all(c[1:3] == ["-m", "halo_env.eval"] and c[c.index("--base_url") + 1] == "http://127.0.0.1:8000/v1" for c in runs)
    assert checks.checked == [(name, f"{name}__ss{s}") for s in (0, 1, 2)]
    a = halo_eval.parse_args(runs[0][3:])
    assert a.mode == ("codemode" if name == "dev" else "emit") and a.engine == "lite"
    assert name == "dev" or a.format == "js"
    facts = json.loads((tmp_path / "out" / "serving.json").read_text())
    assert facts["weights"].startswith("merged@sha256:") and facts["launch_args"] == ec.pinned_facts(SPEC)["launch_args"]
    score = json.loads((tmp_path / "out" / "score.json").read_text())
    assert score["ok"] and [r["unseen"] for r in score["runs"]] == [42, 42, 42]
    last = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert last == {"eval": name, "executor": executor or "workflow", "weights": facts["weights"], "ok": True,
                    "unseen_pass": [[42, 80]] * 3}  # fmt: skip


def test_the_command_fails_when_a_result_does_not_match_the_spec(weights, tmp_path):
    rc = ec.main(["--weights", str(weights), "--eval", "dev", "--sampling_seeds", "0", "1", "--out", str(tmp_path / "o")],
                 run=lambda cmd, **kw: None, server_cls=_Server, evalspec=_Checks(bad={"dev400_wf__ss1"}))  # fmt: skip
    assert rc == 1
    score = json.loads((tmp_path / "o" / "score.json").read_text())
    assert [r["ok"] for r in score["runs"]] == [True, False] and score["runs"][1]["cells"] == {}


def test_a_server_already_up_is_scored_without_starting_one(weights, tmp_path, monkeypatch):
    monkeypatch.setattr(ec, "_get_json", lambda url, timeout=5.0: {"version": ec.pinned_facts(SPEC)["vllm_version"]})

    class NoServer:
        def __init__(self, *a, **k):
            raise AssertionError("no server is started when --base_url is given")

    runs = []
    rc = ec.main(["--weights", str(weights), "--eval", "dev", "--sampling_seeds", "0", "--base_url", "http://gpu:9/v1/",
                  "--out", str(tmp_path / "o")], run=lambda cmd, **kw: runs.append(cmd), server_cls=NoServer, evalspec=_Checks())  # fmt: skip
    assert rc == 0 and runs[0][runs[0].index("--base_url") + 1] == "http://gpu:9/v1"


def test_seed_runs_one_sampling_seed_and_excludes_sampling_seeds(weights, tmp_path, capsys):
    runs = []
    rc = ec.main(["--weights", str(weights), "--eval", "dev", "--seed", "2", "--out", str(tmp_path / "o")],
                 run=lambda cmd, **kw: runs.append(cmd), server_cls=_Server, evalspec=_Checks())  # fmt: skip
    assert rc == 0 and [c[c.index("--sampling_seed") + 1] for c in runs] == ["2"]
    assert json.loads((tmp_path / "o" / "score.json").read_text())["sampling_seeds"] == [2]
    capsys.readouterr()
    with pytest.raises(SystemExit):
        ec.parse_args(["--weights", "w", "--seed", "1", "--sampling_seeds", "0", "1"])
    assert "not allowed with argument" in capsys.readouterr().err


def test_a_placeholder_model_id_is_refused_before_anything_runs(capsys):
    for placeholder in ("<HUB_REPO>@<REVISION>", "org/name@<REVISION>", "MISSING(owner): hub repo"):
        with pytest.raises(SystemExit):
            ec.parse_args(["--weights", placeholder])
        assert "is a placeholder" in capsys.readouterr().err
    assert ec.parse_args(["--weights", "Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0"]).weights.startswith("Qwen/")


def test_the_headline_eval_is_the_held_out_one():
    assert ec.parse_args(["--weights", "w"]).eval == "heldout" and ec.parse_args(["--weights", "w"]).sampling_seeds == [0, 1, 2]


# Fresh blocks (GRADERPATH gap 8): the held-out eval drawn at an eval seed block nobody has scored a model on.
SYS = "the system prompt"
FRESH_SPEC = json.loads(json.dumps({**SPEC, "evals": {**SPEC["evals"], **{n: {**SPEC["evals"][n],
                                    "system_prompt_sha256": hashlib.sha256(SYS.encode()).hexdigest()} for n in ("heldout", "heldout_wf")}}}))  # fmt: skip


def _fresh_run(block: int, name: str = "heldout_wf") -> dict:
    """A held-out eval's files as the eval would write them at ``block``: 5 items per held-out family and the 6-item
    ambiguous slice of the 6 families the spec's meta names, every seed in the block."""
    from halo_env import backends, dataset

    worlds = backends.load_worlds("halo_worlds")
    fixed = FRESH_SPEC["evals"][name]["meta_fixed"]
    prompts, _ = dataset._eval_block_ranges(block)
    plan = [(f.id, None) for f in worlds.families("heldout_family") for _ in range(fixed["n_per_family"])]
    plan += [(fid, "ambiguous") for fid, n in fixed["ambiguous_found"]["heldout_family"].items() for _ in range(n)]
    eps, traj = {}, {}
    for i, (fid, slice_) in enumerate(plan):
        rid, seed = f"{fid}/{i}", prompts.start + i
        eps[rid] = {"id": rid, "solved": True, "slice": slice_}
        traj[rid] = {"id": rid, "split": "heldout_family", "messages": [{"content": SYS}, {"content": f"task {i}"}],
                     "record": {"family_id": fid, "prompt_seed": seed, "unseen_seeds": backends.unseen_seed_pool(seed)[:4],
                                "ambiguous": slice_ is not None}}  # fmt: skip
    meta = {**fixed, "seed": block, "model": "m", "sampling_seed": 0}
    return {"meta": meta, "eps": eps, "traj": traj}


class _FreshEs:
    def __init__(self, runs: dict):
        es = ec._evalspec()
        self.runs, self.VARIABLE_META, self.SERVING_META, self.stored_items = runs, es.VARIABLE_META, es.SERVING_META, es.stored_items

    def load(self, stem):
        r = self.runs[Path(stem).name]
        return r["meta"], None, r["eps"], r["traj"]

    @staticmethod
    def serving_check(spec, name, stem, meta):
        return True, "serving: ok"

    @staticmethod
    def cells(eps, traj, worlds):
        return {"all|heldout_family|judged": {"unseen": 10, "unseen_n": 20, "solved": 3, "items": 5},
                "all|heldout_family|judged|writes": {"unseen": 6, "unseen_n": 12, "solved": 2, "items": 3}}


def test_the_fresh_argv_is_the_held_out_argv_at_another_block(tmp_path):
    from halo_env import eval as halo_eval

    argv = ec.eval_argv(SPEC, "heldout", base_url="http://h/v1", sampling_seed=1, serving=tmp_path / "s.json", out=tmp_path, block=700)
    a = halo_eval.parse_args(argv)
    want = halo_eval.parse_args(["--base_url", "http://h/v1", *SPEC["evals"]["heldout"]["argv"]])
    assert a.seed == 700 and want.seed == 0 and a.tag == "heldout_b700__ss1"
    same = ("splits", "n", "mode", "max_turns", "ambiguous_n", "model", "chat_template_kwargs", "node_extra_body", "max_workers")
    assert all(getattr(a, k) == getattr(want, k) for k in same)


@pytest.mark.parametrize("argv", [["--fresh_block", "699"], ["--fresh_block", "900"], ["--fresh_block", "400"],
                                  ["--eval", "dev", "--fresh_block", "700"]])  # fmt: skip
def test_a_fresh_block_is_700_to_899_and_held_out_only(argv):
    with pytest.raises(SystemExit):
        ec.parse_args(["--weights", "w", *argv])


STOCK = SPEC["baseline_model"]


@pytest.mark.parametrize("argv", [
    ["--fresh_block", "899"],  # reserved: needs --spend_block
    ["--fresh_block", "898", "--spend_block", "898"],  # 898 is not a spent block
    ["--fresh_block", "899", "--spend_block", "898"],  # the spend names another block
    ["--spend_block", "899"],  # a spend without the fresh block
    ["--fresh_block", "899", "--spend_block", "899", "--executor", "code"],  # the check runs the headline executor
])  # fmt: skip
def test_block_899_runs_only_as_the_approved_check(argv):
    with pytest.raises(SystemExit):
        ec.parse_args(["--weights", STOCK, *argv])


@pytest.fixture()
def unspent(monkeypatch):
    """Block 899 as it stood before the lead's check ran (ap-Y437nZEO1UWs2S0bESHsf5): approved, no run recorded."""
    monkeypatch.setitem(ec.SPENT_BLOCKS, 899, {**ec.SPENT_BLOCKS[899], "run": None})


def test_the_approved_check_parses_and_other_fresh_blocks_need_no_spend(unspent):
    a = ec.parse_args(["--weights", STOCK, "--fresh_block", "899", "--spend_block", "899"])
    assert (a.fresh_block, a.spend_block, a.executor) == (899, 899, "workflow")
    assert ec.parse_args(["--weights", "w", "--fresh_block", "898"]).spend_block is None


def test_a_recorded_spend_refuses_the_block_for_good(capsys):
    assert ec.SPENT_BLOCKS[899]["run"].startswith("ap-Y437nZEO1UWs2S0bESHsf5 ")  # the recorded run of the check
    with pytest.raises(SystemExit):
        ec.parse_args(["--weights", STOCK, "--fresh_block", "899", "--spend_block", "899"])
    assert "--fresh_block 899 is spent (lead's end-to-end check, base weights; ap-Y437nZEO1UWs2S0bESHsf5" in capsys.readouterr().err


def test_the_check_on_a_spent_block_scores_the_stock_weights_only(weights, tmp_path, unspent):
    started = []
    with pytest.raises(ec.EvalCommandError, match="stock weights"):
        ec.main(["--weights", str(weights), "--fresh_block", "899", "--spend_block", "899", "--out", str(tmp_path / "o")],
                run=lambda cmd, **kw: started.append(cmd), server_cls=_Server, evalspec=None)  # fmt: skip
    assert started == [] and not (tmp_path / "o").exists()


def test_the_approved_check_scores_the_stock_weights_at_block_899(weights, tmp_path, capsys, monkeypatch, unspent):
    monkeypatch.setattr(ec, "load_spec", lambda: FRESH_SPEC)
    runs = []
    es = _FreshEs({f"heldout_wf_b899__ss{s}": _fresh_run(899) for s in (0, 1, 2)})
    rc = ec.main(["--weights", STOCK, "--fresh_block", "899", "--spend_block", "899", "--out", str(tmp_path / "o")],
                 run=lambda cmd, **kw: runs.append(cmd), server_cls=_Server, evalspec=es, download=lambda r, rev: weights)  # fmt: skip
    assert rc == 0 and [c[c.index("--seed") + 1] for c in runs] == ["899"] * 3
    score = json.loads((tmp_path / "o" / "score.json").read_text())
    assert score["block"] == 899 and score["weights"].startswith(STOCK + "@") and all(r["ok"] for r in score["runs"])


def test_the_command_scores_the_held_out_eval_at_a_fresh_block(weights, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(ec, "load_spec", lambda: FRESH_SPEC)
    runs = []
    es = _FreshEs({f"heldout_wf_b712__ss{s}": _fresh_run(712) for s in (0, 1, 2)})
    rc = ec.main(["--weights", str(weights), "--fresh_block", "712", "--out", str(tmp_path / "o")],
                 run=lambda cmd, **kw: runs.append(cmd), server_cls=_Server, evalspec=es)  # fmt: skip
    assert rc == 0 and [c[c.index("--seed") + 1] for c in runs] == ["712"] * 3
    score = json.loads((tmp_path / "o" / "score.json").read_text())
    assert score["block"] == 712 and all(r["ok"] for r in score["runs"]), score["runs"][0]["check"]
    last = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert last["eval"] == "heldout_wf" and last["executor"] == "workflow" and last["block"] == 712 and last["unseen_pass"] == [[10, 20]] * 3


def _dev_family(r):
    rid = next(iter(r["traj"]))
    r["traj"][rid]["record"]["family_id"] = "bookings.request_from_email"


def _published_seed(r):
    rid = next(iter(r["traj"]))
    r["traj"][rid]["record"]["prompt_seed"] = 1_000_000


def _unseen_outside(r):
    rid = next(iter(r["traj"]))
    r["traj"][rid]["record"]["unseen_seeds"] = [1_000_000_001]


def _one_fewer(r):
    rid = next(iter(r["traj"]))
    del r["traj"][rid], r["eps"][rid]


def _one_fewer_ambiguous(r):
    rid = next(reversed(r["traj"]))  # the last item is in the ambiguous slice: main counts stay 5 per family
    del r["traj"][rid], r["eps"][rid]


def _mislabelled(r):
    r["traj"][next(iter(r["traj"]))]["split"] = "dev"


def _system(r):
    r["traj"][next(iter(r["traj"]))]["messages"][0]["content"] = "another"


@pytest.mark.parametrize("change,why", [
    (_dev_family, "not held-out: bookings.request_from_email"),
    (_mislabelled, "not held-out"),
    (_published_seed, "1 item(s) with a seed outside block 712"),
    (_unseen_outside, "1 item(s) with a seed outside block 712"),
    (_one_fewer, "item counts differ: 110 items, want 111"),
    (_one_fewer_ambiguous, "item counts differ: 110 items, want 111"),
    (_system, "system prompt DIFFERS"),
    (lambda r: r["meta"].update(seed=0), "seed 0, not 712"),
    (lambda r: r["meta"].update(n_per_family=6), "DIFFERS: n_per_family"),
    (lambda r: r["eps"][next(iter(r["eps"]))].update(solved=None), "errored 1"),
])  # fmt: skip
def test_a_fresh_run_that_is_not_the_held_out_eval_at_that_block_is_refused(change, why):
    from halo_env import backends

    r = _fresh_run(712)
    change(r)
    ok, line, _ = ec.check_fresh(FRESH_SPEC, 712, Path("heldout_b712__ss0"), backends.load_worlds("halo_worlds"), _FreshEs({"heldout_b712__ss0": r}))
    assert not ok and why in line, line


# Vendored pi-codemode (gap 5c, lead 12-02): the grader's path runs no npm and reaches no registry.
def _node_or_skip() -> str:
    import shutil

    from agentrun_bridge._node import MIN_VERSION, _version

    for cand in (os.environ.get("HALO_NODE"), os.environ.get("AGENTRUN_NODE"), shutil.which("node")):
        if cand and (_version(cand) or (0, 0, 0)) >= MIN_VERSION:
            return cand
    pytest.skip(f"no Node {'.'.join(map(str, MIN_VERSION))}+ in HALO_NODE, AGENTRUN_NODE or PATH (the bridge's floor)")


def test_setup_runs_no_npm_and_reaches_no_network(tmp_path, monkeypatch):
    import socket
    import subprocess

    node = _node_or_skip()
    only = tmp_path / "bin"
    only.mkdir()
    (only / "node").symlink_to(node)
    monkeypatch.setenv("PATH", str(only))
    monkeypatch.delenv("AGENTRUN_NODE", raising=False)
    monkeypatch.delenv("HALO_NODE", raising=False)

    def no_network(*a, **k):
        raise AssertionError("setup_node reached the network")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    ran = []
    real_run, real_popen = subprocess.run, subprocess.Popen
    monkeypatch.setattr(subprocess, "run", lambda cmd, *a, **k: ran.append(cmd) or real_run(cmd, *a, **k))
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, *a, **k: ran.append(cmd) or real_popen(cmd, *a, **k))
    env = ec.setup_node()
    assert env == {"HALO_NODE": str(only / "node"), "AGENTRUN_NODE": str(only / "node")}
    assert ran and all(Path(str(c[0] if isinstance(c, list) else c)).name == "node" for c in ran), ran  # node --version only


def test_the_vendored_codemode_runs_a_script_with_no_network_and_only_node_on_path(tmp_path):
    import shutil
    import subprocess

    node = _node_or_skip()
    if not shutil.which("unshare") or subprocess.run(["unshare", "-rn", "true"], capture_output=True).returncode:
        pytest.skip("no unprivileged network namespace here")
    only = tmp_path / "bin"
    only.mkdir()
    (only / "node").symlink_to(node)
    job = json.dumps({"run": {"source": "return 1 + 2;", "tools": [], "timeoutMs": 10000, "memoryLimitBytes": 64 << 20}})
    done = subprocess.run(["unshare", "-rn", "env", "-i", f"PATH={only}", "node", "runner.mjs"], input=job + "\n",
                          cwd=ec.CODEMODE_HOST, capture_output=True, text=True, timeout=120)  # fmt: skip
    assert json.loads(done.stdout.strip().splitlines()[-1]) == {"done": {"ok": True, "value": 3, "calls": 0, "output": ""}}, done.stderr


def test_the_vendored_set_is_the_lockfiles_and_ships_its_licenses():
    assert ec.vendored_packages() == {"@earendil-works/pi-codemode": "1.7.0", "acorn": "8.19.0", "quickjs-wasi": "3.6.2"}
    notices = (ec.CODEMODE_HOST / "THIRD_PARTY_NOTICES.md").read_text()
    for name, version in ec.vendored_packages().items():
        assert f"`{name}` | {version} | MIT" in notices
    assert (ec.CODEMODE_HOST / "licenses" / "pi-codemode.LICENSE").read_text().startswith("MIT License")
    for name in ("acorn", "quickjs-wasi"):
        assert (ec.CODEMODE_HOST / "node_modules" / name / "LICENSE").read_text().startswith("MIT License")


def test_a_missing_or_other_version_vendored_package_is_refused(tmp_path):
    import shutil

    host = tmp_path / "host"
    shutil.copytree(ec.CODEMODE_HOST, host, ignore=shutil.ignore_patterns(".bin"))
    shutil.rmtree(host / "node_modules" / "acorn")
    pj = host / "node_modules" / "quickjs-wasi" / "package.json"
    pj.write_text(json.dumps({**json.loads(pj.read_text()), "version": "9.9.9"}))
    with pytest.raises(SystemExit, match=r"acorn 8\.19\.0 \(missing\), quickjs-wasi 3\.6\.2 \(vendored 9\.9\.9\)"):
        ec.vendored_packages(host)
