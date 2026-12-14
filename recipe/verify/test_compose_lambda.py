"""compose_lambda.py's teardown, with the Lambda API and the instance faked: whatever goes wrong after launch, the
instance is terminated, the SSH key deleted, the watchdog stopped, and the key appears nowhere in the record."""
from __future__ import annotations

import importlib.util
import json
import os
import signal
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
KEY = "secret-test-key-" + "x" * 40


@pytest.fixture
def cl(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("compose_lambda", HERE / "compose_lambda.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setenv(mod.KEY_VAR, KEY)
    calls = []
    state = {"status": "booting", "terminated": False}

    def api(method, path, body=None):
        calls.append((method, path, body))
        if path == "/ssh-keys" and method == "POST":
            return {"data": {"id": "key1", "name": body["name"]}}
        if path == "/instance-operations/launch":
            return {"data": {"instance_ids": ["inst1"]}}
        if path == "/instance-operations/terminate":
            state["terminated"] = True
            return {"data": {"terminated_instances": []}}
        if path.startswith("/instances/"):
            return {"data": {"status": "terminated" if state["terminated"] else state["status"], "ip": "203.0.113.9"}}
        return {"data": {}}

    def export(halo, dest, overlay=None):
        dest.mkdir(parents=True)
        (dest / "f").write_text("x")
        return {"files": 1}

    monkeypatch.setattr(mod, "api", api)
    monkeypatch.setattr(mod, "h100_types", lambda: [{"name": "gpu_4x_h100_sxm5", "gpu": "H100", "price_cents_per_hour": 1876,
                                                   "specs": {}, "regions_with_capacity": ["us-x-1"]}])
    monkeypatch.setattr(mod, "build_export", export)
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    # every watchdog this test starts dies with the test, even when the code under test (or a mutant of it) leaks one
    children = []
    real_popen = mod.subprocess.Popen

    def popen(cmd, *a, **k):
        p = real_popen(cmd, *a, **k)
        children.append(p)
        return p

    monkeypatch.setattr(mod.subprocess, "Popen", popen)
    mod._calls, mod._state = calls, state
    yield mod
    for p in children:
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                p.kill()
            p.wait(timeout=10)


def _check_teardown(cl, out: Path):
    paths = [(m, p) for m, p, _ in cl._calls]
    assert ("POST", "/instance-operations/terminate") in paths
    assert ("DELETE", "/ssh-keys/key1") in paths
    text = out.read_text()
    assert KEY not in text
    res = json.loads(text)
    assert res["ok"] is False and res["final_status"] == "terminated" and res["instance_id"] == "inst1"
    return res


def _watchdog_gone(pid: int) -> bool:
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return True
    return False


def test_instance_that_never_comes_up_is_terminated(cl, tmp_path):
    cl._state["status"] = "unhealthy"
    out = tmp_path / "r.json"
    assert cl.main(["--halo", str(tmp_path), "--out", str(out), "--log-dir", str(tmp_path / "logs")]) == 1
    res = _check_teardown(cl, out)
    assert "unhealthy" in res["error"]


def test_a_signal_mid_stage_terminates_the_instance(cl, tmp_path, monkeypatch):
    cl._state["status"] = "active"
    monkeypatch.setattr(cl, "ssh_base", lambda key, known, ip: ["true"])
    spawned = []
    real_popen = cl.subprocess.Popen

    def popen(cmd, *a, **k):
        p = real_popen(cmd, *a, **k)
        if "-c" in cmd:
            spawned.append(p)
        return p

    monkeypatch.setattr(cl.subprocess, "Popen", popen)

    def stage(*a, **k):
        os.kill(os.getpid(), signal.SIGTERM)
        raise AssertionError("the signal handler should have raised")

    monkeypatch.setattr(cl, "run_remote", stage)
    out = tmp_path / "r.json"
    assert cl.main(["--halo", str(tmp_path), "--out", str(out), "--log-dir", str(tmp_path / "logs")]) == 1
    res = _check_teardown(cl, out)
    assert res["error"].startswith("Stop: signal")
    assert spawned, "the watchdog was not started"
    spawned[0].wait(timeout=10)
    assert _watchdog_gone(spawned[0].pid)
    for p in spawned:
        assert KEY not in " ".join(p.args)
