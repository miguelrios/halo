"""Replaying stored scripts through both executors: codemode (the fake QuickJS runner) and --format js (the fake
compiler), on each episode's own seeds, with the paired outcome table."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from halo_env import replay

HERE = Path(__file__).resolve().parent
FAKE_RUNNER = [sys.executable, str(HERE / "fake_codemode_runner.py")]
REFUND = "shop.refund_if_eligible"
PLAN = json.dumps({"calls": [], "done": {"ok": True, "value": {"refunded": False, "amount": 0}}})
COMPILES = f"/* workflow: refund-correct */\n{PLAN}\n"
REFUSED = f"/* refuse: an effect in a while loop */\n{PLAN}\n"


def _trajectories(tmp_path: Path, mode: dict, scripts: list[str | None]) -> Path:
    lines = [{"meta": {"model": "m", **mode}}]
    for i, script in enumerate(scripts):
        lines.append({"id": f"{REFUND}/{i}", "family_id": REFUND, "split": "train",
                      "record": {"family_id": REFUND, "prompt_seed": i, "unseen_seeds": [100 + i, 200 + i], "script": script}})  # fmt: skip
    path = tmp_path / "codemode__m__seed0.trajectories.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    return path


def test_load_rows_reads_scripts_from_codemode_and_js_runs_only(tmp_path):
    path = _trajectories(tmp_path, {"mode": "codemode"}, [COMPILES, None, REFUSED])
    rows, sources = replay.load_rows([path])
    assert sources == [path.name] and [r["prompt_seed"] for r in rows] == [0, 2]
    assert rows[0]["script"] == COMPILES and rows[0]["unseen_seeds"] == [100, 200]
    (tmp_path / "x").mkdir()
    _trajectories(tmp_path / "x", {"mode": "emit", "format": "json"}, [COMPILES])
    assert replay.load_rows([tmp_path / "x"]) == ([], [])


def test_replay_runs_one_arm_alone_without_a_paired_table(tmp_path):
    path = _trajectories(tmp_path, {"mode": "emit", "format": "js"}, [COMPILES, REFUSED])
    out = tmp_path / "out"
    replay.main([str(path), "--arms", "js", "--worlds", "halo_env.fakes", "--runner", "halo_env.fakes:FakeCompilingRunner",
                 "--node_adapters", "halo_env.fakes:scripted_adapters", "--out", str(out), "--tag", "t", "--quiet"])  # fmt: skip
    js = json.loads((out / "t.js.json").read_text())
    assert js["meta"]["arm"] == "js" and len(js["episodes"]) == 2
    assert not (out / "t.codemode.json").exists() and not (out / "t.paired.json").exists()
    with pytest.raises(SystemExit):
        replay.main([str(path), "--arms", "js", "js", "--out", str(out), "--tag", "u", "--quiet"])


def test_replay_runs_both_arms_and_pairs_them(tmp_path):
    path = _trajectories(tmp_path, {"mode": "emit", "format": "js"}, [COMPILES, REFUSED])
    out = tmp_path / "out"
    replay.main([str(path), "--worlds", "halo_env.fakes", "--runner", "halo_env.fakes:FakeCompilingRunner", "--node_adapters",
                 "halo_env.fakes:scripted_adapters", "--codemode_command", *FAKE_RUNNER, "--out", str(out), "--tag", "t", "--quiet"])  # fmt: skip
    js = json.loads((out / "t.js.json").read_text())
    cm = json.loads((out / "t.codemode.json").read_text())
    assert js["meta"]["arm"] == "js" and cm["meta"]["arm"] == "codemode" and js["meta"]["mode"] == "replay-js"
    js_out = {e["id"].rsplit("/", 1)[1]: replay.outcome(e) for e in js["episodes"]}
    cm_out = {e["id"].rsplit("/", 1)[1]: replay.outcome(e) for e in cm["episodes"]}
    assert js_out == {"0": "solved", "1": "refused_before_run"}
    assert set(cm_out.values()) <= {"solved", "failed_no_writes"}  # both scripts run in code mode; the plan writes nothing
    pair = json.loads((out / "t.paired.json").read_text())
    assert pair["scripts"] == 2 and pair["by_arm"]["js"] == {"solved": 1, "refused_before_run": 1}
    assert sum(sum(r.values()) for r in pair["pairs"].values()) == 2
    md = (out / "t.paired.md").read_text()
    assert "| codemode \\ js |" in md and "| total |" in md
    traj = [json.loads(x) for x in (out / "t.js.trajectories.jsonl").read_text().splitlines()]
    assert traj[1]["record"]["script"] == COMPILES  # replayed verbatim: the same script in both arms
    cm_traj = [json.loads(x) for x in (out / "t.codemode.trajectories.jsonl").read_text().splitlines()]
    assert cm_traj[1]["record"]["script"] == COMPILES and cm_traj[1]["record"]["unseen_seeds"] == [100, 200]


def test_replay_without_a_compiler_fails_before_any_run(tmp_path):
    path = _trajectories(tmp_path, {"mode": "codemode"}, [COMPILES])
    with pytest.raises(Exception, match="compile"):
        replay.main([str(path), "--worlds", "halo_env.fakes", "--runner", "halo_env.fakes:FakeRunner", "--node_adapters",
                     "halo_env.fakes:scripted_adapters", "--codemode_command", *FAKE_RUNNER, "--out", str(tmp_path / "o"), "--tag", "t"])  # fmt: skip
    assert not (tmp_path / "o").exists()


@pytest.mark.parametrize(
    ("rec", "expected"),
    [
        ({"solved": True, "effects": {"tool_calls": 3, "changed": True}}, "solved"),
        ({"solved": False, "invalid": True}, "host_failure"),
        ({"solved": False, "effects": {"stage": "invalid", "tool_calls": 0, "changed": False}}, "refused_before_run"),
        ({"solved": False, "effects": {"stage": "ran", "tool_calls": 0, "changed": False}}, "failed_no_writes"),
        ({"solved": False, "effects": {"stage": "ran", "tool_calls": 2, "changed": True}}, "failed_after_writes"),
        ({"solved": False, "effects": {"tool_calls": 2, "changed": False}}, "failed_no_writes"),
        ({"solved": False, "effects": {}}, "failed_unknown"),
    ],
)
def test_outcomes(rec, expected):
    assert replay.outcome(rec) == expected


def test_a_host_failure_keeps_its_script_in_the_attempt():
    assert replay.stored_script({"script": None, "attempts": [{"script": "a"}, {"script": "b"}]}) == "b"
    assert replay.stored_script({"script": "s", "attempts": [{"script": "b"}]}) == "s"
    assert replay.stored_script({"attempts": []}) is None


def test_paired_splits_by_model_in_the_loop():
    def rep(*eps):
        return {"episodes": [{"id": i, "solved": s, "model_in_loop": m, "effects": {"stage": "ran", "changed": False}} for i, s, m in eps]}

    pair = replay.paired({"codemode": rep(("a", True, False), ("b", False, True), ("c", True, False)),
                          "js": rep(("a", True, False), ("b", True, False), ("c", False, False))})  # fmt: skip
    assert pair["scripts"] == 3 and pair["pairs"] == {"solved": {"solved": 1, "failed_no_writes": 1}, "failed_no_writes": {"solved": 1}}
    assert pair["pairs_by_model"]["with_model"] == {"scripts": 1, "pairs": {"failed_no_writes": {"solved": 1}}}
    assert pair["pairs_by_model"]["code_only"]["scripts"] == 2
    md = replay.render_paired(pair)
    assert "no model in the loop" in md and "the model's own variation" in md


# --- --oracle ---------------------------------------------------------------------------------------------------------

JUDGED = f"// models.classify\n{COMPILES}"
UNMAPPED = f"// models.classify unmapped\n{COMPILES}"
OPTION_MAP = {"threatens": True, "no_threat": False, "unclear": "unsure"}
UNPAIRED = f"/* models.classify: an extra choice with no neutral answer */\n{PLAN}\n"


def test_oracle_for_gives_each_seed_its_own_asked_list_and_the_rows_question_map(monkeypatch):
    from halo_env import equivalence, fakes

    calls = []
    judge = lambda request: {"answers": {}}  # noqa: E731
    monkeypatch.setattr(equivalence, "oracle_adapters", lambda instance, family, asked, qmap, omaps: calls.append((instance, asked, qmap, omaps)) or ("n", judge))
    family = fakes.get(REFUND)
    omaps = {"q": {"yes": True, "no": False}}
    replay._episode.row, replay._episode.asked, replay._episode.faults = {"question_map": {"q": "refund_ok"}, "option_maps": omaps}, {}, set()
    try:
        run_node, run_judge = replay.oracle_for(family, 100)
        assert run_node == "n" and run_judge({"questions": {}}) == {"answers": {}}
        replay.oracle_for(family, 200)
        replay.oracle_for(family, 100)
    finally:
        replay._episode.row = replay._episode.asked = replay._episode.faults = None
    assert [c[2] for c in calls] == [{"q": "refund_ok"}] * 3
    assert [c[3] for c in calls] == [omaps] * 3  # the pairing's option maps reach the oracle
    assert calls[0][1] is calls[2][1] and calls[0][1] is not calls[1][1]  # one list per seed, never shared across seeds
    assert calls[0][0].seed == 100 and calls[1][0].seed == 200


def test_oracle_answers_it_cannot_give_as_asked_are_faults_and_leave_the_script_out_of_the_paired_table(monkeypatch):
    # A boolean procedure question asked as a choice of other labels: the oracle's truth (True) is not an offered option.
    # Pi passes the off-list choice through, the interpreter refuses it, so neither arm's outcome measures the script.
    from halo_env import equivalence, fakes

    answers = iter([{"answers": {"intent": {"type": "choice", "choice": True}}}, {"answers": {"intent": {"type": "choice", "choice": "no_threat"}}}])

    def judge(request):
        out = next(answers, None)
        if out is None:
            raise ValueError("not enough values to unpack (expected 2, got 0)")
        return out

    monkeypatch.setattr(equivalence, "oracle_adapters", lambda instance, family, asked, qmap, omaps: ("n", judge))
    family = fakes.get(REFUND)
    asked = {"questions": {"intent": {"type": "choice", "criteria": {"threatens": "", "unclear": "", "no_threat": ""}}}}
    replay._episode.row, replay._episode.asked, replay._episode.faults = {"question_map": {"intent": "refund_ok"}}, {}, set()
    try:
        _, run_judge = replay.oracle_for(family, 100)
        run_judge(asked)
        assert replay._episode.faults == {"oracle-off-option: intent"}
        run_judge(asked)  # an offered option is no fault
        with pytest.raises(ValueError):
            run_judge(asked)
        assert replay._episode.faults == {"oracle-off-option: intent", "oracle-error: ValueError"}
    finally:
        replay._episode.row = replay._episode.asked = replay._episode.faults = None

    def ep(i, outcome, faults=()):
        return {"id": i, "solved": outcome == "solved", "outcome": outcome, "oracle": {"faults": list(faults)}}

    reports = {arm: {"episodes": [ep("a", "solved"), ep("b", "solved", ["oracle-off-option: intent"] if arm == replay.ARMS[1] else [])]}
               for arm in replay.ARMS}  # fmt: skip
    table = replay.paired(reports)
    assert table["scripts"] == 1 and table["oracle_faults"] == {"oracle-off-option": 1}


def test_oracle_replay_pairs_once_drops_unverifiable_scripts_and_answers_both_arms_per_seed(tmp_path, monkeypatch):
    from halo_env import equivalence, fakes, script_verify

    verified = []

    def fake_verify(script, family, seeds, **kw):
        verified.append((script, list(seeds)))
        if script == UNPAIRED:
            return {"passed": False, "infra": False, "runs": [{}], "question_map": {"map": {"q": None}}, "drop_reason": equivalence.UNPAIRED, "unpaired": ["q"]}
        if script == UNMAPPED:
            return {"passed": False, "infra": False, "runs": [{}], "question_map": {"map": {"q": "refund_ok"}, "options": {"q": None}},
                    "drop_reason": "unmapped-options", "unpaired": ["q"], "crossed": ["q"]}  # fmt: skip
        return {"passed": True, "infra": False, "runs": [{}], "question_map": {"map": {"q": "refund_ok"}, "options": {"q": OPTION_MAP}},
                "equivalence": {"passed": True}, "crossed": ["q"]}  # fmt: skip

    oracles = []

    def fake_oracle(instance, family, asked, qmap, omaps=None):
        oracles.append((instance.seed, qmap, omaps))
        return fakes.scripted_adapters()

    monkeypatch.setattr(script_verify, "verify_script", fake_verify)
    monkeypatch.setattr(equivalence, "oracle_adapters", fake_oracle)
    path = _trajectories(tmp_path, {"mode": "codemode"}, [JUDGED, UNPAIRED, UNMAPPED, COMPILES])
    out = tmp_path / "out"
    replay.main([str(path), "--worlds", "halo_env.fakes", "--runner", "halo_env.fakes:FakeCompilingRunner", "--node_adapters",
                 "halo_env.fakes:scripted_adapters", "--codemode_command", *FAKE_RUNNER, "--out", str(out), "--tag", "t", "--quiet",
                 "--oracle", "--max_workers", "1"])  # fmt: skip
    # Only the scripts that classify are paired, once each, on their own unseen seeds and target.
    assert sorted(verified) == sorted([(JUDGED, [100, 200, 0]), (UNPAIRED, [101, 201, 1]), (UNMAPPED, [102, 202, 2])])
    report = json.loads((out / "t.oracle.json").read_text())
    dropped = {"unpaired-question": 1, "unmapped-options": 1}  # a crossing pair 1017 could not map leaves both arms
    assert (report["scripts"], report["paired"], report["kept"], report["dropped"], report["crossed"]) == (4, 3, 2, dropped, 1)
    pair = json.loads((out / "t.paired.json").read_text())
    assert pair["scripts"] == 2 and pair["oracle"]["dropped"] == dropped
    # Each arm asks the oracle once per seed, with the pairing's question and option maps for the judged script and
    # none for the plain one.
    assert sorted(oracles, key=repr) == sorted([(s, {"q": "refund_ok"}, {"q": OPTION_MAP}) for s in (100, 200, 0)] * 2
                                               + [(s, None, None) for s in (103, 203, 3)] * 2, key=repr)  # fmt: skip
    js = json.loads((out / "t.js.json").read_text())
    assert js["meta"]["oracle"] is True and all(e["oracle"]["unverifiable"] == [] for e in js["episodes"])
    assert "answered by the instance's oracle" in (out / "t.paired.md").read_text()


def test_oracle_replay_with_pinned_pairing_keeps_the_same_scripts_every_run_without_asking_the_judge(tmp_path, monkeypatch):
    # The equivalence judge is not deterministic: pairing a script again can keep it once and drop it the next time,
    # so two runs would compare different script sets. --pairing reuses one run's maps and drops instead.
    from halo_env import backends, equivalence, fakes, script_verify

    def verify(script, family, seeds, **kw):
        if script == UNPAIRED:
            return {"passed": False, "infra": False, "runs": [{}], "question_map": {"map": {"q": None}}, "drop_reason": equivalence.UNPAIRED, "unpaired": ["q"]}
        return {"passed": True, "infra": False, "runs": [{}], "question_map": {"map": {"q": "refund_ok"}, "options": {"q": OPTION_MAP}},
                "equivalence": {"passed": True}, "crossed": ["q"]}  # fmt: skip

    oracles = []
    monkeypatch.setattr(script_verify, "verify_script", verify)
    monkeypatch.setattr(equivalence, "oracle_adapters", lambda instance, family, asked, qmap, omaps=None: oracles.append((qmap, omaps)) or fakes.scripted_adapters())
    path = _trajectories(tmp_path, {"mode": "codemode"}, [JUDGED, UNPAIRED, COMPILES])
    ROW = f"{path.stem.removesuffix('.trajectories')}/{REFUND}"  # noqa: N806

    def run(tag, *extra, path=path):
        replay.main([str(path), "--worlds", "halo_env.fakes", "--runner", "halo_env.fakes:FakeCompilingRunner", "--node_adapters",
                     "halo_env.fakes:scripted_adapters", "--codemode_command", *FAKE_RUNNER, "--out", str(tmp_path / tag), "--tag", "t",
                     "--quiet", "--oracle", "--max_workers", "1", *extra])  # fmt: skip
        report = json.loads((tmp_path / tag / "t.oracle.json").read_text())
        kept = sorted(e["id"] for e in report["scripts_detail"] if not e.get("drop"))
        episodes = sorted(e["id"] for e in json.loads((tmp_path / tag / "t.js.json").read_text())["episodes"])
        return report, kept, episodes

    maps, kept, episodes = run("maps")
    assert kept == episodes == [f"{ROW}/0", f"{ROW}/2"] and maps["dropped"] == {"unpaired-question": 1}
    assert all(e["script_sha256"] for e in maps["scripts_detail"])
    pinned = tmp_path / "maps" / "t.oracle.json"
    sha = hashlib.sha256(pinned.read_bytes()).hexdigest()

    def no_judge(*a, **k):
        raise AssertionError("a pinned pairing asks no judge")

    monkeypatch.setattr(script_verify, "verify_script", no_judge)
    monkeypatch.setattr(backends, "load_node_adapters", no_judge)
    oracles.clear()
    runs = [run(tag, "--pairing", str(pinned)) for tag in ("a", "b")]
    for report, kept_again, episodes_again in runs:
        assert kept_again == episodes_again == kept  # the same kept set as the maps' run, every time
        assert report["dropped"] == {"unpaired-question": 1} and report["judge"] == {"pinned": "t.oracle.json", "sha256": sha}
    # The kept judged script still answers both arms with the pinned maps.
    assert {(repr(q), repr(o)) for q, o in oracles} == {(repr({"q": "refund_ok"}), repr({"q": OPTION_MAP})), ("None", "None")}

    # A script the maps don't hold (same row, other text) is dropped and logged, never paired again.
    (tmp_path / "x").mkdir()
    changed = _trajectories(tmp_path / "x", {"mode": "codemode"}, [JUDGED + "\n", UNPAIRED, COMPILES])
    report, kept_changed, _ = run("c", "--pairing", str(pinned), path=changed)
    assert kept_changed == [f"{ROW}/2"] and report["dropped"] == {replay.PAIRING_NOT_PINNED: 1, "unpaired-question": 1}


def test_two_replays_with_one_pinned_maps_file_keep_the_same_scripts_for_the_same_reasons(tmp_path, monkeypatch):
    # One maps file, two replays: the same kept set and the same drop reason per script, with no pairing judge. The maps
    # are written by hand here, so the result doesn't depend on the pairing pre-pass.
    from halo_env import backends, equivalence, fakes, script_verify

    def no_judge(*a, **k):
        raise AssertionError("a pinned pairing asks no judge")

    monkeypatch.setattr(script_verify, "verify_script", no_judge)
    monkeypatch.setattr(backends, "load_node_adapters", no_judge)
    monkeypatch.setattr(equivalence, "oracle_adapters", lambda instance, family, asked, qmap, omaps=None: fakes.scripted_adapters())
    other = f"// models.classify other\n{COMPILES}"
    path = _trajectories(tmp_path, {"mode": "codemode"}, [JUDGED, UNPAIRED, UNMAPPED, COMPILES, other])
    row = f"{path.stem.removesuffix('.trajectories')}/{REFUND}"
    def sha(script):
        return hashlib.sha256(script.encode()).hexdigest()

    maps = {"scripts_detail": [
        {"id": f"{row}/0", "script_sha256": sha(JUDGED), "paired": True, "question_map": {"q": "refund_ok"}, "option_maps": {"q": OPTION_MAP}},
        {"id": f"{row}/1", "script_sha256": sha(UNPAIRED), "paired": True, "question_map": {"q": None}, "option_maps": {}, "drop": "unpaired-question"},
        {"id": f"{row}/2", "script_sha256": sha(UNMAPPED), "paired": True, "question_map": {"q": "refund_ok"}, "option_maps": {"q": None}, "drop": "unmapped-options"},
        {"id": f"{row}/3", "script_sha256": sha(COMPILES), "paired": False},
    ]}  # fmt: skip
    # Row 4 is a classify script the maps don't hold.
    pinned = tmp_path / "maps.oracle.json"
    pinned.write_text(json.dumps(maps))

    def run(tag):
        replay.main([str(path), "--worlds", "halo_env.fakes", "--runner", "halo_env.fakes:FakeCompilingRunner", "--node_adapters",
                     "halo_env.fakes:scripted_adapters", "--codemode_command", *FAKE_RUNNER, "--out", str(tmp_path / tag), "--tag", "t",
                     "--quiet", "--oracle", "--max_workers", "4", "--pairing", str(pinned)])  # fmt: skip
        report = json.loads((tmp_path / tag / "t.oracle.json").read_text())
        kept = sorted(e["id"] for e in json.loads((tmp_path / tag / "t.js.json").read_text())["episodes"])
        return kept, {e["id"]: e.get("drop") for e in report["scripts_detail"]}, report

    (kept_a, drops_a, report_a), (kept_b, drops_b, report_b) = run("a"), run("b")
    assert kept_a == kept_b == [f"{row}/0", f"{row}/3"]
    assert drops_a == drops_b == {f"{row}/0": None, f"{row}/1": "unpaired-question", f"{row}/2": "unmapped-options", f"{row}/3": None,
                                  f"{row}/4": "pairing-not-pinned"}  # fmt: skip
    assert report_a["judge"] == report_b["judge"] == {"pinned": pinned.name, "sha256": hashlib.sha256(pinned.read_bytes()).hexdigest()}
