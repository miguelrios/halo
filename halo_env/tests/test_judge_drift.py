"""Judge drift (halo_env.judge_drift): four real replays (halo_env.replay, the fake compiler and worlds) of two script
sets against two stub judges served behind one adapter spec, read into the 2x2 worked out by hand below."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from halo_env import fakes, judge_drift, replay

DAMAGE = "shop.tag_damage_tickets"
JUDGE = "/* workflow: damage-judge */\n{}\n"  # asks the judge; passes a run when the judge is right
REGEX = "/* workflow: damage-regex */\n{}\n"  # no model call: matches damag|broken|crack
W_BASE, W_CKPT = "base@weights-1", "ckpt@weights-2"
SPEC = "test_judge_drift:served_judge"

# The stub judges. Seed s draws (DAMAGED if s even else NOT_DAMAGED)[(s // 2) % 6].
# truth: right on every text. wrong: says "not damaged" for DAMAGED[4] (seed 8) and "damaged" for NOT_DAMAGED[1]
# (seed 3, "Does the damage waiver cover ...").
WRONG = {fakes.DAMAGED[4]: False, fakes.NOT_DAMAGED[1]: True}
SERVED = {"judge": "truth"}  # which judge is behind the endpoint now (a server swap between replays)


def served_judge(**_kwargs):
    def run_judge(request: dict) -> dict:
        text = next(iter(request.get("state", {}).values()), "")
        truth = fakes.TRUTH.get(text, False)
        return {"answers": {"damaged": WRONG.get(text, truth) if SERVED["judge"] == "wrong" else truth}, "usage": {"input_tokens": 9, "output_tokens": 1}}

    def run_node(request: dict) -> dict:
        raise AssertionError("no generative node in these scripts")

    return run_node, run_judge


# Items: (prompt seed, unseen seeds, base script, ckpt script).
#   A unseen 0,3,8,9:    judge script: truth 4/4, wrong 2/4 (seeds 3, 8).  regex: 2/4 (3 "damage waiver" -> damaged, 8 missed).
#   B unseen 2,4,5,6:    judge script: 4/4 under both judges.               regex: 2/4 (4 "shattered", 6 "soaked" missed).
#   C unseen 1,7,13,14:  no script on either side: 0/4 under every cell.
#   D unseen 16..19:     regex on both sides: 2/4 (16 "shattered", 18 "soaked" missed), whichever judge.
ITEMS = {"A": (10, [0, 3, 8, 9], JUDGE, REGEX), "B": (11, [2, 4, 5, 6], REGEX, JUDGE),
         "C": (12, [1, 7, 13, 14], None, None), "D": (13, [16, 17, 18, 19], REGEX, REGEX)}  # fmt: skip
STEM = "emit-js_ss0__m__seed0"
# Hand-worked unseen passes per item and cell (scripts/judge).
EXPECTED = {
    "base/base": {"A": 4, "B": 2, "C": 0, "D": 2},  # 8/16
    "base/ckpt": {"A": 2, "B": 2, "C": 0, "D": 2},  # 6/16
    "ckpt/base": {"A": 2, "B": 4, "C": 0, "D": 2},  # 8/16
    "ckpt/ckpt": {"A": 2, "B": 4, "C": 0, "D": 2},  # 8/16
}


def rid(item: str) -> str:
    return f"{STEM}/{DAMAGE}/{ITEMS[item][0]}"


def write_side(root: Path, side: str) -> Path:
    """A stored eval of one script set: a trajectory file and its report, with serving weights (runs: store_own_runs)."""
    d = root / side
    d.mkdir(parents=True)
    meta = {"engine": "lite", "mode": "emit", "format": "js", "model": "m", "k_unseen": 4, "node_adapters": SPEC,
            "judge_adapter": SPEC, "node_extra_body": None, "serving": {"weights": W_BASE if side == "base" else W_CKPT}}  # fmt: skip
    lines, episodes = [{"meta": meta}], []
    for name, (seed, unseen, base, ckpt) in ITEMS.items():
        script = base if side == "base" else ckpt
        lines.append({"id": f"{DAMAGE}/{seed}", "family_id": DAMAGE, "split": "dev",
                      "record": {"family_id": DAMAGE, "prompt_seed": seed, "unseen_seeds": unseen, "script": script}})  # fmt: skip
        episodes.append({"id": f"{DAMAGE}/{seed}", "family_id": DAMAGE, **({"slice": "ambiguous"} if name == "A" else {})})
    path = d / f"{STEM}.trajectories.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    (d / f"{STEM}.json").write_text(json.dumps({"meta": meta, "episodes": episodes}))
    return path


def run_cell(root: Path, stored: Path, judge: str, tag: str) -> str:
    SERVED["judge"] = judge
    try:
        replay.main([str(stored), "--arms", "js", "--worlds", "halo_env.fakes", "--runner", "halo_env.fakes:FakeCompilingRunner",
                     "--node_adapters", SPEC, "--out", str(root / "replay"), "--tag", tag, "--quiet"])  # fmt: skip
    finally:
        SERVED["judge"] = "truth"
    return str(root / "replay" / tag)


@pytest.fixture(scope="module")
def grid(tmp_path_factory):
    root = tmp_path_factory.mktemp("drift")
    stored = {side: write_side(root, side) for side in ("base", "ckpt")}
    cells = {}
    for name in judge_drift.CELLS:
        scripts, judge = name.split("/")
        cells[name] = run_cell(root, stored[scripts], "truth" if judge == "base" else "wrong", name.replace("/", "-"))
    for side in ("base", "ckpt"):
        store_own_runs(stored[side], cells[f"{side}/{side}"], lose=("B" if side == "ckpt" else None))
    declared = {"base/base": W_BASE, "ckpt/base": W_BASE, "base/ckpt": W_CKPT, "ckpt/ckpt": W_CKPT}
    return root, stored, cells, declared


def store_own_runs(stored: Path, own: str, lose: str | None) -> None:
    """The stored eval's runs are its own-judge replay's (the eval ran the same final scripts against its own judge),
    except that one passing unseen run of ``lose`` failed in the eval: the noise floor's one difference."""
    replayed = {json.loads(x)["id"]: json.loads(x)["record"] for x in Path(f"{own}.js.trajectories.jsonl").read_text().splitlines()[1:]}
    lines = [json.loads(x) for x in stored.read_text().splitlines()]
    report = json.loads(stored.with_name(f"{STEM}.json").read_text())
    rewards = {}
    for line in lines[1:]:
        runs = [dict(r) for r in (replayed.get(f"{STEM}/{line['id']}") or {}).get("runs") or []]
        if lose and line["id"] == f"{DAMAGE}/{ITEMS[lose][0]}":
            next(r for r in runs if r["role"] == "unseen" and r["passed"])["passed"] = False
        line["record"]["runs"] = runs
        rewards[line["id"]] = sum(r["passed"] for r in runs if r["role"] == "unseen") / 4
    for e in report["episodes"]:
        e["reward"] = rewards[e["id"]]
    stored.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    stored.with_name(f"{STEM}.json").write_text(json.dumps(report))


def _argv(root, stored, cells, declared, out="drift", skip=()):
    argv = ["--stored_base", str(stored["base"]), "--stored_ckpt", str(stored["ckpt"]), "--out", str(root / out)]
    for name, prefix in cells.items():
        if name not in skip:
            argv += ["--cell", f"{name}={prefix}"]
    for name, w in declared.items():
        argv += ["--declare_judge", f"{name}={w}"]
    return argv


def test_the_four_cells_match_the_hand_worked_2x2(grid):
    root, stored, cells, declared = grid
    assert judge_drift.main(_argv(root, stored, cells, declared)) == 0
    d = json.loads((root / "drift.json").read_text())
    assert d["verdict"] == "OK" and d["problems"] == []
    for name, per_item in EXPECTED.items():
        t = d["cells"][name]["totals"]
        assert (t["passed"], t["of"], t["items"]) == (sum(per_item.values()), 16, 4), name
        assert d["cells"][name]["judge"] == "declared, not recorded"
    bb = d["cells"]["base/base"]["totals"]
    assert bb["by_kind"]["judge-only"] == {"items": 1, "passed": 4, "of": 4}  # A
    assert bb["by_kind"]["none"] == {"items": 2, "passed": 4, "of": 8}  # B, D
    assert bb["by_kind"]["scriptless"] == {"items": 1, "passed": 0, "of": 4}  # C fails under every cell
    assert bb["judged"] == {"items": 1, "passed": 4, "of": 4}
    assert bb["by_slice"]["ambiguous"] == {"items": 1, "passed": 4, "of": 4}
    assert d["cells"]["base/ckpt"]["totals"]["by_slice"]["ambiguous"]["passed"] == 2
    j, s = d["judge_at_fixed_scripts"], d["scripts_at_fixed_judge"]
    assert (j["base scripts"]["better"], j["base scripts"]["worse"], j["base scripts"]["net"]) == (0, 1, -2)
    assert j["base scripts"]["worse_ids"] == [rid("A")]
    assert (j["ckpt scripts"]["better"], j["ckpt scripts"]["worse"], j["ckpt scripts"]["net"]) == (0, 0, 0)
    assert (s["base judge"]["better"], s["base judge"]["worse"], s["base judge"]["net"]) == (1, 1, 0)
    assert s["base judge"]["better_ids"] == [rid("B")] and s["base judge"]["worse_ids"] == [rid("A")]
    assert (s["ckpt judge"]["better"], s["ckpt judge"]["worse"], s["ckpt judge"]["net"]) == (1, 0, 2)
    assert d["faults"] == {"base scripts": [], "ckpt scripts": []}
    n = d["noise_floor"]
    assert (n["base/base"]["better"], n["base/base"]["worse"], n["base/base"]["net"]) == (0, 0, 0)
    assert (n["ckpt/ckpt"]["better"], n["ckpt/ckpt"]["worse"], n["ckpt/ckpt"]["net"]) == (1, 0, 1)
    assert n["base/base"]["lane_b_summarize"]["run_pass_differs"] == {}
    assert n["ckpt/ckpt"]["lane_b_summarize"]["run_pass_differs"] == {"stored_fail_replay_pass": 1}
    assert n["ckpt/ckpt"]["better_ids"] == [rid("B")]
    md = (root / "drift.md").read_text()
    assert "| base/ckpt | declared, not recorded | 6/16 |" in md and "Verdict: OK" in md


def _tamper(prefix: str, item: str, edit) -> None:
    path = Path(f"{prefix}.js.trajectories.jsonl")
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    for line in lines[1:]:
        if line["id"] == rid(item):
            edit(line["record"])
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n")


def _copy_cell(src: str, dst: Path) -> str:
    for ext in (".js.json", ".js.trajectories.jsonl"):
        Path(f"{dst}{ext}").write_text(Path(f"{src}{ext}").read_text())
    return str(dst)


def test_a_script_with_no_model_call_that_scores_differently_under_the_two_judges_is_a_fault(grid, tmp_path):
    root, stored, cells, declared = grid
    bad = _copy_cell(cells["ckpt/ckpt"], tmp_path / "cc")

    def flip(record):  # D's regex script: no model call; one unseen run now passes under the ckpt judge alone
        run = next(r for r in record["runs"] if r["role"] == "unseen" and not r["passed"])
        run["passed"] = True

    _tamper(bad, "D", flip)
    assert judge_drift.main(_argv(tmp_path, stored, {**cells, "ckpt/ckpt": bad}, declared)) == 1
    d = json.loads((tmp_path / "drift.json").read_text())
    assert d["verdict"] == "FAULT" and [f["id"] for f in d["faults"]["ckpt scripts"]] == [rid("D")]
    assert d["faults"]["base scripts"] == []


def test_a_judged_script_that_differs_under_the_two_judges_is_not_a_fault(grid, tmp_path):
    root, stored, cells, declared = grid  # A's judge script differs (4 vs 2) between base/base and base/ckpt: the judge's
    assert judge_drift.main(_argv(tmp_path, stored, cells, declared)) == 0


def test_a_missing_cell_is_not_comparable_and_the_others_still_print(grid, tmp_path, capsys):
    root, stored, cells, declared = grid
    assert judge_drift.main(_argv(tmp_path, stored, cells, declared, skip=("base/ckpt", "ckpt/base", "ckpt/ckpt"))) == 2
    d = json.loads((tmp_path / "drift.json").read_text())
    assert d["verdict"] == "NOT COMPARABLE" and sorted(d["problems"]) == ["base/ckpt: missing", "ckpt/base: missing", "ckpt/ckpt: missing"]
    assert d["cells"]["base/base"]["totals"]["passed"] == 8 and "base/base" in d["noise_floor"]
    assert d["judge_at_fixed_scripts"] == {} and "Verdict: NOT COMPARABLE" in capsys.readouterr().out


def test_a_cell_judged_by_the_wrong_weights_or_undeclared_is_refused(grid, tmp_path):
    root, stored, cells, declared = grid
    assert judge_drift.main(_argv(tmp_path, stored, cells, {**declared, "base/ckpt": W_BASE})) == 2
    d = json.loads((tmp_path / "drift.json").read_text())
    assert any("base/ckpt: judge weights 'base@weights-1', not the ckpt side's" in p for p in d["problems"])
    assert "totals" not in d["cells"]["base/ckpt"] and d["judge_at_fixed_scripts"].get("base scripts") is None
    assert judge_drift.main(_argv(tmp_path, stored, cells, {k: v for k, v in declared.items() if k != "ckpt/base"})) == 2
    d = json.loads((tmp_path / "drift.json").read_text())
    assert any(p.startswith("ckpt/base: judge weights neither recorded") for p in d["problems"])


def test_a_recorded_judge_beats_no_declaration_and_a_contradicting_declaration_is_refused(grid, tmp_path):
    root, stored, cells, declared = grid
    rec = _copy_cell(cells["base/base"], tmp_path / "bb")
    report = json.loads(Path(f"{rec}.js.json").read_text())
    report["meta"]["judge_serving"] = {"weights": W_BASE}
    Path(f"{rec}.js.json").write_text(json.dumps(report))
    rest = {k: v for k, v in declared.items() if k != "base/base"}
    assert judge_drift.main(_argv(tmp_path, stored, {**cells, "base/base": rec}, rest)) == 0
    assert json.loads((tmp_path / "drift.json").read_text())["cells"]["base/base"]["judge"] == "recorded"
    assert judge_drift.main(_argv(tmp_path, stored, {**cells, "base/base": rec}, {**rest, "base/base": W_CKPT})) == 2
    d = json.loads((tmp_path / "drift.json").read_text())
    assert any("declared judge 'ckpt@weights-2' contradicts the recorded 'base@weights-1'" in p for p in d["problems"])


def test_a_cell_that_replayed_the_other_sides_scripts_is_refused(grid, tmp_path):
    root, stored, cells, declared = grid  # stems match across sides, so only the scripts tell the sides apart
    assert judge_drift.main(_argv(tmp_path, stored, {**cells, "ckpt/base": cells["base/base"]}, declared)) == 2
    d = json.loads((tmp_path / "drift.json").read_text())
    assert any(p.startswith("ckpt/base: 2 replayed scripts differ from this side's stored ones") for p in d["problems"])


def test_a_cell_missing_a_scripted_item_or_with_an_invalid_episode_is_refused(grid, tmp_path):
    root, stored, cells, declared = grid
    bad = _copy_cell(cells["base/base"], tmp_path / "bb")
    report = json.loads(Path(f"{bad}.js.json").read_text())
    report["episodes"] = [e for e in report["episodes"] if e["id"] != rid("A")]
    Path(f"{bad}.js.json").write_text(json.dumps(report))
    assert judge_drift.main(_argv(tmp_path, stored, {**cells, "base/base": bad}, declared)) == 2
    assert any("base/base: items: 1 scripted items not replayed" in p for p in json.loads((tmp_path / "drift.json").read_text())["problems"])
    bad = _copy_cell(cells["base/base"], tmp_path / "bb2")
    report = json.loads(Path(f"{bad}.js.json").read_text())
    next(e for e in report["episodes"] if e["id"] == rid("B"))["invalid"] = True
    Path(f"{bad}.js.json").write_text(json.dumps(report))
    assert judge_drift.main(_argv(tmp_path, stored, {**cells, "base/base": bad}, declared)) == 2
    assert any("1 replayed episodes invalid" in p for p in json.loads((tmp_path / "drift.json").read_text())["problems"])


def test_a_replay_with_an_episode_id_twice_is_refused(grid, tmp_path):
    root, stored, cells, declared = grid  # two script sets fed to one replay collide on <stem>/<id>
    bad = _copy_cell(cells["base/base"], tmp_path / "bb")
    report = json.loads(Path(f"{bad}.js.json").read_text())
    report["episodes"].append(dict(report["episodes"][0]))
    Path(f"{bad}.js.json").write_text(json.dumps(report))
    assert judge_drift.main(_argv(tmp_path, stored, {**cells, "base/base": bad}, declared)) == 2
    assert any("episode ids twice" in p for p in json.loads((tmp_path / "drift.json").read_text())["problems"])


def _side_copy(src: Path, dst: Path, edit_meta=None, drop_item=None) -> Path:
    dst.mkdir()
    lines = [json.loads(x) for x in src.read_text().splitlines()]
    if edit_meta:
        edit_meta(lines[0]["meta"])
    if drop_item:
        lines = [x for x in lines if x.get("id") != f"{DAMAGE}/{ITEMS[drop_item][0]}"]
    out = dst / src.name
    out.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    (dst / src.name.replace(".trajectories.jsonl", ".json")).write_text(src.with_name(src.name.replace(".trajectories.jsonl", ".json")).read_text())
    return out


@pytest.mark.parametrize("case, match", [
    ("drop", "item ids differ: 0 only in base, 1 only in ckpt"),
    ("same_weights", "both sides carry the weights"),
    ("no_weights", "no serving.weights"),
    ("mixed_weights", "carry 2 serving.weights"),
    ("judge", "the stored evals' judges differ"),
])  # fmt: skip
def test_script_sides_that_do_not_pair_are_not_comparable(grid, tmp_path, capsys, case, match):
    root, stored, cells, declared = grid
    base, ckpt = [stored["base"]], [stored["ckpt"]]
    if case == "drop":
        base = [_side_copy(stored["base"], tmp_path / "b", drop_item="C")]
    elif case == "same_weights":
        ckpt = [_side_copy(stored["ckpt"], tmp_path / "c", edit_meta=lambda m: m["serving"].update(weights=W_BASE))]
    elif case == "no_weights":
        ckpt = [_side_copy(stored["ckpt"], tmp_path / "c", edit_meta=lambda m: m.pop("serving"))]
    elif case == "mixed_weights":
        other = _side_copy(stored["ckpt"], tmp_path / "c", edit_meta=lambda m: m["serving"].update(weights="third@w"))
        renamed = other.with_name("emit-js_dev400_ss0__m__seed0.trajectories.jsonl")
        other.rename(renamed)
        ckpt = [stored["ckpt"], renamed]
    elif case == "judge":
        ckpt = [_side_copy(stored["ckpt"], tmp_path / "c", edit_meta=lambda m: m.update(judge_adapter="text-match"))]
    argv = ["--stored_base", *map(str, base), "--stored_ckpt", *map(str, ckpt), "--out", str(tmp_path / "d")]
    for name, prefix in cells.items():
        argv += ["--cell", f"{name}={prefix}", "--declare_judge", f"{name}={declared[name]}"]
    assert judge_drift.main(argv) == 2
    assert match in capsys.readouterr().out


def test_cell_flags_name_a_cell_once():
    with pytest.raises(SystemExit, match="CELL=VALUE"):
        judge_drift._pairs(["base/both=x"], "--cell")
    with pytest.raises(SystemExit, match="CELL=VALUE"):
        judge_drift._pairs(["base/base=x", "base/base=y"], "--cell")


def test_a_script_that_calls_a_model_under_one_judge_only_is_a_fault(grid, tmp_path):
    root, stored, cells, declared = grid  # D's regex script made no call under the base judge: its path can't depend on one
    bad = _copy_cell(cells["ckpt/ckpt"], tmp_path / "cc")
    _tamper(bad, "D", lambda record: record["runs"][0]["counters"].update(judge_calls=1))
    assert judge_drift.main(_argv(tmp_path, stored, {**cells, "ckpt/ckpt": bad}, declared)) == 1
    (fault,) = json.loads((tmp_path / "drift.json").read_text())["faults"]["ckpt scripts"]
    assert fault["id"] == rid("D") and fault["kinds"] == ["none", "judge-only"] and fault["runs_differ"] == []


def test_a_cell_whose_judge_adapter_is_not_the_stored_evals_is_refused(grid, tmp_path):
    root, stored, cells, declared = grid  # replay defaults to text-match; the evals ran their own adapter
    bad = _copy_cell(cells["base/ckpt"], tmp_path / "bc")
    report = json.loads(Path(f"{bad}.js.json").read_text())
    report["meta"].update(node_adapters="text-match", judge_adapter="text-match")
    Path(f"{bad}.js.json").write_text(json.dumps(report))
    assert judge_drift.main(_argv(tmp_path, stored, {**cells, "base/ckpt": bad}, declared)) == 2
    problems = json.loads((tmp_path / "drift.json").read_text())["problems"]
    assert f"base/ckpt: node_adapters 'text-match', not the stored evals' {SPEC!r}" in problems
