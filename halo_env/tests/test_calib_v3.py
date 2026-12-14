"""CALIB-V3 (lead 12-02): rung 3's parent calibration on the v3 bank (freeze-pins/rung3-v3-calibration-pin.md). The
aggregates are checked on small synthetic matrices whose A, T, t-null, t and H were worked out by hand (in the
comments), and the reader on three no-model dry-run sessions: it refuses what the pin does not let it read and prints
no prompt id either way."""

from __future__ import annotations

import importlib.util
import json
import math
import re
from pathlib import Path

import pytest

from test_evalspec import WORK, _card

TOOL = WORK / "halo_env/cards/eval-q3b/calib_v3.py"
MANIFEST = "results/v3bank/manifest.json"
WEIGHTS = "Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0"
ID_LIKE = re.compile(r"[a-z_]+\.[a-z_]+/\d{4,}")  # <family>/<prompt seed>


def _tool():
    spec = importlib.util.spec_from_file_location("calib_v3", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- the aggregates on hand-worked matrices --------------------------------------------------------------------------

# f1 and f2, six prompts each; columns ss0, ss1, ss2.
CASE = [("f1", (4, 4, 4)), ("f1", (4, 4, 4)), ("f1", (3, 3, 3)), ("f1", (2, 3, 2)), ("f1", (0, 1, 0)), ("f1", (4, 3, 4)),
        ("f2", (1, 1, 1)), ("f2", (2, 2, 2)), ("f2", (0, 0, 0)), ("f2", (3, 4, 3)), ("f2", (4, 4, 4)), ("f2", (2, 2, 3))]
MASK = [False, False, True, False, False, False, True, False, False, False, False, False]


def _agg(rows, mask):
    return _tool().aggregates([f for f, _r in rows], [list(r) for _f, r in rows], mask)


def test_the_hand_worked_case():
    agg = _agg(CASE, MASK)
    # 0->1: up (2,3,2) (0,1,0) (3,4,3), down (4,3,4): B 3, W 1. 0->2: up (2,2,3): B 1, W 0.
    # 1->2: up (4,3,4) (2,2,3), down (2,3,2) (0,1,0) (3,4,3): B 2, W 3.
    assert {k: (p["B"], p["W"]) for k, p in agg["pairs"].items()} == {"0->1": (3, 1), "0->2": (1, 0), "1->2": (2, 3)}
    assert agg["pairs"]["0->1"]["families"] == {"f1": {"B": 2, "W": 1}, "f2": {"B": 1, "W": 0}}
    assert agg["pairs"]["1->2"]["families"] == {"f1": {"B": 1, "W": 2}, "f2": {"B": 1, "W": 1}}
    # A = max(max(2, 2*2), max(1, 2*1), max(1, 2*sqrt 5)) = 2 sqrt 5 = 4.472..., unrounded; T = max(4, 4 + 1) = 5
    assert agg["A"] == 2 * math.sqrt(5) and agg["T"] == 5
    # t-null: f1 has 3 prompts with unequal runs, f2 has 2; each is W, tie or B with 1/3 each under the null. P(no veto
    # at t) = P(f1 < t) P(f2 < t): t=2: 1 - (23/27)(8/9) = 59/243 > .1; t=3: 1 - (26/27)(1) = 1/27 <= .1, so t-null 3.
    assert agg["t_null"] == 3 and agg["t_null_false_veto"] == pytest.approx(1 / 27)
    # ordered pairs, W - B per family: 1->0 f1 +1, f2 +1; 1->2 f1 +1 is the largest, so 1 + 1 = 2; t = max(3, 2) = 3
    assert agg["ordered_pairs_family_W_minus_B"]["1->0"] == {"f1": 1, "f2": 1}
    assert agg["ordered_pairs_family_W_minus_B"]["2->1"] == {"f1": -1, "f2": 0}
    assert agg["t_base_pairs"] == 2 and agg["t"] == 3
    # H at ss0: f1 3, 2, 0 below 4 (3); f2 1, 2, 0, 3, 2 (5); ss1: f1 3, 3, 1, 3 and f2 1, 2, 0, 2; ss2: f1 3, 2, 0, f2 5
    assert agg["H"] == 8 and agg["H_by_seed_family"] == {"0": {"f1": 3, "f2": 5}, "1": {"f1": 4, "f2": 4},
                                                         "2": {"f1": 3, "f2": 5}}  # fmt: skip
    assert agg["H_write"] == 2 and agg["H_minus_T"] == 3
    assert agg["headroom"] == "SUFFICIENT" and agg["insufficient_because"] == []


def test_an_integer_band_still_adds_one():
    # four prompts rise 3 -> 4 on both 0->1 and 0->2: A = max(4, 2 sqrt 4) = 4.0 exactly, T = 4 + 1 = 5
    agg = _agg([("f", (3, 4, 4))] * 4 + [("f", (2, 2, 2))] * 6, [True] * 10)
    assert agg["A"] == 4.0 and agg["T"] == 5


@pytest.mark.parametrize("rows, mask, want", [
    # A 0 (nothing moves), T 4, H 4 >= T, but 2^-4 = .0625 >= .05
    ([("f", (3, 3, 3))] * 4 + [("f", (4, 4, 4))] * 2, [True] + [False] * 5, ["2^-H >= .05 (H 4)"]),
    # nine prompts fall 4 -> 3 on 0->1 and rise back on 1->2: A = max(9, 2*3) = 9, T 10; H 6 (the 3,3,3s), 2^-6 < .05
    ([("f", (4, 3, 4))] * 9 + [("f", (3, 3, 3))] * 6, [False] * 9 + [True] * 6, ["H 6 < T 10"]),
    # the hand-worked case with no failed write-expecting world at ss0
    (CASE, [False] * 12, ["H-write 0"]),
])  # fmt: skip
def test_headroom_insufficient(rows, mask, want, capsys):
    agg = _agg(rows, mask)
    assert agg["headroom"] == "INSUFFICIENT" and agg["insufficient_because"] == want
    assert any(line.startswith("HEADROOM INSUFFICIENT: ") for line in _tool().render(agg))


def test_five_prompts_of_headroom_clear_the_sign_test_bound():
    agg = _agg([("f", (3, 3, 3))] * 5, [True] * 5)  # 2^-5 = .03125 < .05; T 4 <= H 5
    assert agg["headroom"] == "SUFFICIENT" and agg["H_minus_T"] == 1
    assert _tool().render(agg)[-1].startswith("headroom sufficient")


@pytest.mark.parametrize("row", [(5, 4, 4), (4, 4), (-1, 0, 0), (True, 0, 0)])
def test_a_matrix_row_outside_0_to_4_is_refused(row):
    with pytest.raises(ValueError):
        _tool().aggregates(["f"], [list(row)], [False])


# --- the reader on dry-run sessions -----------------------------------------------------------------------------------


class _Prose:
    """A policy that never writes a script: every row is the model's own refusal and scores zero."""

    def create(self, **body):
        return {"choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Done."}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2}}  # fmt: skip


def _reseed(stem: str, out: Path, seed: int, weights: str = WEIGHTS, name: str | None = None) -> str:
    """A copy of the dry run's two files at another sampling seed, with P's served weights in meta."""
    summary = json.loads(Path(f"{stem}.json").read_text())
    lines = Path(f"{stem}.trajectories.jsonl").read_text().splitlines()
    meta = {**summary["meta"], "sampling_seed": seed, "serving": {"weights": weights}}
    summary["meta"] = meta
    new = out / (name or f"v3_ss{seed}")
    Path(f"{new}.json").write_text(json.dumps(summary))
    Path(f"{new}.trajectories.jsonl").write_text("\n".join([json.dumps({"meta": meta}), *lines[1:]]) + "\n")
    return str(new)


@pytest.fixture(scope="module")
def sessions(tmp_path_factory):
    from halo_env import eval as halo_eval, lite_eval

    out = tmp_path_factory.mktemp("v3cal")
    ev = json.loads(_card().SPEC.read_text())["banks"]["v3_wf"]
    args = halo_eval.parse_args(["--base_url", "http://offline.invalid/v1", *ev["argv"], "--sampling_seed", "0", "--out", str(out)])
    report = lite_eval.run(args, client=_Prose())
    stem = str(lite_eval.write_outputs(report, str(out), "dry")["json"])[: -len(".json")]
    return out, [_reseed(stem, out, s) for s in (2, 0, 1)]  # any order: read by sampling seed


pytestmark = pytest.mark.skipif(not (WORK / MANIFEST).exists(), reason="the v3 bank manifest is not in this tree")


def _ids() -> list[str]:
    return json.loads((WORK / MANIFEST).read_text())["ids"]


def _no_ids(text: str):
    ids = _ids()
    assert not ID_LIKE.search(text) and not any(i in text for i in ids)


def test_the_dry_run_calibrates_every_refusal_as_zero(sessions, tmp_path):
    out, stems = sessions
    tool = _tool()
    record, lines = tool.calibrate(stems, tmp_path / "cal", parent_weights=WEIGHTS, require_committed=False,
                                   check_serving=False)  # fmt: skip
    # every prompt scores 0 at every seed: nothing moves (A 0, T 4), every prompt has headroom (H 240), the prompts
    # with a write-expecting unseen world (all 240: the 200 of the writes cell are counted by their target world) all
    # fail one, and with no unequal runs the null never vetoes (t-null 1)
    assert record["prompts"] == 240 and record["family_prompts"] == {
        "billing.expense_categorize": 80, "bookings.request_from_email": 80, "support.churn_risk": 80}
    assert record["A"] == 0.0 and record["T"] == 4 and record["t_null"] == 1 and record["t"] == 1
    assert record["H"] == 240 and record["H_write"] == 240 and record["headroom"] == "SUFFICIENT"
    assert sorted(record["sessions"]) == ["ss0", "ss1", "ss2"]
    matrix = json.loads((tmp_path / "cal" / "sealed-matrix.json").read_text())
    assert [r[0] for r in matrix["rows"]] == _ids() and {tuple(r[1:4]) for r in matrix["rows"]} == {(0, 0, 0)}
    assert record["matrix_sha256"] == tool.sha256((tmp_path / "cal" / "sealed-matrix.json").read_bytes())
    _no_ids("\n".join(lines))
    _no_ids((tmp_path / "cal" / "aggregates.json").read_text())


def test_refusals(sessions, tmp_path):
    out, stems = sessions
    tool = _tool()

    def refused(stems_, **kw):
        kw = {"parent_weights": WEIGHTS, "require_committed": False, "check_serving": False, **kw}
        with pytest.raises(tool.Refused) as got:
            tool.calibrate(stems_, tmp_path / "x", **kw)
        _no_ids(str(got.value))
        return str(got.value)

    assert "three sessions" in refused(stems[:2])
    assert "sampling seeds must be exactly" in refused([stems[0], stems[0], stems[1]])
    assert "not the parent's" in refused(stems, parent_weights="Qwen/Qwen3.8-27B@0000")
    other = _reseed(stems[1], out, 1, weights="someone/else@1", name="other_weights")
    assert "not the parent's" in refused([stems[0], other, stems[2]])
    assert "not committed" in refused(stems, require_committed=True)
    # a reordered session: verify_rows INCOMPLETE, a count and no prompt id
    summary = json.loads(Path(f"{stems[0]}.json").read_text())
    lines = Path(f"{stems[0]}.trajectories.jsonl").read_text().splitlines()
    summary["episodes"][3], summary["episodes"][4] = summary["episodes"][4], summary["episodes"][3]
    lines[4], lines[5] = lines[5], lines[4]
    swapped = out / "swapped"
    Path(f"{swapped}.json").write_text(json.dumps(summary))
    Path(f"{swapped}.trajectories.jsonl").write_text("\n".join(lines) + "\n")
    assert "is not VERIFIED" in refused([str(swapped), stems[1], stems[2]])
    assert not (tmp_path / "x").exists()  # nothing written on a refusal


def test_the_command_refuses_uncommitted_sessions_and_prints_no_id(sessions, tmp_path, capsys):
    _out, stems = sessions
    assert _tool().main([*stems, "--parent_weights", WEIGHTS, "--out", str(tmp_path / "c")]) == 2
    text = capsys.readouterr()
    assert text.out.startswith("REFUSED: ") and "not committed" in text.out
    _no_ids(text.out + text.err)


def test_a_bank_manifest_that_is_not_its_pinned_commit_is_refused(sessions, tmp_path, monkeypatch):
    _out, stems = sessions
    tool = _tool()
    monkeypatch.setattr(tool, "git_bytes", lambda commit, path: b"{}")
    with pytest.raises(tool.Refused, match="pinned commit"):
        tool.calibrate(stems, tmp_path / "x", parent_weights=WEIGHTS, require_committed=False, check_serving=False)
