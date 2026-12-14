"""J3-LABELS census: one count per choice question per call site, the abstention label and its description, train only."""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "j3_label_census.py"
spec = importlib.util.spec_from_file_location("j3_label_census", SCRIPT)
census_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(census_mod)


def trajectory(options, split="train", prose="If it is unclear, refer it.", script='criteria: { a: "x", unclear: "cannot tell" }'):
    call = {"label": "L3 models.classify #1", "questions": {"q": {"type": "choice", "options": options}}}
    return {"split": split, "family_id": "gen.x.y", "messages": [{"role": "user", "content": prose}],
            "record": {"script": script, "runs": [{"judge_calls": [call]}, {"judge_calls": [call]}]}}  # fmt: skip


def write(tmp_path, rows):
    path = tmp_path / "t.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in [{"meta": {}}, *rows]))
    return path


def test_each_call_site_counts_once_with_its_label_and_description(tmp_path, monkeypatch):
    monkeypatch.setattr(census_mod, "WORK", tmp_path)
    rows = [trajectory(["a", "unclear"]), trajectory(["a", "ambiguous"], prose="Truly ambiguous: refer.", script='ambiguous: ""'),
            trajectory(["a", "b"])]
    got = census_mod.census(write(tmp_path, rows))
    assert got["choice_questions"] == 3  # each trajectory's question once, though two runs sent it
    assert got["abstention_label"]["unclear"] == 1 and got["abstention_label"]["ambiguous"] == 1 and got["abstention_label"]["(none)"] == 1
    assert got["abstention_description"] == {"ambiguous": {"empty": 1}, "unclear": {"described": 1}}
    assert got["abstention_label_by_prompt_prose"]["ambiguous"] == {"prompt prose says ambiguous": 1}
    assert "cannot tell" not in json.dumps(got) and "refer" not in json.dumps(got)  # counts only, no text


def test_a_non_train_trajectory_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(census_mod, "WORK", tmp_path)
    with pytest.raises(SystemExit, match="train trajectories only"):
        census_mod.census(write(tmp_path, [trajectory(["a", "unclear"]), trajectory(["a", "unclear"], split="dev")]))
