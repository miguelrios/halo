"""token_mix (recipe/token_mix.py): a training file's trained tokens per replay stratum and per judge source, through
Halo's own data path.

The grouping tests need nothing. The measured tests need HALO_ROOT and the pinned revision's tokenizer and config files,
as test_r4dose's do; their fixtures are test_r4dose's stub replay (replay320's prompts, stub completions) plus synthetic
judge rows, so the counts they pin are the fixtures', not rung 3's."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

RECIPE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import recipe_load  # noqa: E402  (recipe's judge_rows bound while a recipe module imports)


def _load(name: str, path: Path):
    return recipe_load.load(name, path)


tm = _load("token_mix", RECIPE / "token_mix.py")
fx = _load("test_r4dose_fixtures", Path(__file__).resolve().parent / "test_r4dose.py")
jr = tm.jr
STRATA = ("instruction_following", "tool_use/call", "tool_use/abstention", "knowledge")  # math removed (0cd38f3)


def _prompts() -> list[dict]:
    return tm.rows_of(fx.PROMPTS.read_bytes())


# ---- grouping ------------------------------------------------------------------------------------------------------


def test_a_replay_row_counts_under_its_prompts_stratum_and_a_judge_row_under_its_source():
    prompts = _prompts()
    rows = [{"id": prompts[0]["id"], "source": "self-replay"}, {"id": "j1", "source": "oracle-label"},
            {"id": prompts[-1]["id"], "source": "self-replay"}, {"id": "j2", "source": "brief-label"}]
    group, names = tm.freeze_groups(rows, prompts)
    assert group == {prompts[0]["id"]: prompts[0]["stratum"], "j1": "oracle-label",
                     prompts[-1]["id"]: prompts[-1]["stratum"], "j2": "brief-label"}
    assert names == (prompts[0]["stratum"], "oracle-label", prompts[-1]["stratum"], "brief-label")


def test_grouping_refuses_a_replay_row_that_is_not_a_prompt_and_a_repeated_id():
    with pytest.raises(tm.MixRefused, match="self-replay row 'replay320/nope/000' is not a replay prompt"):
        tm.freeze_groups([{"id": "replay320/nope/000", "source": "self-replay"}], _prompts())
    with pytest.raises(tm.MixRefused, match="row id 'j1' repeats"):
        tm.freeze_groups([{"id": "j1", "source": "oracle-label"}, {"id": "j1", "source": "brief-label"}], _prompts())


# ---- measured ------------------------------------------------------------------------------------------------------


def judge_rows(n: int = 40) -> bytes:
    rows = []
    for i in range(n):
        source = "oracle-label" if i % 2 else "brief-label"
        rows.append({"id": f"judge/{i:03d}", "source": source, "tools": "null",
                     "messages": [jr.message("user", f"Text {i}: " + "The account was paused. " * (1 + i % 9)
                                             + "Was it reopened? A) yes B) no C) unclear"),
                                  jr.message("assistant", "C" if i % 3 == 0 else "B")]})
    return jr.dumps(rows)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    pytest.importorskip("huggingface_hub")
    from huggingface_hub import hf_hub_download

    try:
        for name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"):
            hf_hub_download("Qwen/Qwen3.8-27B", name, revision=fx.INPUTS["model_revision"])
    except Exception:  # noqa: BLE001  (offline, no cache)
        pytest.skip("the pinned revision's tokenizer and config files are not reachable")
    d = tmp_path_factory.mktemp("token_mix")
    replay = fx.stub_replay()
    (d / "replay.jsonl").write_bytes(replay)
    (d / "combined.jsonl").write_bytes(jr.combine(replay, judge_rows()))
    return d


def token_mix(*argv, cwd: Path) -> tuple[int, dict]:
    env = {**os.environ, "HF_DATASETS_CACHE": str(cwd / "hf"), "TMPDIR": str(cwd)}
    done = subprocess.run([sys.executable, str(RECIPE / "token_mix.py"), *argv], capture_output=True, text=True,
                          env=env, cwd=cwd, timeout=1800)
    lines = [l for l in done.stdout.splitlines() if l.startswith("{")]
    assert lines, done.stderr[-3000:]
    return done.returncode, json.loads(lines[-1])


@fx.needs_halo
def test_the_combined_file_reports_trained_tokens_per_stratum_and_per_judge_source(files):
    rc, got = token_mix("--file", str(files / "combined.jsonl"), "--prompts", str(fx.PROMPTS), cwd=files)
    assert (rc, got["problems"]) == (0, [])
    assert got["collator"] == "DataCollatorForCompletionOnlyLMWithPacking"
    assert got["groups"] == [*STRATA, "brief-label", "oracle-label"]
    whole, packed = got["whole_file"], got["train_packed"]
    assert {g: whole[g]["rows"] for g in STRATA} == dict(zip(STRATA, (120, 80, 40, 40)))
    assert whole["brief-label"]["rows"] == whole["oracle-label"]["rows"] == 20
    # R4DOSE measured the same stub replay, alone per row, at 29,895 trained tokens in all (whole file): the strata
    # here must add up to it, whatever rows sit beside them.
    assert sum(whole[g]["trained"] for g in STRATA) == R4DOSE_REPLAY_WHOLE
    assert sum(c["rows"] for c in packed.values()) == 320 - 4  # Halo's 1% test split: ceil(3.2) rows
    assert got["whole_file_trained"]["total_trained"] == sum(c["trained"] for c in whole.values())
    assert {g: whole[g]["trained"] for g in got["groups"]} == WHOLE_TRAINED
    assert {g: packed[g]["trained"] for g in got["groups"]} == PACKED_TRAINED


@fx.needs_halo
def test_the_cli_refuses_a_replay_row_with_no_prompt(files):
    rows = tm.rows_of((files / "replay.jsonl").read_bytes())[:3]
    rows[1]["id"] = "replay320/nope/000"
    (files / "stray.jsonl").write_bytes(jr.dumps(rows))
    rc, got = token_mix("--file", str(files / "stray.jsonl"), "--prompts", str(fx.PROMPTS), cwd=files)
    assert rc == 1 and "'replay320/nope/000' is not a replay prompt" in got["refused"]


# R4DOSE's measured replay total on the same stub replay (test_r4dose, 2026-12-02).
# On the 320 prompts it was 34,699 with math at 4,804; whole-file counts are per row, so removing math leaves the other
# four strata as they were.
R4DOSE_REPLAY_WHOLE = 29895
# Measured on the fixtures above with Halo at the pinned commit (2026-12-02; the packed split remeasured on the 280
# prompts of 0cd38f3, since packing groups rows across strata).
WHOLE_TRAINED = {"instruction_following": 16136, "tool_use/call": 1871, "tool_use/abstention": 6200, "knowledge": 5688,
                 "brief-label": 180, "oracle-label": 180}
PACKED_TRAINED = {"instruction_following": 15888, "tool_use/call": 1850, "tool_use/abstention": 6200, "knowledge": 5628,
                  "brief-label": 180, "oracle-label": 180}
