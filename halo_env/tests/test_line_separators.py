"""Every JSONL reader in halo_env splits rows on "\\n" only (lead sweep, 12-02).

Rows and trajectories are written with ``json.dumps(..., ensure_ascii=False)``, and the node helpers answer with
``JSON.stringify``; both leave U+2028, U+2029 and U+0085 raw inside a JSON string. ``str.splitlines`` breaks a row at
each of them, so a reply or script holding one used to stop the reader with JSONDecodeError.
"""

from __future__ import annotations

import hashlib
import json
import sys
from types import SimpleNamespace

from halo_env import contamination, hf_stage, js_lint, lite_eval, residual, uncalled, wraprate

SEPARATORS = "a\u2028b\u2029c\x85d"


def _jsonl(rows) -> str:
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    assert "\u2028" in text and "\x85" in text  # raw, as the writers leave them
    return text


def _echo(**answer) -> list[str]:
    """A stand-in node helper: one ``JSON.stringify``-like line per input line, separators left raw."""
    code = ("import json, sys\n"
            f"answer = json.loads({json.dumps(json.dumps(answer))})\n"
            "for line in sys.stdin.read().split('\\n'):\n"
            "    if line.strip():\n"
            "        sys.stdout.write(json.dumps({'id': json.loads(line)['id'], **answer}, ensure_ascii=False) + '\\n')\n")
    return [sys.executable, "-c", code]


def test_contamination_reads_an_sft_row_holding_a_separator_as_one_row(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(_jsonl([{"id": "r1", "family_id": "f", "messages": [{"role": "user", "content": SEPARATORS}]},
                            {"id": "r2", "family_id": "f", "messages": [{"role": "user", "content": "x"}]}]), encoding="utf-8")
    got = contamination.sft_rows(path)
    assert [r["id"] for r in got] == ["r1", "r2"] and got[0]["text"] == SEPARATORS


def test_contamination_reads_a_grpo_jsonl_row_holding_a_separator_as_one_row(tmp_path):
    path = tmp_path / "grpo.jsonl"
    path.write_text(_jsonl([{"id": "g1", "family_id": "f", "prompt_seed": 1, "prompt": SEPARATORS},
                            {"id": "g2", "family_id": "f", "prompt_seed": 2, "prompt": "x"}]), encoding="utf-8")
    got = contamination.grpo_rows(path)
    assert [r["id"] for r in got] == ["g1", "g2"] and got[0]["text"] == SEPARATORS


def test_lite_eval_reads_stored_first_replies_holding_a_separator(tmp_path):
    path = tmp_path / "run.trajectories.jsonl"
    stored = {"id": "p1", "messages": [{"role": "system", "content": "SYS"}, {"role": "user", "content": "ask"},
                                       {"role": "assistant", "content": SEPARATORS}]}  # fmt: skip
    path.write_text(_jsonl([{"meta": {"note": SEPARATORS}}, stored]), encoding="utf-8")
    core = SimpleNamespace(system_prompt=lambda: "SYS", LENGTH_NUDGE="nudge")
    got = lite_eval.load_first_replies(str(path), [{"id": "p1", "prompt": "ask"}], core)
    assert got["p1"]["content"] == SEPARATORS


def test_residual_loads_prompts_from_trajectories_holding_a_separator(tmp_path):
    path = tmp_path / "run.trajectories.jsonl"
    row = {"id": "fam/0", "family_id": "fam", "record": {"prompt_seed": 7, "script": SEPARATORS},
           "messages": [{"role": "assistant", "content": SEPARATORS}]}  # fmt: skip
    path.write_text(_jsonl([{"meta": {}}, row]), encoding="utf-8")
    (got,) = residual.load_prompts(path)
    assert got["id"] == "fam/0" and got["reply"] == SEPARATORS and got["script"] == SEPARATORS


def test_the_hub_stage_reads_rows_holding_a_separator(tmp_path):
    rows = _jsonl([{"id": "0", "source": "composed", "teacher_model": "", "messages": [{"role": "user", "content": SEPARATORS}]},
                   {"id": "1", "source": "composed", "teacher_model": "", "messages": []}]).encode()  # fmt: skip
    sha = hashlib.sha256(rows).hexdigest()
    card, data = tmp_path / "card", tmp_path / "data"
    card.mkdir()
    data.mkdir()
    (card / "README.md").write_text("---\nlicense: mit\nconfigs:\n- config_name: messages\n  data_files: messages.jsonl\n---\n\n# card\n")
    (card / "manifest.json").write_text(json.dumps({"candidate": {"rows_sha256": sha}, "files": {"messages.jsonl": sha},
                                                    "renders": {"qwen": {"by_teacher_model": {}}}}))  # fmt: skip
    (data / "messages.jsonl").write_bytes(rows)
    staged = hf_stage.stage(card, data, tmp_path / "out")
    assert staged["files"]["messages.jsonl"]["sha256"] == sha


def test_wraprate_reads_a_classifier_answer_holding_a_separator():
    got = wraprate.classify(["x = 1;\x85 foo()"], command=_echo(**{"class": "other", "detail": f"Unexpected character '{SEPARATORS}'"}))
    assert got[0]["class"] == "other" and SEPARATORS in got[0]["detail"]


def test_uncalled_reads_a_checker_answer_holding_a_separator():
    got = uncalled.inspect(["x = 1;\x85 foo()"], command=_echo(**{"class": "other", "detail": SEPARATORS, "parsed": False,
                                                                 "effects": [], "declared": []}))  # fmt: skip
    assert got[0]["detail"] == SEPARATORS


def test_js_lint_reads_a_linter_answer_holding_a_separator():
    got = js_lint.lint([{"source": "x = 1;\x85 foo()"}], command=_echo(ok=False, issues=[{"message": SEPARATORS}]))
    assert len(got) == 1 and got[0]["issues"][0]["message"] == SEPARATORS
