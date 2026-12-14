"""J3-LABELS check 2 on constructed inputs: distinct-description counting for J3 rows, the probe and P's scripts."""

import importlib.util
import json
from pathlib import Path

import pytest

WORK = Path(__file__).resolve().parents[2]
SCRIPT = WORK / "halo_env" / "scripts" / "j3_descriptions.py"


@pytest.fixture(scope="module")
def jd():
    spec = importlib.util.spec_from_file_location("j3_descriptions", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _row(desc):
    user = f"Question?\nOptions:\nA. yes: it is\nB. unclear: {desc}\nC. no: it is not"
    return json.dumps({"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": "B"}]})


def test_rows_count_one_option_line_each_whitespace_normalised(jd, tmp_path):
    p = tmp_path / "rows.jsonl"
    p.write_text("\n".join([_row("Fits two  equally."), _row("Fits two equally."), _row("Fits two equally."), _row("Other.")]) + "\n")
    got = jd.j3_rows(p)
    assert got == {"Fits two equally.": 3, "Other.": 1}
    s = jd._summary(got, listed=True)
    assert (s["occurrences"], s["distinct"], s["most_repeated"]) == (4, 2, 3) and s["strings"] == dict(got)


def test_a_row_with_two_abstention_lines_is_refused(jd, tmp_path):
    p = tmp_path / "rows.jsonl"
    p.write_text(json.dumps({"messages": [{"role": "user", "content": "A. unclear: x\nB. unclear: y"}]}) + "\n")
    with pytest.raises(ValueError):
        jd.j3_rows(p)


def test_p_scripts_read_train_only_and_every_p_label(jd, tmp_path):
    t = {"split": "train", "record": {"script": "criteria: { a: 'A', unclear: \"Two fit.\", ambiguous: `Torn.` }"}}
    p = tmp_path / "t.jsonl"
    p.write_text(json.dumps({"meta": 1}) + "\n" + json.dumps(t) + "\n")
    got = jd.p_scripts(p)
    assert got["unclear"] == {"Two fit.": 1} and got["ambiguous"] == {"Torn.": 1} and not got["open"]
    p.write_text(json.dumps({**t, "split": "dev"}) + "\n")
    with pytest.raises(SystemExit):
        jd.p_scripts(p)


def test_many_strings_are_counted_not_listed(jd):
    import collections

    s = jd._summary(collections.Counter({str(i): 1 for i in range(jd.MAX_LISTED + 1)}), listed=True)
    assert "strings" not in s and s["distinct"] == jd.MAX_LISTED + 1
