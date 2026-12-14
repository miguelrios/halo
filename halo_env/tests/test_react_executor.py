"""React as a third, reported-only executor in evalspec (lead 12-02): ``pair`` and ``cells`` read ``--mode react
--react_instances unseen`` evals against spec.json's ``react`` section, on the code-mode evals' items, with no keep bar;
``cells --executors`` puts the three executors' base evals side by side (executor-question.md's third contrast)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from test_evalspec import WORK, _card, needs_results

R = WORK / "results/bakeoff/Qwen-Qwen3.8-27B"
CODE_DEV = R / "dev400-base/codemode_dev400_ss0__Qwen-Qwen3.8-27B__seed0"
WF_DEV = R / "wf-dev400-base/emit-js_dev400_ss0__Qwen-Qwen3.8-27B__seed0"
needs_dev_bases = pytest.mark.skipif(not Path(f"{CODE_DEV}.json").exists() or not Path(f"{WF_DEV}.json").exists(),
                                     reason="the dev400 base evals are not in this tree")  # fmt: skip


class _Prose:
    """A react agent that answers prose at once: one call per episode, no tool call, no parsed answer."""

    def __init__(self):
        self.requests = []

    def create(self, **body):
        self.requests.append(body)
        return {"choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Done."}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2}}  # fmt: skip


def _react_eval(tmp_path, card, name="dev400_react", *, sampling_seed=0, serving=None, edit=None):
    """Run the spec's react argv for ``name`` in process (the real worlds, a prose agent) and write its files; returns
    the stem. ``edit(report)`` changes the report before it is written."""
    from halo_env import eval as halo_eval, lite_eval

    spec = json.loads(card.SPEC.read_text())
    argv = spec["react"]["evals"][name]["argv"]
    args = halo_eval.parse_args(["--base_url", "http://offline.invalid/v1", *argv, "--sampling_seed", str(sampling_seed),
                                 "--out", str(tmp_path), "--max_workers", "8"])  # fmt: skip
    report = lite_eval.run(args, client=_Prose())
    if serving is not None:
        report["meta"]["serving"] = serving
    if edit:
        edit(report)
    paths = lite_eval.write_outputs(report, str(tmp_path), f"{name}_ss{sampling_seed}")
    return str(paths["json"])[: -len(".json")]


def test_the_react_executor_is_named_by_its_meta_and_has_no_bar():
    card = _card()
    assert card.executor_of_meta({"mode": "react", "react_instances": "unseen"}) == "react"
    assert card.executor_of_meta({"mode": "react", "react_instances": "target"}) is None  # the shown instance alone
    assert card.executor_of_meta({"mode": "react"}) is None  # a react eval from before the wrapper
    assert [card.executor_of(n) for n in ("curated", "curated_wf", "curated_react")] == ["code", "workflow", "react"]
    assert card.base_of("dev400_react") == "dev" and card.eval_name("dev", "react") == "dev400_react"
    with pytest.raises(ValueError):
        card.executor_of("dev400")
    spec = json.loads(card.SPEC.read_text())
    for fn in (card.bar, card.bar_for_write):
        with pytest.raises(SystemExit, match="react is reported only"):
            fn(spec, "react")
    assert card.bar(spec, "workflow") == spec["keep_rule"]["workflow"]


def test_the_react_section_holds_the_code_evals_items_with_their_react_prompts():
    """Same count and ids hash as the code and workflow evals; every prompt-free item field equal; each unseen
    instance's react prompt recorded. The items sha differs by design: react is sent other prompts."""
    from halo_env import backends
    from halo_env.prompt import REACT_SYSTEM_PROMPT

    card = _card()
    spec = json.loads(card.SPEC.read_text())
    assert "react" not in spec["evals"] and "curated_react" not in spec["evals"]  # readers of `evals` see two executors
    worlds = backends.load_worlds("halo_worlds")
    for base, name in card.REACT_NAMES.items():
        ev, wf, react = spec["evals"][base], spec["evals"][card.WF_NAMES[base]], spec["react"]["evals"][name]
        assert (react["n_items"], react["ids_sha256"]) == (ev["n_items"], ev["ids_sha256"]) == (wf["n_items"], wf["ids_sha256"])
        assert [{k: v for k, v in i.items() if k != "unseen_prompts_sha256"} for i in react["items"]] == \
            [{k: v for k, v in i.items() if k != "user_prompt_sha256"} for i in ev["items"]]  # fmt: skip
        assert react["items"] == card.react_items(ev["items"], worlds)
        assert react["system_prompt_sha256"] == card.sha256(REACT_SYSTEM_PROMPT.encode())
        assert react["executor"] == "react" and react["argv"][react["argv"].index("--max_turns") + 1] == "12"
        assert react["meta_fixed"]["react_instances"] == "unseen" and react["meta_fixed"]["max_turns"] == 12
        assert react["items_sha256"] != ev["items_sha256"]


@needs_results
@needs_dev_bases
def test_a_react_eval_checks_against_its_spec_eval_and_pairs_reported_only(tmp_path, capsys):
    card = _card()
    spec = card.with_react(json.loads(card.SPEC.read_text()))
    from halo_env import backends

    worlds = backends.load_worlds("halo_worlds")
    serving = json.loads(Path(f"{CODE_DEV}.json").read_text())["meta"]["serving"]
    stem = _react_eval(tmp_path, card, serving=serving)
    ok, line, _data = card.check_eval(spec, "dev400_react", stem, worlds, check_serving=False)
    assert ok, line
    assert "meta matches; items match" in line and "system prompt matches" in line
    assert card.main(["pair", stem, stem]) == 0
    out = capsys.readouterr().out
    assert "REPORTED ONLY (react): no keep bar, never a keep/revert call" in out
    assert "B against A, dev400_react (react; reported only)" in out and "episodes 80 (react" in out
    with pytest.raises(SystemExit, match="react is reported only"):
        card.main(["band", stem, stem, stem])
    with pytest.raises(SystemExit, match="react is reported only"):
        card.main(["calibrate-veto", stem, stem, stem])


@needs_results
def test_a_react_row_on_the_wrong_prompt_or_a_target_only_eval_is_refused(tmp_path, capsys):
    """Fail-first: one episode sent the target's prompt in place of its unseen instance's fails the prompt check; a
    react eval of the shown instance alone (--react_instances target) matches no spec eval."""
    from halo_env import backends

    card = _card()
    spec = card.with_react(json.loads(card.SPEC.read_text()))
    worlds = backends.load_worlds("halo_worlds")

    def swap(report):
        t = next(t for t in report["_trajectories"] if "episodes" in t)
        t["episodes"][2]["messages"][1]["content"] = t["episodes"][0]["messages"][1]["content"]

    stem = _react_eval(tmp_path / "swapped", card, edit=swap)
    ok, line, _data = card.check_eval(spec, "dev400_react", stem, worlds, check_serving=False)
    assert not ok and "system prompt DIFFERS" in line

    def target(report):
        report["meta"]["react_instances"] = "target"

    stem = _react_eval(tmp_path / "target", card, edit=target)
    assert card.main(["cells", stem]) == 2
    assert "NOT COMPARABLE: matches no spec eval" in capsys.readouterr().out


@needs_results
@needs_dev_bases
def test_cells_puts_the_three_executors_side_by_side(tmp_path, capsys):
    card = _card()
    serving = json.loads(Path(f"{CODE_DEV}.json").read_text())["meta"]["serving"]
    react = _react_eval(tmp_path, card, serving=serving)
    assert card.main(["cells", "--executors", str(CODE_DEV), str(WF_DEV), react]) == 0
    out = capsys.readouterr().out
    assert "executors side by side, dev items (reported only; sampling seeds code 0, workflow 0, react 0" in out
    line = next(ln for ln in out.splitlines() if ln.strip().startswith("all|dev|judged"))
    assert "unseen pass: code " in line and "  workflow " in line and "  react 0/" in line and "(0 at 4/4)" in line
    assert "solved" not in out.split("executors side by side", 1)[1]  # no shared solved row
    assert card.main(["cells", "--executors", str(CODE_DEV), str(WF_DEV)]) == 2  # one per executor
    shutil.rmtree(tmp_path)
