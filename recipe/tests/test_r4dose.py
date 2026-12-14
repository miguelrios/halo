"""R4DOSE (recipe/r4dose.py): the rung-4 script dose, measured on the built file through Halo's own data path.

The rule tests need nothing. The measured tests need HALO_ROOT and the pinned revision's tokenizer and config files (the
HF cache, or the Hub); no GPU, no weights. Their fixtures are the committed replay320 prompts with stub completions and
synthetic script rows, so the shares they pin are the fixtures', not rung 4's."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

RECIPE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import recipe_load  # noqa: E402  (recipe's judge_rows bound while a recipe module imports)
WORK = RECIPE.parent
HALO_ROOT = os.environ.get("HALO_ROOT")
INPUTS = json.loads((RECIPE / "qwen3.8-27b" / "inputs.json").read_text())
PROMPTS = WORK / INPUTS["replay_prompts"]["path"]


def _load(name: str, path: Path):
    return recipe_load.load(name, path)


dose = _load("r4dose", RECIPE / "r4dose.py")
jr = dose.jr


# ---- the rule ------------------------------------------------------------------------------------------------------


def test_choose_k_takes_the_longest_prefix_at_or_under_the_share():
    assert dose.choose_k([10, 10, 10, 10], 90, 0.25) == 3  # 30/120 = .25 is allowed; 40/130 is over
    assert dose.choose_k([10, 50, 1], 90, 0.25) == 1  # a prefix: the cheap third script never jumps the queue
    assert dose.choose_k([], 90, 0.25) == 0
    assert dose.choose_k([0, 0, 5], 10, 0.0) == 2  # scripts that train nothing keep the share at 0


def test_choose_k_refuses_when_the_replay_trains_nothing():
    with pytest.raises(dose.DoseRefused, match="no script share is defined, even at zero scripts"):
        dose.choose_k([1, 2], 0, 0.25)


def test_the_priority_is_seeded_and_recorded():
    ids = [f"s{i}" for i in range(50)]
    one = sorted(ids, key=lambda i: dose.priority(i, 1))
    assert one == sorted(ids, key=lambda i: dose.priority(i, 1)) and one != sorted(ids, key=lambda i: dose.priority(i, 2))
    want = int.from_bytes(hashlib.sha256(b"s7#1").digest()[:8], "big")
    assert dose.priority("s7", 1) == (want, "s7")
    assert dose.MAX_SHARE == 0.25


# ---- fixtures --------------------------------------------------------------------------------------------------------


def _h(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")


def stub_replay() -> bytes:
    """replay320's prompts answered by a stub: a call to the first offered tool on tool_use/call prompts, else a plain
    reply whose length varies with the id. Rows go through judge_rows.reply_row, so they are the schema's rows."""
    rows = []
    for prompt in (json.loads(l) for l in PROMPTS.read_text().splitlines() if l.strip()):
        tools = jr.offered(prompt.get("tools"))
        if prompt["stratum"] == "tool_use/call" and tools:
            call = {"id": "x", "type": "function", "function": {"name": tools[0]["function"]["name"], "arguments": "{}"}}
            choice = {"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [call]}}
        else:
            choice = {"finish_reason": "stop",
                      "message": {"content": " ".join(["Stub answer sentence."] * (2 + _h(prompt["id"]) % 60))}}
        rows.append(jr.reply_row(prompt, choice))
    return jr.dumps(rows)


SYSTEM = "You compose workflow scripts."
FAMILY = "gen.test.compose_task__v1"  # no R4BANK procedure: the guard passes it
P_WEIGHTS = f"{INPUTS['model']}@{INPUTS['model_revision']}"  # R4BASE, the weights judge_sft.yaml trains


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def target(i: int, reply: str | None = None, *, family: str = FAMILY, subseed: int = 0) -> dict:
    """One row of bmin_select's targets.jsonl (halo_env/halo_env/bmin_select.py, fb64550)."""
    if reply is None:
        lines = [f"step_{j} = call('tool_{j % 7}', account=ctx.account, value={j})" for j in range(4 + _h(f"s{i}") % 40)]
        reply = "```python\n" + "\n".join(lines) + "\n```"
    return {"prompt_id": f"{family}/{1000 + i}", "family_id": family, "procedure": family.split("__")[0], "app": "test",
            "opportunity": "compose", "prompt_seed": 1000 + i, "subseed": subseed, "priority": _h(f"p{i}"),
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": f"Compose the workflow script for task {i}."}],
            "reply": reply, "reply_sha256": sha(reply), "script_sha256": sha(reply), "record_sha256": sha(f"record {i}")}


def write_targets(d: Path, rows: list[dict], *, all_pass: tuple = (), dropped: tuple = (), **selection) -> Path:
    """A bmin_select --out directory: targets.jsonl as its main writes it, and selection.json naming that file's sha,
    with the all-pass cap's fields (10dc33c): ``all_pass`` the retained all-pass prompts, ``dropped`` the capped ones."""
    body = "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in rows)
    d.mkdir(parents=True, exist_ok=True)
    (d / "targets.jsonl").write_text(body, encoding="utf-8")
    n = len(rows)
    cap = {"seed": "bmin-allpass-v1", "rule": "4A <= N", "before": {"all_pass": len(all_pass) + len(dropped), "targets": n + len(dropped)},
           "after": {"all_pass": len(all_pass), "targets": n}, "dropped": list(dropped)}
    record = {"name": "bmin-select", "manifest": {"name": "r4harvest-test", "canon_sha256": "c" * 64}, "subseeds": [0, 1, 2, 3],
              "serving": {"weights": P_WEIGHTS, "served_model_name": INPUTS["model"]}, "verdict": "COMPLETE",
              "problems": [], "counts": {"prompts_with_target": n + len(dropped), "targets_retained": n},
              "all_pass_prompts": sorted([*all_pass, *dropped]), "all_pass_cap": cap, "targets_sha256": sha(body)} | selection
    (d / "selection.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return d


def stub_targets(d: Path, n: int = 240) -> Path:
    """b-min targets of varying length: a task prompt, then a composed script as P's first reply."""
    return write_targets(d, [target(i) for i in range(n)])


needs_halo = pytest.mark.skipif(not HALO_ROOT, reason="set HALO_ROOT to a Halo checkout at the pinned commit")


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    pytest.importorskip("huggingface_hub")
    from huggingface_hub import hf_hub_download

    try:
        for name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"):
            hf_hub_download("Qwen/Qwen3.8-27B", name, revision=INPUTS["model_revision"])
    except Exception:  # noqa: BLE001  (offline, no cache)
        pytest.skip("the pinned revision's tokenizer and config files are not reachable")
    d = tmp_path_factory.mktemp("r4dose")
    (d / "replay.jsonl").write_bytes(stub_replay())
    stub_targets(d / "targets")
    return d


def r4dose(*argv, cwd: Path) -> tuple[int, dict]:
    env = {**os.environ, "HF_DATASETS_CACHE": str(cwd / "hf"), "TMPDIR": str(cwd)}
    done = subprocess.run([sys.executable, str(RECIPE / "r4dose.py"), *argv], capture_output=True, text=True, env=env,
                          cwd=cwd, timeout=1800)
    lines = [l for l in done.stdout.splitlines() if l.startswith("{")]
    assert lines, done.stderr[-3000:]
    return done.returncode, json.loads(lines[-1])


# ---- measured ------------------------------------------------------------------------------------------------------


# Measured on the fixtures above with Halo at the pinned commit (R4DOSE, 2026-12-02; remeasured on the 280 prompts of
# REPLAY-PROMPTS 0cd38f3, math removed; remeasured again on the b-min targets fixture, whose rows carry a system turn
# and bmin/<prompt_id>#<subseed> ids, 12-02): all 240 are unchanged at 0.7986 whole file, 0.8011 packed (the system turns
# train nothing); seed 1 keeps 20 of them in a new order (0.2425 whole file, 0.2364 packed train split).
SHARE_ALL_WHOLE = 0.7986
SHARE_ALL_PACKED = 0.8011
BUILT_SEED_1 = (20, 0.2425, 0.2364)


# ---- b-min targets: the one input spec for script rows (lead 17:53) ------------------------------------------------
# Each test plants one violation in an otherwise clean targets directory and expects the refusal that names it.


def expected_row(t: dict) -> dict:
    """The training row the spec says a target becomes: its prompt messages and its first reply, the strings as they
    are, in the row shape Halo's loader reads (judge_rows.message)."""
    return {"id": f"bmin/{t['prompt_id']}#{t['subseed']}", "source": "bmin-self", "tools": "null",
            "messages": [jr.message(m["role"], m["content"]) for m in t["messages"]] + [jr.message("assistant", t["reply"])]}


def read_targets(d: Path) -> list[dict]:
    return [json.loads(l) for l in (d / "targets.jsonl").read_bytes().decode().split("\n") if l.strip()]


def jsonl(data: bytes) -> list[dict]:
    """JSONL split on b"\n" only: a reply may hold U+2028, which str.splitlines would split on."""
    return [json.loads(l) for l in data.split(b"\n") if l.strip()]


def offline_build(monkeypatch, tmp_path: Path, tdir: Path, replay: list[dict] | None = None, k: int | None = None, *,
                  over: int = 0, max_share: float = 0.25, out: str = "out", **kw) -> dict:
    """build with Halo's counts stubbed (every script kept, or the first ``k``; every row trains 1 token): the input
    spec runs, nothing is measured. The first ``over`` measurements report the packed share over the dose."""
    (tmp_path / "r.jsonl").write_bytes(jr.dumps(clean_replay() if replay is None else replay))
    if k != "real":  # "real": choose_k as written, on the stubbed counts
        monkeypatch.setattr(dose, "choose_k", lambda scripts, *a: len(scripts) if k is None else k)
    monkeypatch.setattr(dose, "per_row_whole", lambda halo, r, s: {row["id"]: 1 for row in jsonl(r + s)})
    calls = []

    def measured(halo, r, s):
        calls.append(len(jsonl(s)))
        return {"problems": [], "share": {"whole_file": 0.1, "train_packed": 0.9 if len(calls) <= over else 0.1},
                "collator": None, "train_packed": {}, "whole_file": {}}
    monkeypatch.setattr(dose, "measure", measured)
    return dose.build(None, tmp_path / "r.jsonl", tdir, 1, max_share, tmp_path / out, **kw)


ODD = "```python\nx = call('t', note=\"café ✓\") y = 1\r\n```\n\n"  # a fence, non-ASCII, U+2028, CRLF, trailing newlines


@pytest.mark.parametrize("verdict", ["PASS", "KILL", "INCOMPLETE", None])
def test_a_selection_whose_verdict_is_not_complete_is_refused(verdict, tmp_path):
    tdir = write_targets(tmp_path / "t", [target(0)], verdict=verdict)
    with pytest.raises(dose.TargetsRefused, match=f"verdict {verdict!r}: only COMPLETE"):
        dose.targets_input(tdir, dose.CONFIG)


def test_a_targets_file_whose_bytes_are_not_the_selections_is_refused(tmp_path):
    tdir = write_targets(tmp_path / "t", [target(0), target(1)])
    path = tdir / "targets.jsonl"
    path.write_bytes(path.read_bytes().replace(b"task 1.", b"task 1!"))  # a prompt edited after selection
    with pytest.raises(dose.TargetsRefused, match="targets.jsonl sha256 .* is not selection.json targets_sha256"):
        dose.targets_input(tdir, dose.CONFIG)


@pytest.mark.parametrize("serving", [
    {"weights": f"{INPUTS['model']}@{'0' * 40}", "served_model_name": INPUTS["model"]},  # another revision
    {"weights": f"Qwen/Qwen3.8-14B@{INPUTS['model_revision']}", "served_model_name": "Qwen/Qwen3.8-14B"},
    {"weights": "/ckpt/r3-child/step-200", "served_model_name": INPUTS["model"]},  # a child checkpoint as P
    {"served_model_name": INPUTS["model"]}, None,
], ids=["other-revision", "other-model", "child-checkpoint", "no-weights", "no-serving"])
def test_targets_served_by_another_parent_are_refused(serving, tmp_path):
    """Point 5: the serving parent selection.json records must be the weights the build trains (the --config yaml's
    model_name_or_path@model_revision, R4BASE)."""
    tdir = write_targets(tmp_path / "t", [target(0)], serving=serving)
    with pytest.raises(dose.TargetsRefused, match=f"is not the parent this build trains, {P_WEIGHTS}"):
        dose.targets_input(tdir, dose.CONFIG)


# The serving dict of the dry verify record (results/r4harvest/bmin-screen-dry/dry-verify.shard0of32.jsonl, 2e6c288),
# as bmin_select copies it into selection.json.
DRY_SERVING = {
    "chat_template_sha256": "ccd62a46e6118c63528730cd3e21a738c142ae390ac10566529f08d321ce7d86", "dtype": "bfloat16",
    "launch_args": {"--default-chat-template-kwargs": {"enable_thinking": False}, "--enable-auto-tool-choice": True,
                    "--enable-prefix-caching": True, "--logprobs-mode": "processed_logprobs", "--max-num-seqs": "256",
                    "--reasoning-parser": "qwen3", "--return-tokens-as-token-ids": True, "--tool-call-parser": "qwen3_xml"},
    "max_model_len": 32768, "sampling_defaults": {"temperature": 1.0, "top_k": 20, "top_p": 0.95},
    "served_model_name": "Qwen/Qwen3.8-27B", "vllm_version": "0.32.0",
    "weights": "Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0"}


def test_the_parent_is_read_from_the_config_the_build_trains_under(tmp_path):
    other = tmp_path / "other.yaml"
    other.write_text(dose.CONFIG.read_text().replace(INPUTS["model_revision"], "1" * 40))
    tdir = write_targets(tmp_path / "t", [target(0)])
    assert dose.parent_weights(dose.CONFIG) == P_WEIGHTS
    with pytest.raises(dose.TargetsRefused, match=f"is not the parent this build trains, {INPUTS['model']}@{'1' * 40}"):
        dose.targets_input(tdir, other)


def test_parent_as_its_own_teacher_is_allowed_on_this_path_only(tmp_path, monkeypatch):
    """Point 4, both directions: r4dose admits its one source only while its own registry (recipe/r4dose-sources.json)
    names it, and no other path admits that source (judge_sft's row check, sft-sources.json, the teachers)."""
    own = json.loads(dose.SOURCES_PATH.read_text())
    # BT-GATE (lead 09:47Z): bmin-self-gated is registered here too, admitted only with --gate-base (test_gate_dose.py)
    assert dose.SOURCES_PATH == RECIPE / "r4dose-sources.json" and sorted(own) == ["_doc", "bmin-self", "bmin-self-gated", "self-replay"]
    sources = json.loads((WORK / "halo_env" / "configs" / "sft-sources.json").read_text())
    assert own["self-replay"] == sources["judge_sft"]["self-replay"]
    assert "bmin-self" not in jr.SOURCES and "bmin-self" not in json.dumps(sources)
    assert "bmin-self-gated" not in jr.SOURCES
    row = expected_row(target(0))
    assert jr.row_problems(row) == [f"source 'bmin-self': one of {list(jr.SOURCES)}"]
    assert jr.row_problems({**row, "source": jr.REPLAY_SOURCE}) == []  # the shape is judge_sft's
    unregistered = tmp_path / "r4dose-sources.json"
    unregistered.write_text(json.dumps({k: v for k, v in own.items() if k != "bmin-self"}))
    monkeypatch.setattr(dose, "SOURCES_PATH", unregistered)
    with pytest.raises(dose.TargetsRefused, match="bmin-self is not registered in r4dose-sources.json"):
        dose.targets_input(write_targets(tmp_path / "t", [target(0)]), dose.CONFIG)


def test_script_rows_enter_only_as_targets(tmp_path):
    """No --scripts: a rows file can't bypass the verdict, hash and parent checks."""
    (tmp_path / "r.jsonl").write_bytes(jr.dumps(clean_replay()))
    (tmp_path / "s.jsonl").write_bytes(jr.dumps([expected_row(target(0))]))
    for cmd in (["measure"], ["build", "--seed", "1", "--out", str(tmp_path / "out")]):
        with pytest.raises(SystemExit) as exc:
            dose.main([*cmd, "--replay", str(tmp_path / "r.jsonl"), "--scripts", str(tmp_path / "s.jsonl")])
        assert exc.value.code == 2
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("plant", ["verdict", "serving", "reply"])
def test_the_command_line_refuses_targets_before_loading_halo(plant, tmp_path, capsys, monkeypatch):
    rows, selection = [target(0), target(1)], {}
    if plant == "verdict":
        selection = {"verdict": "PASS"}
    elif plant == "serving":
        selection = {"serving": {"weights": f"{INPUTS['model']}@{'0' * 40}"}}
    else:
        rows[1]["reply_sha256"] = sha("another reply")
    tdir = write_targets(tmp_path / "t", rows, **selection)
    (tmp_path / "r.jsonl").write_bytes(jr.dumps(clean_replay()))
    monkeypatch.setitem(sys.modules, "halo_text", None)  # importing Halo's text path would fail: it is never reached
    for cmd in (["measure"], ["build", "--seed", "1", "--out", str(tmp_path / "out")]):
        assert dose.main([*cmd, "--replay", str(tmp_path / "r.jsonl"), "--targets", str(tdir)]) == 1
        assert "refused" in json.loads(capsys.readouterr().out.splitlines()[-1])
    assert not (tmp_path / "out").exists()


# ---- the script order: family round-robin (lead's ruling from R24) -------------------------------------------------
# Repeatedly take the remaining row that minimizes (family_used[family_id], h(row)), h the seeded priority key; then
# family_used[family_id] += 1. choose_k takes a prefix of that order, so a lower dose is always a prefix of a higher one.


def greedy_order(ids: list[str], family: dict[str, str], seed: int) -> list[str]:
    """The rule as the lead stated it, step by step (the test's own reading, not the module's)."""
    used: dict[str, int] = {}
    left, out = list(ids), []
    while left:
        best = min(left, key=lambda i: (used.get(family[i], 0), dose.priority(i, seed)))
        left.remove(best)
        out.append(best)
        used[family[best]] = used.get(family[best], 0) + 1
    return out


def family_rows(sizes: dict[str, int]) -> tuple[list[dict], dict[str, str]]:
    rows, family, n = [], {}, 0
    for fam, k in sizes.items():
        for _ in range(k):
            r = expected_row(target(n, family=fam))
            rows.append(r)
            family[r["id"]] = fam
            n += 1
    return rows, family


SIZES = {"gen.test.a__v1": 6, "gen.test.b__v1": 2, "gen.test.c__v1": 2}


def test_the_order_is_the_family_round_robin_the_ruling_states():
    rows, family = family_rows(SIZES)
    ids = [r["id"] for r in rows]
    for seed in range(1, 6):
        got = [r["id"] for r in dose.script_order(rows, seed, family)]
        assert got == greedy_order(ids, family, seed)


def test_a_family_the_hash_order_repeats_is_spread():
    rows, family = family_rows(SIZES)
    for seed in range(1, 50):  # a seed whose plain hash order repeats a family among its first three rows
        plain = sorted((r["id"] for r in rows), key=lambda i: dose.priority(i, seed))
        if len({family[i] for i in plain[:3]}) < 3:
            break
    else:
        pytest.fail("no seed in 1..49 repeats a family in the hash order's first three")
    got = [r["id"] for r in dose.script_order(rows, seed, family)]
    assert {family[i] for i in got[:3]} == set(SIZES)  # one of each family first
    assert {family[i] for i in got[3:6]} == set(SIZES)  # then one of each again
    assert [family[i] for i in got[6:]] == ["gen.test.a__v1"] * 4  # only a is left
    within = [i for i in got if family[i] == "gen.test.a__v1"]
    assert within == sorted(within, key=lambda i: dose.priority(i, seed))  # a family's rows keep their hash order


def test_the_order_is_deterministic_by_seed():
    rows, family = family_rows(SIZES)
    one = [r["id"] for r in dose.script_order(rows, 1, family)]
    assert one == [r["id"] for r in dose.script_order(list(reversed(rows)), 1, family)]  # input order doesn't matter
    assert any(one != [r["id"] for r in dose.script_order(rows, s, family)] for s in range(2, 6))


def test_a_lower_dose_is_a_prefix_of_a_higher_one():
    rows, family = family_rows(SIZES)
    order = [r["id"] for r in dose.script_order(rows, 1, family)]
    prompt = {i: i[len("bmin/"):].rsplit("#", 1)[0] for i in order}
    counts = {i: 10 + 7 * n % 13 for n, i in enumerate(order)}
    kept25, _ = dose.dose_pick(order, counts, 120, 0.25, prompt, set())
    kept40, _ = dose.dose_pick(order, counts, 120, 0.40, prompt, set())
    assert 0 < len(kept25) < len(kept40) and kept40[:len(kept25)] == kept25


# ---- the all-pass cap, rechecked after the dose cut (lead 12-02, a review finding on item 5) -------------------------
# bmin_select keeps 4A <= N over the targets it writes (A all-pass prompts among N). choose_k's prefix ignores all-pass
# status, so the dosed set is rechecked: surplus all-pass prompts are dropped in bmin_select's order (highest
# sha256("bmin-allpass-v1|<prompt id>") first), then non-all-pass prompts refill in choose_k's order within the dose.


def cap_rank(pid: str) -> str:
    return hashlib.sha256(f"bmin-allpass-v1|{pid}".encode()).hexdigest()


def pid(i: int) -> str:
    return f"{FAMILY}/{1000 + i}"


def pick(n: int, all_pass: set[int], budget: int, seed: int = 1):
    """dose_pick on n unit-cost scripts (row i is prompt i) with a whole-file budget of ``budget`` scripts."""
    rows = [expected_row(target(i)) for i in range(n)]
    order = [r["id"] for r in sorted(rows, key=lambda r: dose.priority(r["id"], seed))]
    prompt = {r["id"]: r["id"][len("bmin/"):].rsplit("#", 1)[0] for r in rows}
    counts = {i: 1 for i in order}
    replay = 3 * budget  # budget/(budget+replay) = 0.25 exactly
    kept, info = dose.dose_pick(order, counts, replay, 0.25, prompt, {pid(i) for i in all_pass})
    return order, prompt, kept, info


def test_a_dosed_prefix_under_the_cap_is_unchanged():
    order, prompt, kept, info = pick(20, all_pass=set(), budget=8)
    assert kept == order[:8]
    assert info == {"rule": dose.ALL_PASS_RULE, "all_pass_in_selection": 0, "before": {"A": 0, "N": 8},
                    "after": {"A": 0, "N": 8}, "dropped": [], "refilled": []}
    # all-pass prompts that keep 4A <= N in the prefix stay too
    order, prompt, _, _ = pick(20, all_pass=set(), budget=8)
    first = [int(prompt[i].rsplit("/", 1)[1]) - 1000 for i in order[:8]]
    _, _, kept, info = pick(20, all_pass={first[0], first[5]}, budget=8)
    assert kept == order[:8] and info["before"] == info["after"] == {"A": 2, "N": 8} and info["dropped"] == []


def test_a_dosed_prefix_that_breaks_the_cap_is_fixed_in_the_registered_orders():
    order, prompt, _, _ = pick(20, all_pass=set(), budget=8)
    idx = lambda rid: int(prompt[rid].rsplit("/", 1)[1]) - 1000  # noqa: E731
    planted = {idx(order[j]) for j in (0, 2, 4, 6)} | {idx(order[j]) for j in (9, 12)}  # 4 in the prefix, 2 after it
    _, _, kept, info = pick(20, all_pass=planted, budget=8)
    # Expected, from the rule alone: A=4 of N=8 breaks 4A <= N. Drop the prefix's all-pass prompts, highest rank first,
    # until it holds: 3/7 no, 2/6 no, 1/5 yes; three dropped. Refill the next non-all-pass rows in order, skipping
    # all-pass ones (positions 9 and 12), until the budget of 8 is spent again.
    in_prefix = sorted((order[j] for j in (0, 2, 4, 6)), key=lambda rid: cap_rank(prompt[rid]), reverse=True)
    dropped = in_prefix[:3]
    refill = [rid for rid in order[8:] if idx(rid) not in planted][:3]
    assert kept == [rid for rid in order[:8] if rid not in dropped] + refill
    assert info["before"] == {"A": 4, "N": 8} and info["after"] == {"A": 1, "N": 8}
    assert info["dropped"] == [prompt[r] for r in dropped] and info["refilled"] == [prompt[r] for r in refill]
    assert pick(20, all_pass=planted, budget=8)[2:] == (kept, info)  # deterministic
    a = sum(prompt[r] in {pid(i) for i in planted} for r in kept)
    assert 4 * a <= len(kept)


def test_the_refill_stops_at_the_dose_and_never_adds_an_all_pass_prompt():
    order, prompt, _, _ = pick(10, all_pass=set(), budget=4)
    idx = lambda rid: int(prompt[rid].rsplit("/", 1)[1]) - 1000  # noqa: E731
    planted = {idx(r) for r in order[:4]} | {idx(r) for r in order[4:]}  # every prompt all-pass: nothing can refill
    _, _, kept, info = pick(10, all_pass=planted, budget=4)
    assert kept == [] and info["after"] == {"A": 0, "N": 0} and info["refilled"] == []
    assert len(info["dropped"]) == 4


def test_the_refill_ends_at_the_first_script_that_does_not_fit():
    """As in choose_k, a cheaper script later in the order never jumps the queue."""
    rows = [expected_row(target(i)) for i in range(10)]
    order = [r["id"] for r in sorted(rows, key=lambda r: dose.priority(r["id"], 1))]
    prompt = {r["id"]: r["id"][len("bmin/"):].rsplit("#", 1)[0] for r in rows}
    counts = {i: 10 for i in order}
    counts[order[4]] = 1000  # the first refill candidate is too long for the dose; order[5] would fit
    kept, info = dose.dose_pick(order, counts, 120, 0.25, prompt, {prompt[order[0]], prompt[order[1]]})
    # the budget (40/160) keeps 4: A=2 breaks; dropping both leaves 2; order[4] doesn't fit, so the refill stops there
    assert kept == order[2:4] and info["refilled"] == [] and info["after"] == {"A": 0, "N": 2}


# ---- R4BANK: every input refused through r4bank_guard, the one procedure rule (lead 12-02 R4GUARD-B) ----------------

SIBLING = "gen.claims.emergency_help__claim_closed-no_help"  # the lead's planted sibling of a held-out procedure


def planted_target() -> dict:
    """A training row on a held-out procedure's training variant (as a script row would carry it)."""
    return {"id": f"bmin/{SIBLING}/1000#0", "source": "bmin-self", "family_id": SIBLING, "tools": "null",
            "messages": [jr.message("user", "Compose the workflow script."), jr.message("assistant", "```js\n```")]}


def clean_replay() -> list[dict]:
    return [{"id": "replay320/knowledge/000", "source": jr.REPLAY_SOURCE, "tools": "null",
             "messages": [jr.message("user", "What is 2+2?"), jr.message("assistant", "4")]}]


def clean_scripts(n: int) -> list[dict]:
    return [expected_row(target(i)) for i in range(n)]


# ---- post-OK (lead 12-02): next_script, the default config, the record of every removal, the superset refusal ------


def replay_rows(n: int) -> list[dict]:
    return [{**clean_replay()[0], "id": f"replay320/knowledge/{j:03d}"} for j in range(n)]


def capped_fixture(tmp_path: Path, ap_at: tuple[int, ...]) -> tuple[Path, list[str]]:
    """16 unit-cost targets in seed-1 order; the prompts at ``ap_at`` (positions in that order) retained all-pass."""
    rows = [target(i) for i in range(16)]
    order = sorted((expected_row(t)["id"] for t in rows), key=lambda i: dose.priority(i, 1))
    return write_targets(tmp_path / "t", rows, all_pass=tuple(prompt_id(order[j]) for j in ap_at)), order


def prompt_id(rid: str) -> str:
    return rid[len("bmin/"):].rsplit("#", 1)[0]


def next_dose_by_steps(order, counts, replay, max_share, prompt, all_pass) -> dict | None:
    """The oracle (a review's property, 12-02, with exact steps): raise the whole-file budget one trained token at a
    time, rerunning dose_pick, until its kept set changes; what the dose there adds and removes."""
    kept, _ = dose.dose_pick(order, counts, replay, max_share, prompt, all_pass)
    for t in range(1, sum(counts.values()) + 1):
        if t / (t + replay) <= max_share:
            continue
        kept2, _ = dose.dose_pick(order, counts, replay, t / (t + replay), prompt, all_pass)
        if set(kept2) != set(kept):
            return {"dose": t / (t + replay), "added": [i for i in kept2 if i not in set(kept)],
                    "removed": [i for i in kept if i not in set(kept2)], "scripts": len(kept2),
                    "trained": sum(counts[i] for i in kept2)}
    return None


def lane_a_case(rng):
    """One case of the review's generator (12-02 next.py), the all-pass trim made deterministic."""
    nf, n, seed = rng.randint(1, 12), rng.randint(4, 60), rng.randint(0, 50)
    rows = [{"id": f"bmin/gen.a.f{rng.randrange(nf)}/{1000 + i}#{rng.randrange(4)}"} for i in range(n)]
    order = [r["id"] for r in dose.script_order(rows, seed, {r["id"]: r["id"].split("/")[1] for r in rows})]
    prompt = {i: prompt_id(i) for i in order}
    ap = sorted({prompt[i] for i in order if rng.random() < rng.choice([.1, .25, .5])})
    while 4 * len(ap) > n:
        ap.pop()
    counts = {i: rng.randint(50, 400) for i in order}
    return order, counts, rng.randint(500, 6000), prompt, set(ap)


def test_next_script_is_what_the_next_larger_dose_changes():
    """next_dose is the dose(s') pick at the smallest s' > s where the kept set changes, found by building, never
    predicted: on the review's generator it agrees with the token-by-token oracle in every case, including the ones where
    the larger dose readmits a capped all-pass prompt or removes a row."""
    import random

    rng, seen = random.Random(11), {"readmits": 0, "removes": 0, "cases": 0}
    for _ in range(400):
        order, counts, replay, prompt, ap = lane_a_case(rng)
        want = next_dose_by_steps(order, counts, replay, 0.25, prompt, ap)
        assert dose.next_dose(order, counts, replay, 0.25, prompt, ap) == want
        if want:
            seen["cases"] += 1
            seen["removes"] += bool(want["removed"])
            seen["readmits"] += any(prompt[i] in ap for i in want["added"])
    assert seen["cases"] > 300 and seen["removes"] > 0 and seen["readmits"] > 0  # the hard cases are in the sample


def test_no_larger_dose_changes_a_pick_that_keeps_every_script():
    order = A_ORDER[:3]
    assert dose.next_dose(order, {i: 10 for i in order}, 1000, 0.25, {i: prompt_id(i) for i in order}, set()) is None


A_ORDER = [f"bmin/gen.t.f{i}/{1340 + i}#0" for i in range(12)]  # a review's counterexample (12-02)


def test_lane_as_counterexample_a_higher_dose_can_displace_a_lower_doses_row():
    prompt = {i: prompt_id(i) for i in A_ORDER}
    counts = {i: 100 for i in A_ORDER}
    all_pass = {prompt[A_ORDER[j]] for j in (0, 7, 8)}
    kept25, info25 = dose.dose_pick(A_ORDER, counts, 1600, 0.25, prompt, all_pass)
    kept40, info40 = dose.dose_pick(A_ORDER, counts, 1600, 0.40, prompt, all_pass)
    assert kept25 == A_ORDER[0:5] and info25["dropped"] == []  # 500/2100 fits, 600/2200 doesn't; A=1 of 5 holds
    assert info40["dropped"] == [prompt[A_ORDER[0]]] and kept40 == A_ORDER[1:11]  # A=3 of 10 breaks; 10 refills
    assert dose.displaced(kept25, kept40) == ["bmin/gen.t.f0/1340#0"]
    assert dose.displaced(kept25, kept25 + ["x"]) == [] and dose.displaced([], kept40) == []


def superset_base(tmp_path: Path, monkeypatch, tdir: Path, k: int, *, edit=None) -> Path:
    """A 0.25 build of ``tdir`` keeping the first ``k`` (its r4dose.json), optionally edited."""
    offline_build(monkeypatch, tmp_path, tdir, replay_rows(24), k=k, out="base")
    path = tmp_path / "base" / "r4dose.json"
    if edit:
        record = json.loads(path.read_text())
        edit(record)
        path.write_text(json.dumps(record))
    return path


@pytest.mark.parametrize("plant", ["missing"])
def test_a_quarter_build_that_is_not_comparable_is_refused(plant, tmp_path, monkeypatch):
    tdir, order = capped_fixture(tmp_path, ())
    edits = {"seed": lambda r: r.update(seed=2), "replay": lambda r: r["replay"].update(sha256="0" * 64),
             "targets": lambda r: r["scripts_in"].update(sha256="0" * 64),
             "rows-sha": lambda r: r["scripts_kept"].update(sha256="0" * 64),
             "not-lower": lambda r: r.update(max_share=0.40), "not-the-quarter": lambda r: r.update(max_share=0.2),
             "unknown-row": lambda r: r["scripts_kept"].update(ids=r["scripts_kept"]["ids"] + ["bmin/x/1#0"])}
    if plant == "missing":
        with pytest.raises(dose.DoseRefused, match="--superset-of"):
            offline_build(monkeypatch, tmp_path, tdir, replay_rows(24), k=6, max_share=0.40)
    else:
        base = superset_base(tmp_path, monkeypatch, tdir, 3, edit=edits[plant])
        with pytest.raises(dose.DoseRefused, match="superset"):
            offline_build(monkeypatch, tmp_path, tdir, replay_rows(24), k=6, max_share=0.40, superset_of=base)
    assert not (tmp_path / "out").exists()


# ---- R5BANK (lead 12-03, after R5GUARD-WIRE): the dose builder refuses what halo_env.r5bank_guard refuses -----------
# Expected results are the lead's order: a row with an R5 bank seed or pool seed, or sharing bank judged text, is
# refused (on either input and on the built file); a bank that cannot be read as committed refuses; a clean build
# records an all-zeros r5bank_guard gate.

R5_BANK_SEED = 1_440_000  # block 440, offset 0: an R5-BANK prompt seed (r4bank's rule passes it: its blocks are 430-433)
R5_POOL_SEED = 10**9 + R5_BANK_SEED * 64 + 1  # the first seed of its unseen pool


def r5_bank_text() -> str:
    """The longest judged label text of the first R5 bank item's worlds, as the bank serves it."""
    from halo_env import r5bank_guard, r5bank_worlds

    item = r5bank_guard.load_items()[0]
    family = r5bank_worlds.bank.get(item["family_id"])
    return max((label["text"] for s in (item["prompt_seed"], *item["unseen_seeds"]) for label in family.sample(s).labels), key=len)


