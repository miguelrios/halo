"""The recipe's three stage orders, run end to end on CPU with stub trainers: every stage reads what the stage before it
wrote. ``judge`` is the base regenerating the general replay completions through vLLM, the judge-answer SFT from the
base, and its merge. ``grpo-judge`` puts env GRPO from the base first (its fields from a card), merges it, and uses
that merge as the parent of the same three stages. ``sft-grpo`` is rung-1 SFT, its merge, then env GRPO from it.

    HALO_ROOT=<Halo checkout at the pinned commit> python -m pytest -q recipe/tests/test_recipe_order.py

The trainers, the merge script, the gates and the vLLM server are stubs. Each stub writes what its real counterpart
leaves on disk: an env GRPO checkpoint also holds optimizer shards and prefetch state, and an adapter records the base
it trained on. Nothing here measures model quality.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest
import yaml

RECIPE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import recipe_load  # noqa: E402  (recipe's judge_rows bound while a recipe module imports)
WORK = RECIPE.parent
OUT = RECIPE / "qwen3.8-27b"
HALO_ROOT = os.environ.get("HALO_ROOT")

pytestmark = pytest.mark.skipif(not HALO_ROOT, reason="set HALO_ROOT to a Halo checkout at the pinned commit")

# The orders as the lead named them (12-02, updated after the rung-2 verdict), written out here rather than read from
# run_stage.ORDERS, so a missing or reordered stage fails: (stage, arguments, the model the vLLM server serves during
# it; None for no server).
EXPECTED = {
    # the CW rebuild from the stock base: r4_sft.yaml, then its update-18 adapter merged onto the hub base
    "cw": [("r4_sft", (), None), ("merge", ("--of", "r4_sft"), None)],
    # PROPOSED (review 1810a): BRIER-ANCHOR-4 from the stock base, each stage on the previous stage's local merge
    "ba4": [("dose3_sft", (), None), ("merge", ("--of", "dose3_sft"), None), ("brier_fit", (), None),
            ("merge", ("--of", "brier_fit"), None)],
    # the judge SFT trains on the shipped REPLAY-280 rows: nothing is sampled on the box (lead, 12-02)
    "judge": [("judge_sft", (), None), ("merge", ("--of", "judge_sft"), None)],
    "replay-check": [("self_replay", (), "base")],
    "grpo-judge": [("data", (), None), ("env_grpo", ("--init", "base", "--card", "$GRPO_CARD"), "base"),
                   ("merge", ("--of", "env_grpo"), None), ("self_replay", ("--parent", "grpo"), "merged-grpo"),
                   ("judge_sft", ("--parent", "grpo"), None), ("merge", ("--of", "judge_sft", "--parent", "grpo"), None)],
    "sft-grpo": [("data", (), None), ("sft", (), None), ("merge", (), None), ("env_grpo", (), "merged")],
    # VALID-JEV-3 from the stock base: stage 1 (DOSE3 v3.2, last assistant only), its merge, the JEV-3c fit, its merge
    "valid-jev3": [("vj3_sft", (), None), ("merge", ("--of", "vj3_sft"), None), ("vj3_fit", (), None),
                   ("merge", ("--of", "vj3_fit"), None)],
    # RFT-1: VALID-JEV-3's stages on RFT-1's rows
    "rft1": [("rft1_sft", (), None), ("merge", ("--of", "rft1_sft"), None), ("rft1_fit", (), None),
             ("merge", ("--of", "rft1_fit"), None)],
    # SOUP-2: RFT-1's stage 1, RFT-1's fit at seeds 42..46 each with its fold, then the uniform soup
    "soup2": [("rft1_sft", (), None), ("merge", ("--of", "rft1_sft"), None),
              ("soup2_fit_s42", (), None), ("merge", ("--of", "soup2_fit_s42"), None),
              ("soup2_fit_s43", (), None), ("merge", ("--of", "soup2_fit_s43"), None),
              ("soup2_fit_s44", (), None), ("merge", ("--of", "soup2_fit_s44"), None),
              ("soup2_fit_s45", (), None), ("merge", ("--of", "soup2_fit_s45"), None),
              ("soup2_fit_s46", (), None), ("merge", ("--of", "soup2_fit_s46"), None),
              ("soup2_merge", (), None)],
}
# grpo-judge stays an order but refuses at its first sampled stage: no pinned static replay set exists for a GRPO merge
GRPO_REFUSED = "no pinned static replay set"
STATIC = "recipe/qwen3.8-27b/data"
SEP = "\u2028"  # a line separator inside a JSON string: str.splitlines() splits on it, a JSONL file does not
# A card's env GRPO fields; test values, chosen to be none of env_grpo.yaml's (a card names its own run).
CARD_FIELDS = {"max_steps": 6, "learning_rate": 1.5e-6, "lr_scheduler_type": "linear", "warmup_steps": 1, "save_steps": 4}
MODEL = "Qwen/Qwen3.8-27B"
# CW's training record, as literals (results/bakeoff/Qwen-Qwen3.8-27B/rung4-dose/sft_r4__20261203-025104-rung4-dose-
# Qwen3.8-27B.json): 18 optimizer updates, an adapter kept at 10 and 18, the update-18 adapter's sha256, and the per-step
# loss; the merge record's digest of CW's merged files (CW_WEIGHTS).
CW_UPDATES, CW_CHECKPOINTS = 18, [10, 18]
CW_ADAPTER = "75c01616612346d7180aef4422aa2bf521448a463052d3daf7c9bdeb7086aa43"
CW_DIGEST = "697d2e41a9cb088f07fa1f90e6f70de5d5c8440ee8d1a0ef796bb947addff759"
CW_LOSS = [0.2337, 0.2597, 0.3114, 0.2764, 0.1844, 0.129, 0.2288, 0.2438, 0.08772, 0.1637, 0.1489, 0.1894, 0.1673, 0.2229,
           0.1713, 0.1866, 0.2257, 0.2491]
R4_ROWS = "recipe/qwen3.8-27b/data/r4-dose/messages.jsonl"
WEATHER = [{"type": "function", "function": {"name": "get_weather", "description": "The weather in a city.",
                                             "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
# The call the stub server makes on a tool prompt, as vLLM's parser returns it (a random id, no content).
CALL = {"id": "chatcmpl-tool-5f1e", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
STORED_CALL = [{"id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture()
def stage():
    return recipe_load.load("run_stage_order", RECIPE / "run_stage.py")


class Box:
    """A checkout, a scratch volume, stub trainers and a stub vLLM server, wired into a fresh run_stage module."""

    def __init__(self, stage, tmp_path: Path, monkeypatch, pin: bool = True):
        self.stage, self.mp = stage, monkeypatch
        self.ws, self.scratch = tmp_path / "ws", tmp_path / "scratch"
        shutil.copytree(OUT, self.ws / "recipe" / "qwen3.8-27b")
        self.cfg = {name: yaml.safe_load((OUT / f"{name}.yaml").read_text()) for name in ("sft", "env_grpo", "judge_sft")}
        self.inputs = copy.deepcopy(stage.INPUTS)
        self.snap = f"/hub/models--Qwen--Qwen3.8-27B/snapshots/{self.inputs['model_revision']}"
        self.pinning = False  # pin() sets it: the freeze then pins the combined judge_sft file before judge_sft runs
        if pin:
            self.pin()
        self.card = tmp_path / "card.json"
        self.card.write_text(json.dumps({"fields": CARD_FIELDS}))
        monkeypatch.setattr(stage, "ROOT", self.ws)
        monkeypatch.setattr(stage, "RECIPE", self.ws / "recipe" / "qwen3.8-27b")
        monkeypatch.setattr(stage, "INPUTS", self.inputs)
        monkeypatch.setattr(stage, "check_code", lambda roots: [])
        monkeypatch.setattr(stage, "check_data", lambda root, which=None: [])  # the data pins have their own tests
        monkeypatch.setenv("HALO_SCRATCH", str(self.scratch))
        monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
        monkeypatch.syspath_prepend(HALO_ROOT)  # judge_sft loads its datasets with Halo's loader
        monkeypatch.delenv("VLLM_PORT", raising=False)
        monkeypatch.setattr(stage.subprocess, "run", self.run)
        monkeypatch.setattr(stage.urllib.request, "urlopen", self.urlopen)
        self.serving = None  # the model the stub server serves: None (down), "base" or a merge's directory name
        self.calls, self.requests, self.trained = [], [], []

    def pin(self) -> None:
        """Pins the judge rows and the replay prompts to files written here, as the rung-3 freeze will."""
        judge = self.ws / self.inputs["judge_rows"]["path"]
        judge.parent.mkdir(parents=True, exist_ok=True)  # the copied tree ships data/
        judge.write_text("".join(json.dumps(judge_row(f"j{i}")) + "\n" for i in range(8)))
        prompts = self.ws / self.inputs["replay_prompts"]["path"]
        prompts.parent.mkdir(parents=True, exist_ok=True)
        # replay320's prompt shape: an id, metadata, one user turn, the tools as a list
        rows = [{"id": "if-0", "stratum": "instruction_following", "messages": [{"role": "user", "content": "say hi"}]},
                {"id": "tool-0", "stratum": "tool_use/call", "messages": [{"role": "user", "content": "weather in Paris?"}],
                 "tools": WEATHER},
                {"id": "tool-1", "stratum": "tool_use/abstention",
                 "messages": [{"role": "user", "content": "ABSTAIN: book a flight"}], "tools": WEATHER},
                {"id": "know-0", "stratum": "knowledge", "messages": [{"role": "user", "content": "LONG essay"}]}]
        prompts.write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.inputs["judge_rows"].update(sha256=sha256(judge), rows=8)
        # every other pin as committed, but the per-stratum limit: each stratum here has one prompt, so any drop is 100%
        self.inputs["replay_prompts"].update(sha256=sha256(prompts), rows=4,
                                             drop_limits={"total": 14, "stratum_fraction": 1.0})
        self.static_replay(rows)
        self.pinning = True

    def static_replay(self, prompts: list[dict]) -> None:
        """The shipped replay rows and their generation record, pinned in inputs.json as the recipe ships REPLAY-280."""
        jr = self.stage.judge_rows
        choices = {"if-0": {"finish_reason": "stop", "message": {"content": "static reply"}},
                   "tool-0": {"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [CALL]}},
                   "tool-1": {"finish_reason": "stop", "message": {"content": "static reply"}}}
        rows = [jr.reply_row(p, choices[p["id"]]) for p in prompts if p["id"] in choices]
        spec = self.inputs["replay_rows"]
        path, record = self.ws / spec["path"], self.ws / spec["record"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(jr.dumps(rows))
        record.write_text(json.dumps({"parent": "base", "model": MODEL, "revision": self.inputs["model_revision"],
                                      "prompts_sha256": self.inputs["replay_prompts"]["sha256"],
                                      "finish_reasons": {"stop": 2, "tool_calls": 1}, "dropped_truncated": [],
                                      "dropped_parse": [], "rows": 3, "rows_sha256": sha256(path)}))
        spec.update(sha256=sha256(path), rows=3, record_sha256=sha256(record))

    def root_of(self, serving: str) -> str:
        return MODEL if serving == "base" else str(self.scratch / "qwen3.8-27b" / serving)

    # --- stub vLLM server --------------------------------------------------------------------------------------------
    def urlopen(self, req, timeout=None):
        if self.serving is None:
            raise urllib.error.URLError("connection refused")
        url = req if isinstance(req, str) else req.full_url
        if url.endswith("/v1/models"):
            body = {"data": [{"id": MODEL, "root": self.root_of(self.serving)}]}
        else:
            sent = json.loads(req.data)
            self.requests.append((self.serving, sent))
            text = sent["messages"][-1]["content"]
            reply = {"role": "assistant", "content": f"reply by {self.root_of(self.serving)}", "tool_calls": [],
                     "reasoning_content": None}
            finish = "length" if "LONG" in text else "stop"
            if sent.get("tools") and "ABSTAIN" not in text:
                reply, finish = {**reply, "content": None, "tool_calls": [CALL]}, "tool_calls"
            body = {"choices": [{"finish_reason": finish, "message": reply}]}
        return type("R", (), {"read": lambda self_: json.dumps(body).encode()})()

    # --- stub trainers, merge script and gates ------------------------------------------------------------------------
    def adapter(self, ckpt: Path, base: str, grpo: bool) -> None:
        ckpt.mkdir(parents=True)
        (ckpt / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": base, "r": 64, "lora_alpha": 128}))
        (ckpt / "adapter_model.safetensors").write_bytes(ckpt.name.encode())  # which checkpoint a copy came from
        state = ["trainer_state.json", "scheduler.pt", "rng_state_0.pth"]
        if grpo:  # what a Halo env GRPO checkpoint holds beside the adapter (Lambda r3's ENV_GRPO_CKPT listing)
            state += ["optimizer_shard_0.pt", "optimizer_meta.pt", "prefetch_pending-0.pt"]
        else:
            state += ["optimizer.pt"]
        for name in state:
            (ckpt / name).write_bytes(b"s")

    def run(self, cmd, *a, **k):
        self.calls.append(list(cmd))
        done = lambda out="": subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")  # noqa: E731
        if cmd[:2] == [sys.executable, "-c"]:
            return done(self.snap + "\n")
        sets = {c.split("=", 1)[0][2:]: c.split("=", 1)[1] for c in cmd if c.startswith("--") and "=" in c}
        if cmd[:3] == ["halo", "launch", "sft"]:
            cfg = yaml.safe_load((self.ws / cmd[3]).read_text())
            base = sets.get("model_name_or_path", self.snap)
            self.trained.append((cmd[3], base, cfg["dataset"]))
            if cfg.get("save_strategy") == "steps":  # r4_sft.yaml: every save_steps and the last, over CW's 18 updates
                for step in sorted({*range(cfg["save_steps"], CW_UPDATES + 1, cfg["save_steps"]), CW_UPDATES}):
                    ckpt = self.ws / cfg["output_dir"] / f"checkpoint-{step}"
                    self.adapter(ckpt, base, grpo=False)
                    # HF's trainer state: one logged loss per update (here CW's, shifted by 0.01), then the run summary
                    logs = [{"step": i, "loss": round(CW_LOSS[i - 1] + 0.01, 5)} for i in range(1, step + 1)]
                    (ckpt / "trainer_state.json").write_text(json.dumps(
                        {"global_step": step, "log_history": [*logs, {"step": step, "train_loss": 0.2}]}))
            else:
                for epoch in range(1, cfg["num_train_epochs"] + 1):
                    self.adapter(self.ws / cfg["output_dir"] / f"checkpoint-{epoch * 5}", base, grpo=False)
        elif cmd[:1] == ["torchrun"]:
            config = next(c for c in cmd if c.endswith(".yaml"))
            cfg = {**yaml.safe_load((self.ws / config).read_text()),  # Halo applies --key=value over the file
                   **{k: yaml.safe_load(v) for k, v in sets.items() if k != "model_name_or_path"}}
            base = sets.get("model_name_or_path", self.snap)
            assert self.serving is not None and self.root_of(self.serving) == (base if base != self.snap else MODEL)
            self.trained.append((config, base, cfg["dataset"]))
            # every save_steps, and the last step (HF Trainer saves at the end under a save strategy)
            for step in sorted({*range(cfg["save_steps"], cfg["max_steps"] + 1, cfg["save_steps"]), cfg["max_steps"]}):
                self.adapter(self.ws / cfg["output_dir"] / f"checkpoint-{step}", base, grpo=True)
        elif "scripts/after_training/merge_peft_adapters.py" in cmd:
            adapter, out = Path(cmd[cmd.index("--adapter_dir") + 1]), Path(cmd[cmd.index("--output_dir") + 1])
            out.mkdir(parents=True)
            folded = json.loads((adapter / "adapter_config.json").read_text())["base_model_name_or_path"]
            (out / "config.json").write_text(json.dumps({"folded_onto": folded, "files": sorted(p.name for p in adapter.iterdir())}))
        return done()

    def step(self, stage: str, args=(), serving=None) -> int:
        self.serving = serving
        replay = self.ws / self.inputs["replay_rows"]["path"]
        if stage == "judge_sft" and self.pinning and replay.is_file():  # as the freeze pins the shipped rows' combine
            data = self.stage.judge_rows.combine(replay.read_bytes(), (self.ws / self.inputs["judge_rows"]["path"]).read_bytes())
            self.inputs["judge_sft_data"].update(sha256=hashlib.sha256(data).hexdigest(), rows=data.count(b"\n"))
        return self.stage.main([stage, *(str(self.card) if a == "$GRPO_CARD" else a for a in args)])

    def merged(self, name: str) -> dict:
        return json.loads((self.scratch / "qwen3.8-27b" / name / "config.json").read_text())

    def after(self, script: str, sub: str | None = None) -> list[list[str]]:
        return [c for c in self.calls if script in c and (sub is None or sub in c)]

    def body(self, text: str) -> dict:
        """The request the replay sent for the prompt whose user turn starts with ``text`` (requests run concurrently)."""
        return next(b for _, b in self.requests if b["messages"][-1]["content"].startswith(text))


def message(role: str, content: str, tool_calls=None) -> dict:
    return {"role": role, "content": content, "thinking": None, "tool_calls": tool_calls, "tool_call_id": None}


def judge_row(rid: str, answer: str = "A") -> dict:
    """A judge row in recipe/judge_sft_row.schema.json's shape."""
    return {"id": rid, "source": "oracle-label", "messages": [message("system", "Answer with one letter."),
                                                              message("user", "Which? A or B"), message("assistant", answer)],
            "tools": "null"}


def check_replay_requests(stage, box) -> None:
    """Every replay request is general_check's served request for the base: the pinned decoding, thinking off, the
    per-request seed from the row id at the run seed, the tools only where the prompt offers them."""
    pins = box.inputs["replay_prompts"]
    assert len(box.requests) == 4
    for text, rid, tools in (("say hi", "if-0", None), ("weather", "tool-0", WEATHER), ("ABSTAIN", "tool-1", WEATHER),
                             ("LONG", "know-0", None)):
        body = box.body(text)
        want = {"model": MODEL, "messages": [{"role": "user", "content": body["messages"][-1]["content"]}],
                **pins["decoding"], "chat_template_kwargs": {"enable_thinking": False},
                "seed": stage.judge_rows.request_seed(rid, pins["seed"]["run_seed"])}
        assert body == ({**want, "tools": tools} if tools else want), rid


def check_replay_rows(stage, box, by: str) -> list[dict]:
    rows = [json.loads(l) for l in (box.ws / stage.REPLAY_CHECK_ROWS).read_text().split("\n") if l]
    assert [r["id"] for r in rows] == ["if-0", "tool-0", "tool-1"]  # know-0 hit the token limit: dropped, not stored
    assert [r["messages"][-1] for r in rows] == [message("assistant", f"reply by {by}"), message("assistant", "", STORED_CALL),
                                                 message("assistant", f"reply by {by}")]
    assert [r["tools"] for r in rows] == ["null", json.dumps(WEATHER), json.dumps(WEATHER)]
    assert all(stage.judge_rows.row_problems(r) == [] for r in rows)
    record = json.loads(stage.replay_record_path().read_text())
    assert stage.replay_record_path() == box.ws / "checkpoints/qwen3.8-27b/replay-check/replay.json"
    assert (record["dropped_truncated"], record["dropped_parse"], record["tool_call_rows"], record["rows"]) == (["know-0"], [], 1, 3)
    assert record["by_stratum"]["knowledge"] == {"prompts": 1, "truncated": 1, "parse": 0, "rows": 0}
    assert record["finish_reasons"] == {"length": 1, "stop": 2, "tool_calls": 1}
    pins = box.inputs["replay_prompts"]
    assert {k: record[k] for k in ("decoding", "seed", "concurrency", "serve", "on_truncated", "gpu_memory_utilization")} == \
        {k: pins[k] for k in ("decoding", "seed", "concurrency", "serve", "on_truncated", "gpu_memory_utilization")}
    assert record["rows_sha256"] == sha256(box.ws / stage.REPLAY_CHECK_ROWS)
    assert record["schema_sha256"] == sha256(RECIPE / "judge_sft_row.schema.json")
    return rows


def check_judge_sft_file(stage, box) -> None:
    """judge_sft trained on one file: the shipped replay rows, then the judge rows, byte for byte."""
    combined = (box.ws / stage.JUDGE_SFT_ROWS).read_bytes()
    static = box.ws / box.inputs["replay_rows"]["path"]
    assert combined == static.read_bytes() + (box.ws / box.inputs["judge_rows"]["path"]).read_bytes()
    record = json.loads(stage.judge_sft_record_path().read_text())
    assert record["order"] == "replay rows, then judge rows" and record["rows_sha256"] == sha256(box.ws / stage.JUDGE_SFT_ROWS)
    assert (record["replay_rows"]["rows"], record["judge_rows"]["rows"], record["rows"]) == (3, 8, 11)
    assert record["replay_rows"]["path"] == box.inputs["replay_rows"]["path"] and record["replay_rows"]["sha256"] == sha256(static)


def test_the_orders_are_the_chains_the_lead_named(stage):
    assert {name: list(order) for name, order in stage.ORDERS.items()} == {k: [(s, tuple(a), v) for s, a, v in o]
                                                                           for k, o in EXPECTED.items()}


def test_grpo_judge_runs_its_env_grpo_and_merge_then_refuses_at_the_replay(stage, tmp_path, monkeypatch, capsys):
    """grpo-judge stays an order (lead, 12-02) but stops with the reason at its first sampled stage: the replay rows
    would come from the GRPO merge on this box, and no pinned static set exists for them."""
    box = Box(stage, tmp_path, monkeypatch)
    run_until(box, "grpo-judge", "self_replay")
    s = box.scratch / "qwen3.8-27b"

    # env GRPO trained from the base, on the base the server served, with the card's fields and no merge override
    grpo = next(c for c in box.calls if c[:1] == ["torchrun"])
    assert grpo[3:] == ["recipe/qwen3.8-27b/env_grpo.yaml", "--max_steps=6", "--learning_rate=1.5e-06",
                        "--lr_scheduler_type=linear", "--warmup_steps=1", "--save_steps=4"]
    assert box.trained[0][:2] == ("recipe/qwen3.8-27b/env_grpo.yaml", box.snap)
    run = json.loads((box.ws / "checkpoints/qwen3.8-27b/env-grpo/recipe_run.json").read_text())
    assert run["card"]["sha256"] == sha256(box.card) and run["max_steps"] == 6 and run["init"] == "base"

    # its merge took the final checkpoint, without the optimizer, scheduler, prefetch or trainer state, onto the hub base
    first = box.merged("merged-grpo")
    assert first == {"folded_onto": MODEL, "files": ["adapter_config.json", "adapter_model.safetensors"]}
    assert json.loads((s / "adapter-grpo" / "adapter_config.json").read_text())["revision"] == box.inputs["model_revision"]
    assert sorted(p.name for p in (box.ws / "checkpoints/qwen3.8-27b/env-grpo").glob("checkpoint-*")) == ["checkpoint-4", "checkpoint-6"]
    assert (s / "adapter-grpo" / "adapter_model.safetensors").read_bytes() == b"checkpoint-6"  # the card's last step
    assert json.loads((s / "adapter-grpo" / "adapter_config.json").read_text())["base_model_name_or_path"] == MODEL

    for name, args, serving in EXPECTED["grpo-judge"][3:5]:  # self_replay --parent grpo, judge_sft --parent grpo
        with pytest.raises(SystemExit, match=GRPO_REFUSED):
            box.step(name, args, serving)
    with pytest.raises(SystemExit, match=GRPO_REFUSED):
        stage.order_commands("grpo-judge")
    assert not box.requests and len(box.trained) == 1 and not (box.ws / stage.JUDGE_SFT_ROWS).exists()
    done = [json.loads(l) for l in capsys.readouterr().out.splitlines() if l.startswith('{"run_stage"')]
    assert [(d["run_stage"], d.get("of")) for d in done] == [("data", None), ("env_grpo", None), ("merge", "env_grpo")]


def test_sft_grpo_still_runs_end_to_end(stage, tmp_path, monkeypatch):
    box = Box(stage, tmp_path, monkeypatch, pin=False)
    for name, args, serving in EXPECTED["sft-grpo"]:
        assert box.step(name, args, serving) == 0, name
    s = box.scratch / "qwen3.8-27b"
    assert box.trained[0][:2] == ("recipe/qwen3.8-27b/sft.yaml", box.snap)
    assert box.merged("merged") == {"folded_onto": MODEL, "files": ["adapter_config.json", "adapter_model.safetensors"]}
    epochs = box.cfg["sft"]["num_train_epochs"]
    assert json.loads((s / "adapter" / "adapter_config.json").read_text())["base_model_name_or_path"] == MODEL
    merge = box.after("scripts/after_training/merge_peft_adapters.py")[0]
    assert merge[merge.index("--adapter_dir") + 1] == str(s / "adapter")
    assert box.trained[1] == ("recipe/qwen3.8-27b/env_grpo.yaml", str(s / "merged"), box.cfg["env_grpo"]["dataset"])
    assert next(c for c in box.calls if c[:1] == ["torchrun"])[-1] == f"--model_name_or_path={s / 'merged'}"
    assert len(list((box.ws / "checkpoints/qwen3.8-27b/sft").glob("checkpoint-*"))) == epochs
    assert not box.requests and not (s / "merged-grpo").exists()


def grpo_judge_adapters(box) -> None:
    """judge_sft's two epoch checkpoints as a run from the GRPO merge would leave them (judge_sft --parent grpo refuses
    now; the merge stage's handling of that parent is still tested)."""
    for step in (5, 10):
        box.adapter(box.ws / f"checkpoints/qwen3.8-27b/judge-sft/checkpoint-{step}",
                    str(box.scratch / "qwen3.8-27b/merged-grpo"), grpo=False)


def run_until(box, order: str, last: str, args=None) -> None:
    """Runs the order's steps before the first ``last`` step (with ``args``, when given)."""
    for name, a, serving in EXPECTED[order]:
        if name == last and (args is None or tuple(args) == a):
            return
        assert box.step(name, a, serving) == 0, name


def test_judge_runs_end_to_end_from_the_base(stage, tmp_path, monkeypatch, capsys):
    """The primary rung-3 order (rung 2 ineligible, c8f4540): no env GRPO stage, the base is the parent."""
    box = Box(stage, tmp_path, monkeypatch)
    for name, args, serving in EXPECTED["judge"]:
        assert box.step(name, args, serving) == 0, name
    s = box.scratch / "qwen3.8-27b"

    # nothing sampled: no server, no request; the judge SFT trains on the shipped replay rows
    assert not box.requests and not stage.replay_record_path().exists()

    # the judge SFT started from the base (judge_sft.yaml's model, no override), on one file: replay rows, judge rows
    assert box.trained == [("recipe/qwen3.8-27b/judge_sft.yaml", box.snap, [stage.JUDGE_SFT_ROWS])]
    check_judge_sft_file(stage, box)
    assert box.cfg["judge_sft"]["model_name_or_path"] == MODEL
    assert not any(c for c in box.calls if any(a.startswith("--model_name_or_path") for a in c))

    # its merge folded the last epoch's adapter onto the hub base at the pinned revision, gated against the snapshot
    assert box.merged("merged-judge") == {"folded_onto": MODEL, "files": ["adapter_config.json", "adapter_model.safetensors"]}
    adapter = json.loads((s / "adapter-judge" / "adapter_config.json").read_text())
    assert (adapter["base_model_name_or_path"], adapter["revision"]) == (MODEL, box.inputs["model_revision"])
    assert (s / "adapter-judge" / "adapter_model.safetensors").read_bytes() == b"checkpoint-10"
    gates = [c for c in box.calls if str(s / "merged-judge") in c and "merge_peft_adapters.py" not in " ".join(c)]
    assert len(gates) == 4
    for cmd in gates:
        flag = "--base-id" if "logits" in cmd else "--base"
        got = cmd[cmd.index(flag) + 1] if flag in cmd else cmd[2]  # fold_check takes the base first
        assert got == (MODEL if flag == "--base-id" else box.snap), cmd
    assert not (s / "merged-grpo").exists() and not any(c[:1] == ["torchrun"] for c in box.calls)
    done = [json.loads(l) for l in capsys.readouterr().out.splitlines() if l.startswith('{"run_stage"')]
    assert [(d["run_stage"], d.get("of")) for d in done] == [("judge_sft", None), ("merge", "judge_sft")]


def test_judge_sft_never_reads_rows_the_box_sampled(stage, tmp_path, monkeypatch):
    """A replay this box ran (the verify-only check, or an old run's rows at the old path) never reaches training."""
    box = Box(stage, tmp_path, monkeypatch)
    assert box.step("self_replay", serving="base") == 0
    old = box.ws / "checkpoints/qwen3.8-27b/replay/messages.jsonl"
    old.parent.mkdir(parents=True)
    old.write_bytes((box.ws / stage.REPLAY_CHECK_ROWS).read_bytes())
    assert box.step("judge_sft") == 0
    check_judge_sft_file(stage, box)


def test_the_replay_check_samples_into_its_own_files_and_reports_against_the_pinned_record(stage, tmp_path, monkeypatch,
                                                                                         capsys):
    """self_replay is verify-only: its rows and record go under replay-check/, the shipped files don't change, and it
    reports its rows, drops and finish reasons beside the pinned record's. Sampling isn't byte-reproducible, so a
    different file is reported, not refused."""
    box = Box(stage, tmp_path, monkeypatch)
    static = box.ws / box.inputs["replay_rows"]["path"]
    before = static.read_bytes()
    for name, args, serving in EXPECTED["replay-check"]:
        assert box.step(name, args, serving) == 0, name
    assert [served for served, _ in box.requests] == ["base"] * 4
    check_replay_requests(stage, box)
    check_replay_rows(stage, box, MODEL)
    assert static.read_bytes() == before and not (box.ws / "checkpoints/qwen3.8-27b/replay/messages.jsonl").exists()
    [out] = [json.loads(l) for l in capsys.readouterr().out.splitlines() if l.startswith('{"run_stage"')]
    assert out["run_stage"] == "self_replay" and out["verify_only"] is True
    assert out["against_pinned"] == {"same_bytes": False, "rows": [3, 3], "dropped_truncated": [1, 0],
                                     "dropped_parse": [0, 0], "finish_reasons": [{"length": 1, "stop": 2, "tool_calls": 1},
                                                                                 {"stop": 2, "tool_calls": 1}]}


@pytest.mark.parametrize("tamper", ["rows", "record", "parent", "model", "revision", "prompts", "record-rows",
                                    "pinned-parent"])
def test_judge_sft_refuses_shipped_replay_rows_off_their_pins(stage, tmp_path, monkeypatch, tamper):
    """The shipped rows must be the pinned file, with the pinned generation record: the base's, from the pinned prompts,
    naming this file. Nothing is written or trained on a refusal."""
    box = Box(stage, tmp_path, monkeypatch)
    spec = box.inputs["replay_rows"]
    path, record = box.ws / spec["path"], box.ws / spec["record"]
    rec = json.loads(record.read_text())
    if tamper == "rows":
        with path.open("a") as f:
            f.write("{}\n")
        match = "inputs.json pins"
    elif tamper == "record":
        record.write_text(record.read_text() + " ")
        match = "record .* inputs.json pins"
    elif tamper == "pinned-parent":  # inputs.json itself says the shipped rows are another parent's (7c4e951)
        spec["parent"] = "grpo"
        match = "replay_rows: parent 'grpo'"
    else:
        rec |= {"parent": {"parent": "grpo"}, "model": {"model": "Qwen/Qwen3.8-9B"}, "revision": {"revision": "1" * 40},
                "prompts": {"prompts_sha256": "0" * 64},
                "record-rows": {"rows_sha256": "0" * 64}}[tamper]
        record.write_text(json.dumps(rec))
        spec["record_sha256"] = sha256(record)
        match = {"parent": "generated by", "model": "generated by", "revision": "generated by", "prompts": "prompts", "record-rows": "names rows"}[tamper]
    with pytest.raises(SystemExit, match=match):
        box.step("judge_sft")
    assert not (box.ws / stage.JUDGE_SFT_ROWS).exists() and not stage.judge_sft_record_path().exists()
    assert not any(c[:3] == ["halo", "launch", "sft"] for c in box.calls)


def test_self_replay_refuses_a_server_serving_another_model(stage, tmp_path, monkeypatch):
    box = Box(stage, tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="not serving"):
        box.step("self_replay", serving="merged-grpo")
    assert not box.requests


@pytest.mark.parametrize("trained_on", ["base", "grpo"])
def test_the_judge_merge_refuses_an_adapter_trained_on_the_other_parent(stage, tmp_path, monkeypatch, trained_on):
    box = Box(stage, tmp_path, monkeypatch)
    if trained_on == "base":
        run_until(box, "judge", "merge", ("--of", "judge_sft"))
    else:  # judge_sft --parent grpo refuses now; an adapter trained on the GRPO merge, as one would be
        run_until(box, "grpo-judge", "self_replay")
        grpo_judge_adapters(box)
    other = ("--parent", "grpo") if trained_on == "base" else ()
    if trained_on == "base":  # a GRPO merge to fold onto, so only the adapter's base is wrong
        (box.scratch / "qwen3.8-27b" / "merged-grpo").mkdir(parents=True)
        (box.scratch / "qwen3.8-27b" / "merged-grpo" / "config.json").write_text("{}")
    with pytest.raises(SystemExit, match="not on the merge it must fold onto" if trained_on == "base" else "is not 'Qwen/Qwen3.8-27B'"):
        box.step("merge", ("--of", "judge_sft", *other))
    assert not (box.scratch / "qwen3.8-27b" / "merged-judge").exists()


def test_the_grpo_parent_stages_refuse_before_the_grpo_merge_exists(stage, tmp_path, monkeypatch):
    box = Box(stage, tmp_path, monkeypatch)
    run_until(box, "grpo-judge", "merge", ("--of", "env_grpo"))
    with pytest.raises(SystemExit, match=GRPO_REFUSED):
        box.step("self_replay", ("--parent", "grpo"), serving="merged-grpo")
    with pytest.raises(SystemExit, match=GRPO_REFUSED):
        box.step("judge_sft", ("--parent", "grpo"))
    box.adapter(box.ws / "checkpoints/qwen3.8-27b/judge-sft/checkpoint-5", str(box.scratch / "qwen3.8-27b/merged-grpo"), grpo=False)
    with pytest.raises(SystemExit, match="no merge at"):
        box.step("merge", ("--of", "judge_sft", "--parent", "grpo"))


def test_the_grpo_merge_refuses_a_run_without_a_card(stage, tmp_path, monkeypatch):
    """env_grpo.yaml holds chain A's smoke numbers; the grpo-judge order's GRPO fields come only from a card."""
    box = Box(stage, tmp_path, monkeypatch)
    run_until(box, "grpo-judge", "env_grpo")
    assert box.step("env_grpo", ("--init", "base"), serving="base") == 0
    with pytest.raises(SystemExit, match="had no --card"):
        box.step("merge", ("--of", "env_grpo"))
    assert not (box.scratch / "qwen3.8-27b" / "merged-grpo").exists()


@pytest.mark.parametrize("card", [{"fields": {k: v for k, v in CARD_FIELDS.items() if k != "learning_rate"}},
                                  {"fields": {**CARD_FIELDS, "output_dir": "elsewhere"}},
                                  {"fields": {**CARD_FIELDS, "save_steps": 0}},
                                  {"fields": {**CARD_FIELDS, "ladder": {"cost_weight": 0}}},
                                  {"max_steps": 6}])
def test_env_grpo_refuses_a_card_missing_a_field_or_naming_the_recipes_paths(stage, tmp_path, monkeypatch, card):
    box = Box(stage, tmp_path, monkeypatch)
    box.card.write_text(json.dumps(card))
    with pytest.raises(SystemExit, match="--card"):
        box.step("env_grpo", ("--init", "base", "--card", "$GRPO_CARD"), serving="base")
    assert not any(c[:1] == ["torchrun"] for c in box.calls)


def test_a_smoke_override_beats_the_cards_steps_and_the_merge_follows_it(stage, tmp_path, monkeypatch):
    box = Box(stage, tmp_path, monkeypatch)
    run_until(box, "grpo-judge", "env_grpo")
    assert box.step("env_grpo", ("--init", "base", "--card", "$GRPO_CARD", "--set", "max_steps=2"), serving="base") == 0
    assert next(c for c in box.calls if c[:1] == ["torchrun"])[-1] == "--max_steps=2"
    assert box.step("merge", ("--of", "env_grpo")) == 0
    assert (box.scratch / "qwen3.8-27b" / "adapter-grpo" / "adapter_model.safetensors").read_bytes() == b"checkpoint-2"


@pytest.mark.parametrize("unset", ["judge_rows", "replay_rows", "replay_prompts", "decoding", "on_truncated", "seed", "serve",
                                   "kwargs"])
def test_the_rung3_stages_refuse_an_unpinned_input(stage, tmp_path, monkeypatch, unset):
    box = Box(stage, tmp_path, monkeypatch)
    spec = box.inputs["replay_prompts"]
    match = {"replay_prompts": "not pinned yet", "decoding": "decoding", "on_truncated": "always dropped",
             "seed": "seed", "serve": "launcher", "kwargs": "chat_template_kwargs"}.get(unset)
    if unset == "decoding":
        spec["decoding"]["temperature"] = None
    elif unset == "on_truncated":  # truncated replies are always dropped: "keep" is not a choice
        spec["on_truncated"] = "keep"
    elif unset == "seed":
        spec["seed"] = {"run_seed": None, "rule": spec["seed"]["rule"]}
    elif unset == "serve":  # the chat template is compose.env's (the launcher's), never a serve pin
        spec["serve"] = [*spec["serve"], "--chat-template", "other.jinja"]
    elif unset == "kwargs":
        spec["chat_template_kwargs"] = {"enable_thinking": True}
    else:
        box.inputs[unset]["sha256"] = None
    if unset in ("judge_rows", "replay_rows"):
        with pytest.raises(SystemExit, match=f"{unset}: not pinned yet"):
            box.step("judge_sft")
        assert not (box.ws / stage.JUDGE_SFT_ROWS).exists()
    else:
        with pytest.raises(SystemExit, match=match):
            box.step("self_replay", serving="base")
        assert not box.requests


REPLAY_280 = f"{STATIC}/replay-280.messages.jsonl"  # the shipped copy of REPLAY-280's rows
REPLAY_280_SHA256 = "b2046acab55e6e97d23594973a2cab3eaba03314a4322513ce4bc0fe6afe84f7"  # REPLAY-280 fb54a1b
# Each shipped copy is also the blob of the commit that made it: the path list names that commit under provenance, and
# the overlay build refuses a copy that is not (fork_tree.provenance); a fork's history holds none of those commits.


def test_the_shipped_inputs_are_their_pins(stage):
    """REPLAY-280's rows and record, the J3-LABELS rows and the replay prompts ship under recipe/; inputs.json pins the
    replay rows (and their record) beside the other two."""
    spec = stage.INPUTS["replay_rows"]
    assert (spec["path"], spec["sha256"], spec["rows"], spec["parent"]) == \
        (f"{STATIC}/replay-280.messages.jsonl", REPLAY_280_SHA256, 280, "base")
    assert (spec["record"], spec["record_sha256"]) == (f"{STATIC}/replay-280.json", sha256(WORK / f"{STATIC}/replay-280.json"))
    judge_rows = (WORK / stage.INPUTS["judge_rows"]["path"]).is_file()  # CW's rung-3 judge rows: held back from the fork
    for name in ("replay_rows", "judge_rows", "replay_prompts"):
        if name != "judge_rows" or judge_rows:
            assert stage.check_pinned(WORK, name) == [], name
    assert stage.static_replay_problems(WORK) == []
    if judge_rows:
        built = stage.judge_rows.combine((WORK / spec["path"]).read_bytes(),
                                         (WORK / stage.INPUTS["judge_rows"]["path"]).read_bytes())
        assert hashlib.sha256(built).hexdigest() == stage.INPUTS["judge_sft_data"]["sha256"]


def test_the_shipped_r4_dose_is_its_pin_and_the_gate_record_for_this_r4_sft_yaml(stage):
    """Rung 4's rows ship under recipe/ (lead 12-02): inputs.json r4_dose_data pins the training file, its r4dose.json
    and scripts.jsonl; r4_sft.yaml trains on that file; the record is the gate for exactly these rows and this yaml
    (the fields bake_train's r4_dose_problems reads), and its script rows are the file's tail."""
    spec = stage.INPUTS["r4_dose_data"]
    assert spec["path"] == f"{STATIC}/r4-dose/messages.jsonl" and stage.check_pinned(WORK, "r4_dose_data") == []
    record_bytes = (WORK / spec["record"]).read_bytes()
    assert hashlib.sha256(record_bytes).hexdigest() == spec["record_sha256"]
    assert sha256(WORK / spec["scripts"]) == spec["scripts_sha256"]
    r4 = yaml.safe_load((OUT / "r4_sft.yaml").read_text())
    assert r4["dataset"] == [spec["path"]]
    dose = json.loads(record_bytes)
    assert dose["config_sha256"] == sha256(OUT / "r4_sft.yaml")
    assert dose["gate"]["kind"] == "r4dose" and dose["gate"]["version"] == 1
    assert dose["gate"]["built"]["sha256"] == dose["built"]["sha256"] == spec["sha256"] and dose["gate"]["built"]["conflicts"] == 0
    assert (dose["targets"]["verdict"], dose["targets"]["parent"]) == ("COMPLETE", f"{MODEL}@{stage.INPUTS['model_revision']}")
    assert dose["max_share"] == 0.25 and dose["seed"] == 0 and dose["measured"]["share"]["train_packed"] <= 0.25
    rows = (WORK / spec["path"]).read_bytes().splitlines(keepends=True)
    scripts = (WORK / spec["scripts"]).read_bytes().splitlines(keepends=True)
    assert len(rows) == spec["rows"] == 280 + len(scripts) and dose["replay"]["rows"] == 280
    assert [json.loads(r)["id"] for r in rows[280:]] == [json.loads(r)["id"] for r in scripts] == dose["scripts_kept"]["ids"]
    assert dose["scripts_kept"]["rows"] == len(scripts) == dose["measured"]["whole_file"]["script"]["rows"]
    assert hashlib.sha256(b"".join(scripts)).hexdigest() == dose["scripts_kept"]["sha256"] == spec["scripts_sha256"]
    assert hashlib.sha256(b"".join(rows[:280])).hexdigest() == stage.INPUTS["replay_rows"]["sha256"]


def test_a_row_holding_a_line_separator_counts_and_reads_as_one_row(stage, tmp_path, monkeypatch):
    """JSONL rows end at "\\n" only. A U+2028 inside a JSON string (json.dumps(ensure_ascii=False) writes it raw) is
    part of its row: the pin's row count, the row checks, the replay prompt reader and judge_sft's record all count it
    once."""
    box = Box(stage, tmp_path, monkeypatch)
    judge = box.ws / box.inputs["judge_rows"]["path"]
    rows = [judge_row(f"j{i}", answer=f"A{SEP}B" if i == 0 else "A") for i in range(8)]
    judge.write_bytes(stage.judge_rows.dumps(rows))
    assert SEP in judge.read_text() and len(judge.read_text().splitlines()) == 9
    box.inputs["judge_rows"].update(sha256=sha256(judge), rows=8)
    assert stage.check_pinned(box.ws, "judge_rows") == []
    assert stage.judge_rows.file_problems(judge, "judge rows") == []
    assert box.step("judge_sft") == 0
    assert json.loads(stage.judge_sft_record_path().read_text())["judge_rows"]["rows"] == 8
    prompts = box.ws / box.inputs["replay_prompts"]["path"]
    lines = prompts.read_text().split("\n")
    first = json.loads(lines[0])
    first["messages"][0]["content"] = f"say{SEP}hi"
    prompts.write_text("\n".join([json.dumps(first, ensure_ascii=False), *lines[1:]]))
    box.inputs["replay_prompts"].update(sha256=sha256(prompts))
    assert stage.check_pinned(box.ws, "replay_prompts") == []
    assert box.step("self_replay", serving="base") == 0
    assert box.body("say")["messages"][-1]["content"] == f"say{SEP}hi"


def test_the_committed_rung3_inputs_are_pinned_or_refused(stage):
    """The replay prompts are pinned to the committed file (REPLAY-PROMPTS 0cd38f3), the judge rows to the
    relabel (J3-LABELS 0d38d0a, never J3ROWS f0526fe7), and the combined training file (PIN 2) to REPLAY-280's rows
    then those judge rows, recomputed here from the two committed files."""
    pins = {"replay_prompts": ("00b8dfde2cca78c523e85f1be9c77725e3049cfec6f52994d237fdd5b82dfeec", 280),
            "judge_rows": ("2cc69b599b1884a2b1d0a64c583a0a04ebd62eeb2c492a727966978d68023e08", 1834),
            "judge_sft_data": ("55021b0cffd438a51fb2f99322b4125e068c8cd2c10761077a950e41ff8fbb1b", 2114)}
    for name, (sha, rows) in pins.items():
        assert (stage.INPUTS[name]["sha256"], stage.INPUTS[name]["rows"]) == (sha, rows)
        if (WORK / stage.INPUTS[name]["path"]).is_file():
            assert stage.check_pinned(WORK, name) == []
    assert stage.INPUTS["judge_rows"]["path"] == f"{STATIC}/judge-rows.jsonl"
    assert stage.INPUTS["replay_prompts"]["path"] == f"{STATIC}/replay-prompts.jsonl"
    replay = WORK / REPLAY_280
    if replay.is_file() and (WORK / stage.INPUTS["judge_rows"]["path"]).is_file():
        assert hashlib.sha256(replay.read_bytes()).hexdigest() == REPLAY_280_SHA256
        built = stage.judge_rows.combine(replay.read_bytes(), (WORK / stage.INPUTS["judge_rows"]["path"]).read_bytes())
        assert (hashlib.sha256(built).hexdigest(), built.count(b"\n")) == pins["judge_sft_data"]


def test_merges_read_each_stage_where_its_config_writes(stage):
    out = {name: yaml.safe_load((OUT / f"{name}.yaml").read_text())["output_dir"]
           for name in ("sft", "env_grpo", "judge_sft", "r4_sft", "dose3_sft")}
    out["brier_fit"] = "checkpoints/qwen3.8-27b/brier-ba4"  # not a Halo trainer's output_dir: brier_local.py --out
    out["vj3_sft"] = yaml.safe_load((OUT / "vj3_sft.yaml").read_text())["output_dir"]
    out["vj3_fit"] = "checkpoints/qwen3.8-27b/vj3-fit"  # brier_local.py --out, as brier_fit's
    out["rft1_sft"] = yaml.safe_load((OUT / "rft1_sft.yaml").read_text())["output_dir"]
    out["rft1_fit"] = "checkpoints/qwen3.8-27b/rft1-fit"
    out.update({f"soup2_fit_s{s}": f"checkpoints/qwen3.8-27b/soup2-fit-s{s}" for s in (42, 43, 44, 45, 46)})
    assert {src: f"checkpoints/qwen3.8-27b/{m['adapters']}" for src, m in stage.MERGES.items()} == out
    assert stage.PARENTS == {"base": None, "grpo": stage.MERGES["env_grpo"]["out"], "cw": "merged-cw",
                             "dose3": "merged-dose3", "vj3_s1": stage.MERGES["vj3_sft"]["out"],
                             "rft1_s1": stage.MERGES["rft1_sft"]["out"]}
    judge = yaml.safe_load((OUT / "judge_sft.yaml").read_text())
    assert judge["dataset"] == [stage.JUDGE_SFT_ROWS]


def test_the_lead_named_numbers_reach_the_configs_and_no_bracket_numbers_do():
    """The judge SFT is LoRA r64/alpha128, lr 3e-5, 2 epochs, ga 2, from the base; env_grpo.yaml keeps chain A's smoke
    values, with none of the bracket's (6e-6, 64 steps) baked in (lead, RECIPE-ORDER and its update, 12-02)."""
    grpo = yaml.safe_load((OUT / "env_grpo.yaml").read_text())
    assert {k: grpo[k] for k in ("learning_rate", "lr_scheduler_type", "warmup_steps", "max_steps", "save_steps")} == \
        {"learning_rate": 2.0e-6, "lr_scheduler_type": "constant", "warmup_steps": 0, "max_steps": 2, "save_steps": 20}
    judge = yaml.safe_load((OUT / "judge_sft.yaml").read_text())
    assert {k: judge[k] for k in ("lora_r", "lora_alpha", "learning_rate", "num_train_epochs", "gradient_accumulation_steps",
                                  "model_name_or_path")} == \
        {"lora_r": 64, "lora_alpha": 128, "learning_rate": 3.0e-5, "num_train_epochs": 2, "gradient_accumulation_steps": 2,
         "model_name_or_path": MODEL}
    sft = yaml.safe_load((OUT / "sft.yaml").read_text())
    same = {k for k in set(sft) | set(judge) if sft.get(k) == judge.get(k)}
    assert set(sft) | set(judge) == same | {"dataset", "output_dir", "learning_rate", "num_train_epochs",
                                             "gradient_accumulation_steps"}


def test_judge_sft_config_parses_under_halo():
    spec = importlib.util.spec_from_file_location("check_configs", WORK / "halo_env" / "scripts" / "check_configs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.check_sft(OUT / "judge_sft.yaml").startswith("sft model=Qwen/Qwen3.8-27B lora_r=64")


@pytest.mark.parametrize("order", sorted(set(EXPECTED) - {"grpo-judge"}))
def test_readme_lists_each_order_as_run_stage_prints_it(stage, order):
    assert "\n".join(stage.order_commands(order)) in (RECIPE / "README.md").read_text()


def test_judge_sft_refuses_judge_rows_off_the_schema(stage, tmp_path, monkeypatch):
    """Rows in the rung-1 SFT shape (extra columns, message keys of their own) are not judge_sft rows: judge_sft stops
    on the schema before it writes the training file or launches."""
    import gzip

    if not (WORK / stage.INPUTS["sft_rows"]["packed"]).is_file():
        pytest.skip("CW's rung-1 SFT rows are held back from the fork overlay")
    box = Box(stage, tmp_path, monkeypatch)
    run_until(box, "judge", "judge_sft")
    sft = gzip.decompress((WORK / stage.INPUTS["sft_rows"]["packed"]).read_bytes()).decode().splitlines()[:40]
    judge = box.ws / box.inputs["judge_rows"]["path"]
    judge.write_text("".join(l + "\n" for l in sft))
    box.inputs["judge_rows"].update(sha256=sha256(judge), rows=40)
    with pytest.raises(SystemExit, match="judge rows line 1: keys"):
        box.step("judge_sft")
    assert not (box.ws / stage.JUDGE_SFT_ROWS).exists()
    assert not any(c[:3] == ["halo", "launch", "sft"] for c in box.calls)


def test_judge_sft_stops_when_halo_refuses_the_training_file(stage, tmp_path, monkeypatch):
    box = Box(stage, tmp_path, monkeypatch)
    run_until(box, "judge", "judge_sft")

    def refuse(paths, *a, **k):
        assert paths == [str(box.ws / stage.JUDGE_SFT_ROWS)]
        raise ValueError("conversation_field='messages' is a type mismatch")

    monkeypatch.setattr(stage.judge_rows, "halo_load", refuse)
    with pytest.raises(SystemExit, match="don't load under Halo: ValueError: conversation_field"):
        box.step("judge_sft")
    assert not any(c[:3] == ["halo", "launch", "sft"] for c in box.calls)


def test_a_judge_adapter_naming_its_parent_with_a_trailing_slash_folds(stage, tmp_path, monkeypatch):
    box = Box(stage, tmp_path, monkeypatch)
    run_until(box, "grpo-judge", "self_replay")
    grpo_judge_adapters(box)
    for ckpt in (box.ws / "checkpoints/qwen3.8-27b/judge-sft").glob("checkpoint-*"):
        cfg = json.loads((ckpt / "adapter_config.json").read_text())
        (ckpt / "adapter_config.json").write_text(json.dumps({**cfg, "base_model_name_or_path": cfg["base_model_name_or_path"] + "/"}))
    assert box.step("merge", ("--of", "judge_sft", "--parent", "grpo")) == 0


@pytest.mark.parametrize("reply,finish,why", [
    ({"content": '<tool_call>\n<function=get_weather>\n<parameter=city>Paris</parameter>', "tool_calls": []}, "stop",
     "markup"),  # the parser didn't read the call
    ({"content": None, "tool_calls": [{**CALL, "function": {"name": "get_weather", "arguments": "{city: Paris"}}]},
     "tool_calls", "arguments must be a JSON object"),
    ({"content": None, "tool_calls": [{**CALL, "function": {"name": "book_flight", "arguments": "{}"}}]}, "tool_calls",
     "don't offer"),
    ({"content": "Paris is sunny.", "reasoning_content": "Let me think"}, "stop", "reasoning parser"),
    ({"content": "", "tool_calls": []}, "stop", "empty content"),
    ({"content": "ok"}, "abort", "finish_reason"),
])
def test_self_replay_drops_and_counts_a_reply_its_parsers_did_not_read(stage, tmp_path, monkeypatch, reply, finish, why):
    """A malformed reply is dropped with its reason and counted in its stratum, never stored or repaired."""
    box = Box(stage, tmp_path, monkeypatch)
    plain = box.urlopen

    def broken(req, timeout=None):
        r = plain(req, timeout)
        if isinstance(req, str) or not json.loads(req.data).get("tools") or "ABSTAIN" in req.data.decode():
            return r
        body = {"choices": [{"finish_reason": finish, "message": {"role": "assistant", **reply}}]}
        return type("R", (), {"read": lambda self_: json.dumps(body).encode()})()

    monkeypatch.setattr(stage.urllib.request, "urlopen", broken)
    assert box.step("self_replay", serving="base") == 0
    rows = [json.loads(l) for l in (box.ws / stage.REPLAY_CHECK_ROWS).read_text().split("\n") if l]
    assert [r["id"] for r in rows] == ["if-0", "tool-1"]
    record = json.loads(stage.replay_record_path().read_text())
    [dropped] = record["dropped_parse"]
    assert (dropped["id"], dropped["stratum"]) == ("tool-0", "tool_use/call") and re.search(why, dropped["reason"])
    assert record["by_stratum"]["tool_use/call"] == {"prompts": 1, "truncated": 0, "parse": 1, "rows": 0}
    assert record["dropped_truncated"] == ["know-0"]


@pytest.mark.parametrize("limits,match", [({"total": 1, "stratum_fraction": 1.0}, "2 dropped in all"),
                                          ({"total": 14, "stratum_fraction": 0.10}, "stratum knowledge: 1 of 1 dropped")])
def test_self_replay_refuses_and_writes_nothing_past_the_drop_limits(stage, tmp_path, monkeypatch, limits, match):
    box = Box(stage, tmp_path, monkeypatch)
    plain = box.urlopen

    def one_bad(req, timeout=None):
        r = plain(req, timeout)
        if isinstance(req, str) or "Paris" not in req.data.decode():
            return r
        body = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "<tool_call>x"}}]}
        return type("R", (), {"read": lambda self_: json.dumps(body).encode()})()

    monkeypatch.setattr(stage.urllib.request, "urlopen", one_bad)
    box.inputs["replay_prompts"]["drop_limits"] = limits
    with pytest.raises(SystemExit, match=f"refused, nothing written: too many replies dropped: .*{match}.*tool-0: .*markup"):
        box.step("self_replay", serving="base")
    assert not (box.ws / stage.REPLAY_CHECK_ROWS).exists() and not stage.replay_record_path().exists()


@pytest.mark.parametrize("pin", ["unset", "other"])
def test_judge_sft_refuses_a_training_file_other_than_the_pinned_one(stage, tmp_path, monkeypatch, pin):
    box = Box(stage, tmp_path, monkeypatch)
    run_until(box, "judge", "judge_sft")
    box.pinning = False
    box.inputs["judge_sft_data"].update(sha256=None if pin == "unset" else "0" * 64)
    replay = (box.ws / box.inputs["replay_rows"]["path"]).read_bytes()
    judge = (box.ws / box.inputs["judge_rows"]["path"]).read_bytes()
    built = hashlib.sha256(stage.judge_rows.combine(replay, judge)).hexdigest()
    with pytest.raises(SystemExit, match=("judge_sft_data: not pinned yet" if pin == "unset" else "inputs.json pins 0000")
                       + f".*the file built from these inputs has sha256 {built}"):
        box.step("judge_sft")
    assert not (box.ws / stage.JUDGE_SFT_ROWS).exists() and not stage.judge_sft_record_path().exists()
    assert not any(c[:3] == ["halo", "launch", "sft"] for c in box.calls)


def test_the_replay_server_takes_the_serve_pins_and_rollout_servers_keep_compose_env(stage):
    """`order` brings the replay server up with inputs.json's serve args in place of compose.env's rollout args, and
    the pinned GPU memory; an env GRPO server keeps compose.env's."""
    pins = stage.INPUTS["replay_prompts"]
    seen = set()
    for order in ("replay-check", "sft-grpo"):
        lines = stage.order_commands(order)
        for i, line in enumerate(lines):
            if line.endswith("run_stage.py self_replay") or "run_stage.py self_replay " in line:
                seen.add("self_replay")
                block = lines[i - 5:i]  # compose.env, GPU memory, model, args, up
                assert block[1] == f"export VLLM_GPU_MEM={pins['gpu_memory_utilization']}"
                extra = block[3].split("=", 1)[1]
                got = shlex_split_bash(extra)
                assert got[:len(pins["serve"])] == pins["serve"]
                assert got[len(pins["serve"]):] in (["--revision", stage.INPUTS["model_revision"]],
                                                    ["--served-model-name", MODEL])
            if "run_stage.py env_grpo" in line:
                seen.add("env_grpo")
                assert lines[i - 2].startswith('export VLLM_EXTRA_ARGS="$VLLM_EXTRA_ARGS ')
                assert not any("VLLM_GPU_MEM" in l for l in lines[i - 4:i])
    assert seen == {"self_replay", "env_grpo"}


def shlex_split_bash(value: str) -> list[str]:
    """What bash leaves in the variable, split as docker compose splits the command."""
    import shlex

    out = subprocess.run(["bash", "-c", f"X={value}; printf %s \"$X\""], capture_output=True, text=True, check=True).stdout
    return shlex.split(out)


@pytest.mark.skipif(not shutil.which("docker"), reason="needs docker compose to render the command")
def test_compose_renders_the_replay_server_command(stage, tmp_path):
    """docker compose turns the order's replay block into the vllm serve argv the base's general_check server had."""
    halo = Path(HALO_ROOT)
    block = stage.order_commands("replay-check")[:4]
    script = "\n".join([f"cd {shlex_quote(str(WORK))}", *block, f"cd {shlex_quote(str(halo))}",
                        "docker compose -f docker-compose.vllm.yml config --format json"])
    env = {**os.environ, "HALO_SCRATCH": str(tmp_path), "HALO_DATA_ROOT": str(tmp_path)}
    p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env)
    if p.returncode != 0 or "{" not in p.stdout:
        pytest.skip(f"docker compose config failed here: {p.stderr[-300:]}")
    cmd = json.loads(p.stdout[p.stdout.index("{"):])["services"]["vllm-server"]["command"]
    pins = stage.INPUTS["replay_prompts"]
    assert cmd[0] == MODEL and cmd[-2:] == ["--revision", stage.INPUTS["model_revision"]]
    assert cmd[-2 - len(pins["serve"]):-2] == pins["serve"]
    assert cmd[cmd.index("--gpu-memory-utilization") + 1] == str(pins["gpu_memory_utilization"])
    assert cmd.count("--gpu-memory-utilization") == 1 and cmd.count("--chat-template") == 1
    assert cmd[cmd.index("--chat-template") + 1] == "/jinja-templates/qwen3/qwen3.8-reasoning-effort.jinja"
    assert "--enable-auto-tool-choice" in cmd and cmd.count("--tool-call-parser") == 1


def shlex_quote(s: str) -> str:
    import shlex

    return shlex.quote(s)


def test_parent_applies_only_to_the_judge_stages(stage, tmp_path, monkeypatch):
    box = Box(stage, tmp_path, monkeypatch)
    for argv in (["env_grpo", "--parent", "grpo"], ["merge", "--parent", "grpo"], ["sft", "--card", "x.json"]):
        with pytest.raises(SystemExit):
            stage.main(argv)
    assert not box.calls


# ---- rung 4: the b-min dose SFT (lead, 12-02: judge_sft.yaml's clone, warmup 2, 2 epochs, lr 2e-5, LoRA r64/a128 per
# R20, and the update-10 checkpoint kept) ----------------------------------------------------------------------------
R4_CHANGES = {"learning_rate": 2.0e-5, "warmup_steps": 2, "save_strategy": "steps", "save_steps": 10,
              "dataset": ["recipe/qwen3.8-27b/data/r4-dose/messages.jsonl"], "output_dir": "checkpoints/qwen3.8-27b/r4-sft"}


def test_r4_sft_is_judge_sft_with_the_lead_named_changes_only():
    judge = yaml.safe_load((OUT / "judge_sft.yaml").read_text())
    r4 = yaml.safe_load((OUT / "r4_sft.yaml").read_text())
    assert {k: r4.get(k) for k in set(r4) | set(judge) if r4.get(k) != judge.get(k)} == R4_CHANGES
    assert {k: r4[k] for k in ("num_train_epochs", "lora_r", "lora_alpha", "model_name_or_path")} == \
        {"num_train_epochs": 2, "lora_r": 64, "lora_alpha": 128, "model_name_or_path": MODEL}


def test_r4_sft_config_parses_under_halo():
    spec = importlib.util.spec_from_file_location("check_configs", WORK / "halo_env" / "scripts" / "check_configs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.check_sft(OUT / "r4_sft.yaml").startswith("sft model=Qwen/Qwen3.8-27B lora_r=64")


@pytest.mark.parametrize("updates", [12, 18, 24])
def test_r4_sft_keeps_update_10_and_the_last_under_hfs_save_rule(updates):
    """Parse r4_sft.yaml with Halo's sft dataclasses and step HF's DefaultFlowCallback through a run of ``updates``
    optimizer steps (the R20 band is 12-24): it saves at update 10 and at the last, and at 20 when the run reaches it."""
    import dataclasses

    sys.path.insert(0, HALO_ROOT)
    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.parser import HaloArgumentParser
    from halo.configs.script_arguments import ModelArguments
    from halo.configs.sft import SFTScriptArguments
    from transformers.trainer_callback import DefaultFlowCallback, TrainerControl, TrainerState
    from trl import SFTConfig

    parser = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))
    values = {**parser.load_values([str(OUT / "r4_sft.yaml")]), "use_cpu": True, "bf16": False}
    args = next(o for o in parser.parse_dict(values) if isinstance(o, SFTConfig))
    assert (args.warmup_steps, args.learning_rate, args.save_total_limit) == (2, 2.0e-5, None)  # nothing deletes 10
    assert not dataclasses.asdict(args)["load_best_model_at_end"]
    state = TrainerState()
    state.max_steps = updates
    state.compute_steps(args, updates)
    flow, saved = DefaultFlowCallback(), []
    for step in range(1, updates + 1):
        state.global_step = step
        control = flow.on_step_end(args, state, TrainerControl())
        if control.should_save:
            saved.append(step)
    assert saved == sorted({10, updates} | ({20} if updates >= 20 else set()))


def test_cw_runs_end_to_end_from_the_stock_base(stage, tmp_path, monkeypatch, capsys):
    """The CW rebuild: r4_sft.yaml from the stock base (CW's sft_config is that file but for its paths, on stock P), its
    update-18 adapter merged onto the hub base into its own slot, gated on the rows it trained on, and reported beside
    CW's record without gating on it."""
    box = Box(stage, tmp_path, monkeypatch, pin=False)
    for name, args, serving in EXPECTED["cw"]:
        assert box.step(name, args, serving) == 0, name
    s = box.scratch / "qwen3.8-27b"

    # trained once, from the base (no override), on the shipped dose rows; nothing served, nothing sampled
    assert box.trained == [("recipe/qwen3.8-27b/r4_sft.yaml", box.snap, [R4_ROWS])]
    assert not any(a.startswith("--model_name_or_path") for c in box.calls for a in c) and not box.requests
    ckpts = sorted(int(p.name.rsplit("-", 1)[1]) for p in (box.ws / "checkpoints/qwen3.8-27b/r4-sft").glob("checkpoint-*"))
    assert ckpts == CW_CHECKPOINTS

    # the merge folded update 18, without trainer state, onto the hub base at the pinned revision, into merged-cw-rebuild
    assert box.merged("merged-cw-rebuild") == {"folded_onto": MODEL, "files": ["adapter_config.json", "adapter_model.safetensors"]}
    assert (s / "adapter-r4" / "adapter_model.safetensors").read_bytes() == b"checkpoint-18"
    adapter = json.loads((s / "adapter-r4" / "adapter_config.json").read_text())
    assert (adapter["base_model_name_or_path"], adapter["revision"]) == (MODEL, box.inputs["model_revision"])
    assert not (s / "merged-cw").exists() and not (s / "merged").exists()

    # every gate compares against the snapshot, and the two that read rows read the dose rows, not rung 1's
    gates = [c for c in box.calls if str(s / "merged-cw-rebuild") in c and "merge_peft_adapters.py" not in " ".join(c)]
    assert len(gates) == 4
    assert [c[c.index("--rows") + 1] for c in gates if "--rows" in c] == [R4_ROWS, R4_ROWS]
    for cmd in gates:
        flag = "--base-id" if "logits" in cmd else "--base"
        assert (cmd[cmd.index(flag) + 1] if flag in cmd else cmd[2]) == (MODEL if flag == "--base-id" else box.snap), cmd

    done = [json.loads(l) for l in capsys.readouterr().out.splitlines() if l.startswith('{"run_stage"')]
    assert [(d["run_stage"], d.get("of")) for d in done] == [("r4_sft", None), ("merge", "r4_sft")]
    # the base download is timed on its own, before the trainer starts, and the stage's times are kept on the volume
    assert [w[0] for w in done[0]["wall_s"]] == [f"{sys.executable} recipe/runtime_patch.py", "base snapshot",
                                                 "halo launch sft recipe/qwen3.8-27b/r4_sft.yaml -n 2"]
    assert done[0]["wall_record"] == str(s / "r4-sft.wall.json")
    assert json.loads((s / "r4-sft.wall.json").read_text()) == {"wall_s": done[0]["wall_s"]}
    assert box.calls[1][:2] == [sys.executable, "-c"] and box.calls[2][:3] == ["halo", "launch", "sft"]  # download first
    timed = [w[0].split(" ")[1] if w[0].startswith(sys.executable) else w[0] for w in done[1]["wall_s"]]
    assert timed == ["recipe/runtime_patch.py", "base snapshot", "scripts/after_training/merge_peft_adapters.py",
                     "modal_launch/chain_check.py", "modal_launch/chain_check.py", "modal_launch/chain_check.py",
                     "recipe/fold_check.py", "cw_compare"]
    assert all(isinstance(w[1], float) and w[1] >= 0 for w in done[1]["wall_s"])

    # the report beside CW: never a gate; the stub's bytes are not CW's, its trace is CW's shifted by 0.01
    cmp = done[1]["cw_compare"]
    assert cmp["gates"] is False and cmp["adapter"] == str(box.ws / "checkpoints/qwen3.8-27b/r4-sft/checkpoint-18")
    assert cmp["cw"] == {"adapter_sha256": CW_ADAPTER, "digest": CW_DIGEST, "final_step": CW_UPDATES, "loss_by_step": CW_LOSS}
    assert cmp["rebuild"]["adapter_sha256"] == hashlib.sha256(b"checkpoint-18").hexdigest()
    assert cmp["rebuild"]["digest"] == stage.serving_digest(s / "merged-cw-rebuild")
    assert cmp["same"] == {"adapter_sha256": False, "digest": False, "final_step": True}
    assert (cmp["loss_steps_compared"], cmp["loss_max_abs_diff"]) == (18, 0.01)
    # file by file against CW's 27: the stub merge writes only config.json, and its bytes are not CW's
    assert cmp["files"] == {"same": [], "differ": ["config.json"], "extra": [],
                            "missing": sorted(set(stage_cw_files()) - {"config.json"})}
    record = json.loads((s / "merged-cw-rebuild.compare.json").read_text())
    assert done[1]["compare_record"] == str(s / "merged-cw-rebuild.compare.json")
    assert {k: record[k] for k in cmp} == cmp and record["wall_s"] == done[1]["wall_s"]


@pytest.mark.parametrize("steps", [[18], [10], [10, 18, 20], [5, 10]])
def test_the_cw_merge_refuses_any_checkpoint_set_but_cws(stage, tmp_path, monkeypatch, steps):
    """Only a run that saved exactly CW's adapters (updates 10 and 18) is folded, and update 18 is the one: a run of
    another length would merge something that isn't the rebuild."""
    box = Box(stage, tmp_path, monkeypatch, pin=False)
    for step in steps:
        box.adapter(box.ws / f"checkpoints/qwen3.8-27b/r4-sft/checkpoint-{step}", box.snap, grpo=False)
    with pytest.raises(SystemExit, match=r"expected CW's checkpoints \[10, 18\]"):
        box.step("merge", ("--of", "r4_sft"))
    assert not box.after("scripts/after_training/merge_peft_adapters.py")


def test_the_cw_merge_of_a_named_adapter_reports_a_match_with_cw(stage, tmp_path, monkeypatch, capsys):
    """Rehearsal part A: ``merge --of r4_sft --adapter DIR`` folds that adapter (CW's own, backed up) and needs no
    training run; when its bytes and the merged files are CW's, the report says so (CW's pins swapped for the stub's)."""
    box = Box(stage, tmp_path, monkeypatch, pin=False)
    named = tmp_path / "backup" / "checkpoint-18"
    box.adapter(named, MODEL, grpo=False)  # as CW's adapter_config names its base: the hub id
    (named / "trainer_state.json").write_text(json.dumps({"global_step": 18, "log_history": [
        {"step": i, "loss": loss} for i, loss in enumerate(CW_LOSS, 1)]}))
    expect = copy.deepcopy(stage.CW_RECORD)
    assert {k: expect[k] for k in ("adapter_sha256", "digest", "final_step", "loss_by_step", "checkpoints")} == \
        {"adapter_sha256": CW_ADAPTER, "digest": CW_DIGEST, "final_step": CW_UPDATES, "loss_by_step": CW_LOSS,
         "checkpoints": CW_CHECKPOINTS}
    real_run = box.run

    def run(cmd, *a, **k):  # once the stub merge has written its files, pin CW's record and files to them
        out = real_run(cmd, *a, **k)
        if "scripts/after_training/merge_peft_adapters.py" in cmd:
            files = stage.files_sha256(box.scratch / "qwen3.8-27b" / "merged-cw-rebuild")
            expect.update(adapter_sha256=hashlib.sha256(b"checkpoint-18").hexdigest(), digest=stage.digest_of(files))
            (box.ws / "recipe/qwen3.8-27b" / stage.CW_FILES).write_text(json.dumps({"files_sha256": files}))
        return out

    monkeypatch.setattr(stage.subprocess, "run", run)
    monkeypatch.setattr(stage, "CW_RECORD", expect)
    assert box.step("merge", ("--of", "r4_sft", "--adapter", str(named))) == 0
    assert not box.trained and not (box.ws / "checkpoints/qwen3.8-27b/r4-sft").exists()
    done = [json.loads(l) for l in capsys.readouterr().out.splitlines() if l.startswith('{"run_stage"')]
    cmp = done[0]["cw_compare"]
    assert cmp["adapter"] == str(named) and cmp["same"] == {"adapter_sha256": True, "digest": True, "final_step": True}
    assert cmp["files"] == {"same": ["config.json"], "differ": [], "missing": [], "extra": []}
    assert (cmp["loss_steps_compared"], cmp["loss_max_abs_diff"]) == (18, 0.0)


def test_a_cw_adapter_without_a_readable_trainer_state_reports_a_null_trace(stage, tmp_path, monkeypatch, capsys):
    """The report never stops a merge that passed its gates: an adapter whose trainer_state.json isn't JSON (or is
    absent) reads a null step and trace."""
    box = Box(stage, tmp_path, monkeypatch, pin=False)
    named = tmp_path / "backup" / "checkpoint-18"
    box.adapter(named, MODEL, grpo=False)  # the stub's trainer_state.json is b"s"
    assert box.step("merge", ("--of", "r4_sft", "--adapter", str(named))) == 0
    cmp = [json.loads(l) for l in capsys.readouterr().out.splitlines() if l.startswith('{"run_stage"')][0]["cw_compare"]
    assert (cmp["rebuild"]["final_step"], cmp["rebuild"]["loss_by_step"], cmp["loss_steps_compared"],
            cmp["loss_max_abs_diff"]) == (None, None, 0, None)
    assert cmp["same"]["final_step"] is False


@pytest.mark.parametrize("which", ["path", "record", "scripts", "rows"])
def test_the_cw_stages_refuse_dose_rows_off_their_pins(stage, tmp_path, monkeypatch, which):
    """r4_sft and its merge read the shipped dose rows, the gate record and the script rows by their inputs.json pins:
    a changed byte or row count stops either stage before it launches anything."""
    box = Box(stage, tmp_path, monkeypatch, pin=False)
    entry = box.inputs["r4_dose_data"]
    if which == "rows":
        entry["rows"] += 1
    else:
        f = box.ws / entry[which]
        f.write_bytes(f.read_bytes() + b"\n")
    for name, args in (("r4_sft", ()), ("merge", ("--of", "r4_sft"))):
        with pytest.raises(SystemExit, match="rows, inputs.json pins" if which == "rows" else "inputs.json pins"):
            box.step(name, args)
    assert not box.trained and not box.after("scripts/after_training/merge_peft_adapters.py")


def stage_cw_files() -> dict:
    return json.loads((OUT / "cw-merged-files.json").read_text())["files_sha256"]


def test_cws_merged_files_are_the_merge_records_and_digest_to_cws_pin(stage):
    """The 27 files the rebuild is compared with are CW's merge record's, and they digest to the pin the server checks."""
    files = stage_cw_files()
    rec = json.loads((WORK / "results/bakeoff/Qwen-Qwen3.8-27B/rung4-child/"
                      "merge__20261203-025104-rung4-dose-Qwen3.8-27B__merged-sft-s18.json").read_text())
    assert files == rec["merged"]["files_sha256"] and len(files) == 27
    assert stage.digest_of(files) == CW_DIGEST == json.loads((OUT / "cw-merged-files.json").read_text())["digest"]
    assert stage.CW_FILES == "cw-merged-files.json"


def test_the_committed_dose_rows_record_and_scripts_are_their_pins(stage):
    assert stage.r4_dose_problems(WORK) == []
    assert stage.MERGES["r4_sft"]["out"] not in stage.PARENTS.values()  # the rebuild is never a pinned parent
