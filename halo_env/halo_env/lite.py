"""The eval without Halo: standard library only, for a CPU machine scoring remote OpenAI-compatible endpoints.

``python -m halo_env.eval`` uses this engine when Halo is not importable (or with ``--engine lite``). It plays the
same episodes as the Halo engine: the compile episode is :class:`halo_env.compile_core.CompileCore`, the one
``AgentRunCompileEnv`` drives, and the ReAct baseline follows ``AgentRunReactEnv`` (native tool calls against the
instance's world, graded by the same world check). Records and tables are the same; the trajectory file is a plain
``{id, family_id, split, messages, record}`` per line instead of Halo's format.

What Halo does that this does not: effort binding, its retry policy (here: 429, 5xx and connection errors retry with
backoff), and its trajectory schema.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from halo_env import backends
from halo_env.compile_core import STAGE_INFRA, eval_fields
from halo_env.reward import STAGE_RAN, STAGE_UNPARSEABLE
from halo_env.prompt import REACT_SYSTEM_PROMPT
from halo_env.reward import parse_workflow

logger = logging.getLogger(__name__)

class ChatError(RuntimeError):
    """The endpoint failed after every retry: a generation error, left out of every rate."""


class ChatClient:
    """``POST {base_url}/chat/completions`` with urllib. Sends ``Authorization`` only when ``OPENAI_API_KEY`` is set."""

    def __init__(self, base_url: str, *, timeout: float = 300.0, retries: int = 4, api_key: str | None = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.timeout = float(timeout)
        self.retries = int(retries)
        self._api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")

    def create(self, **body: Any) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        data = json.dumps(body).encode()
        last = ""
        for attempt in range(self.retries + 1):
            try:
                request = urllib.request.Request(self.url, data=data, headers=headers)
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read())
            except urllib.error.HTTPError as error:
                last = f"{error.code}: {error.read().decode(errors='replace')[:300]}"
                if error.code < 500 and error.code not in (408, 409, 429):
                    break
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as error:
                last = repr(error)
            if attempt < self.retries:
                time.sleep(min(30.0, 2.0 * 2**attempt))
        raise ChatError(f"{self.url} failed: {last}")


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_s: float = 0.0

    def add(self, response: Mapping[str, Any], wall_s: float) -> None:
        usage = response.get("usage") or {}
        self.calls += 1
        self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.completion_tokens += int(usage.get("completion_tokens") or 0)
        self.wall_s += wall_s

    def as_dict(self) -> dict[str, float]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "tokens": self.prompt_tokens + self.completion_tokens,
            "wall_s": self.wall_s,
        }


@dataclass
class Sampling:
    model: str
    temperature: float = 0.6
    top_p: float = 0.95
    max_tokens: int = 8192
    extra_body: dict[str, Any] = field(default_factory=dict)  # chat_template_kwargs, response_format, ...
    seed: int | None = None  # the eval's sampling seed: each request then sends its own (request_seed)

    def body(self, messages: list[dict], **extra: Any) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            **self.extra_body,
            **extra,
        }


def request_seed(seed: int, item_id: str, index: int) -> int:
    """The vLLM ``seed`` of one request: the eval's sampling seed, the item and the request's place in its episode."""
    digest = hashlib.sha256(f"{int(seed)}\0{item_id}\0{int(index)}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def _chat(client: ChatClient, sampling: Sampling, messages: list[dict], usage: Usage, **extra: Any) -> tuple[dict, str | None]:
    """One completion: ``(assistant message, finish_reason)``, metered into ``usage``."""
    started = time.monotonic()
    response = client.create(**sampling.body(list(messages), **extra))
    usage.add(response, time.monotonic() - started)
    choice = (response.get("choices") or [{}])[0]
    return dict(choice.get("message") or {}), choice.get("finish_reason")


def _base_record(row: Mapping[str, Any], mode: str) -> dict[str, Any]:
    return {
        "id": row["id"],
        "family_id": row["family_id"],
        "split": row.get("split"),
        "mode": mode,
        "solved": None,
        "invalid": False,
        "error": None,
        "reward": None,
        "policy": Usage().as_dict(),
        "workflow": {"llm_calls": 0, "tokens": 0, "wall_s": 0.0},
        "compile": None,
    }


# --- compile (emit, emit_fewshot) ----------------------------------------------------------------------------------


def compile_episode(
    core: Any, client: ChatClient, sampling: Sampling, row: Mapping[str, Any], *, max_turns: int = 1,
    max_recoveries: int = 1, first_reply: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(aggregate record, trajectory)`` for one compile episode, the turn logic of ``AgentRunCompileEnv``. ``core``
    is a :class:`CompileCore` or anything with its episode interface (:class:`halo_env.python_mode.PythonCore`).
    ``first_reply`` (``eval --first_reply_from``, FS-2): ``{content, finish}``, a stored first reply used as turn 1
    instead of a request; every later turn is live, and its request seed keeps its place (index 1 onward). The record
    then holds ``first_reply_replayed``, the reply's sha256."""
    rec = _base_record(row, "compile")
    record, examples = core.new_record(row["family_id"], row["prompt_seed"], row.get("unseen_seeds"))
    messages = [
        {"role": "system", "content": core.system_prompt(examples)},
        {"role": "user", "content": row["prompt"]},
    ]
    usage = Usage()
    completed = False
    turns = recoveries = 0
    first: dict[str, Any] | None = None  # the first reply: its own stage and output tokens, whatever follows it
    replayed = 0
    try:
        while turns < max_turns:
            if first_reply is not None and first is None:
                message, finish, replayed = {"content": first_reply["content"]}, first_reply.get("finish") or "stop", 1
                record["first_reply_replayed"] = hashlib.sha256(str(first_reply["content"]).encode()).hexdigest()
            else:
                seeded = {} if sampling.seed is None else {"seed": request_seed(sampling.seed, row["id"], usage.calls + replayed)}
                message, finish = _chat(client, sampling, messages, usage, **seeded)
            content = message.get("content") or ""
            messages.append({"role": "assistant", "content": content})
            last_turn = turns + 1 >= max_turns
            if first is None:
                first = {"stage": None, "checked": False, "cut_off": finish == "length", "completion_tokens": usage.completion_tokens}
            if finish == "length" or not content.strip():
                if first["stage"] is None:
                    first["stage"] = STAGE_UNPARSEABLE  # no script recorded: what it scores with no nudge after it
                if recoveries < max_recoveries:
                    recoveries += 1
                    messages.append({"role": "user", "content": core.LENGTH_NUDGE if finish == "length" else core.EMPTY_NUDGE})
                    continue
                break
            turns += 1
            attempt = core.check(content, record)
            core.record_attempt(record, attempt)
            if first["stage"] is None:
                first["stage"], first["checked"] = attempt["stage"], True
            if attempt["stage"] == STAGE_INFRA:
                completed = True
                break
            if core.wants_repair(attempt) and not last_turn:
                messages.append({"role": "user", "content": core.repair_message(attempt)})
                continue
            core.finish(record, attempt)
            completed = True
            break
    except ChatError as exc:
        rec.update(error=str(exc), policy=usage.as_dict())
        _turn_facts(rec, record, None, recoveries)
        return rec, {"messages": messages, "record": record}
    rec["policy"] = usage.as_dict()
    reason = core.invalid_reason(record)
    if reason:
        rec.update(invalid=True, solved=False, reward=0.0, error=reason)
        _turn_facts(rec, record, None, recoveries)
        return rec, {"messages": messages, "record": record}
    _turn_facts(rec, record, first_reply_grade(core, record, first), recoveries)
    result = core.grade(record, completed=completed)
    metrics = core.metrics(record)
    rec.update(eval_fields(record))
    rec["reward"] = result.objective
    rec["solved"] = metrics.get("outcome/solve_rate", 0.0) == 1.0
    rec["metrics"] = metrics
    return rec, {"messages": messages, "record": record}


def first_reply_grade(core: Any, record: Mapping[str, Any], first: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The first reply graded on its own, as if no nudge or repair turn followed it: a cut-off or empty reply is
    unparseable, an invalid one never ran, and one that ran is priced on its own runs (it ended the episode, since
    only an unparseable or invalid reply gets a repair turn, except under a feedback format: then its pass is None,
    since its own runs were never made). None when there was no reply or the host failed."""
    if first is None or first["stage"] in (None, STAGE_INFRA):
        return None
    probe = copy.deepcopy(dict(record))
    for key in ("runs", "ladder", "final_stage", "dry_run"):
        probe.pop(key, None)
    probe["attempts"] = list(record.get("attempts") or [])[:1] if first["checked"] else []
    probe["final_stage"] = first["stage"]
    if first["stage"] == STAGE_RAN:
        if len(record.get("attempts") or []) != 1:  # a feedback repair followed it (formats/eval_format.py)
            return {"stage": STAGE_RAN, "cut_off": first["cut_off"], "parse": 1.0, "valid": 1.0, "pass_rate": None,
                    "unseen_passed": None, "solved": None, "completion_tokens": first["completion_tokens"],
                    "ungraded": "a repair turn followed this script, so only the final script ran"}  # fmt: skip
        probe["runs"], probe["dry_run"] = record.get("runs") or [], record.get("dry_run")
    completed = first["checked"]  # a cut-off or empty first reply scores as an episode that ended there
    ladder = core.grade(probe, completed=completed)
    unseen = [r for r in probe.get("runs") or [] if r["role"] == "unseen"]
    return {"stage": first["stage"], "cut_off": first["cut_off"], "parse": ladder.parse, "valid": ladder.valid,
            "pass_rate": ladder.pass_rate, "unseen_passed": sum(1 for r in unseen if r["passed"]),
            "solved": core.metrics(probe).get("outcome/solve_rate", 0.0) == 1.0,
            "completion_tokens": first["completion_tokens"]}  # fmt: skip


def _turn_facts(rec: dict, record: dict, first: dict[str, Any] | None, nudges: int) -> None:
    """Into both the aggregate record and the trajectory: the first reply's own grade, repair turns and nudges."""
    facts = {"first_reply": first, "repair_turns": max(0, len(record.get("attempts") or []) - 1), "nudges": nudges}
    rec.update(facts)
    record.update(facts)


# --- react ---------------------------------------------------------------------------------------------------------


def openai_tools(family: Any) -> list[dict[str, Any]]:
    """The family's tools as OpenAI function schemas, result schema in the description (as ``AgentRunReactEnv``)."""
    tools = []
    for tool in family.tools:
        spec = backends.tool_spec(tool)
        description = spec.description
        if spec.returns is not None:
            description = f"{description} Returns: {json.dumps(spec.returns, separators=(',', ':'))}"
        tools.append({"type": "function", "function": {"name": spec.name, "description": description, "parameters": dict(spec.parameters)}})
    return tools


def _tool_result(world: Any, name: str, raw_args: str) -> str:
    try:
        args = json.loads(raw_args or "{}")
        if not isinstance(args, dict):
            raise ValueError("arguments must be a JSON object")
    except (json.JSONDecodeError, ValueError) as exc:
        return json.dumps({"error": {"code": "invalid_arguments", "message": str(exc)}})
    try:
        return json.dumps(world.call(name, args), ensure_ascii=False)
    except Exception as exc:  # halo_worlds.ToolError carries code and message; the world is unchanged
        code = getattr(exc, "code", type(exc).__name__)
        return json.dumps({"error": {"code": code, "message": getattr(exc, "message", str(exc))}}, ensure_ascii=False)


def react_episode(
    worlds: Any, client: ChatClient, sampling: Sampling, row: Mapping[str, Any], *, max_turns: int = 12
) -> tuple[dict[str, Any], dict[str, Any]]:
    """A tool-calling agent on the row's own instance, up to ``max_turns`` model turns; its last message without tool
    calls is the answer, checked with the world against the instance's tests."""
    rec = _base_record(row, "react")
    family = worlds.get(row["family_id"])
    backends.refuse_final(int(row["prompt_seed"]))
    instance = family.sample(int(row["prompt_seed"]))
    world = backends.world_of(instance)
    before = world.snapshot()
    tools = openai_tools(family)
    messages: list[dict[str, Any]] = [{"role": "system", "content": REACT_SYSTEM_PROMPT}, {"role": "user", "content": row["prompt"]}]
    usage = Usage()
    answer: str | None = None
    tool_calls = 0
    try:
        for _ in range(max_turns):
            seeded = {} if sampling.seed is None else {"seed": request_seed(sampling.seed, row["id"], usage.calls)}
            message, _finish = _chat(client, sampling, messages, usage, tools=tools, **seeded)
            calls = message.get("tool_calls") or []
            entry = {"role": "assistant", "content": message.get("content") or ""}
            if calls:
                entry["tool_calls"] = calls
            messages.append(entry)
            if not calls:
                answer = message.get("content") or ""
                break
            for call in calls:
                fn = call.get("function") or {}
                tool_calls += 1
                messages.append({"role": "tool", "tool_call_id": call.get("id"), "content": _tool_result(world, fn.get("name"), fn.get("arguments"))})
    except ChatError as exc:
        rec.update(error=str(exc), policy=usage.as_dict())
        return rec, {"messages": messages}
    output = None
    if answer is not None:
        output, why = parse_workflow(answer)
        rec["parse_error"] = why
    check = instance.check(world, output)
    passed = answer is not None and output is not None and bool(check.passed)
    rec.update(policy=usage.as_dict(), solved=passed, reward=1.0 if passed else 0.0, tool_calls=tool_calls)
    # No pre-check in react: a failure is caught before any tool call only when the agent made none.
    rec["effects"] = {"stage": None, **backends.world_effects(instance, world, before)}
    return rec, {"messages": messages, "output": output, "tests": list(getattr(check, "tests", []) or [])}


def react_unseen_episode(
    worlds: Any, client: ChatClient, sampling: Sampling, row: Mapping[str, Any], *, max_turns: int = 12
) -> tuple[dict[str, Any], dict[str, Any]]:
    """ReAct graded as a script is (lead 12-02, peer review r4): one fresh :func:`react_episode` on each of the item's unseen
    instances, each on that instance's own rendered prompt, with the same tools, system prompt, output contract and
    turn cap, and no transcript carried from one to the next. Its unseen pass is the instances passed, in the fields a
    script's carries (``compile.pass_rate``; the trajectory record's ``runs`` with role ``unseen``, which
    :func:`halo_env.paired.unseen_passes` reads), and the item is solved only when every one passes. The target
    instance is not run. Each episode's requests are seeded from its own id (``<item id>@<unseen seed>``). A failed
    endpoint drops the item from the rates (as a script episode's ChatError does) unless an earlier instance already
    failed: then the item is unsolved whatever the rest would do, and the error is kept in ``react_error``. The
    item's ``effects`` are not set (they describe a target world); each run carries its own."""
    from halo_env.prompt import render_react_user_prompt

    rec = _base_record(row, "react")
    family = worlds.get(row["family_id"])
    seeds = [int(s) for s in row.get("unseen_seeds") or []]
    if not seeds:
        raise ValueError(f"{row['id']}: no unseen seeds; react on unseen instances needs --k_unseen > 0")
    policy = Usage().as_dict()
    runs: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []
    prompts = {seed: render_react_user_prompt(backends.task_spec(family, family.sample(seed))) for seed in seeds}
    facts = {"ambiguous": backends.is_ambiguous(family.sample(int(row["prompt_seed"]))),
             "unseen_prompts_sha256": [hashlib.sha256(prompts[s].encode()).hexdigest() for s in seeds]}  # fmt: skip
    for seed in seeds:
        sub = {**row, "id": f"{row['id']}@{seed}", "prompt_seed": seed, "prompt": prompts[seed]}
        got, traj = react_episode(worlds, client, sampling, sub, max_turns=max_turns)
        policy = {k: policy[k] + got["policy"][k] for k in policy}
        episodes.append({"seed": seed, "prompt": sub["prompt"], **traj})
        if got.get("error"):
            why = f"unseen {seed}: {got['error']}"
            if any(not r["passed"] for r in runs):  # already unsolved: the error can't change the verdict
                break
            rec.update(error=why, policy=policy)  # no signal for the item, as a script episode's ChatError
            return rec, {"messages": episodes[0]["messages"], "episodes": episodes, "record": _react_record(row, runs, facts)}
        runs.append({"seed": seed, "role": "unseen", "passed": bool(got["solved"]),
                     "status": "complete" if got.get("parse_error") is None and traj.get("output") is not None else "no_answer",
                     "parse_error": got.get("parse_error"), "tool_calls": got["tool_calls"], "effects": got["effects"],
                     "tests": traj.get("tests")})  # fmt: skip
    else:
        why = None
    passed = sum(r["passed"] for r in runs)  # an instance not run (after an error) counts as failed
    rec.update(policy=policy, solved=passed == len(seeds), reward=passed / len(seeds), tool_calls=sum(r["tool_calls"] for r in runs),
               compile={"pass_rate": passed / len(seeds), "unseen_passed": passed, "unseen_n": len(seeds)})  # fmt: skip
    if why:
        rec["react_error"] = why
    return rec, {"messages": episodes[0]["messages"], "episodes": episodes, "record": _react_record(row, runs, facts)}


def _react_record(row: Mapping[str, Any], runs: list[dict[str, Any]], facts: Mapping[str, Any]) -> dict[str, Any]:
    """The trajectory record (family, seeds, the unseen runs) in a script record's shape; react writes no script.
    ``facts``: whether the item is ambiguous (as a script record says) and the sha256 of each unseen instance's prompt,
    rendered before any episode, so a read can check every prompt sent (evalspec's react evals)."""
    return {"family_id": row["family_id"], "prompt_seed": row["prompt_seed"], "unseen_seeds": list(row.get("unseen_seeds") or []),
            "runs": runs, "final_stage": None, "react_instances": "unseen", **facts}  # fmt: skip


# --- driver --------------------------------------------------------------------------------------------------------


def run_rows(
    rows: list[dict[str, Any]], episode: Callable[[dict[str, Any]], tuple[dict, dict]], *, max_workers: int = 16,
    progress: bool = True,
) -> tuple[list[dict], list[dict]]:
    """Every row through ``episode`` on a thread pool; returns records and trajectories in row order."""
    done = 0
    lock = threading.Lock()

    def one(row: dict[str, Any]) -> tuple[dict, dict]:
        nonlocal done
        try:
            rec, traj = episode(row)
        except Exception as exc:  # a bug or a backend failure on one row must not lose the others
            logger.exception("episode %s failed", row.get("id"))
            rec, traj = {**_base_record(row, "?"), "error": f"episode crashed: {exc!r}"}, {}
        with lock:
            done += 1
            if progress:
                mark = {True: "solved", False: "failed", None: "error"}[rec.get("solved")]
                print(f"[{done}/{len(rows)}] {row['id']}: {mark}", flush=True)
        return rec, {"id": row["id"], "family_id": row["family_id"], "split": row.get("split"), **traj}

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        pairs = list(pool.map(one, rows))
    return [p[0] for p in pairs], [p[1] for p in pairs]


def write_trajectories(path: str, meta: Mapping[str, Any], trajectories: list[dict]) -> None:
    with open(path, "w") as fh:
        fh.write(json.dumps({"meta": dict(meta)}, default=str) + "\n")
        for traj in trajectories:
            fh.write(json.dumps(traj, ensure_ascii=False, default=str) + "\n")
