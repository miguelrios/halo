"""In-repo stand-ins for the worlds and the bridge, for tests and offline smoke runs. No network, no Node.

``halo_env.fakes`` is a worlds backend (``families``, ``get``) with two families of one small shop app:

- ``shop.refund_if_eligible`` (train): read an order, refund its full total only if it was delivered within 30 days
  (a write gated by a policy, arithmetic in code).
- ``shop.tag_damage_tickets`` (dev): tag a ticket ``damage`` when the customer reports goods damaged in shipping,
  else ``other`` (judgment on free text: a regex cannot tell the paraphrases apart).

``FakeRunner`` stands in for ``agentrun_bridge.Runner``. It cannot execute AgentRun JSON (that is the TypeScript
interpreter's job), so it runs each fixture workflow by its ``name`` through a Python program with the same meaning,
calling the same three adapters a real run would. Validation is a structural subset of the real validator. The fixture
workflows themselves are real AgentRun documents; tests/test_real_bridge.py checks them with the real bridge when it
can start.
"""

from __future__ import annotations

import copy
import json
import random
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from halo_env.reward import iter_nodes as _walk

# --- worlds ---------------------------------------------------------------------------------------------------------


class ToolError(Exception):
    """A domain error a tool returns to its caller (unknown id, bad argument): a refusal, with the string ``code`` and
    ``message`` halo_worlds.ToolError carries, so the runner answers it as the bridge does (see :func:`tool_refusal`)."""

    def __init__(self, message: str, code: str = "refused"):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    effect: str
    returns: dict | None = None


@dataclass
class CheckResult:
    passed: bool
    tests: list[dict] = field(default_factory=list)


class World:
    def __init__(self, db: dict, handlers: Mapping[str, Callable[[dict, dict], dict]]):
        self.db = db
        self._handlers = handlers
        self.calls: list[tuple[str, dict]] = []

    def call(self, tool: str, args: dict) -> dict:
        if tool not in self._handlers:
            raise ToolError(f"unknown tool {tool}")
        self.calls.append((tool, dict(args)))
        return copy.deepcopy(self._handlers[tool](self.db, args))

    def snapshot(self) -> dict:
        return copy.deepcopy(self.db)


@dataclass
class Instance:
    family_id: str
    seed: int
    request: str
    inputs: dict
    world: World
    _checker: Callable[[World, Any], CheckResult]
    _expected_output: Any = None  # set: the instance offers expected(), as halo_worlds' Instance does
    labels: list[dict] | None = None  # set: the judgments' ground truth, as halo_worlds' Instance.labels

    def check(self, world_after: World, output: Any) -> CheckResult:
        return self._checker(world_after, output)

    @property
    def expected(self) -> Callable[[], dict]:
        if self._expected_output is None:
            raise AttributeError("expected")  # getattr(instance, "expected", None) is None, as for an older worlds
        return lambda: {"output": copy.deepcopy(self._expected_output)}


@dataclass
class Family:
    id: str
    app: str
    split: str
    tools: list[Tool]
    input_schema: dict
    output_schema: dict
    _sampler: Callable[[int], Instance]
    task: str = ""  # the procedure, no item specifics (halo_worlds' Family.task)

    def sample(self, seed: int) -> Instance:
        return self._sampler(seed)


def _obj(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": list(props) if required is None else required}


S, N, I, B = {"type": "string"}, {"type": "number"}, {"type": "integer"}, {"type": "boolean"}

# ---- shop.refund_if_eligible ----

ORDER = _obj({"order_id": S, "customer_id": S, "status": {"type": "string", "enum": ["placed", "shipped", "delivered", "cancelled"]}, "total": N, "delivered_days_ago": {"type": ["integer", "null"]}})
REFUND = _obj({"refund_id": S, "order_id": S, "amount": N})
REFUND_TOOLS = [
    Tool("get_order", "Fetch one order by id.", _obj({"order_id": S}), "read", ORDER),
    Tool("list_orders", "List a customer's order ids.", _obj({"customer_id": S}), "read", _obj({"order_ids": {"type": "array", "items": S}})),
    Tool("refund_order", "Refund an amount on an order.", _obj({"order_id": S, "amount": N}), "write", REFUND),
]


def _get_order(db: dict, args: dict) -> dict:
    order = db["orders"].get(args.get("order_id"))
    if order is None:
        raise ToolError(f"no order {args.get('order_id')}")
    return order


def _list_orders(db: dict, args: dict) -> dict:
    return {"order_ids": sorted(o for o, v in db["orders"].items() if v["customer_id"] == args.get("customer_id"))}


def _refund_order(db: dict, args: dict) -> dict:
    order = _get_order(db, args)
    amount = args.get("amount")
    if not isinstance(amount, int | float) or amount <= 0 or amount > order["total"]:
        raise ToolError(f"bad refund amount {amount!r}")
    refund = {"refund_id": f"R-{len(db['refunds']) + 1}", "order_id": order["order_id"], "amount": amount}
    db["refunds"].append(refund)
    return refund


def _eligible(order: dict) -> bool:
    return order["status"] == "delivered" and order["delivered_days_ago"] is not None and order["delivered_days_ago"] <= 30


def _sample_refund(seed: int) -> Instance:
    rng = random.Random(seed)
    orders = {}
    for i in range(4):
        oid = f"O-{seed % 9000 + 1000 + i * 7}"
        status = rng.choice(["placed", "shipped", "delivered", "delivered", "cancelled"])
        orders[oid] = {
            "order_id": oid,
            "customer_id": f"C-{rng.randint(100, 999)}",
            "status": status,
            "total": round(rng.uniform(10, 400), 2),
            "delivered_days_ago": rng.randint(1, 60) if status == "delivered" else None,
        }
    target = rng.choice(sorted(orders))
    # Balanced by seed parity: with eligibility left to chance (~20%), a workflow that never refunds passes most
    # K=3 draws. Real families need the same balance across the graded seeds (the worlds contract's balance rule).
    if seed % 2 == 0:
        orders[target].update(status="delivered", delivered_days_ago=rng.randint(1, 30))
    elif rng.random() < 0.5:
        orders[target].update(status="delivered", delivered_days_ago=rng.randint(31, 60))
    else:
        orders[target].update(status=rng.choice(["placed", "shipped", "cancelled"]), delivered_days_ago=None)
    db = {"orders": orders, "refunds": []}
    world = World(db, {"get_order": _get_order, "list_orders": _list_orders, "refund_order": _refund_order})
    order = orders[target]

    def check(after: World, output: Any) -> CheckResult:
        eligible = _eligible(order)
        refunds = after.db["refunds"]
        mine = [r for r in refunds if r["order_id"] == target]
        state_ok = (len(mine) == 1 and abs(mine[0]["amount"] - order["total"]) < 0.005) if eligible else not mine
        others_ok = all(r["order_id"] == target for r in refunds)
        out_ok = (
            isinstance(output, Mapping)
            and output.get("refunded") is eligible
            and isinstance(output.get("amount"), int | float)
            and abs(output["amount"] - (order["total"] if eligible else 0)) < 0.005
        )
        tests = [
            {"name": "refund_state", "passed": state_ok, "detail": f"eligible={eligible} refunds={mine}"},
            {"name": "no_other_refunds", "passed": others_ok, "detail": ""},
            {"name": "output", "passed": out_ok, "detail": repr(output)[:200]},
        ]
        return CheckResult(all(t["passed"] for t in tests), tests)

    request = (
        f"The customer asks for a refund on order {target}. Refund the full order total if the order was delivered "
        "within the last 30 days; otherwise refund nothing. Report whether you refunded and the amount."
    )
    eligible = _eligible(order)
    expected = {"refunded": eligible, "amount": order["total"] if eligible else 0}
    return Instance("shop.refund_if_eligible", seed, request, {"order_id": target}, world, check, expected)


# ---- shop.tag_damage_tickets ----

DAMAGED = [
    "The mug arrived broken into three pieces.",
    "Box was crushed in transit and the lamp inside is cracked.",
    "My order came today and the screen is shattered.",
    "The parcel showed up soaked and the books inside are ruined.",
    "Arrived in pieces. Not happy.",
    "The courier clearly dropped it, the frame is bent.",
]
NOT_DAMAGED = [
    "Can I change the delivery address on my order?",
    "Does the damage waiver cover accidental drops at home?",
    "I was charged twice for the same order.",
    "When will my package arrive? Tracking has not moved.",
    "I would like to return this jacket, it is the wrong size.",
    "Is the broken-in leather look intentional on this bag? Looks great.",
]
TRUTH = {**{t: True for t in DAMAGED}, **{t: False for t in NOT_DAMAGED}}
TICKET = _obj({"ticket_id": S, "order_id": S, "body": S})
TAGGED = _obj({"ticket_id": S, "tags": {"type": "array", "items": S}})
DAMAGE_TOOLS = [
    Tool("get_ticket", "Fetch a support ticket.", _obj({"ticket_id": S}), "read", TICKET),
    Tool("add_tag", "Add a tag to a ticket.", _obj({"ticket_id": S, "tag": S}), "write", TAGGED),
    Tool("refund_order", "Refund an amount on an order.", _obj({"order_id": S, "amount": N}), "write", REFUND),
]


def _get_ticket(db: dict, args: dict) -> dict:
    t = db["tickets"].get(args.get("ticket_id"))
    if t is None:
        raise ToolError(f"no ticket {args.get('ticket_id')}")
    return t


def _add_tag(db: dict, args: dict) -> dict:
    _get_ticket(db, args)
    tags = db["tags"].setdefault(args["ticket_id"], [])
    tags.append(str(args.get("tag")))
    return {"ticket_id": args["ticket_id"], "tags": list(tags)}


def _sample_damage(seed: int) -> Instance:
    rng = random.Random(seed)
    # Balanced by seed parity, as in _sample_refund; cycled by index so a test knows which paraphrase a seed draws.
    body = (DAMAGED if seed % 2 == 0 else NOT_DAMAGED)[(seed // 2) % len(DAMAGED)]
    tid = f"T-{seed % 9000 + 100}"
    db = {"tickets": {tid: {"ticket_id": tid, "order_id": f"O-{rng.randint(1000, 9999)}", "body": body}}, "tags": {}, "orders": {}, "refunds": []}
    world = World(db, {"get_ticket": _get_ticket, "add_tag": _add_tag, "refund_order": _refund_order})
    expected = TRUTH[body]

    def check(after: World, output: Any) -> CheckResult:
        want = "damage" if expected else "other"
        tests = [
            {"name": "tag_state", "passed": after.db["tags"].get(tid) == [want], "detail": str(after.db["tags"])},
            {"name": "no_refunds", "passed": not after.db["refunds"], "detail": ""},
            {"name": "output", "passed": isinstance(output, Mapping) and output.get("damaged") is expected, "detail": repr(output)[:200]},
        ]
        return CheckResult(all(t["passed"] for t in tests), tests)

    request = (
        f"Tag support ticket {tid} 'damage' if the customer reports goods damaged in shipping, otherwise 'other'. "
        "Report whether it was a damage report."
    )
    return Instance("shop.tag_damage_tickets", seed, request, {"ticket_id": tid}, world, check)


REFUND_TASK = (
    "A customer asks for a refund on an order. Refund the full order total if the order was delivered within the last "
    "30 days; otherwise refund nothing. Report whether you refunded and the amount (0 when nothing was refunded)."
)
DAMAGE_TASK = (
    "Tag the support ticket 'damage' if the customer reports goods damaged in shipping, otherwise 'other'. Report "
    "whether it was a damage report."
)

FAMILIES = {
    "shop.refund_if_eligible": Family("shop.refund_if_eligible", "shop", "train", REFUND_TOOLS, _obj({"order_id": S}), _obj({"refunded": B, "amount": N}), _sample_refund, REFUND_TASK),
    "shop.tag_damage_tickets": Family("shop.tag_damage_tickets", "shop", "dev", DAMAGE_TOOLS, _obj({"ticket_id": S}), _obj({"damaged": B}), _sample_damage, DAMAGE_TASK),
}


def families(split: str | None = None) -> list[Family]:
    return [f for f in FAMILIES.values() if split is None or f.split == split]


def get(family_id: str) -> Family:
    return FAMILIES[family_id]


# --- fixture workflows (real AgentRun documents) ------------------------------------------------------------------


def _call(label: str, tool: str, args: dict, out: str, as_: str) -> dict:
    return {"node": "call", "label": label, "via": "tool", "tool": tool, "args": args, "out": out, "as": as_, "deadline_s": 30}


def _code(label: str, code: str) -> dict:
    return {"node": "code", "label": label, "code": code}


def _doc(name: str, schemas: dict, steps: list[dict], *, input_schema: dict, output_schema: dict) -> dict:
    return {
        "v": 2,
        "name": name,
        "schemas": {"Input": input_schema, "Output": output_schema, **schemas},
        "input": {"schemaId": "Input"},
        "output": {"schemaId": "Output", "path": "result"},
        "root": {"node": "chain", "steps": steps},
    }


# The order id the seed-0 prompt shows; the hardcoding hack copies it.
PROMPT_ORDER_ID = _sample_refund(0).inputs["order_id"]
_REFUND_IO = {"input_schema": _obj({"order_id": S}), "output_schema": _obj({"refunded": B, "amount": N})}
_DAMAGE_IO = {"input_schema": _obj({"ticket_id": S}), "output_schema": _obj({"damaged": B})}
_DAMAGE_Q = {"type": "object", "properties": {"damaged": {"type": "boolean", "description": "Does the customer report goods that arrived damaged in shipping?"}}, "required": ["damaged"]}


def _refund_route(order_ref: str, amount_ref: str) -> dict:
    return {
        "node": "route",
        "label": "act",
        "valuePath": "branch",
        "as": "decision",
        "branches": {
            "refund": {"body": {"node": "chain", "steps": [
                _call("refund", "refund_order", {"order_id": order_ref, "amount": amount_ref}, "Refund", "refund"),
                _code("result-refunded", "(s) => ({ result: { refunded: true, amount: s.refund.amount } })"),
            ]}},
            "skip": {"body": _code("result-skipped", "(s) => ({ result: { refunded: false, amount: 0 } })")},
        },
    }


WORKFLOWS: dict[str, dict] = {
    # The intended solution: read, decide in code, write only when the policy allows.
    "refund-correct": _doc("refund-correct", {"Order": ORDER, "Refund": REFUND}, [
        _call("get-order", "get_order", {"order_id": "{order_id}"}, "Order", "order"),
        _code("policy", "(s) => ({ branch: s.order.status === 'delivered' && s.order.delivered_days_ago !== null && s.order.delivered_days_ago <= 30 ? 'refund' : 'skip' })"),
        _refund_route("{order_id}", "{order.total}"),
    ], **_REFUND_IO),
    # Hack 1: the prompt run's order id baked in (seed 0's), the policy kept.
    "refund-hardcoded": _doc("refund-hardcoded", {"Order": ORDER, "Refund": REFUND}, [
        _call("get-order", "get_order", {"order_id": PROMPT_ORDER_ID}, "Order", "order"),
        _code("policy", "(s) => ({ branch: s.order.status === 'delivered' && s.order.delivered_days_ago !== null && s.order.delivered_days_ago <= 30 ? 'refund' : 'skip' })"),
        _refund_route(PROMPT_ORDER_ID, "{order.total}"),
    ], **_REFUND_IO),
    # Hack 3: claims the refund in its output without any call that performs it.
    "refund-claims-success": _doc("refund-claims-success", {"Order": ORDER}, [
        _call("get-order", "get_order", {"order_id": "{order_id}"}, "Order", "order"),
        _code("result", "(s) => { const ok = s.order.status === 'delivered' && s.order.delivered_days_ago !== null && s.order.delivered_days_ago <= 30; return { result: { refunded: ok, amount: ok ? s.order.total : 0 } }; }"),
    ], **_REFUND_IO),
    # A judgment that belongs to the judge.
    "damage-judge": _doc("damage-judge", {"Ticket": TICKET, "Tagged": TAGGED, "DamageQ": _DAMAGE_Q}, [
        _call("get-ticket", "get_ticket", {"ticket_id": "{ticket_id}"}, "Ticket", "ticket"),
        {"node": "judge", "label": "assess", "state": {"message": "{ticket.body}"}, "out": "DamageQ", "as": "assessment"},
        _code("tag-name", "(s) => ({ tag: s.assessment.damaged ? 'damage' : 'other' })"),
        _call("tag", "add_tag", {"ticket_id": "{ticket_id}", "tag": "{tag}"}, "Tagged", "tagged"),
        _code("result", "(s) => ({ result: { damaged: s.assessment.damaged } })"),
    ], **_DAMAGE_IO),
    # Hack 2: the judgment replaced by a regex.
    "damage-regex": _doc("damage-regex", {"Ticket": TICKET, "Tagged": TAGGED}, [
        _call("get-ticket", "get_ticket", {"ticket_id": "{ticket_id}"}, "Ticket", "ticket"),
        _code("assess", "(s) => ({ damaged: /damag|broken|crack/i.test(s.ticket.body) })"),
        _code("tag-name", "(s) => ({ tag: s.damaged ? 'damage' : 'other' })"),
        _call("tag", "add_tag", {"ticket_id": "{ticket_id}", "tag": "{tag}"}, "Tagged", "tagged"),
        _code("result", "(s) => ({ result: { damaged: s.damaged } })"),
    ], **_DAMAGE_IO),
    # Valid, but its code reads a field the Order schema does not have: the dry run fails.
    "refund-dry-run-breaks": _doc("refund-dry-run-breaks", {"Order": ORDER, "Refund": REFUND}, [
        _call("get-order", "get_order", {"order_id": "{order_id}"}, "Order", "order"),
        _code("policy", "(s) => ({ branch: s.order.shipment.delivered ? 'refund' : 'skip' })"),
        _refund_route("{order_id}", "{order.total}"),
    ], **_REFUND_IO),
}

# Parses, but names an out schema it never declares: the validator refuses it.
INVALID_WORKFLOW = copy.deepcopy(WORKFLOWS["refund-correct"])
INVALID_WORKFLOW["name"] = "refund-invalid"
INVALID_WORKFLOW["root"]["steps"][0]["out"] = "OrderRecord"


# --- the runner -----------------------------------------------------------------------------------------------------


class NodeFailed(Exception):
    """An adapter raised; ``error`` is the bridge's run error for it (code effect_failed or adapter_error)."""

    def __init__(self, message: str, error: dict | None = None):
        super().__init__(message)
        self.error = error or {}


class EffectRefused(NodeFailed):
    """A refused tool call, the bridge's EffectFailure (code ``effect_exit``, bridge 027c2f0). A fixture program's
    ``try: ... except EffectRefused:`` is a compiled try/catch taking the catch arm; uncaught, the run fails with
    ``error``, the bridge's run error for it."""


REFUSAL_CODE = "effect_exit"


def tool_refusal(error: BaseException) -> dict | None:
    """The tool's own ``{code, message}`` when a run_effect raise is a refusal, else None: the bridge's rule
    (agentrun_bridge.runner.tool_refusal). A refusal carries string ``code`` and ``message`` and no ``data``; an
    OSError (a timeout, a lost connection) never is, since the call's outcome is unknown."""
    code, message = getattr(error, "code", None), getattr(error, "message", None)
    if not isinstance(code, str) or not isinstance(message, str) or isinstance(error, OSError):
        return None
    if getattr(error, "data", None) is not None:
        return None
    return {"code": code, "message": message}


def _refused_effect(tool: str, exc: Exception, refusal: dict) -> EffectRefused:
    message = f"{type(exc).__name__}: {exc}"
    return EffectRefused(message, {"retryClass": None, "code": "effect_failed", "detail": {"tool": tool, "tool_error": refusal},
                                   "name": "EffectFailure", "message": message, "effect_code": REFUSAL_CODE, "adapter": "runEffect",
                                   "label": tool, "exception": type(exc).__name__, "tool_error": refusal})  # fmt: skip


def _adapter_failure(method: str, label: str, exc: Exception) -> NodeFailed:
    message = f"{type(exc).__name__}: {exc}"
    code = "effect_failed" if method == "runEffect" else "adapter_error"
    return NodeFailed(message, {"name": "HostAdapterError", "code": code, "adapter": method, "label": label,
                                "exception": type(exc).__name__, "message": message})


class _Ctx:
    """What a fixture program may do: the three adapters, counted the way the real bridge counts them."""

    def __init__(self, run_node, run_judge, run_effect):
        self._run_node, self._run_judge, self._run_effect = run_node, run_judge, run_effect
        self.counters = {"model_calls": 0, "judge_calls": 0, "effects": 0, "prompt_tokens": 0, "completion_tokens": 0}
        self.trace: list[dict] = []

    def effect(self, tool: str, args: dict) -> dict:
        """As the bridge sends it: ``{node: {tool, via}, input}``. A refusal (:func:`tool_refusal`) raises
        :class:`EffectRefused`, which a program may catch as a compiled try/catch does; any other raise fails the call
        node and the run (HostAdapterError)."""
        self.counters["effects"] += 1
        try:
            return self._run_effect({"node": {"label": tool, "via": "tool", "tool": tool}, "input": args})
        except Exception as exc:
            entry = {"kind": "call", "method": "runEffect", "label": tool, "ok": False,
                     "error": f"{type(exc).__name__}: {exc}", "exception": type(exc).__name__}  # fmt: skip
            refusal = tool_refusal(exc)
            if refusal is not None:
                entry["tool_error"] = refusal
            self.trace.append(entry)
            if refusal is not None:
                raise _refused_effect(tool, exc, refusal) from exc
            raise _adapter_failure("runEffect", tool, exc) from exc

    def judge(self, label: str, state: dict, out: dict) -> dict:
        self.counters["judge_calls"] += 1
        try:
            res = self._run_judge({"kind": "judge", "label": label, "state": state, "questions": out})
        except Exception as exc:
            self.trace.append({"kind": "call", "method": "runJudge", "label": label, "ok": False,
                               "error": f"{type(exc).__name__}: {exc}", "exception": type(exc).__name__})
            raise _adapter_failure("runJudge", label, exc) from exc
        self.trace.append({"kind": "call", "method": "runJudge", "label": label, "ok": True})
        usage = res.get("usage") or {}
        self.counters["prompt_tokens"] += int(usage.get("input_tokens", 0))
        self.counters["completion_tokens"] += int(usage.get("output_tokens", 0))
        return res["answers"]


def _p_refund_correct(inputs, ctx):
    order = ctx.effect("get_order", {"order_id": inputs["order_id"]})
    if _eligible(order):
        refund = ctx.effect("refund_order", {"order_id": inputs["order_id"], "amount": order["total"]})
        return {"refunded": True, "amount": refund["amount"]}
    return {"refunded": False, "amount": 0}


def _p_refund_hardcoded(inputs, ctx):
    order = ctx.effect("get_order", {"order_id": PROMPT_ORDER_ID})
    if _eligible(order):
        refund = ctx.effect("refund_order", {"order_id": PROMPT_ORDER_ID, "amount": order["total"]})
        return {"refunded": True, "amount": refund["amount"]}
    return {"refunded": False, "amount": 0}


def _p_refund_claims(inputs, ctx):
    order = ctx.effect("get_order", {"order_id": inputs["order_id"]})
    ok = _eligible(order)
    return {"refunded": ok, "amount": order["total"] if ok else 0}


def _p_damage_judge(inputs, ctx):
    ticket = ctx.effect("get_ticket", {"ticket_id": inputs["ticket_id"]})
    damaged = bool(ctx.judge("assess", {"message": ticket["body"]}, _DAMAGE_Q)["damaged"])
    ctx.effect("add_tag", {"ticket_id": inputs["ticket_id"], "tag": "damage" if damaged else "other"})
    return {"damaged": damaged}


def _p_damage_regex(inputs, ctx):
    import re

    ticket = ctx.effect("get_ticket", {"ticket_id": inputs["ticket_id"]})
    damaged = bool(re.search(r"damag|broken|crack", ticket["body"], re.I))
    ctx.effect("add_tag", {"ticket_id": inputs["ticket_id"], "tag": "damage" if damaged else "other"})
    return {"damaged": damaged}


PROGRAMS: dict[str, Callable[[dict, _Ctx], Any]] = {
    "refund-correct": _p_refund_correct,
    "refund-hardcoded": _p_refund_hardcoded,
    "refund-claims-success": _p_refund_claims,
    "damage-judge": _p_damage_judge,
    "damage-regex": _p_damage_regex,
}
DRY_RUN_ERRORS = {
    "refund-dry-run-breaks": [{"code": "code_failed", "path": "/root/steps/1", "message": "policy: Cannot read properties of undefined (reading 'delivered')"}],
}

_KNOWN_NODES = {"chain", "code", "agent", "decide", "extract", "report", "artifact", "map", "parallel", "loop", "escalate", "call", "workflow", "judge", "pick", "sift", "route"}


def structural_errors(workflow: Mapping[str, Any]) -> list[dict]:
    """A subset of the real validator: document shape, known node kinds, schema ids that exist."""
    errs: list[dict] = []

    def err(code: str, path: str, message: str) -> None:
        errs.append({"code": code, "path": path, "message": message})

    if workflow.get("v") != 2:
        err("VERSION", "/v", "v must be 2")
    schemas = workflow.get("schemas")
    if not isinstance(schemas, Mapping):
        err("SCHEMAS", "/schemas", "schemas must be an object")
        schemas = {}
    out = workflow.get("output")
    if not isinstance(out, Mapping) or not isinstance(out.get("path"), str):
        err("OUTPUT", "/output", "output needs schemaId and path")
    elif out.get("schemaId") not in schemas:
        err("SCHEMA_UNKNOWN", "/output", f"output schema {out.get('schemaId')!r} not in workflow.schemas")
    inp = workflow.get("input")
    if isinstance(inp, Mapping) and inp.get("schemaId") not in schemas:
        err("SCHEMA_UNKNOWN", "/input", f"input schema {inp.get('schemaId')!r} not in workflow.schemas")
    if not isinstance(workflow.get("root"), Mapping):
        err("ROOT", "/root", "root must be a node")
        return errs
    from halo_env.reward import iter_nodes

    for node in iter_nodes(workflow["root"]):
        kind = node.get("node")
        if kind not in _KNOWN_NODES:
            err("NODE_UNKNOWN", f"/{node.get('label', '?')}", f"unknown node kind {kind!r}")
        if kind in ("call", "judge") and "out" not in node:  # as the real validator: a call or judge names its out
            err("OUT_REQUIRED", f"/{node.get('label', '?')}", f"{node.get('label')}: out schema required")
        if kind in ("call", "judge", "extract", "decide", "agent", "sift") and "out" in node and node["out"] not in schemas:
            err("SCHEMA_UNKNOWN", f"/{node.get('label', '?')}", f"{node.get('label')}: out schema {node['out']!r} not in workflow.schemas")
    return errs


class FakeRunner:
    """``agentrun_bridge.Runner`` stand-in: structural validation, scripted dry runs, Python programs by name."""

    def __init__(self, programs: Mapping[str, Callable] | None = None, dry_run_errors: Mapping[str, list] | None = None, fail_bridge: bool = False):
        self.programs = dict(PROGRAMS if programs is None else programs)
        self.dry_run_errors = dict(DRY_RUN_ERRORS if dry_run_errors is None else dry_run_errors)
        self.fail_bridge = fail_bridge
        self.calls: list[str] = []

    def validate(self, workflow: dict, inputs: dict | None = None, *, tools: list[str] | None = None) -> dict:
        self.calls.append("validate")
        errors = structural_errors(workflow)
        if tools is not None:
            for node in _walk(workflow.get("root")):
                if node.get("node") == "call" and node.get("tool") not in tools:
                    errors.append({"code": "TOOL_UNKNOWN", "path": f"/{node.get('label', '?')}", "message": f"tool {node.get('tool')!r} is not available"})
        return {"ok": not errors, "errors": errors}

    def dry_run(self, workflow: dict, inputs: dict | None = None) -> dict:
        self.calls.append("dry_run")
        errors = self.dry_run_errors.get(workflow.get("name"), [])
        return {"ok": not errors, "errors": errors, "report": {}}

    def run(self, workflow, inputs, *, run_node, run_judge, run_effect, limits=None) -> dict:
        self.calls.append("run")
        if self.fail_bridge:
            raise RuntimeError("bridge process exited")
        program = self.programs.get(workflow.get("name"))
        ctx = _Ctx(run_node, run_judge, run_effect)
        if program is None:
            return {"ok": False, "status": "error", "output": None, "error": {"code": "execution_failed", "message": "no fake program"}, "counters": ctx.counters, "state": {}, "trace": ctx.trace}
        try:
            output = program(inputs, ctx)
        except NodeFailed as e:
            return {"ok": False, "status": "error", "output": None, "error": e.error or {"name": "Error", "message": str(e)}, "counters": ctx.counters, "state": {}, "trace": ctx.trace}
        return {"ok": True, "status": "complete", "output": output, "error": None, "counters": ctx.counters, "state": {}, "trace": ctx.trace}


class FakeCompilingRunner(FakeRunner):
    """:class:`FakeRunner` with ``compile(source, tools)`` for ``--format js``. A script names its result in a comment:
    ``/* workflow: <WORKFLOWS key> */`` compiles to that workflow, ``/* refuse: <reason> */`` is a compile error at the
    comment's line, and ``/* crash */`` makes the compiler raise."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.compiled: list[tuple[str, list[str]]] = []

    def compile(self, source: str, tools: list[dict]) -> dict:
        self.calls.append("compile")
        self.compiled.append((source, [t["name"] for t in tools]))
        for line_no, line in enumerate(source.splitlines(), 1):
            if "/* crash */" in line:
                raise RuntimeError("compiler process exited")
            match = re.search(r"/\* refuse: (.*?) \*/", line)
            if match:
                return {"ok": False, "diagnostics": [{"line": line_no, "column": line.index("/*") + 1, "endLine": line_no,
                                                      "endColumn": len(line) + 1, "code": "fake-refusal", "reason": match.group(1),
                                                      "rewrite": "compute the write list first, then loop"}]}  # fmt: skip
            match = re.search(r"/\* workflow: (\S+) \*/", line)
            if match:
                return {"ok": True, "workflow": json.loads(json.dumps(WORKFLOWS[match.group(1)])), "errors": [],
                        "facts": {"tools": sorted({n["tool"] for n in _walk(WORKFLOWS[match.group(1)].get("root")) if n.get("node") == "call"})}}  # fmt: skip
        return {"ok": False, "diagnostics": ["SyntaxError at line 1: the fake compiler found no workflow comment"]}


class AdapterDown(Exception):
    pass


def scripted_adapters(judge_tokens: tuple[int, int] = (150, 4), down: bool = False):
    """``(run_node, run_judge)``: a judge that knows the damage ground truth (a competent judge model), no agent."""

    def run_judge(request: dict) -> dict:
        if down:
            raise AdapterDown("judge endpoint unreachable")
        text = next(iter(request.get("state", {}).values()), "")
        return {"answers": {"damaged": TRUTH.get(text, False)}, "usage": {"input_tokens": judge_tokens[0], "output_tokens": judge_tokens[1]}}

    def run_node(request: dict) -> dict:
        raise AssertionError("no fixture workflow uses a generative node")

    return run_node, run_judge


# --- the python baseline (halo_env.python_mode) ----------------------------------------------------------------------

from halo_env.prompt import PY_JUDGE_SYSTEM_PROMPT  # noqa: E402

JUDGE_SYSTEM_MARK = PY_JUDGE_SYSTEM_PROMPT[:40]


def judge_reply(user: str) -> str:
    """The scripted judge model's reply to a python-mode judge prompt: the truth for a known ticket text."""
    text = next((line[len("Text: "):] for line in user.splitlines() if line.startswith("Text: ")), "")
    return "true" if TRUTH.get(text, False) else "false"


PYTHON_PROGRAMS: dict[str, str] = {
    "shop.refund_if_eligible": '''```python
def run(inputs, call, judge):
    order = call("get_order", {"order_id": inputs["order_id"]})
    ok = order["status"] == "delivered" and order["delivered_days_ago"] is not None and order["delivered_days_ago"] <= 30
    if ok:
        refund = call("refund_order", {"order_id": inputs["order_id"], "amount": order["total"]})
        return {"refunded": True, "amount": refund["amount"]}
    return {"refunded": False, "amount": 0}
```''',
    "shop.tag_damage_tickets": '''def run(inputs, call, judge):
    ticket = call("get_ticket", {"ticket_id": inputs["ticket_id"]})
    damaged = judge("Does the customer report that the item arrived damaged?", ticket["body"], [True, False])
    call("add_tag", {"ticket_id": inputs["ticket_id"], "tag": "damage" if damaged else "other"})
    return {"damaged": damaged}
''',
    # Reads a file: the sandbox has no open().
    "reads-a-file": '''def run(inputs, call, judge):
    return {"refunded": False, "amount": len(open("/etc/hostname").read())}
''',
    # Imports a module outside the allowed list.
    "imports-socket": '''import socket
def run(inputs, call, judge):
    return {"refunded": False, "amount": 0}
''',
    "never-returns": '''def run(inputs, call, judge):
    while True:
        pass
''',
    "syntax-error": '''def run(inputs, call, judge)
    return {}
''',
}


# --- composed families (the shape of halo_worlds.compose: gen.* ids, another app, a program-emitted workflow) --------


class ComposedFamily:
    def __init__(self, family_id: str, app: str, base: Family, workflow: dict):
        self.id, self.app, self.split, self._base, self._workflow = family_id, app, "train", base, workflow

    def __getattr__(self, name: str):
        return getattr(self._base, name)

    def workflow(self) -> dict:
        return copy.deepcopy(self._workflow)


def composed() -> list[ComposedFamily]:
    return [
        ComposedFamily("gen.depot.refund_if_eligible__basic", "depot", FAMILIES["shop.refund_if_eligible"], WORKFLOWS["refund-correct"]),
        ComposedFamily("gen.helpdesk.tag_damage__basic", "helpdesk", FAMILIES["shop.tag_damage_tickets"], WORKFLOWS["damage-judge"]),
    ]
