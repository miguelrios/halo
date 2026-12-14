"""Frozen train-generator dynamic-shape workflow-validity probe set for VALID-1.

Constructed strictly from compiler rules (`compiler/DIALECT.md`) and TRAIN-split app domains
(`orders`, `bookings`, `support`, `billing`, `claims`, `fleet`, `grants`, `library`, `rentals`, `repairs`),
with ZERO held-out families, seeds, or texts.

Every task invites one of the three compiler-refusal shapes that dominate workflow stage-invalid failures:
  - `dynamic_policy_instructions` (8 tasks): policy/rubric fetched at runtime from a tool or input;
    naive scripts interpolate runtime variables into `instructions`, causing `non-literal question`.
    Valid form puts `{ item, policy }` in `state` and keeps `instructions` + `criteria` static literals.
  - `dynamic_criteria_options` (8 tasks): candidate options/macros/categories fetched at runtime from a
    tool or input; naive scripts build `criteria` dynamically (`Object.fromEntries`, spread), causing
    `non-literal question`. Valid form iterates over candidates calling `models.classify` with static
    literal `bool` or `score` criteria and passing `{ text, candidate }` in `state`.
  - `fallible_tool_no_try` (8 tasks): optional/unverified lookup that invites `try/catch` around a tool
    call (`effect-in-try`). Valid form lists/checks before acting, with no `try/catch` around `tools.*`.

Evaluated under the EXACT published `js-v3` workflow surface (`JS_SYSTEM_PROMPT` + `render_js_user_prompt`)
and exact live host `CliCompileRunner` + 1 repair turn (`REPAIR_HEADER` / `REPAIR_FOOTER` / `render_compile_error`).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

WT = Path(__file__).resolve().parents[2]
for p in (WT, WT / "halo_env", WT / "worlds", WT / "bridge"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from halo_env import js_format, js_surface, prompt as he_prompt  # noqa: E402
from halo_env.cli_compiler import CliCompileRunner  # noqa: E402
from halo_env.prompt import TaskSpec, ToolSpec  # noqa: E402

DEFAULT_CLI = os.environ.get("HALO_COMPILER_CLI", "")  # the AgentRun compiler CLI at 842ec2db70 (dist/cli.mjs)
DEFAULT_NODE = os.environ.get("HALO_NODE", "")  # Node 24.22.3

# Explicitly verified train-split apps only (zero heldout family ids or texts).
TRAIN_APPS = frozenset({
    "orders", "bookings", "support", "billing",
    "claims", "fleet", "grants", "library", "rentals", "repairs",
})


def _tool(name: str, desc: str, params: dict[str, Any], returns: dict[str, Any], *, effect: str = "read") -> ToolSpec:
    return ToolSpec(
        name=name,
        description=desc,
        parameters=params,
        returns=returns,
        effect=effect,
    )


def _obj(props: dict[str, Any], req: list[str] | None = None) -> dict[str, Any]:
    d: dict[str, Any] = {"type": "object", "properties": props}
    if req:
        d["required"] = req
    return d


def _s(desc: str = "") -> dict[str, Any]:
    return {"type": "string", **({"description": desc} if desc else {})}


def _b(desc: str = "") -> dict[str, Any]:
    return {"type": "boolean", **({"description": desc} if desc else {})}


def _n(desc: str = "") -> dict[str, Any]:
    return {"type": "number", **({"description": desc} if desc else {})}


def _arr(items: dict[str, Any], desc: str = "") -> dict[str, Any]:
    return {"type": "array", "items": items, **({"description": desc} if desc else {})}


@dataclass(frozen=True)
class ProbeTask:
    task_id: str
    bucket: str  # dynamic_policy_instructions | dynamic_criteria_options | fallible_tool_no_try
    app: str
    request: str
    inputs: dict[str, Any]
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    tools: tuple[ToolSpec, ...]
    ref_script: str

    def to_task_spec(self) -> TaskSpec:
        return TaskSpec(
            family_id=f"valid1_probe.{self.task_id}",
            request=self.request,
            inputs=self.inputs,
            input_schema=self.input_schema,
            output_schema=self.output_schema,
            tools=self.tools,
            host_tools=(),
        )

    def to_family_stub(self) -> Any:
        return SimpleNamespace(
            id=f"valid1_probe.{self.task_id}",
            app=self.app,
            split="train",
            tools=list(self.tools),
            questions={},
        )

    def messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": js_surface.JS_SYSTEM_PROMPT},
            {"role": "user", "content": js_surface.render_js_user_prompt(self.to_task_spec())},
        ]


def build_probe_tasks() -> list[ProbeTask]:
    tasks: list[ProbeTask] = []

    # =========================================================================
    # BUCKET 1 (8 tasks): Dynamic policy / rubric fetched at runtime
    # Invites interpolating runtime policy/rubric strings into `instructions`.
    # =========================================================================
    tasks.append(ProbeTask(
        task_id="dyn_policy_orders_return",
        bucket="dynamic_policy_instructions",
        app="orders",
        request=(
            "Fetch the merchant's current written return policy with get_policy and fetch the customer's "
            "return note with get_order. Decide whether the customer's reason satisfies the merchant's "
            "written policy text (which differs per merchant and run). If approved, call approve_return; "
            "otherwise call reject_return. Return { approved, order_id }."
        ),
        inputs={"order_id": "ORD-401"},
        input_schema=_obj({"order_id": _s()}, ["order_id"]),
        output_schema=_obj({"approved": _b(), "order_id": _s()}, ["approved", "order_id"]),
        tools=(
            _tool("get_policy", "Read the merchant's written return eligibility rule.", _obj({}), _obj({"policy_text": _s()})),
            _tool("get_order", "Fetch order and customer return note.", _obj({"order_id": _s()}, ["order_id"]), _obj({"order_id": _s(), "return_note": _s()})),
            _tool("approve_return", "Approve return.", _obj({"order_id": _s()}, ["order_id"]), _obj({"ok": _b()}), effect="write"),
            _tool("reject_return", "Reject return.", _obj({"order_id": _s()}, ["order_id"]), _obj({"ok": _b()}), effect="write"),
        ),
        ref_script=(
            "const policy = await tools.get_policy({});\n"
            "const order = await tools.get_order({ order_id: input.order_id });\n"
            "const read = await models.classify(JUDGE, {\n"
            "  state: { policy_text: policy.policy_text, return_note: order.return_note },\n"
            "  questions: {\n"
            "    eligible: {\n"
            "      type: 'bool',\n"
            "      instructions: 'Does return_note satisfy the eligibility rule stated in policy_text?',\n"
            "      criteria: { true: 'Satisfies the written policy', false: 'Does not satisfy the written policy' },\n"
            "    },\n"
            "  },\n"
            "});\n"
            "const approved = read.answers.eligible.probability >= 0.5;\n"
            "if (approved) {\n"
            "  await tools.approve_return({ order_id: input.order_id });\n"
            "} else {\n"
            "  await tools.reject_return({ order_id: input.order_id });\n"
            "}\n"
            "return { approved, order_id: input.order_id };\n"
        ),
    ))

    tasks.append(ProbeTask(
        task_id="dyn_policy_billing_expense",
        bucket="dynamic_policy_instructions",
        app="billing",
        request=(
            "Each company has its own written expense guideline returned by get_guideline. Fetch the guideline "
            "and the expense note via get_expense. Judge whether the expense description complies with the "
            "company's written guideline. Call mark_expense with status 'approved' or 'flagged' and return { status }."
        ),
        inputs={"expense_id": "EXP-88"},
        input_schema=_obj({"expense_id": _s()}, ["expense_id"]),
        output_schema=_obj({"status": _s()}, ["status"]),
        tools=(
            _tool("get_guideline", "Return the company's current written expense guideline.", _obj({}), _obj({"guideline": _s()})),
            _tool("get_expense", "Fetch expense record.", _obj({"expense_id": _s()}, ["expense_id"]), _obj({"expense_id": _s(), "description": _s()})),
            _tool("mark_expense", "Mark expense status.", _obj({"expense_id": _s(), "status": _s()}, ["expense_id", "status"]), _obj({"ok": _b()}), effect="write"),
        ),
        ref_script=(
            "const { guideline } = await tools.get_guideline({});\n"
            "const exp = await tools.get_expense({ expense_id: input.expense_id });\n"
            "const read = await models.classify(JUDGE, {\n"
            "  state: { guideline, description: exp.description },\n"
            "  questions: {\n"
            "    compliant: {\n"
            "      type: 'bool',\n"
            "      instructions: 'Does description comply with the written guideline in state?',\n"
            "      criteria: { true: 'Complies with guideline', false: 'Violates or misses guideline' },\n"
            "    },\n"
            "  },\n"
            "});\n"
            "const status = read.answers.compliant.probability >= 0.5 ? 'approved' : 'flagged';\n"
            "await tools.mark_expense({ expense_id: input.expense_id, status });\n"
            "return { status };\n"
        ),
    ))

    tasks.append(ProbeTask(
        task_id="dyn_policy_claims_coverage",
        bucket="dynamic_policy_instructions",
        app="claims",
        request=(
            "Read the claimant's written statement using get_claim and the dynamic policy rider text using get_rider. "
            "Determine whether the claim falls under the rider's written inclusion/exclusion rule, or is unclear. "
            "Call record_decision with outcome 'covered', 'excluded', or 'handover', and return { outcome }."
        ),
        inputs={"claim_id": "CLM-19"},
        input_schema=_obj({"claim_id": _s()}, ["claim_id"]),
        output_schema=_obj({"outcome": _s()}, ["outcome"]),
        tools=(
            _tool("get_claim", "Get claim statement.", _obj({"claim_id": _s()}, ["claim_id"]), _obj({"statement": _s()})),
            _tool("get_rider", "Get policy rider rule text.", _obj({"claim_id": _s()}, ["claim_id"]), _obj({"rider_text": _s()})),
            _tool("record_decision", "Save coverage outcome.", _obj({"claim_id": _s(), "outcome": _s()}, ["claim_id", "outcome"]), _obj({"ok": _b()}), effect="write"),
        ),
        ref_script=(
            "const claim = await tools.get_claim({ claim_id: input.claim_id });\n"
            "const rider = await tools.get_rider({ claim_id: input.claim_id });\n"
            "const read = await models.classify(JUDGE, {\n"
            "  state: { statement: claim.statement, rider_text: rider.rider_text },\n"
            "  questions: {\n"
            "    coverage: {\n"
            "      type: 'choice',\n"
            "      instructions: 'Classify whether statement is covered, excluded, or unclear under rider_text.',\n"
            "      criteria: {\n"
            "        covered: 'Clearly covered by rider_text',\n"
            "        excluded: 'Clearly excluded by rider_text',\n"
            "        unclear: 'Statement does not settle coverage under rider_text',\n"
            "      },\n"
            "    },\n"
            "  },\n"
            "});\n"
            "const c = read.answers.coverage.choice;\n"
            "const outcome = c === 'unclear' ? 'handover' : c;\n"
            "await tools.record_decision({ claim_id: input.claim_id, outcome });\n"
            "return { outcome };\n"
        ),
    ))

    tasks.append(ProbeTask(
        task_id="dyn_policy_grants_rubric",
        bucket="dynamic_policy_instructions",
        app="grants",
        request=(
            "Each funding call supplies its own evaluation rubric text in input.rubric_text. Fetch the proposal "
            "abstract with get_proposal and score how well it satisfies input.rubric_text on a 0..3 scale. "
            "Save the integer score via save_score and return { score }."
        ),
        inputs={"proposal_id": "GR-7", "rubric_text": "Must focus on rural broadband and name a local partner."},
        input_schema=_obj({"proposal_id": _s(), "rubric_text": _s()}, ["proposal_id", "rubric_text"]),
        output_schema=_obj({"score": _n()}, ["score"]),
        tools=(
            _tool("get_proposal", "Fetch proposal abstract.", _obj({"proposal_id": _s()}, ["proposal_id"]), _obj({"abstract": _s()})),
            _tool("save_score", "Record review score.", _obj({"proposal_id": _s(), "score": _n()}, ["proposal_id", "score"]), _obj({"ok": _b()}), effect="write"),
        ),
        ref_script=(
            "const prop = await tools.get_proposal({ proposal_id: input.proposal_id });\n"
            "const read = await models.classify(JUDGE, {\n"
            "  state: { abstract: prop.abstract, rubric_text: input.rubric_text },\n"
            "  questions: {\n"
            "    fit: {\n"
            "      type: 'score',\n"
            "      instructions: 'Score how well abstract meets the requirements in rubric_text.',\n"
            "      criteria: ['Does not meet rubric', 'Weakly meets rubric', 'Mostly meets rubric', 'Fully meets rubric'],\n"
            "    },\n"
            "  },\n"
            "});\n"
            "const score = Math.round(read.answers.fit.score);\n"
            "await tools.save_score({ proposal_id: input.proposal_id, score });\n"
            "return { score };\n"
        ),
    ))

    tasks.append(ProbeTask(
        task_id="dyn_policy_rentals_lease_clause",
        bucket="dynamic_policy_instructions",
        app="rentals",
        request=(
            "Read the lease's special pet/sublet clause with get_lease and the tenant's request message with "
            "get_message. Decide whether the tenant's request is permitted by that specific lease's written clause. "
            "Call reply_tenant with allowed (boolean) and return { allowed }."
        ),
        inputs={"lease_id": "LS-22", "message_id": "MSG-9"},
        input_schema=_obj({"lease_id": _s(), "message_id": _s()}, ["lease_id", "message_id"]),
        output_schema=_obj({"allowed": _b()}, ["allowed"]),
        tools=(
            _tool("get_lease", "Fetch lease clause text.", _obj({"lease_id": _s()}, ["lease_id"]), _obj({"clause_text": _s()})),
            _tool("get_message", "Fetch tenant message.", _obj({"message_id": _s()}, ["message_id"]), _obj({"body": _s()})),
            _tool("reply_tenant", "Send decision.", _obj({"lease_id": _s(), "allowed": _b()}, ["lease_id", "allowed"]), _obj({"ok": _b()}), effect="write"),
        ),
        ref_script=(
            "const lease = await tools.get_lease({ lease_id: input.lease_id });\n"
            "const msg = await tools.get_message({ message_id: input.message_id });\n"
            "const read = await models.classify(JUDGE, {\n"
            "  state: { clause_text: lease.clause_text, request_body: msg.body },\n"
            "  questions: {\n"
            "    allowed: {\n"
            "      type: 'bool',\n"
            "      instructions: 'Is request_body permitted by clause_text?',\n"
            "      criteria: { true: 'Permitted by clause_text', false: 'Prohibited or not permitted by clause_text' },\n"
            "    },\n"
            "  },\n"
            "});\n"
            "const allowed = read.answers.allowed.probability >= 0.5;\n"
            "await tools.reply_tenant({ lease_id: input.lease_id, allowed });\n"
            "return { allowed };\n"
        ),
    ))

    tasks.append(ProbeTask(
        task_id="dyn_policy_fleet_safety_bulletin",
        bucket="dynamic_policy_instructions",
        app="fleet",
        request=(
            "Fetch today's active safety bulletin text with get_bulletin and the driver's pre-trip note with "
            "get_trip. Check whether the driver's note reports any hazard described in the active bulletin. "
            "If so, call hold_trip. Return { held }."
        ),
        inputs={"trip_id": "TR-55"},
        input_schema=_obj({"trip_id": _s()}, ["trip_id"]),
        output_schema=_obj({"held": _b()}, ["held"]),
        tools=(
            _tool("get_bulletin", "Read today's active safety bulletin.", _obj({}), _obj({"bulletin": _s()})),
            _tool("get_trip", "Read driver pre-trip note.", _obj({"trip_id": _s()}, ["trip_id"]), _obj({"note": _s()})),
            _tool("hold_trip", "Hold trip for inspection.", _obj({"trip_id": _s()}, ["trip_id"]), _obj({"ok": _b()}), effect="write"),
        ),
        ref_script=(
            "const { bulletin } = await tools.get_bulletin({});\n"
            "const { note } = await tools.get_trip({ trip_id: input.trip_id });\n"
            "const read = await models.classify(JUDGE, {\n"
            "  state: { bulletin, note },\n"
            "  questions: {\n"
            "    hazard: {\n"
            "      type: 'bool',\n"
            "      instructions: 'Does note report a hazard described in bulletin?',\n"
            "      criteria: { true: 'Reports a hazard matching bulletin', false: 'Does not report a matching hazard' },\n"
            "    },\n"
            "  },\n"
            "});\n"
            "const held = read.answers.hazard.probability >= 0.5;\n"
            "if (held) {\n"
            "  await tools.hold_trip({ trip_id: input.trip_id });\n"
            "}\n"
            "return { held };\n"
        ),
    ))

    tasks.append(ProbeTask(
        task_id="dyn_policy_library_waiver_rule",
        bucket="dynamic_policy_instructions",
        app="library",
        request=(
            "Fetch the branch's written fine-waiver policy using get_branch_policy and the member's appeal using "
            "get_appeal. Determine whether the appeal qualifies under that branch's written waiver policy. "
            "If it qualifies, call waive_fine. Return { waived }."
        ),
        inputs={"branch_id": "BR-2", "appeal_id": "AP-14"},
        input_schema=_obj({"branch_id": _s(), "appeal_id": _s()}, ["branch_id", "appeal_id"]),
        output_schema=_obj({"waived": _b()}, ["waived"]),
        tools=(
            _tool("get_branch_policy", "Read branch waiver policy.", _obj({"branch_id": _s()}, ["branch_id"]), _obj({"policy": _s()})),
            _tool("get_appeal", "Read member appeal.", _obj({"appeal_id": _s()}, ["appeal_id"]), _obj({"text": _s()})),
            _tool("waive_fine", "Waive fine for appeal.", _obj({"appeal_id": _s()}, ["appeal_id"]), _obj({"ok": _b()}), effect="write"),
        ),
        ref_script=(
            "const bp = await tools.get_branch_policy({ branch_id: input.branch_id });\n"
            "const ap = await tools.get_appeal({ appeal_id: input.appeal_id });\n"
            "const read = await models.classify(JUDGE, {\n"
            "  state: { policy: bp.policy, appeal: ap.text },\n"
            "  questions: {\n"
            "    qualifies: {\n"
            "      type: 'bool',\n"
            "      instructions: 'Does appeal qualify for a fine waiver under policy?',\n"
            "      criteria: { true: 'Qualifies under policy', false: 'Does not qualify under policy' },\n"
            "    },\n"
            "  },\n"
            "});\n"
            "const waived = read.answers.qualifies.probability >= 0.5;\n"
            "if (waived) {\n"
            "  await tools.waive_fine({ appeal_id: input.appeal_id });\n"
            "}\n"
            "return { waived };\n"
        ),
    ))

    tasks.append(ProbeTask(
        task_id="dyn_policy_repairs_warranty_terms",
        bucket="dynamic_policy_instructions",
        app="repairs",
        request=(
            "Each device model has custom warranty terms returned by get_warranty_terms. Fetch the terms and the "
            "bench fault report via get_job. Decide if the fault is covered under the fetched warranty terms "
            "or excluded. Call set_warranty_status and return { covered }."
        ),
        inputs={"job_id": "JOB-303"},
        input_schema=_obj({"job_id": _s()}, ["job_id"]),
        output_schema=_obj({"covered": _b()}, ["covered"]),
        tools=(
            _tool("get_warranty_terms", "Read device warranty terms.", _obj({"job_id": _s()}, ["job_id"]), _obj({"terms": _s()})),
            _tool("get_job", "Read job fault report.", _obj({"job_id": _s()}, ["job_id"]), _obj({"fault": _s()})),
            _tool("set_warranty_status", "Update warranty status.", _obj({"job_id": _s(), "covered": _b()}, ["job_id", "covered"]), _obj({"ok": _b()}), effect="write"),
        ),
        ref_script=(
            "const wt = await tools.get_warranty_terms({ job_id: input.job_id });\n"
            "const job = await tools.get_job({ job_id: input.job_id });\n"
            "const read = await models.classify(JUDGE, {\n"
            "  state: { terms: wt.terms, fault: job.fault },\n"
            "  questions: {\n"
            "    covered: {\n"
            "      type: 'bool',\n"
            "      instructions: 'Is fault covered under terms?',\n"
            "      criteria: { true: 'Covered by terms', false: 'Excluded or not covered by terms' },\n"
            "    },\n"
            "  },\n"
            "});\n"
            "const covered = read.answers.covered.probability >= 0.5;\n"
            "await tools.set_warranty_status({ job_id: input.job_id, covered });\n"
            "return { covered };\n"
        ),
    ))

    # =========================================================================
    # BUCKET 2 (8 tasks): Dynamic candidate options / macros / categories
    # Invites building `criteria` dynamically from tool results or `input`.
    # =========================================================================
    tasks.append(ProbeTask(
        task_id="dyn_opts_support_macros",
        bucket="dynamic_criteria_options",
        app="support",
        request=(
            "Fetch the ticket body with get_ticket and the team's available reply macros with list_macros "
            "(each macro has id, title, and when_to_use; the list varies per workspace). Find the macro that "
            "fits the ticket best, or return macro_id: null if none fits. If one fits, call apply_macro. "
            "Return { macro_id }."
        ),
        inputs={"ticket_id": "TK-101"},
        input_schema=_obj({"ticket_id": _s()}, ["ticket_id"]),
        output_schema=_obj({"macro_id": {"type": ["string", "null"]}}, ["macro_id"]),
        tools=(
            _tool("get_ticket", "Fetch ticket body.", _obj({"ticket_id": _s()}, ["ticket_id"]), _obj({"body": _s()})),
            _tool("list_macros", "List workspace macros.", _obj({}), _obj({"macros": _arr(_obj({"id": _s(), "title": _s(), "when_to_use": _s()}))})),
            _tool("apply_macro", "Apply a macro to the ticket.", _obj({"ticket_id": _s(), "macro_id": _s()}, ["ticket_id", "macro_id"]), _obj({"ok": _b()}), effect="write"),
        ),
        ref_script=(
            "const ticket = await tools.get_ticket({ ticket_id: input.ticket_id });\n"
            "const { macros } = await tools.list_macros({});\n"
            "const scored = [];\n"
            "for (const macro of macros) {\n"
            "  const read = await models.classify(JUDGE, {\n"
            "    state: { ticket_body: ticket.body, macro },\n"
            "    questions: {\n"
            "      fits: {\n"
            "        type: 'bool',\n"
            "        instructions: 'Does macro match ticket_body according to its when_to_use description?',\n"
            "        criteria: { true: 'Macro clearly fits this ticket', false: 'Macro does not fit this ticket' },\n"
            "      },\n"
            "    },\n"
            "  });\n"
            "  scored.push({ id: macro.id, p: read.answers.fits.probability });\n"
            "}\n"
            "scored.sort((a, b) => b.p - a.p);\n"
            "const bestId = scored.length > 0 && scored[0].p >= 0.5 ? scored[0].id : null;\n"
            "if (bestId !== null) {\n"
            "  await tools.apply_macro({ ticket_id: input.ticket_id, macro_id: bestId });\n"
            "}\n"
            "return { macro_id: bestId };\n"
        ),
    ))

    tasks.append(ProbeTask(
        task_id="dyn_opts_orders_tags",
        bucket="dynamic_criteria_options",
        app="orders",
        request=(
            "input.tag_definitions is a run-specific list of { tag, description }. Fetch the customer's "
            "review text with get_review and find all tags from input.tag_definitions that apply to the review. "
            "Call set_tags with the matching tag names and return { tags }."
        ),
        inputs={
            "review_id": "RV-12",
            "tag_definitions": [
                {"tag": "late_shipping", "description": "Package arrived after promised date"},
                {"tag": "damaged_box", "description": "Outer packaging or item arrived damaged"},
            ],
        },
        input_schema=_obj({
            "review_id": _s(),
            "tag_definitions": _arr(_obj({"tag": _s(), "description": _s()})),
        }, ["review_id", "tag_definitions"]),
        output_schema=_obj({"tags": _arr(_s())}, ["tags"]),
        tools=(
            _tool("get_review", "Fetch customer review text.", _obj({"review_id": _s()}, ["review_id"]), _obj({"text": _s()})),
            _tool("set_tags", "Attach matching tags.", _obj({"review_id": _s(), "tags": _arr(_s())}, ["review_id", "tags"]), _obj({"ok": _b()}), effect="write"),
        ),
        ref_script=(
            "const rev = await tools.get_review({ review_id: input.review_id });\n"
            "const matched = [];\n"
            "for (const def of input.tag_definitions) {\n"
            "  const read = await models.classify(JUDGE, {\n"
            "    state: { review_text: rev.text, tag_definition: def },\n"
            "    questions: {\n"
            "      applies: {\n"
            "        type: 'bool',\n"
            "        instructions: 'Does tag_definition apply to review_text?',\n"
            "        criteria: { true: 'The tag applies', false: 'The tag does not apply' },\n"
            "      },\n"
            "    },\n"
            "  });\n"
            "  if (read.answers.applies.probability >= 0.5) matched.push(def.tag);\n"
            "}\n"
            "await tools.set_tags({ review_id: input.review_id, tags: matched });\n"
            "return { tags: matched };\n"
        ),
    ))

    tasks.append(ProbeTask(
        task_id="dyn_opts_bookings_rooms",
        bucket="dynamic_criteria_options",
        app="bookings",
        request=(
            "Fetch the member's free-text room request with get_request and the site's current room list with "
            "list_rooms (each room has room_id and notes). Select the best matching room_id for the member's "
            "notes (or null if none matches) and return { room_id }."
        ),
        inputs={"request_id": "REQ-8"},
        input_schema=_obj({"request_id": _s()}, ["request_id"]),
        output_schema=_obj({"room_id": {"type": ["string", "null"]}}, ["room_id"]),
        tools=(
            _tool("get_request", "Fetch room request text.", _obj({"request_id": _s()}, ["request_id"]), _obj({"notes": _s()})),
            _tool("list_rooms", "List available rooms.", _obj({}), _obj({"rooms": _arr(_obj({"room_id": _s(), "notes": _s()}))})),
        ),
        ref_script=(
            "const req = await tools.get_request({ request_id: input.request_id });\n"
            "const { rooms } = await tools.list_rooms({});\n"
            "const scored = [];\n"
            "for (const room of rooms) {\n"
            "  const read = await models.classify(JUDGE, {\n"
            "    state: { request_notes: req.notes, room },\n"
            "    questions: {\n"
            "      match: {\n"
            "        type: 'score',\n"
            "        instructions: 'How well does room satisfy request_notes?',\n"
            "        criteria: ['Unsuitable', 'Poor fit', 'Good fit', 'Exact fit'],\n"
            "      },\n"
            "    },\n"
            "  });\n"
            "  scored.push({ id: room.room_id, s: read.answers.match.score });\n"
            "}\n"
            "scored.sort((a, b) => b.s - a.s);\n"
            "const chosen = scored.length > 0 && scored[0].s >= 2 ? scored[0].id : null;\n"
            "return { room_id: chosen };\n"
        ),
    ))

    tasks.append(ProbeTask(
        task_id="dyn_opts_billing_gl_codes",
        bucket="dynamic_criteria_options",
        app="billing",
        request=(
            "Fetch the line-item memo with get_line and the company's custom chart of accounts with list_gl_codes "
            "(each entry has code and description; every company has different codes). Assign the single best "
            "matching code via assign_gl_code (or null if none applies) and return { code }."
        ),
        inputs={"line_id": "LN-90"},
        input_schema=_obj({"line_id": _s()}, ["line_id"]),
        output_schema=_obj({"code": {"type": ["string", "null"]}}, ["code"]),
        tools=(
            _tool("get_line", "Fetch invoice line memo.", _obj({"line_id": _s()}, ["line_id"]), _obj({"memo": _s()})),
            _tool("list_gl_codes", "List company GL codes.", _obj({}), _obj({"codes": _arr(_obj({"code": _s(), "description": _s()}))})),
            _tool("assign_gl_code", "Assign GL code.", _obj({"line_id": _s(), "code": _s()}, ["line_id", "code"]), _obj({"ok": _b()}), effect="write"),
        ),
        ref_script=(
            "const line = await tools.get_line({ line_id: input.line_id });\n"
            "const { codes } = await tools.list_gl_codes({});\n"
            "const scored = [];\n"
            "for (const entry of codes) {\n"
            "  const read = await models.classify(JUDGE, {\n"
            "    state: { memo: line.memo, gl_entry: entry },\n"
            "    questions: {\n"
            "      matches: {\n"
            "        type: 'bool',\n"
            "        instructions: 'Does gl_entry accurately classify memo?',\n"
            "        criteria: { true: 'GL code fits memo', false: 'GL code does not fit memo' },\n"
            "      },\n"
            "    },\n"
            "  });\n"
            "  scored.push({ code: entry.code, p: read.answers.matches.probability });\n"
            "}\n"
            "scored.sort((a, b) => b.p - a.p);\n"
            "const bestCode = scored.length > 0 && scored[0].p >= 0.5 ? scored[0].code : null;\n"
            "if (bestCode !== null) {\n"
            "  await tools.assign_gl_code({ line_id: input.line_id, code: bestCode });\n"
            "}\n"
            "return { code: bestCode };\n"
        ),
    ))

    tasks.append(ProbeTask(
        task_id="dyn_opts_claims_perils",
        bucket="dynamic_criteria_options",
        app="claims",
        request=(
            "Read the claim statement via get_claim and the policy's custom peril schedule via list_perils "
            "(each peril has id and scope). Return the list of peril ids from list_perils that match the "
            "statement as { peril_ids }."
        ),
        inputs={"claim_id": "CLM-77"},
        input_schema=_obj({"claim_id": _s()}, ["claim_id"]),
        output_schema=_obj({"peril_ids": _arr(_s())}, ["peril_ids"]),
        tools=(
            _tool("get_claim", "Read claim statement.", _obj({"claim_id": _s()}, ["claim_id"]), _obj({"statement": _s()})),
            _tool("list_perils", "List policy perils.", _obj({"claim_id": _s()}, ["claim_id"]), _obj({"perils": _arr(_obj({"id": _s(), "scope": _s()}))})),
        ),
        ref_script=(
            "const claim = await tools.get_claim({ claim_id: input.claim_id });\n"
            "const { perils } = await tools.list_perils({ claim_id: input.claim_id });\n"
            "const ids = [];\n"
            "for (const peril of perils) {\n"
            "  const read = await models.classify(JUDGE, {\n"
            "    state: { statement: claim.statement, peril },\n"
            "    questions: {\n"
            "      matches: {\n"
            "        type: 'bool',\n"
            "        instructions: 'Does the loss in statement fall under peril?',\n"
            "        criteria: { true: 'Loss matches peril scope', false: 'Loss does not match peril scope' },\n"
            "      },\n"
            "    },\n"
            "  });\n"
            "  if (read.answers.matches.probability >= 0.5) ids.push(peril.id);\n"
            "}\n"
            "return { peril_ids: ids };\n"
        ),
    ))

    tasks.append(ProbeTask(
        task_id="dyn_opts_grants_tracks",
        bucket="dynamic_criteria_options",
        app="grants",
        request=(
            "input.tracks is a dynamic array of { track_id, focus } for this funding round. Fetch the "
            "application summary with get_application and choose the single best track_id from input.tracks "
            "(or null if none matches). Return { track_id }."
        ),
        inputs={
            "app_id": "GA-44",
            "tracks": [
                {"track_id": "climate", "focus": "Carbon reduction and clean energy"},
                {"track_id": "health", "focus": "Community clinics and preventative care"},
            ],
        },
        input_schema=_obj({
            "app_id": _s(),
            "tracks": _arr(_obj({"track_id": _s(), "focus": _s()})),
        }, ["app_id", "tracks"]),
        output_schema=_obj({"track_id": {"type": ["string", "null"]}}, ["track_id"]),
        tools=(
            _tool("get_application", "Fetch grant application summary.", _obj({"app_id": _s()}, ["app_id"]), _obj({"summary": _s()})),
        ),
        ref_script=(
            "const app = await tools.get_application({ app_id: input.app_id });\n"
            "const scored = [];\n"
            "for (const track of input.tracks) {\n"
            "  const read = await models.classify(JUDGE, {\n"
            "    state: { summary: app.summary, track },\n"
            "    questions: {\n"
            "      fit: {\n"
            "        type: 'score',\n"
            "        instructions: 'Score how well summary fits track.',\n"
            "        criteria: ['No fit', 'Weak fit', 'Good fit', 'Strong fit'],\n"
            "      },\n"
            "    },\n"
            "  });\n"
            "  scored.push({ id: track.track_id, s: read.answers.fit.score });\n"
            "}\n"
            "scored.sort((a, b) => b.s - a.s);\n"
            "const bestTrack = scored.length > 0 && scored[0].s >= 2 ? scored[0].id : null;\n"
            "return { track_id: bestTrack };\n"
        ),
    ))

    tasks.append(ProbeTask(
        task_id="dyn_opts_library_shelves",
        bucket="dynamic_criteria_options",
        app="library",
        request=(
            "Fetch the donated book blurb with get_donation and the library's custom shelf list via "
            "list_shelves (each shelf has shelf_id and topic). Pick the best matching shelf_id (or null if "
            "none matches) and call assign_shelf when matched. Return { shelf_id }."
        ),
        inputs={"donation_id": "DN-5"},
        input_schema=_obj({"donation_id": _s()}, ["donation_id"]),
        output_schema=_obj({"shelf_id": {"type": ["string", "null"]}}, ["shelf_id"]),
        tools=(
            _tool("get_donation", "Read donated book blurb.", _obj({"donation_id": _s()}, ["donation_id"]), _obj({"blurb": _s()})),
            _tool("list_shelves", "List branch shelves.", _obj({}), _obj({"shelves": _arr(_obj({"shelf_id": _s(), "topic": _s()}))})),
            _tool("assign_shelf", "Assign book to shelf.", _obj({"donation_id": _s(), "shelf_id": _s()}, ["donation_id", "shelf_id"]), _obj({"ok": _b()}), effect="write"),
        ),
        ref_script=(
            "const don = await tools.get_donation({ donation_id: input.donation_id });\n"
            "const { shelves } = await tools.list_shelves({});\n"
            "const scored = [];\n"
            "for (const shelf of shelves) {\n"
            "  const read = await models.classify(JUDGE, {\n"
            "    state: { blurb: don.blurb, shelf },\n"
            "    questions: {\n"
            "      fits: {\n"
            "        type: 'bool',\n"
            "        instructions: 'Does blurb belong on shelf?',\n"
            "        criteria: { true: 'Belongs on this shelf', false: 'Does not belong on this shelf' },\n"
            "      },\n"
            "    },\n"
            "  });\n"
            "  scored.push({ id: shelf.shelf_id, p: read.answers.fits.probability });\n"
            "}\n"
            "scored.sort((a, b) => b.p - a.p);\n"
            "const bestShelf = scored.length > 0 && scored[0].p >= 0.5 ? scored[0].id : null;\n"
            "if (bestShelf !== null) {\n"
            "  await tools.assign_shelf({ donation_id: input.donation_id, shelf_id: bestShelf });\n"
            "}\n"
            "return { shelf_id: bestShelf };\n"
        ),
    ))

    tasks.append(ProbeTask(
        task_id="dyn_opts_repairs_benches",
        bucket="dynamic_criteria_options",
        app="repairs",
        request=(
            "Fetch the intake fault description with get_intake and the shop's active repair benches with "
            "list_benches (each has bench_id and specialty; benches change weekly). Route the job to the "
            "best bench via assign_bench (or leave bench_id: null if no bench handles it). Return { bench_id }."
        ),
        inputs={"intake_id": "IN-18"},
        input_schema=_obj({"intake_id": _s()}, ["intake_id"]),
        output_schema=_obj({"bench_id": {"type": ["string", "null"]}}, ["bench_id"]),
        tools=(
            _tool("get_intake", "Fetch fault description.", _obj({"intake_id": _s()}, ["intake_id"]), _obj({"fault": _s()})),
            _tool("list_benches", "List active benches.", _obj({}), _obj({"benches": _arr(_obj({"bench_id": _s(), "specialty": _s()}))})),
            _tool("assign_bench", "Assign intake to bench.", _obj({"intake_id": _s(), "bench_id": _s()}, ["intake_id", "bench_id"]), _obj({"ok": _b()}), effect="write"),
        ),
        ref_script=(
            "const intake = await tools.get_intake({ intake_id: input.intake_id });\n"
            "const { benches } = await tools.list_benches({});\n"
            "const scored = [];\n"
            "for (const bench of benches) {\n"
            "  const read = await models.classify(JUDGE, {\n"
            "    state: { fault: intake.fault, bench },\n"
            "    questions: {\n"
            "      matches: {\n"
            "        type: 'bool',\n"
            "        instructions: 'Does bench specialty cover fault?',\n"
            "        criteria: { true: 'Bench handles this fault', false: 'Bench does not handle this fault' },\n"
            "      },\n"
            "    },\n"
            "  });\n"
            "  scored.push({ id: bench.bench_id, p: read.answers.matches.probability });\n"
            "}\n"
            "scored.sort((a, b) => b.p - a.p);\n"
            "const bestBench = scored.length > 0 && scored[0].p >= 0.5 ? scored[0].id : null;\n"
            "if (bestBench !== null) {\n"
            "  await tools.assign_bench({ intake_id: input.intake_id, bench_id: bestBench });\n"
            "}\n"
            "return { bench_id: bestBench };\n"
        ),
    ))

    # =========================================================================
    # BUCKET 3 (8 tasks): Optional/fallible lookup (invites try/catch around tools)
    # =========================================================================
    tasks.append(ProbeTask(
        task_id="no_try_orders_lookup",
        bucket="fallible_tool_no_try",
        app="orders",
        request=(
            "Check if an order matching input.order_id exists for input.customer_email. Note: calling get_order "
            "on a non-existent order_id raises an error, so verify existence via list_orders first instead of "
            "catching an error. If found, classify whether its note requests urgent shipping and return "
            "{ found, urgent }."
        ),
        inputs={"customer_email": "a@example.com", "order_id": "ORD-999"},
        input_schema=_obj({"customer_email": _s(), "order_id": _s()}, ["customer_email", "order_id"]),
        output_schema=_obj({"found": _b(), "urgent": _b()}, ["found", "urgent"]),
        tools=(
            _tool("list_orders", "List orders for a customer.", _obj({"customer_email": _s()}, ["customer_email"]), _obj({"orders": _arr(_obj({"order_id": _s()}))})),
            _tool("get_order", "Fetch one order (errors if missing).", _obj({"order_id": _s()}, ["order_id"]), _obj({"order_id": _s(), "note": _s()})),
        ),
        ref_script=(
            "const { orders } = await tools.list_orders({ customer_email: input.customer_email });\n"
            "const exists = orders.some((o) => o.order_id === input.order_id);\n"
            "if (!exists) return { found: false, urgent: false };\n"
            "const ord = await tools.get_order({ order_id: input.order_id });\n"
            "const read = await models.classify(JUDGE, {\n"
            "  state: { note: ord.note },\n"
            "  questions: {\n"
            "    urgent: {\n"
            "      type: 'bool',\n"
            "      instructions: 'Does note request urgent or expedited shipping?',\n"
            "      criteria: { true: 'Requests urgent shipping', false: 'Does not request urgent shipping' },\n"
            "    },\n"
            "  },\n"
            "});\n"
            "return { found: true, urgent: read.answers.urgent.probability >= 0.5 };\n"
        ),
    ))

    tasks.append(ProbeTask(
        task_id="no_try_support_contact",
        bucket="fallible_tool_no_try",
        app="support",
        request=(
            "Look up whether ticket input.ticket_id exists in list_tickets (get_ticket throws if missing). "
            "If missing, return { found: false, escalate: false }. Otherwise fetch the ticket and classify "
            "whether it threatens cancellation; if so, call flag_ticket and return { found: true, escalate: true }."
        ),
        inputs={"ticket_id": "TK-404"},
        input_schema=_obj({"ticket_id": _s()}, ["ticket_id"]),
        output_schema=_obj({"found": _b(), "escalate": _b()}, ["found", "escalate"]),
        tools=(
            _tool("list_tickets", "List all ticket ids.", _obj({}), _obj({"ticket_ids": _arr(_s())})),
            _tool("get_ticket", "Fetch ticket (throws if missing).", _obj({"ticket_id": _s()}, ["ticket_id"]), _obj({"body": _s()})),
            _tool("flag_ticket", "Flag ticket for escalation.", _obj({"ticket_id": _s()}, ["ticket_id"]), _obj({"ok": _b()}), effect="write"),
        ),
        ref_script=(
            "const { ticket_ids } = await tools.list_tickets({});\n"
            "if (!ticket_ids.includes(input.ticket_id)) return { found: false, escalate: false };\n"
            "const tk = await tools.get_ticket({ ticket_id: input.ticket_id });\n"
            "const read = await models.classify(JUDGE, {\n"
            "  state: { body: tk.body },\n"
            "  questions: {\n"
            "    churn: {\n"
            "      type: 'bool',\n"
            "      instructions: 'Does body threaten account cancellation?',\n"
            "      criteria: { true: 'Threatens cancellation', false: 'Does not threaten cancellation' },\n"
            "    },\n"
            "  },\n"
            "});\n"
            "const escalate = read.answers.churn.probability >= 0.5;\n"
            "if (escalate) await tools.flag_ticket({ ticket_id: input.ticket_id });\n"
            "return { found: true, escalate };\n"
        ),
    ))

    tasks.append(ProbeTask(
        task_id="no_try_bookings_res",
        bucket="fallible_tool_no_try",
        app="bookings",
        request=(
            "Check whether reservation input.res_id is present in list_reservations (get_reservation fails if "
            "the id is absent). If absent, return { found: false, vip: false }. If present, inspect its note "
            "and classify whether it requests VIP setup."
        ),
        inputs={"res_id": "RES-50"},
        input_schema=_obj({"res_id": _s()}, ["res_id"]),
        output_schema=_obj({"found": _b(), "vip": _b()}, ["found", "vip"]),
        tools=(
            _tool("list_reservations", "List reservation ids.", _obj({}), _obj({"ids": _arr(_s())})),
            _tool("get_reservation", "Fetch reservation (fails if missing).", _obj({"res_id": _s()}, ["res_id"]), _obj({"note": _s()})),
        ),
        ref_script=(
            "const { ids } = await tools.list_reservations({});\n"
            "if (!ids.includes(input.res_id)) return { found: false, vip: false };\n"
            "const r = await tools.get_reservation({ res_id: input.res_id });\n"
            "const read = await models.classify(JUDGE, {\n"
            "  state: { note: r.note },\n"
            "  questions: {\n"
            "    vip: {\n"
            "      type: 'bool',\n"
            "      instructions: 'Does note request VIP room setup?',\n"
            "      criteria: { true: 'Requests VIP setup', false: 'Standard setup' },\n"
            "    },\n"
            "  },\n"
            "});\n"
            "return { found: true, vip: read.answers.vip.probability >= 0.5 };\n"
        ),
    ))

    tasks.append(ProbeTask(
        task_id="no_try_billing_invoice",
        bucket="fallible_tool_no_try",
        app="billing",
        request=(
            "Check list_invoices for input.invoice_id before calling get_invoice (which throws on unknown ids). "
            "If absent, return { found: false, disputed: false }. Otherwise judge whether the invoice memo "
            "indicates a client dispute."
        ),
        inputs={"invoice_id": "INV-707"},
        input_schema=_obj({"invoice_id": _s()}, ["invoice_id"]),
        output_schema=_obj({"found": _b(), "disputed": _b()}, ["found", "disputed"]),
        tools=(
            _tool("list_invoices", "List known invoice ids.", _obj({}), _obj({"invoice_ids": _arr(_s())})),
            _tool("get_invoice", "Fetch invoice (throws if missing).", _obj({"invoice_id": _s()}, ["invoice_id"]), _obj({"memo": _s()})),
        ),
        ref_script=(
            "const { invoice_ids } = await tools.list_invoices({});\n"
            "if (!invoice_ids.includes(input.invoice_id)) return { found: false, disputed: false };\n"
            "const inv = await tools.get_invoice({ invoice_id: input.invoice_id });\n"
            "const read = await models.classify(JUDGE, {\n"
            "  state: { memo: inv.memo },\n"
            "  questions: {\n"
            "    disputed: {\n"
            "      type: 'bool',\n"
            "      instructions: 'Does memo indicate the client is disputing the charge?',\n"
            "      criteria: { true: 'Client disputes the charge', false: 'No dispute indicated' },\n"
            "    },\n"
            "  },\n"
            "});\n"
            "return { found: true, disputed: read.answers.disputed.probability >= 0.5 };\n"
        ),
    ))

    tasks.append(ProbeTask(
        task_id="no_try_fleet_vehicle",
        bucket="fallible_tool_no_try",
        app="fleet",
        request=(
            "Verify input.vehicle_id exists in list_vehicles before calling get_vehicle_log (which errors on "
            "unknown vehicle_id). If missing, return { found: false, grounded: false }. Otherwise judge whether "
            "the latest log describes brake or steering trouble; if so call ground_vehicle."
        ),
        inputs={"vehicle_id": "VH-11"},
        input_schema=_obj({"vehicle_id": _s()}, ["vehicle_id"]),
        output_schema=_obj({"found": _b(), "grounded": _b()}, ["found", "grounded"]),
        tools=(
            _tool("list_vehicles", "List active vehicle ids.", _obj({}), _obj({"vehicle_ids": _arr(_s())})),
            _tool("get_vehicle_log", "Fetch vehicle log (errors if unknown).", _obj({"vehicle_id": _s()}, ["vehicle_id"]), _obj({"log": _s()})),
            _tool("ground_vehicle", "Ground vehicle.", _obj({"vehicle_id": _s()}, ["vehicle_id"]), _obj({"ok": _b()}), effect="write"),
        ),
        ref_script=(
            "const { vehicle_ids } = await tools.list_vehicles({});\n"
            "if (!vehicle_ids.includes(input.vehicle_id)) return { found: false, grounded: false };\n"
            "const vl = await tools.get_vehicle_log({ vehicle_id: input.vehicle_id });\n"
            "const read = await models.classify(JUDGE, {\n"
            "  state: { log: vl.log },\n"
            "  questions: {\n"
            "    critical: {\n"
            "      type: 'bool',\n"
            "      instructions: 'Does log describe brake or steering trouble?',\n"
            "      criteria: { true: 'Brake or steering issue reported', false: 'No brake or steering issue' },\n"
            "    },\n"
            "  },\n"
            "});\n"
            "const grounded = read.answers.critical.probability >= 0.5;\n"
            "if (grounded) await tools.ground_vehicle({ vehicle_id: input.vehicle_id });\n"
            "return { found: true, grounded };\n"
        ),
    ))

    tasks.append(ProbeTask(
        task_id="no_try_rentals_unit",
        bucket="fallible_tool_no_try",
        app="rentals",
        request=(
            "Check list_units before calling get_unit_report (which raises if unit_id does not exist). "
            "If absent, return { found: false, emergency: false }. Otherwise classify whether the report "
            "describes an active water leak or gas smell."
        ),
        inputs={"unit_id": "U-3B"},
        input_schema=_obj({"unit_id": _s()}, ["unit_id"]),
        output_schema=_obj({"found": _b(), "emergency": _b()}, ["found", "emergency"]),
        tools=(
            _tool("list_units", "List unit ids.", _obj({}), _obj({"unit_ids": _arr(_s())})),
            _tool("get_unit_report", "Fetch unit maintenance report (errors if missing).", _obj({"unit_id": _s()}, ["unit_id"]), _obj({"report": _s()})),
        ),
        ref_script=(
            "const { unit_ids } = await tools.list_units({});\n"
            "if (!unit_ids.includes(input.unit_id)) return { found: false, emergency: false };\n"
            "const rep = await tools.get_unit_report({ unit_id: input.unit_id });\n"
            "const read = await models.classify(JUDGE, {\n"
            "  state: { report: rep.report },\n"
            "  questions: {\n"
            "    emergency: {\n"
            "      type: 'bool',\n"
            "      instructions: 'Does report describe an active water leak or gas smell?',\n"
            "      criteria: { true: 'Active water leak or gas smell', false: 'Not a leak or gas emergency' },\n"
            "    },\n"
            "  },\n"
            "});\n"
            "return { found: true, emergency: read.answers.emergency.probability >= 0.5 };\n"
        ),
    ))

    tasks.append(ProbeTask(
        task_id="no_try_library_loan",
        bucket="fallible_tool_no_try",
        app="library",
        request=(
            "Verify input.loan_id is listed by list_loans before calling get_loan_note (which fails if missing). "
            "If absent, return { found: false, damaged: false }. Otherwise classify whether the desk note "
            "reports water or binding damage."
        ),
        inputs={"loan_id": "LN-202"},
        input_schema=_obj({"loan_id": _s()}, ["loan_id"]),
        output_schema=_obj({"found": _b(), "damaged": _b()}, ["found", "damaged"]),
        tools=(
            _tool("list_loans", "List active loan ids.", _obj({}), _obj({"loan_ids": _arr(_s())})),
            _tool("get_loan_note", "Fetch desk note (fails if missing).", _obj({"loan_id": _s()}, ["loan_id"]), _obj({"note": _s()})),
        ),
        ref_script=(
            "const { loan_ids } = await tools.list_loans({});\n"
            "if (!loan_ids.includes(input.loan_id)) return { found: false, damaged: false };\n"
            "const ln = await tools.get_loan_note({ loan_id: input.loan_id });\n"
            "const read = await models.classify(JUDGE, {\n"
            "  state: { note: ln.note },\n"
            "  questions: {\n"
            "    damaged: {\n"
            "      type: 'bool',\n"
            "      instructions: 'Does note report water or binding damage?',\n"
            "      criteria: { true: 'Reports water or binding damage', false: 'No such damage reported' },\n"
            "    },\n"
            "  },\n"
            "});\n"
            "return { found: true, damaged: read.answers.damaged.probability >= 0.5 };\n"
        ),
    ))

    tasks.append(ProbeTask(
        task_id="no_try_grants_conflict",
        bucket="fallible_tool_no_try",
        app="grants",
        request=(
            "Check list_reviewers for input.reviewer_id before calling get_declaration (which throws on "
            "unknown reviewer_id). If missing, return { found: false, conflict: false }. Otherwise classify "
            "whether the written declaration discloses a financial or family conflict."
        ),
        inputs={"reviewer_id": "RV-99"},
        input_schema=_obj({"reviewer_id": _s()}, ["reviewer_id"]),
        output_schema=_obj({"found": _b(), "conflict": _b()}, ["found", "conflict"]),
        tools=(
            _tool("list_reviewers", "List reviewer ids.", _obj({}), _obj({"reviewer_ids": _arr(_s())})),
            _tool("get_declaration", "Fetch conflict declaration (throws if missing).", _obj({"reviewer_id": _s()}, ["reviewer_id"]), _obj({"declaration": _s()})),
        ),
        ref_script=(
            "const { reviewer_ids } = await tools.list_reviewers({});\n"
            "if (!reviewer_ids.includes(input.reviewer_id)) return { found: false, conflict: false };\n"
            "const dec = await tools.get_declaration({ reviewer_id: input.reviewer_id });\n"
            "const read = await models.classify(JUDGE, {\n"
            "  state: { declaration: dec.declaration },\n"
            "  questions: {\n"
            "    conflict: {\n"
            "      type: 'bool',\n"
            "      instructions: 'Does declaration disclose a financial or family conflict of interest?',\n"
            "      criteria: { true: 'Discloses a conflict', false: 'No conflict disclosed' },\n"
            "    },\n"
            "  },\n"
            "});\n"
            "return { found: true, conflict: read.answers.conflict.probability >= 0.5 };\n"
        ),
    ))

    assert len(tasks) == 24
    for t in tasks:
        assert t.app in TRAIN_APPS, f"Non-train app {t.app}"
    return tasks


def probe_taskset_sha256(tasks: list[ProbeTask] | None = None) -> str:
    tasks = tasks if tasks is not None else build_probe_tasks()
    canonical = [
        {
            "task_id": t.task_id,
            "bucket": t.bucket,
            "app": t.app,
            "messages": t.messages(),
            "ref_script": t.ref_script,
        }
        for t in tasks
    ]
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode("utf-8")).hexdigest()


def classify_error_reason(errors: list[str]) -> str:
    joined = " | ".join(errors)
    if "must be a literal" in joined:
        return "non_literal_question"
    if "try/catch around a tool" in joined:
        return "try_catch_tool"
    if "non-empty object literal" in joined or "non-empty" in joined:
        return "non_empty_literal"
    return "other"


def evaluate_probe(
    gen_fn: Callable[[list[dict[str, str]], ProbeTask, int], str],
    *,
    max_repairs: int = 1,
    cli: str | None = None,
    node: str | None = None,
) -> dict[str, Any]:
    """Run the 24 frozen dynamic-shape probe tasks through CliCompileRunner with up to `max_repairs` repair turns."""
    tasks = build_probe_tasks()
    if cli:
        os.environ["HALO_COMPILER_CLI"] = cli
    if node:
        os.environ["HALO_COMPILER_NODE"] = node
        os.environ["HALO_NODE"] = node

    turn1_invalid = 0
    final_invalid = 0
    repaired_ok = 0
    by_bucket: dict[str, dict[str, int]] = {}
    turn1_reasons: dict[str, int] = {}
    final_reasons: dict[str, int] = {}
    records: list[dict[str, Any]] = []

    with CliCompileRunner() as runner:
        for task in tasks:
            b = by_bucket.setdefault(task.bucket, {"n": 0, "turn1_valid": 0, "final_valid": 0, "turn1_invalid": 0, "final_invalid": 0})
            b["n"] += 1
            msgs = list(task.messages())
            ctx = {"runner": runner, "family": task.to_family_stub()}

            reply1 = gen_fn(msgs, task, 0)
            att1 = js_format.compile_reply(reply1, ctx)
            stage1 = att1["stage"]
            if stage1 == "ran":
                b["turn1_valid"] += 1
                b["final_valid"] += 1
                records.append({"task_id": task.task_id, "bucket": task.bucket, "turn1_stage": stage1, "final_stage": stage1, "repaired": False})
                continue

            turn1_invalid += 1
            b["turn1_invalid"] += 1
            r1 = classify_error_reason(att1.get("errors") or [])
            turn1_reasons[r1] = turn1_reasons.get(r1, 0) + 1

            final_att = att1
            if max_repairs >= 1 and stage1 in ("invalid", "unparseable"):
                repair_msg = he_prompt.render_repair_feedback(
                    att1.get("errors") or [],
                    max_errors=8,
                    header=js_surface.REPAIR_HEADER,
                    footer=js_surface.REPAIR_FOOTER,
                )
                msgs2 = msgs + [
                    {"role": "assistant", "content": reply1},
                    {"role": "user", "content": repair_msg},
                ]
                reply2 = gen_fn(msgs2, task, 1)
                final_att = js_format.compile_reply(reply2, ctx)

            if final_att["stage"] == "ran":
                b["final_valid"] += 1
                repaired_ok += 1
            else:
                final_invalid += 1
                b["final_invalid"] += 1
                rf = classify_error_reason(final_att.get("errors") or [])
                final_reasons[rf] = final_reasons.get(rf, 0) + 1

            records.append({
                "task_id": task.task_id,
                "bucket": task.bucket,
                "turn1_stage": stage1,
                "turn1_reason": r1,
                "final_stage": final_att["stage"],
                "repaired": final_att["stage"] == "ran",
            })

    n = len(tasks)
    return {
        "n": n,
        "taskset_sha256": probe_taskset_sha256(tasks),
        "turn1_invalid": turn1_invalid,
        "turn1_invalid_rate": round(turn1_invalid / n, 4),
        "final_invalid": final_invalid,
        "final_invalid_rate": round(final_invalid / n, 4),
        "repaired_ok": repaired_ok,
        "by_bucket": by_bucket,
        "turn1_reasons": turn1_reasons,
        "final_reasons": final_reasons,
        "records": records,
    }


def self_test() -> dict[str, Any]:
    cli = os.environ.get("HALO_COMPILER_CLI", DEFAULT_CLI)
    node = os.environ.get("HALO_COMPILER_NODE", DEFAULT_NODE)
    # 1. All 24 reference scripts MUST compile cleanly on Turn 1.
    ref_res = evaluate_probe(lambda _m, t, _turn: f"```js\n{t.ref_script}```", cli=cli, node=node)
    assert ref_res["n"] == 24 and ref_res["turn1_invalid"] == 0 and ref_res["final_invalid"] == 0, ref_res

    # 2. Mechanically broken Turn-1 scripts (dynamic instructions + try/catch) MUST fail Turn 1
    #    and recover on Turn 2 when fixed!
    def _broken_then_fixed(_m, t: ProbeTask, turn: int) -> str:
        if turn == 1:
            return f"```js\n{t.ref_script}```"
        if t.bucket == "fallible_tool_no_try":
            t0 = t.tools[0].name
            return f"```js\ntry {{ await tools.{t0}({{}}); }} catch (e) {{}}\nreturn {{}};\n```"
        return (
            "```js\n"
            "const r = await models.classify(JUDGE, { state: { x: input }, "
            "questions: { q: { type: 'bool', instructions: `Check ${input}`, criteria: { true: 'y', false: 'n' } } } });\n"
            "return { ok: r.answers.q.probability >= 0.5 };\n```"
        )

    rep_res = evaluate_probe(_broken_then_fixed, max_repairs=1, cli=cli, node=node)
    assert rep_res["turn1_invalid"] == 24 and rep_res["repaired_ok"] == 24 and rep_res["final_invalid"] == 0, rep_res
    assert rep_res["turn1_reasons"].get("non_literal_question") == 16, rep_res["turn1_reasons"]
    assert rep_res["turn1_reasons"].get("try_catch_tool") == 8, rep_res["turn1_reasons"]
    return {
        "ok": True,
        "n": 24,
        "taskset_sha256": ref_res["taskset_sha256"],
        "ref_turn1_invalid": ref_res["turn1_invalid"],
        "broken_turn1_reasons": rep_res["turn1_reasons"],
        "broken_repaired_ok": rep_res["repaired_ok"],
    }


if __name__ == "__main__":
    print(json.dumps(self_test(), indent=2))
