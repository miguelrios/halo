#!/usr/bin/env python3
"""Track J1 — Deterministic, Compiler- & World-Verified JS Workflow-Mode Jev SFT Builder (--format js / js-v3).

Closes the 0% bool / 0% score / 0% multi-question batching / sparse map+classify gaps in clean DOSE3 on Halo's
headline JS workflow surface (js-v3 + cli.mjs 842ec2db70).

Every generated row is:
  1. Built strictly from split=='train' families + clean qwen38 bank texts (ZERO 1017, ZERO heldout/eval).
  2. Compiled through Halo's pinned 842ec2db70 JS-to-DSL compiler (CliCompileRunner.compile ok == True).
  3. Validated & executed on Halo's real Node 24 agentrun-host.mjs under BOTH clear and uncertain/low-confidence judges
     (and for real halo_worlds train families, verified instance.check(world, output).passed == True!).
  4. Verified with recipe/clean_rows.py check --sft (refused == 0!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

WT = Path(__file__).resolve().parents[2]
for sub in ("bridge", "halo_env", "worlds", "recipe"):
    p = str(WT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import halo_worlds  # noqa: E402
from halo_env import backends, js_format, js_surface  # noqa: E402
from halo_env.cli_compiler import CliCompileRunner  # noqa: E402
from halo_env.prompt import TaskSpec, ToolSpec  # noqa: E402
from halo_worlds import bank as hw_bank  # noqa: E402
from halo_worlds import compose  # noqa: E402
from recipe.jev_track.prompts import make_sft_row  # noqa: E402
from recipe.jev_track import splits as jev_splits  # noqa: E402

DEFAULT_CLI = os.environ.get("HALO_COMPILER_CLI", "")  # the AgentRun compiler CLI at 842ec2db70 (dist/cli.mjs)
DEFAULT_NODE = os.environ.get("HALO_NODE", "")  # Node 24.22.3


def _tool_specs(tools) -> tuple[ToolSpec, ...]:
    return tuple(
        ToolSpec(
            name=t.name,
            description=getattr(t, "description", "") or "",
            parameters=t.parameters,
            returns=getattr(t, "returns", None),
            effect=getattr(t, "effect", "write"),
        )
        for t in tools
    )


def _compile_tools_from_specs(tools: Sequence[ToolSpec], handovers: set[str] | None = None) -> list[dict[str, Any]]:
    ho = handovers or {"escalate", "escalate_ticket", "refer_claim", "flag_for_review"}
    return [
        {
            "name": t.name,
            "description": t.description,
            "parameters": t.parameters,
            "returns": t.returns,
            "effect": "write" if t.effect != "read" else "read",
            "handover": t.name in ho,
        }
        for t in tools
    ]


def _make_judge(noul: float = 0.88, choice_idx: int = 0, choice_conf: float = 0.85, score_probs: list[float] | None = None):
    def _judge(req: dict) -> dict:
        ans = {}
        for qid, q in (req.get("questions") or {}).items():
            t = q["type"]
            if t == "noul":
                ans[qid] = {"type": "noul", "noul": noul}
            elif t == "choice":
                opts = list(q["criteria"].keys())
                idx = min(choice_idx, len(opts) - 1)
                if choice_conf >= 0.5:
                    rem = (1.0 - 0.88) / max(1, len(opts) - 1)
                    probs = {o: (0.88 if i == idx else rem) for i, o in enumerate(opts)}
                else:
                    probs = {o: 1.0 / len(opts) for o in opts}
                ans[qid] = {"type": "choice", "choice": opts[idx], "probabilities": probs, "confidence": choice_conf}
            elif t == "score":
                lv = q["criteria"]
                n = len(lv)
                sp = score_probs if (score_probs and len(score_probs) == n) else ([0.05] * (n - 1) + [1.0 - 0.05 * (n - 1)])
                probs = {str(i): sp[i] for i in range(n)}
                ans[qid] = {
                    "type": "score",
                    "score": sum(i * sp[i] for i in range(n)),
                    "legend": {str(i): s for i, s in enumerate(lv)},
                    "probabilities": probs,
                    "confidence": 0.8 if max(sp) >= 0.6 else 0.2,
                }
        return {"answers": ans, "usage": {"input_tokens": 16, "output_tokens": 1}}
    return _judge


def _load_clean_qwen38_texts(app: str, limit: int = 48) -> list[dict]:
    return jev_splits.load_qwen38_split(app, "train")[:limit]


# --- 1. Real train family: support.route_ticket (batched choice + bool/Noul!) --------------------------------------

def _support_route_ticket_script(conf_thresh: float = 0.55, noul_thresh: float = 0.60) -> str:
    return f"""\
const {{ ticket }} = await tools.get_ticket({{ ticket_id: input.ticket_id }});
const read = await models.classify(JUDGE, {{
  state: {{ subject: ticket.subject, body: ticket.body }},
  questions: {{
    topic: {{
      type: "choice",
      instructions: "Which team should handle this support ticket?",
      criteria: {{
        billing: "invoices, charges, or payment issues",
        technical: "the product misbehaves or fails",
        account_access: "logins, roles, invitations, or ownership",
        sales: "plans, quotes, demos, or purchasing upgrades",
        unclear: "the message is genuinely ambiguous between teams or does not settle the team",
      }},
    }},
    outage: {{
      type: "bool",
      instructions: "Is the customer reporting that the product is completely unusable for their whole organization right now?",
      criteria: {{
        true: "the whole organization cannot use the product right now",
        false: "partial issue, single user, question, or non-outage request",
      }},
    }},
  }},
}});
const {{ choice: topic, confidence }} = read.answers.topic;
const outageProb = read.answers.outage.probability;
if (topic === "unclear" || confidence < {conf_thresh}) {{
  await tools.escalate_ticket({{
    ticket_id: ticket.id,
    to: "support_lead",
    reason: "needs_review",
    note: "Ambiguous or low-confidence routing decision",
  }});
  return {{ team: "unassigned", priority: "unset" }};
}}
const {{ account }} = await tools.get_account({{ account_id: ticket.account_id }});
let priority = "low";
if (outageProb >= {noul_thresh}) {{
  priority = "urgent";
}} else if (account.plan === "enterprise") {{
  priority = "high";
}} else if (account.plan === "growth") {{
  priority = "normal";
}}
await tools.assign_ticket({{ ticket_id: ticket.id, team: topic }});
await tools.set_priority({{ ticket_id: ticket.id, priority }});
return {{ team: topic, priority }};
"""


def _build_real_support_route_rows(runner: CliCompileRunner, seeds: list[int]) -> list[dict]:
    fam = halo_worlds.get("support.route_ticket")
    assert fam.split == "train"
    tools = _tool_specs(fam.tools)
    ctools = js_format.compile_tools(fam)
    rows: list[dict] = []
    thresholds = [(0.50, 0.50), (0.55, 0.60), (0.60, 0.65), (0.50, 0.55)]
    for i, sd in enumerate(seeds):
        ct, nt = thresholds[i % len(thresholds)]
        script = _support_route_ticket_script(conf_thresh=ct, noul_thresh=nt)
        comp = runner.compile(script, ctools)
        assert comp["ok"] is True, f"support.route_ticket compile failed: {comp}"
        wf = backends.attach_result_schemas(comp["workflow"], {t.name: t.returns for t in fam.tools})

        inst = fam.sample(sd)
        assert runner.validate(wf, dict(inst.inputs), tools=[t.name for t in fam.tools])["ok"] is True

        # Live world-checker verification on REAL train instance using oracle judge!
        def _oracle_run_judge(req: dict, _inst=inst, _fam=fam) -> dict:
            ans = {}
            for qid, q in (req.get("questions") or {}).items():
                if q["type"] == "choice":
                    gold = _inst.oracle_judge(_fam.questions["topic"]["question"], req["state"]["body"])
                    if gold == halo_worlds.UNSURE:
                        opts = list(q["criteria"].keys())
                        ans[qid] = {"type": "choice", "choice": "unclear", "probabilities": {o: (0.9 if o == "unclear" else 0.1 / (len(opts) - 1)) for o in opts}, "confidence": 0.85}
                    else:
                        opts = list(q["criteria"].keys())
                        ans[qid] = {"type": "choice", "choice": gold, "probabilities": {o: (0.92 if o == gold else 0.08 / (len(opts) - 1)) for o in opts}, "confidence": 0.90}
                elif q["type"] == "noul":
                    gold_b = _inst.oracle_judge(_fam.questions["outage"]["question"], req["state"]["body"])
                    ans[qid] = {"type": "noul", "noul": 0.95 if gold_b is True else 0.05}
            return {"answers": ans, "usage": {"input_tokens": 10, "output_tokens": 1}}

        run_res = backends.run_on_instance(runner, wf, fam, sd, role="train_verify", run_node=lambda _: {}, run_judge=_oracle_run_judge)
        assert run_res.passed is True, f"support.route_ticket seed {sd} failed world check: {run_res}"

        task = TaskSpec(
            family_id=fam.id,
            request=fam.task,
            inputs=inst.inputs,
            input_schema=fam.input_schema,
            output_schema=fam.output_schema,
            tools=tools,
            app=fam.app,
        )
        user_p = js_surface.render_js_user_prompt(task)
        rows.append(
            make_sft_row(
                f"jev/j1/js-batch-choice-bool/support.route_ticket/{sd}",
                js_surface.JS_SYSTEM_PROMPT,
                user_p,
                script,
                {
                    "track": "J1",
                    "surface": "js-v3",
                    "primitives": ["judge:choice", "judge:bool", "code:threshold", "route:valuePath"],
                    "family_id": fam.id,
                    "seed": sd,
                    "conf_thresh": ct,
                    "noul_thresh": nt,
                    "world_verified": True,
                },
            )
        )
    return rows


# --- 2. Binary Noul-band JS workflows (bool + symmetric uncertainty band + varied thresholds) ----------------------

def _build_bool_noul_band_rows(runner: CliCompileRunner, qwen_rows_by_app: dict[str, list[dict]]) -> list[dict]:
    specs = [
        {
            "id": "claims_fraud_hold",
            "app": "claims",
            "task": (
                "Inspect a claim note and decide whether the claimant describes an accidental incident covered by policy. "
                "Ask a boolean yes/no judgment on the verbatim claim text. "
                "If yes-probability >= {hi}, approve fast-track processing via approve_claim. "
                "If yes-probability <= {lo}, deny via deny_claim with reason 'excluded'. "
                "Otherwise (uncertain probability strictly between {lo} and {hi}), do not approve or deny: "
                "call refer_claim with reason 'uncertain_coverage' and return status 'needs_review'."
            ),
            "q_id": "covered_accident",
            "q_instr": "Does the claimant report a covered accidental loss?",
            "c_true": "clearly describes a covered accidental loss",
            "c_false": "describes an excluded or non-accidental cause",
            "input_key": "claim_id",
            "text_key": "note",
            "tools": (
                ToolSpec("get_claim", "Fetch claim record.", {"type": "object", "properties": {"claim_id": {"type": "string"}}, "required": ["claim_id"]},
                         {"type": "object", "properties": {"claim": {"type": "object", "properties": {"id": {"type": "string"}, "note": {"type": "string"}, "amount_cents": {"type": "integer"}}, "required": ["id", "note", "amount_cents"]}}, "required": ["claim"]}, "read"),
                ToolSpec("approve_claim", "Approve claim.", {"type": "object", "properties": {"claim_id": {"type": "string"}}, "required": ["claim_id"]},
                         {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}, "write"),
                ToolSpec("deny_claim", "Deny claim.", {"type": "object", "properties": {"claim_id": {"type": "string"}, "reason": {"type": "string"}}, "required": ["claim_id", "reason"]},
                         {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}, "write"),
                ToolSpec("refer_claim", "Hand claim over for review.", {"type": "object", "properties": {"claim_id": {"type": "string"}, "reason": {"type": "string"}}, "required": ["claim_id", "reason"]},
                         {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}, "write"),
            ),
            "bands": [(0.75, 0.25), (0.80, 0.20), (0.70, 0.30)],
        },
        {
            "id": "fleet_safety_grounding",
            "app": "fleet",
            "task": (
                "Review a driver's vehicle inspection note. Ask a boolean yes/no judgment on the verbatim inspection text "
                "to determine whether there is a safety-critical defect that requires grounding the vehicle. "
                "If yes-probability >= {hi}, call ground_vehicle with reason 'safety_defect' and return status 'grounded'. "
                "If yes-probability <= {lo}, call clear_vehicle and return status 'cleared'. "
                "Otherwise (uncertain probability between {lo} and {hi}), call escalate with reason 'uncertain_inspection' "
                "and return status 'needs_review'."
            ),
            "q_id": "safety_defect",
            "q_instr": "Does the inspection note report a safety-critical mechanical defect?",
            "c_true": "reports a safety-critical defect making the vehicle unsafe to operate",
            "c_false": "no safety-critical defect reported",
            "input_key": "vehicle_id",
            "text_key": "note",
            "tools": (
                ToolSpec("get_inspection", "Fetch latest inspection.", {"type": "object", "properties": {"vehicle_id": {"type": "string"}}, "required": ["vehicle_id"]},
                         {"type": "object", "properties": {"inspection": {"type": "object", "properties": {"id": {"type": "string"}, "note": {"type": "string"}}, "required": ["id", "note"]}}, "required": ["inspection"]}, "read"),
                ToolSpec("ground_vehicle", "Ground vehicle.", {"type": "object", "properties": {"vehicle_id": {"type": "string"}, "reason": {"type": "string"}}, "required": ["vehicle_id", "reason"]},
                         {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}, "write"),
                ToolSpec("clear_vehicle", "Mark vehicle safe.", {"type": "object", "properties": {"vehicle_id": {"type": "string"}}, "required": ["vehicle_id"]},
                         {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}, "write"),
                ToolSpec("escalate", "Escalate uncertain inspection.", {"type": "object", "properties": {"vehicle_id": {"type": "string"}, "reason": {"type": "string"}}, "required": ["vehicle_id", "reason"]},
                         {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}, "write"),
            ),
            "bands": [(0.70, 0.25), (0.75, 0.20), (0.80, 0.25)],
        },
        {
            "id": "repairs_warranty_bool",
            "app": "repairs",
            "task": (
                "Assess a customer repair note for warranty eligibility. Ask a boolean yes/no judgment on the verbatim note "
                "for whether the failure is a manufacturing defect. "
                "If yes-probability >= {hi}, call authorize_warranty and return status 'approved'. "
                "If yes-probability <= {lo}, call quote_paid_repair and return status 'billable'. "
                "If the probability falls strictly between {lo} and {hi}, call escalate with reason 'uncertain_defect' "
                "and return status 'needs_review'."
            ),
            "q_id": "mfg_defect",
            "q_instr": "Does the repair note describe a manufacturing defect rather than user misuse?",
            "c_true": "describes a manufacturing or component defect",
            "c_false": "describes accidental damage, wear, or misuse",
            "input_key": "job_id",
            "text_key": "note",
            "tools": (
                ToolSpec("get_job", "Fetch repair job.", {"type": "object", "properties": {"job_id": {"type": "string"}}, "required": ["job_id"]},
                         {"type": "object", "properties": {"job": {"type": "object", "properties": {"id": {"type": "string"}, "note": {"type": "string"}}, "required": ["id", "note"]}}, "required": ["job"]}, "read"),
                ToolSpec("authorize_warranty", "Approve warranty repair.", {"type": "object", "properties": {"job_id": {"type": "string"}}, "required": ["job_id"]},
                         {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}, "write"),
                ToolSpec("quote_paid_repair", "Issue paid repair quote.", {"type": "object", "properties": {"job_id": {"type": "string"}}, "required": ["job_id"]},
                         {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}, "write"),
                ToolSpec("escalate", "Escalate uncertain warranty.", {"type": "object", "properties": {"job_id": {"type": "string"}, "reason": {"type": "string"}}, "required": ["job_id", "reason"]},
                         {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}, "write"),
            ),
            "bands": [(0.75, 0.25), (0.80, 0.20), (0.65, 0.35)],
        },
    ]

    out: list[dict] = []
    for sp in specs:
        app_texts = qwen_rows_by_app[sp["app"]]
        tools = sp["tools"]
        ctools = _compile_tools_from_specs(tools, {"escalate", "refer_claim"})
        read_tool = tools[0].name
        read_key = next(iter(tools[0].returns["properties"].keys()))
        pos_tool, neg_tool, esc_tool = tools[1].name, tools[2].name, tools[3].name
        pos_status = {"claims": "approved", "fleet": "grounded", "repairs": "approved"}[sp["app"]]
        neg_status = {"claims": "denied", "fleet": "cleared", "repairs": "billable"}[sp["app"]]
        esc_reason = {"claims": "uncertain_coverage", "fleet": "uncertain_inspection", "repairs": "uncertain_defect"}[sp["app"]]
        pos_args = f"{{ {sp['input_key']}: input.{sp['input_key']} }}" if sp["app"] != "fleet" else f"{{ vehicle_id: input.vehicle_id, reason: 'safety_defect' }}"
        neg_args = f"{{ {sp['input_key']}: input.{sp['input_key']}, reason: 'excluded' }}" if sp["app"] == "claims" else f"{{ {sp['input_key']}: input.{sp['input_key']} }}"

        for bi, (hi, lo) in enumerate(sp["bands"]):
            sample_text = app_texts[(bi * 3) % len(app_texts)]["text"]
            script = f"""\
const {{ {read_key} }} = await tools.{read_tool}({{ {sp['input_key']}: input.{sp['input_key']} }});
const read = await models.classify(JUDGE, {{
  state: {{ note: {read_key}.note }},
  questions: {{
    {sp['q_id']}: {{
      type: "bool",
      instructions: {json.dumps(sp['q_instr'])},
      criteria: {{
        true: {json.dumps(sp['c_true'])},
        false: {json.dumps(sp['c_false'])},
      }},
    }},
  }},
}});
const p = read.answers.{sp['q_id']}.probability;
if (p >= {hi}) {{
  await tools.{pos_tool}({pos_args});
  return {{ status: {json.dumps(pos_status)}, probability: p }};
}}
if (p <= {lo}) {{
  await tools.{neg_tool}({neg_args});
  return {{ status: {json.dumps(neg_status)}, probability: p }};
}}
await tools.{esc_tool}({{ {sp['input_key']}: input.{sp['input_key']}, reason: {json.dumps(esc_reason)} }});
return {{ status: "needs_review", probability: p }};
"""
            comp = runner.compile(script, ctools)
            assert comp["ok"] is True, f"{sp['id']} compile failed: {comp}"
            wf = backends.attach_result_schemas(comp["workflow"], {t.name: t.returns for t in tools})
            sample_in = {sp["input_key"]: f"{sp['app'][:3].upper()}-{2001 + bi}"}
            assert runner.validate(wf, sample_in, tools=[t.name for t in tools])["ok"] is True

            # Verify ALL THREE branches live (high -> pos, mid -> needs_review, low -> neg)!
            for p_val, want_st, want_tool in [(0.92, pos_status, pos_tool), (0.50, "needs_review", esc_tool), (0.10, neg_status, neg_tool)]:
                called: list[str] = []
                def _eff(req: dict, _called=called, _rk=read_key, _st=sample_text) -> dict:
                    tname = req["node"]["tool"]
                    _called.append(tname)
                    if tname == read_tool:
                        return {_rk: {"id": "ID-1", "note": _st, "amount_cents": 12000}}
                    return {"ok": True}
                rres = runner.run(wf, sample_in, run_judge=_make_judge(noul=p_val), run_effect=_eff)
                assert rres["status"] == "complete" and rres["output"]["status"] == want_st and want_tool in called, (sp["id"], p_val, rres, called)

            task = TaskSpec(
                family_id=f"jev.j1.{sp['id']}",
                request=sp["task"].format(hi=hi, lo=lo),
                inputs=sample_in,
                input_schema={"type": "object", "properties": {sp["input_key"]: {"type": "string"}}, "required": [sp["input_key"]], "additionalProperties": False},
                output_schema={"type": "object", "properties": {"status": {"type": "string", "enum": [pos_status, neg_status, "needs_review"]}, "probability": {"type": "number"}}, "required": ["status", "probability"], "additionalProperties": False},
                tools=tools,
                app=sp["app"],
            )
            out.append(
                make_sft_row(
                    f"jev/j1/js-bool-noul-band/{sp['id']}/b{bi}",
                    js_surface.JS_SYSTEM_PROMPT,
                    js_surface.render_js_user_prompt(task),
                    script,
                    {"track": "J1", "surface": "js-v3", "primitives": ["judge:bool", "code:threshold", "route:valuePath"], "hi": hi, "lo": lo},
                )
            )
    return out


# --- 3. Ordinal score (0..3) JS workflows + code threshold ---------------------------------------------------------

def _build_score_js_rows(runner: CliCompileRunner, qwen_rows_by_app: dict[str, list[dict]]) -> list[dict]:
    cases = [
        ("grants_impact_score", "grants", "proposal_id", "get_proposal", "proposal", "fast_track_grant", "standard_review", "escalate",
         "Score the grant proposal narrative on a 0..3 readiness rubric using models.classify with type 'score'. "
         "If confidence < {conf}, call escalate with reason 'uncertain_score' and return tier 'needs_review'. "
         "Otherwise if score >= {hi}, call fast_track_grant and return tier 'fast_track'; else call standard_review and return tier 'standard'.",
         "How ready and concrete is this grant proposal?",
         ["0: vague or missing plan", "1: partial plan with major gaps", "2: solid plan with minor gaps", "3: concrete, complete, and ready for funding"]),
        ("rentals_urgency_score", "rentals", "ticket_id", "get_request", "request", "dispatch_emergency", "schedule_standard", "escalate",
         "Score the maintenance request note on a 0..3 urgency scale using models.classify with type 'score'. "
         "If confidence < {conf}, call escalate with reason 'uncertain_score' and return tier 'needs_review'. "
         "Otherwise if score >= {hi}, call dispatch_emergency and return tier 'emergency'; else call schedule_standard and return tier 'standard'.",
         "How urgent is this rental maintenance request?",
         ["0: cosmetic or routine inquiry", "1: minor inconvenience", "2: significant fault affecting daily use", "3: immediate hazard or habitability failure"]),
        ("library_condition_score", "library", "item_id", "get_report", "report", "retire_item", "return_to_shelf", "escalate",
         "Score the returned item's damage note on a 0..3 wear scale using models.classify with type 'score'. "
         "If confidence < {conf}, call escalate with reason 'uncertain_score' and return tier 'needs_review'. "
         "Otherwise if score >= {hi}, call retire_item and return tier 'retire'; else call return_to_shelf and return tier 'shelf'.",
         "How severe is the physical damage described for this library item?",
         ["0: pristine condition", "1: light shelf wear", "2: damaged but still readable", "3: unusable or missing pages"]),
    ]
    out: list[dict] = []
    for cid, app, ikey, rtool, rkey, htool, ltool, etool, task_tpl, q_instr, criteria in cases:
        tools = (
            ToolSpec(rtool, "Fetch record.", {"type": "object", "properties": {ikey: {"type": "string"}}, "required": [ikey]},
                     {"type": "object", "properties": {rkey: {"type": "object", "properties": {"id": {"type": "string"}, "note": {"type": "string"}}, "required": ["id", "note"]}}, "required": [rkey]}, "read"),
            ToolSpec(htool, "High-score action.", {"type": "object", "properties": {ikey: {"type": "string"}}, "required": [ikey]},
                     {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}, "write"),
            ToolSpec(ltool, "Standard action.", {"type": "object", "properties": {ikey: {"type": "string"}}, "required": [ikey]},
                     {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}, "write"),
            ToolSpec(etool, "Escalate uncertain score.", {"type": "object", "properties": {ikey: {"type": "string"}, "reason": {"type": "string"}}, "required": [ikey, "reason"]},
                     {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}, "write"),
        )
        ctools = _compile_tools_from_specs(tools, {etool})
        hi_tier = {"grants": "fast_track", "rentals": "emergency", "library": "retire"}[app]
        lo_tier = {"grants": "standard", "rentals": "standard", "library": "shelf"}[app]
        sample_text = qwen_rows_by_app[app][0]["text"]

        for bi, (hi_score, conf_min) in enumerate([(2.2, 0.50), (2.4, 0.60)]):
            script = f"""\
const {{ {rkey} }} = await tools.{rtool}({{ {ikey}: input.{ikey} }});
const read = await models.classify(JUDGE, {{
  state: {{ note: {rkey}.note }},
  questions: {{
    rating: {{
      type: "score",
      instructions: {json.dumps(q_instr)},
      criteria: {json.dumps(criteria)},
    }},
  }},
}});
const {{ score, confidence }} = read.answers.rating;
if (confidence < {conf_min}) {{
  await tools.{etool}({{ {ikey}: input.{ikey}, reason: "uncertain_score" }});
  return {{ tier: "needs_review", score }};
}}
if (score >= {hi_score}) {{
  await tools.{htool}({{ {ikey}: input.{ikey} }});
  return {{ tier: {json.dumps(hi_tier)}, score }};
}}
await tools.{ltool}({{ {ikey}: input.{ikey} }});
return {{ tier: {json.dumps(lo_tier)}, score }};
"""
            comp = runner.compile(script, ctools)
            assert comp["ok"] is True, f"{cid} compile failed: {comp}"
            wf = backends.attach_result_schemas(comp["workflow"], {t.name: t.returns for t in tools})
            sample_in = {ikey: f"{app[:3].upper()}-{3001 + bi}"}
            assert runner.validate(wf, sample_in, tools=[t.name for t in tools])["ok"] is True

            for probs, want_t in [([0.0, 0.05, 0.15, 0.80], hi_tier), ([0.75, 0.15, 0.10, 0.0], lo_tier), ([0.25, 0.25, 0.25, 0.25], "needs_review")]:
                def _eff(req: dict, _rk=rkey, _st=sample_text) -> dict:
                    return {_rk: {"id": "ID-1", "note": _st}} if req["node"]["tool"] == rtool else {"ok": True}
                rres = runner.run(wf, sample_in, run_judge=_make_judge(score_probs=probs), run_effect=_eff)
                assert rres["status"] == "complete" and rres["output"]["tier"] == want_t, (cid, probs, rres)

            task = TaskSpec(
                family_id=f"jev.j1.{cid}",
                request=task_tpl.format(hi=hi_score, conf=conf_min),
                inputs=sample_in,
                input_schema={"type": "object", "properties": {ikey: {"type": "string"}}, "required": [ikey], "additionalProperties": False},
                output_schema={"type": "object", "properties": {"tier": {"type": "string", "enum": [hi_tier, lo_tier, "needs_review"]}, "score": {"type": "number"}}, "required": ["tier", "score"], "additionalProperties": False},
                tools=tools,
                app=app,
            )
            out.append(
                make_sft_row(
                    f"jev/j1/js-score-0to3/{cid}/b{bi}",
                    js_surface.JS_SYSTEM_PROMPT,
                    js_surface.render_js_user_prompt(task),
                    script,
                    {"track": "J1", "surface": "js-v3", "primitives": ["judge:score", "code:threshold", "route:valuePath"], "hi_score": hi_score, "conf_min": conf_min},
                )
            )
    return out


# --- 4. Map + Classify (JS sift pattern over fetched item lists) --------------------------------------------------

def _build_map_classify_sift_rows(runner: CliCompileRunner, qwen_rows_by_app: dict[str, list[dict]]) -> list[dict]:
    cases = [
        ("claims_sift_docs", "claims", "claim_id", "list_attachments", "attachments", "flag_attachment",
         "Fetch all attachments for the claim, judge each attachment's note independently in parallel with a boolean "
         "question asking whether it contains evidence of prior damage (threshold >= {th}), flag every matching "
         "attachment with flag_attachment, and return the flagged attachment ids.",
         "Does this attachment note mention pre-existing damage?",
         "mentions prior or pre-existing damage", "does not mention prior damage"),
        ("billing_sift_disputes", "billing", "account_id", "list_notes", "notes", "flag_dispute",
         "Fetch all recent billing notes for the account, judge each note in parallel with a boolean question asking "
         "whether the customer disputes a charge (threshold >= {th}), call flag_dispute for each matching note, and "
         "return the flagged note ids.",
         "Does this note dispute a charge or invoice item?",
         "explicitly disputes a charge or invoice item", "does not dispute a charge"),
    ]
    out: list[dict] = []
    for cid, app, ikey, ltool, lkey, ftool, task_tpl, q_instr, c_true, c_false in cases:
        tools = (
            ToolSpec(ltool, "List items.", {"type": "object", "properties": {ikey: {"type": "string"}}, "required": [ikey]},
                     {"type": "object", "properties": {lkey: {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}, "note": {"type": "string"}}, "required": ["id", "note"]}}}, "required": [lkey]}, "read"),
            ToolSpec(ftool, "Flag matching item.", {"type": "object", "properties": {"item_id": {"type": "string"}}, "required": ["item_id"]},
                     {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}, "write"),
        )
        ctools = _compile_tools_from_specs(tools)
        sample_texts = [r["text"] for r in qwen_rows_by_app[app][:2]]

        for bi, th in enumerate([0.70, 0.80]):
            script = f"""\
const {{ {lkey} }} = await tools.{ltool}({{ {ikey}: input.{ikey} }});
const judged = await Promise.all({lkey}.map(async (entry) => {{
  const read = await models.classify(JUDGE, {{
    state: {{ note: entry.note }},
    questions: {{
      matched: {{
        type: "bool",
        instructions: {json.dumps(q_instr)},
        criteria: {{
          true: {json.dumps(c_true)},
          false: {json.dumps(c_false)},
        }},
      }},
    }},
  }});
  return {{ id: entry.id, prob: read.answers.matched.probability }};
}}));
const kept = judged.filter((x) => x.prob >= {th});
for (const entry of kept) {{
  await tools.{ftool}({{ item_id: entry.id }});
}}
return {{ flagged_ids: kept.map((x) => x.id) }};
"""
            comp = runner.compile(script, ctools)
            assert comp["ok"] is True, f"{cid} compile failed: {comp}"
            wf = backends.attach_result_schemas(comp["workflow"], {t.name: t.returns for t in tools})
            sample_in = {ikey: f"{app[:3].upper()}-{4001 + bi}"}
            assert runner.validate(wf, sample_in, tools=[t.name for t in tools])["ok"] is True

            for p_val, want_n in [(0.88, 2), (0.40, 0)]:
                def _eff(req: dict, _lk=lkey, _st=sample_texts) -> dict:
                    if req["node"]["tool"] == ltool:
                        return {_lk: [{"id": "N-1", "note": _st[0]}, {"id": "N-2", "note": _st[1]}]}
                    return {"ok": True}
                rres = runner.run(wf, sample_in, run_judge=_make_judge(noul=p_val), run_effect=_eff)
                assert rres["status"] == "complete" and len(rres["output"]["flagged_ids"]) == want_n, (cid, p_val, rres)

            task = TaskSpec(
                family_id=f"jev.j1.{cid}",
                request=task_tpl.format(th=th),
                inputs=sample_in,
                input_schema={"type": "object", "properties": {ikey: {"type": "string"}}, "required": [ikey], "additionalProperties": False},
                output_schema={"type": "object", "properties": {"flagged_ids": {"type": "array", "items": {"type": "string"}}}, "required": ["flagged_ids"], "additionalProperties": False},
                tools=tools,
                app=app,
            )
            out.append(
                make_sft_row(
                    f"jev/j1/js-map-classify-sift/{cid}/b{bi}",
                    js_surface.JS_SYSTEM_PROMPT,
                    js_surface.render_js_user_prompt(task),
                    script,
                    {"track": "J1", "surface": "js-v3", "primitives": ["map", "judge:bool", "code:filter"], "threshold": th},
                )
            )
    return out


# --- 1b. Real train family: orders.complaint_triage (clean choice + confidence gate + handover) ---------------------

def _orders_complaint_triage_script(conf_thresh: float = 0.55) -> str:
    return f"""\
const {{ order }} = await tools.get_order({{ order_id: input.order_id }});
const line = order.items.find((it) => it.id === input.order_item_id);
if (!line) {{
  await tools.escalate({{ order_id: order.id, reason: "needs_review", note: "Order line item not found" }});
  return {{ category: "unclear", action: "escalate" }};
}}
const read = await models.classify(JUDGE, {{
  state: {{ message: input.message }},
  questions: {{
    category: {{
      type: "choice",
      instructions: "What is this customer message mainly about?",
      criteria: {{
        damaged: "the item arrived broken, defective, or damaged",
        wrong_item: "they received something other than what they ordered",
        late_delivery: "the order arrived later than promised",
        other: "anything else not covered by damaged, wrong_item, or late_delivery",
        unclear: "the message raises two complaints with equal weight or cannot be settled",
      }},
    }},
  }},
}});
const {{ choice: category, confidence }} = read.answers.category;
if (category === "unclear" || confidence < {conf_thresh}) {{
  await tools.escalate({{ order_id: order.id, reason: "needs_review", note: "Ambiguous or low-confidence complaint" }});
  return {{ category: "unclear", action: "escalate" }};
}}
if (category === "damaged") {{
  await tools.issue_refund({{
    order_id: order.id,
    order_item_id: line.id,
    amount_cents: line.qty * line.unit_price_cents,
    reason: "damaged",
  }});
  return {{ category: "damaged", action: "refund" }};
}}
if (category === "wrong_item") {{
  await tools.create_replacement({{ order_item_id: line.id, qty: line.qty }});
  return {{ category: "wrong_item", action: "replacement" }};
}}
if (category === "late_delivery") {{
  const creditCents = order.shipping_cents > 0 ? order.shipping_cents : 500;
  await tools.issue_credit({{
    customer_id: order.customer_id,
    order_id: order.id,
    amount_cents: creditCents,
    reason: "late_delivery",
  }});
  return {{ category: "late_delivery", action: "credit" }};
}}
await tools.escalate({{ order_id: order.id, reason: "needs_review", note: "Other complaint requires supervisor review" }});
return {{ category: "other", action: "escalate" }};
"""


def _build_real_orders_complaint_rows(runner: CliCompileRunner, seeds: list[int]) -> list[dict]:
    fam = halo_worlds.get("orders.complaint_triage")
    assert fam.split == "train"
    tools = _tool_specs(fam.tools)
    ctools = js_format.compile_tools(fam)
    rows: list[dict] = []
    thresholds = [0.50, 0.55, 0.60, 0.65]
    for i, sd in enumerate(seeds):
        ct = thresholds[i % len(thresholds)]
        script = _orders_complaint_triage_script(conf_thresh=ct)
        comp = runner.compile(script, ctools)
        assert comp["ok"] is True, f"orders.complaint_triage compile failed: {comp}"
        wf = backends.attach_result_schemas(comp["workflow"], {t.name: t.returns for t in fam.tools})

        inst = fam.sample(sd)
        assert runner.validate(wf, dict(inst.inputs), tools=[t.name for t in fam.tools])["ok"] is True

        def _oracle_run_judge(req: dict, _inst=inst, _fam=fam) -> dict:
            ans = {}
            for qid, q in (req.get("questions") or {}).items():
                gold = _inst.oracle_judge(_fam.questions["category"]["question"], req["state"]["message"])
                opts = list(q["criteria"].keys())
                if gold == halo_worlds.UNSURE:
                    ans[qid] = {"type": "choice", "choice": "unclear", "probabilities": {o: (0.9 if o == "unclear" else 0.1 / (len(opts) - 1)) for o in opts}, "confidence": 0.85}
                else:
                    ans[qid] = {"type": "choice", "choice": gold, "probabilities": {o: (0.92 if o == gold else 0.08 / (len(opts) - 1)) for o in opts}, "confidence": 0.90}
            return {"answers": ans, "usage": {"input_tokens": 10, "output_tokens": 1}}

        run_res = backends.run_on_instance(runner, wf, fam, sd, role="train_verify", run_node=lambda _: {}, run_judge=_oracle_run_judge)
        assert run_res.passed is True, f"orders.complaint_triage seed {sd} failed world check: {run_res}"

        task = TaskSpec(
            family_id=fam.id,
            request=fam.task,
            inputs=inst.inputs,
            input_schema=fam.input_schema,
            output_schema=fam.output_schema,
            tools=tools,
            app=fam.app,
        )
        rows.append(
            make_sft_row(
                f"jev/j1/js-choice-handover/orders.complaint_triage/{sd}",
                js_surface.JS_SYSTEM_PROMPT,
                js_surface.render_js_user_prompt(task),
                script,
                {"track": "J1", "surface": "js-v3", "family_id": fam.id, "seed": sd, "primitives": ["judge:choice", "code:threshold", "route:valuePath"], "conf_thresh": ct},
            )
        )
    return rows


# --- 5. Batched multi-question JS (bool + score in a single models.classify call!) ---------------------------------

def _build_batched_bool_score_js_rows(runner: CliCompileRunner, qwen_rows_by_app: dict[str, list[dict]]) -> list[dict]:
    cases = [
        ("claims_triage_batch", "claims", "claim_id", "get_claim", "claim", "expedite_claim", "standard_claim", "refer_claim",
         "Fetch the claim and ask ONE batched models.classify call with two questions: (1) safety_risk (bool) asking if the loss involves an uninhabitable residence or safety hazard, and (2) severity (score 0..2). If severity confidence < {conf}, call refer_claim and return lane 'review'. Otherwise if safety_risk probability >= {noul} and severity score >= {sc}, call expedite_claim and return lane 'expedite'; else call standard_claim and return lane 'standard'.",
         "Does the note report an uninhabitable home or immediate safety risk?",
         "residence uninhabitable or immediate safety hazard", "no immediate safety or habitability hazard",
         "Rate overall claim hardship from 0 to 2.",
         ["0: minor inconvenience", "1: essential loss", "2: severe uninhabitable hardship"]),
        ("fleet_dispatch_batch", "fleet", "incident_id", "get_incident", "incident", "dispatch_recovery", "log_incident", "escalate",
         "Fetch the fleet incident and ask ONE batched models.classify call with two questions: (1) immobilized (bool) asking if the vehicle cannot safely continue, and (2) damage_level (score 0..2). If damage_level confidence < {conf}, call escalate and return lane 'review'. Otherwise if immobilized probability >= {noul} and damage_level score >= {sc}, call dispatch_recovery and return lane 'expedite'; else call log_incident and return lane 'standard'.",
         "Is the vehicle immobilized or unsafe to drive?",
         "vehicle immobilized or unsafe to continue", "vehicle can continue normally",
         "Rate physical damage severity from 0 to 2.",
         ["0: no damage", "1: moderate damage or delay", "2: severe breakdown or ruined cargo"]),
        ("rentals_triage_batch", "rentals", "ticket_id", "get_request", "request", "dispatch_emergency", "schedule_routine", "escalate",
         "Fetch the tenant request and ask ONE batched models.classify call with two questions: (1) habitability (bool) asking if water, power, or heat failed, and (2) urgency (score 0..2). If urgency confidence < {conf}, call escalate and return lane 'review'. Otherwise if habitability probability >= {noul} and urgency score >= {sc}, call dispatch_emergency and return lane 'expedite'; else call schedule_routine and return lane 'standard'.",
         "Has an essential utility or habitability safeguard failed?",
         "water, heat, power, or security failed", "no essential utility failure",
         "Rate repair urgency from 0 to 2.",
         ["0: tenant-handled minor item", "1: routine maintenance", "2: emergency intervention"]),
        ("repairs_quote_batch", "repairs", "job_id", "get_job", "job", "authorize_warranty", "issue_paid_quote", "escalate",
         "Fetch the repair job and ask ONE batched models.classify call with two questions: (1) defect (bool) asking if the failure is a manufacturing defect, and (2) severity (score 0..2). If severity confidence < {conf}, call escalate and return lane 'review'. Otherwise if defect probability >= {noul} and severity score >= {sc}, call authorize_warranty and return lane 'expedite'; else call issue_paid_quote and return lane 'standard'.",
         "Does the report point to a manufacturing defect rather than wear or accident?",
         "clearly describes a manufacturing defect", "wear, misuse, or accidental damage",
         "Rate functional impairment from 0 to 2.",
         ["0: cosmetic issue", "1: partial malfunction", "2: complete device failure"]),
    ]
    out: list[dict] = []
    for cid, app, ikey, rtool, rkey, htool, ltool, etool, task_tpl, b_instr, b_t, b_f, s_instr, s_crit in cases:
        tools = (
            ToolSpec(rtool, "Fetch record.", {"type": "object", "properties": {ikey: {"type": "string"}}, "required": [ikey]},
                     {"type": "object", "properties": {rkey: {"type": "object", "properties": {"id": {"type": "string"}, "note": {"type": "string"}}, "required": ["id", "note"]}}, "required": [rkey]}, "read"),
            ToolSpec(htool, "Expedite action.", {"type": "object", "properties": {ikey: {"type": "string"}}, "required": [ikey]},
                     {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}, "write"),
            ToolSpec(ltool, "Standard action.", {"type": "object", "properties": {ikey: {"type": "string"}}, "required": [ikey]},
                     {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}, "write"),
            ToolSpec(etool, "Escalate uncertain case.", {"type": "object", "properties": {ikey: {"type": "string"}, "reason": {"type": "string"}}, "required": [ikey, "reason"]},
                     {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}, "write"),
        )
        ctools = _compile_tools_from_specs(tools, {etool})
        sample_text = qwen_rows_by_app[app][1]["text"]

        for bi, (conf_min, noul_min, sc_min) in enumerate([(0.50, 0.70, 1.4), (0.60, 0.75, 1.5), (0.55, 0.80, 1.3)]):
            script = f"""\
const {{ {rkey} }} = await tools.{rtool}({{ {ikey}: input.{ikey} }});
const read = await models.classify(JUDGE, {{
  state: {{ note: {rkey}.note }},
  questions: {{
    flag: {{
      type: "bool",
      instructions: {json.dumps(b_instr)},
      criteria: {{
        true: {json.dumps(b_t)},
        false: {json.dumps(b_f)},
      }},
    }},
    rating: {{
      type: "score",
      instructions: {json.dumps(s_instr)},
      criteria: {json.dumps(s_crit)},
    }},
  }},
}});
const flagProb = read.answers.flag.probability;
const {{ score, confidence }} = read.answers.rating;
if (confidence < {conf_min}) {{
  await tools.{etool}({{ {ikey}: input.{ikey}, reason: "needs_review" }});
  return {{ lane: "review", score }};
}}
if (flagProb >= {noul_min} && score >= {sc_min}) {{
  await tools.{htool}({{ {ikey}: input.{ikey} }});
  return {{ lane: "expedite", score }};
}}
await tools.{ltool}({{ {ikey}: input.{ikey} }});
return {{ lane: "standard", score }};
"""
            comp = runner.compile(script, ctools)
            assert comp["ok"] is True, f"{cid} compile failed: {comp}"
            wf = backends.attach_result_schemas(comp["workflow"], {t.name: t.returns for t in tools})
            sample_in = {ikey: f"{app[:3].upper()}-{5001 + bi}"}
            assert runner.validate(wf, sample_in, tools=[t.name for t in tools])["ok"] is True

            for noul_v, s_probs, want_lane in [
                (0.92, [0.05, 0.10, 0.85], "expedite"),
                (0.15, [0.80, 0.15, 0.05], "standard"),
                (0.90, [0.33, 0.34, 0.33], "review"),
            ]:
                def _eff(req: dict, _rk=rkey, _st=sample_text) -> dict:
                    return {_rk: {"id": "ID-1", "note": _st}} if req["node"]["tool"] == rtool else {"ok": True}
                rres = runner.run(wf, sample_in, run_judge=_make_judge(noul=noul_v, score_probs=s_probs), run_effect=_eff)
                assert rres["status"] == "complete" and rres["output"]["lane"] == want_lane and rres["counters"]["judge_calls"] == 1, (cid, rres)

            task = TaskSpec(
                family_id=f"jev.j1.{cid}",
                request=task_tpl.format(conf=conf_min, noul=noul_min, sc=sc_min),
                inputs=sample_in,
                input_schema={"type": "object", "properties": {ikey: {"type": "string"}}, "required": [ikey], "additionalProperties": False},
                output_schema={"type": "object", "properties": {"lane": {"type": "string", "enum": ["expedite", "standard", "review"]}, "score": {"type": "number"}}, "required": ["lane", "score"], "additionalProperties": False},
                tools=tools,
                app=app,
            )
            out.append(
                make_sft_row(
                    f"jev/j1/js-batch-bool-score/{cid}/b{bi}",
                    js_surface.JS_SYSTEM_PROMPT,
                    js_surface.render_js_user_prompt(task),
                    script,
                    {"track": "J1", "surface": "js-v3", "primitives": ["judge:bool", "judge:score", "code:threshold", "route:valuePath"], "conf_min": conf_min, "noul_min": noul_min, "sc_min": sc_min},
                )
            )
    return out


def build_all_j1_rows(out_path: Path, clean_rows_script: Path, cli: str = DEFAULT_CLI, node: str = DEFAULT_NODE) -> dict[str, Any]:
    jev_splits.require_clean_bank("jev-track:j1")
    os.environ["HALO_COMPILER_CLI"] = cli
    os.environ["HALO_COMPILER_NODE"] = node
    qwen_by_app = {app: _load_clean_qwen38_texts(app) for app in ("claims", "fleet", "grants", "library", "rentals", "repairs", "billing")}

    with CliCompileRunner() as runner:
        rows: list[dict] = []
        rows += _build_real_support_route_rows(runner, seeds=list(range(101, 113)))
        rows += _build_real_orders_complaint_rows(runner, seeds=list(range(101, 109)))
        rows += _build_bool_noul_band_rows(runner, qwen_by_app)
        rows += _build_score_js_rows(runner, qwen_by_app)
        rows += _build_map_classify_sift_rows(runner, qwen_by_app)
        rows += _build_batched_bool_score_js_rows(runner, qwen_by_app)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    # Fail-closed clean_rows.py check --sft!
    cp = subprocess.run([sys.executable, "-B", str(clean_rows_script), "check", "--sft", str(out_path)], capture_output=True, text=True)
    rep = json.loads(cp.stdout.strip()) if cp.stdout.strip() else {}
    if cp.returncode != 0 or (rep.get("sft") or {}).get("refused") != 0:
        raise SystemExit(f"J1 clean_rows.py check --sft FAILED (rc={cp.returncode}): {rep} {cp.stderr}")

    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return {"track": "J1", "rows": len(rows), "sha256": sha, "clean_rows": rep["sft"], "out": str(out_path)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Track J1 compiler- & world-verified JS Jev SFT rows.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--clean-rows-script", type=Path, default=WT / "recipe/clean_rows.py")
    ap.add_argument("--cli", default=DEFAULT_CLI)
    ap.add_argument("--node", default=DEFAULT_NODE)
    args = ap.parse_args()
    summary = build_all_j1_rows(args.out, args.clean_rows_script, cli=args.cli, node=args.node)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
