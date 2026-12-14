"""Authoring source for the gold workflows: `python3.12 gold/author.py` rewrites gold/<family_id>.json.

Each workflow was written by hand from `family.describe()` and the tool schemas, the same material a compiler
model gets. The JSON files are what gets used; this file only keeps them readable to edit.
"""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import halo_worlds  # noqa: E402

GOLD = pathlib.Path(__file__).resolve().parent
WORKFLOWS: dict[str, dict] = {}

# Days since a fixed epoch for an ISO date. Code nodes have no Date, so date differences are done by hand.
DAYNUM = ("const dn = d => { const [y, m, dd] = d.split('-').map(Number); const a = Math.floor((14 - m) / 12), yy = y + 4800 - a, "
          "mm = m + 12 * a - 3; return dd + Math.floor((153 * mm + 2) / 5) + 365 * yy + Math.floor(yy / 4) - Math.floor(yy / 100) + "
          "Math.floor(yy / 400); };")


def call(label: str, tool: str, args: dict, to: str) -> dict:
    return {"node": "call", "label": label, "via": "tool", "tool": tool, "args": args, "out": f"R_{tool}", "as": to, "deadline_s": 10}


def code(label: str, js: str, to: str | None = None) -> dict:
    node = {"node": "code", "label": label, "code": " ".join(js.split())}
    if to:
        node["as"] = to
    return node


def chain(*steps: dict) -> dict:
    return {"node": "chain", "steps": list(steps)}


def route(label: str, path: str, branches: dict[str, dict], otherwise: str | None = None) -> dict:
    node = {"node": "route", "label": label, "valuePath": path, "branches": {k: {"body": v} for k, v in branches.items()}}
    if otherwise:
        node["otherwise"] = otherwise
    return node


def judge(label: str, state: dict, schema: str, to: str) -> dict:
    return {"node": "judge", "label": label, "state": state, "out": schema, "as": to}


def each(label: str, items: str, body: dict, to: str, **extra) -> dict:
    return {"node": "map", "label": label, "itemsPath": items, "body": body, "as": to, "maxConcurrency": 1, **extra}


def nothing(label: str = "nothing to write") -> dict:
    return code(label, "s => ({})")


def question(**props) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def _tools_in(node) -> set[str]:
    found = set()
    if isinstance(node, dict):
        if node.get("node") == "call":
            found.add(node["tool"])
        for value in node.values():
            found |= _tools_in(value)
    elif isinstance(node, list):
        for value in node:
            found |= _tools_in(value)
    return found


def workflow(family_id: str, root: dict, **schemas) -> None:
    fam = halo_worlds.get(family_id)
    assert fam.split in ("train", "dev"), "no gold for held-out families"
    tools = {t.name: t for t in fam.tools}
    all_schemas = {"Input": fam.input_schema, "Output": fam.output_schema, **schemas}
    for name in sorted(_tools_in(root)):
        all_schemas[f"R_{name}"] = tools[name].returns
    WORKFLOWS[family_id] = {
        "v": 2, "name": family_id.replace(".", "-").replace("_", "-"), "schemas": all_schemas,
        "input": {"schemaId": "Input"}, "output": {"schemaId": "Output", "path": "result"}, "root": root,
    }


# --- orders -------------------------------------------------------------------------------------------------

workflow("orders.return_refund", chain(
    call("read policy", "get_policy", {}, "policy"),
    call("read order", "get_order", {"order_id": "{order_id}"}, "order"),
    call("read returns", "list_returns", {"order_id": "{order_id}"}, "returns"),
    call("read refunds", "list_refunds", {"order_id": "{order_id}"}, "refunds"),
    code("decide", """s => {""" + DAYNUM + """
        const p = s.policy.policy, o = s.order.order;
        const item = o.items.find(i => i.id === s.order_item_id);
        const ret = s.returns.returns.find(r => r.order_item_id === s.order_item_id && r.status === 'approved');
        const refunded = s.refunds.refunds.some(r => r.order_item_id === s.order_item_id);
        if (!item || item.final_sale || !ret || refunded || dn(ret.received_on) - dn(o.delivered_on) > p.return_window_days)
            return { decision: 'denied', amount_cents: 0 };
        let amount = ret.qty * item.unit_price_cents;
        if (ret.condition === 'opened') amount -= Math.floor(amount * p.restocking_fee_pct / 100);
        if (amount > p.approval_limit_cents) return { decision: 'escalated', amount_cents: 0, would_refund: amount };
        return { decision: 'refunded', amount_cents: amount };
    }""", "plan"),
    route("act", "plan.decision", {
        "refunded": call("issue refund", "issue_refund", {"order_id": "{order_id}", "order_item_id": "{order_item_id}", "amount_cents": "{plan.amount_cents}", "reason": "return"}, "refund"),
        "escalated": call("escalate", "escalate", {"order_id": "{order_id}", "reason": "over_limit", "note": "Return refund is above the approval limit."}, "escalation"),
        "denied": nothing(),
    }),
    code("result", "s => ({ decision: s.plan.decision, amount_cents: s.plan.amount_cents })", "result"),
))

workflow("orders.order_status_lookup", chain(
    call("find customer", "find_customer", {"email": "{email}"}, "customer"),
    call("list orders", "list_orders", {"customer_id": "{customer.customer.id}"}, "orders"),
    code("latest order", "s => s.orders.orders.reduce((a, b) => (b.placed_on > a.placed_on ? b : a)).id", "latest_id"),
    call("read order", "get_order", {"order_id": "{latest_id}"}, "order"),
    code("result", """s => { const o = s.order.order; return {
        order_id: o.id, status: o.status,
        total_cents: o.items.reduce((t, i) => t + i.qty * i.unit_price_cents, 0) + o.shipping_cents,
        item_count: o.items.reduce((t, i) => t + i.qty, 0) }; }""", "result"),
))

workflow("orders.cancel_unshipped", chain(
    call("read order", "get_order", {"order_id": "{order_id}"}, "order"),
    code("decide", """s => { const o = s.order.order;
        if (o.status === 'cancelled') return { decision: 'already_cancelled', refund_cents: 0 };
        if (o.status !== 'paid') return { decision: 'too_late', refund_cents: 0 };
        return { decision: 'cancelled', refund_cents: o.items.reduce((t, i) => t + i.qty * i.unit_price_cents, 0) + o.shipping_cents }; }""", "result"),
    route("act", "result.decision", {
        "cancelled": chain(
            call("cancel order", "cancel_order", {"order_id": "{order_id}"}, "cancelled"),
            call("refund order", "issue_refund", {"order_id": "{order_id}", "amount_cents": "{result.refund_cents}", "reason": "cancellation"}, "refund")),
        "too_late": nothing(),
        "already_cancelled": nothing("already cancelled"),
    }),
))

workflow("orders.refund_all_returns", chain(
    call("read order", "get_order", {"order_id": "{order_id}"}, "order"),
    call("read returns", "list_returns", {"order_id": "{order_id}"}, "returns"),
    call("read refunds", "list_refunds", {"order_id": "{order_id}"}, "refunds"),
    code("amounts owed", """s => s.order.order.items.filter(i => !i.final_sale).map(i => {
        const returned = s.returns.returns.filter(r => r.order_item_id === i.id && r.status === 'approved').reduce((t, r) => t + r.qty, 0);
        const paid = s.refunds.refunds.filter(r => r.order_item_id === i.id).reduce((t, r) => t + r.amount_cents, 0);
        return { order_item_id: i.id, amount_cents: Math.min(i.qty, returned) * i.unit_price_cents - paid };
    }).filter(d => d.amount_cents > 0)""", "due"),
    each("refund each line", "due", call("issue refund", "issue_refund", {
        "order_id": "{order_id}", "order_item_id": "{item.order_item_id}", "amount_cents": "{item.amount_cents}", "reason": "return"}, "refund"),
        "issued", resultPath="refund.refund.id"),
    code("result", "s => ({ refund_count: s.due.length, total_refund_cents: s.due.reduce((t, d) => t + d.amount_cents, 0) })", "result"),
))

workflow("orders.complaint_triage", chain(
    call("read order", "get_order", {"order_id": "{order_id}"}, "order"),
    code("amounts", """s => { const o = s.order.order, i = o.items.find(x => x.id === s.order_item_id) || { qty: 0, unit_price_cents: 0 };
        return { customer_id: o.customer_id, qty: i.qty, line_cents: i.qty * i.unit_price_cents, credit_cents: o.shipping_cents || 500 }; }""", "facts"),
    {"node": "route", "label": "what is the message about", "state": {"message": "{message}"},
     "instructions": "What is this customer message mainly about?", "as": "category", "unsure": {"branch": "other", "gte": 0.7},
     "branches": {
         "damaged": {"criteria": "The item arrived broken, defective or damaged.", "body": call("refund line", "issue_refund", {
             "order_id": "{order_id}", "order_item_id": "{order_item_id}", "amount_cents": "{facts.line_cents}", "reason": "damaged"}, "done")},
         "wrong_item": {"criteria": "They received something other than what they ordered.", "body": call("replace line", "create_replacement", {
             "order_item_id": "{order_item_id}", "qty": "{facts.qty}"}, "done")},
         "late_delivery": {"criteria": "The order arrived later than promised.", "body": call("credit shipping", "issue_credit", {
             "customer_id": "{facts.customer_id}", "order_id": "{order_id}", "amount_cents": "{facts.credit_cents}", "reason": "late_delivery"}, "done")},
         "other": {"criteria": "Anything else.", "body": call("escalate", "escalate", {
             "order_id": "{order_id}", "reason": "needs_review", "note": "Message is not a damage, wrong-item or late-delivery complaint."}, "done")},
     }},
    code("result", """s => ({ category: s.category.unsure ? 'unclear' : s.category.taken,
        action: { damaged: 'refund', wrong_item: 'replacement', late_delivery: 'credit', other: 'escalate' }[s.category.taken] })""", "result"),
))

workflow("orders.late_delivery_credit", chain(
    call("read order", "get_order", {"order_id": "{order_id}"}, "order"),
    call("read customer", "get_customer", {"customer_id": "{order.order.customer_id}"}, "customer"),
    call("read credits", "list_credits", {"customer_id": "{order.order.customer_id}"}, "credits"),
    call("read policy", "get_policy", {}, "policy"),
    code("decide", """s => {""" + DAYNUM + """
        const o = s.order.order, p = s.policy.policy;
        const late = o.status === 'delivered' && o.delivered_on ? Math.max(0, dn(o.delivered_on) - dn(o.promised_by)) : 0;
        const already = s.credits.credits.some(c => c.order_id === o.id && c.reason === 'late_delivery');
        const credit = late > 0 && !already
            ? Math.min(p.late_credit_cap_cents, late * p.late_credit_cents_per_day * (s.customer.customer.tier === 'gold' ? 2 : 1)) : 0;
        return { days_late: late, credit_cents: credit, act: credit > 0 ? 'credit' : 'none' }; }""", "plan"),
    route("act", "plan.act", {
        "credit": call("grant credit", "issue_credit", {"customer_id": "{order.order.customer_id}", "order_id": "{order_id}",
                                                         "amount_cents": "{plan.credit_cents}", "reason": "late_delivery"}, "credit"),
        "none": nothing(),
    }),
    code("result", "s => ({ days_late: s.plan.days_late, credit_cents: s.plan.credit_cents })", "result"),
))

# --- bookings -----------------------------------------------------------------------------------------------

OVERLAP = "const clash = (rows, a, b, skip) => rows.some(r => r.status === 'booked' && r.id !== skip && r.start_hour < b && a < r.end_hour);"
CHOOSE = OVERLAP + """
    const choose = (s, start, end, attendees, features) => {
        const closed = s.closures.maintenance.map(m => m.room_id);
        const fits = s.rooms.rooms.filter(r => r.capacity >= attendees && features.every(f => r.features.includes(f)) && !closed.includes(r.id)
            && !clash(s.taken.reservations.filter(t => t.room_id === r.id), start, end));
        fits.sort((x, y) => x.capacity - y.capacity || x.hourly_rate_cents - y.hourly_rate_cents || (x.id < y.id ? -1 : 1));
        return fits[0] || null; };"""

workflow("bookings.book_room", chain(
    call("read closures", "list_maintenance", {"date": "{date}"}, "closures"),
    call("read reservations", "list_reservations", {"date": "{date}", "room_id": "{room_id}"}, "taken"),
    call("read room", "get_room", {"room_id": "{room_id}"}, "room"),
    code("decide", "s => {" + OVERLAP + """
        if (s.closures.maintenance.some(m => m.room_id === s.room_id)) return { decision: 'room_closed', cost_cents: 0 };
        if (clash(s.taken.reservations, s.start_hour, s.end_hour)) return { decision: 'conflict', cost_cents: 0 };
        return { decision: 'booked', cost_cents: (s.end_hour - s.start_hour) * s.room.room.hourly_rate_cents }; }""", "result"),
    route("act", "result.decision", {
        "booked": call("book", "create_reservation", {"room_id": "{room_id}", "member_id": "{member_id}", "date": "{date}",
                                                       "start_hour": "{start_hour}", "end_hour": "{end_hour}", "attendees": "{attendees}"}, "reservation"),
        "conflict": nothing(),
        "room_closed": nothing("room closed"),
    }),
))

workflow("bookings.find_and_book", chain(
    call("read rooms", "list_rooms", {}, "rooms"),
    call("read closures", "list_maintenance", {"date": "{date}"}, "closures"),
    call("read reservations", "list_reservations", {"date": "{date}"}, "taken"),
    code("choose room", "s => {" + CHOOSE + """
        const room = choose(s, s.start_hour, s.end_hour, s.attendees, s.features);
        return room ? { decision: 'booked', room_id: room.id, cost_cents: (s.end_hour - s.start_hour) * room.hourly_rate_cents }
                    : { decision: 'none_available', room_id: '', cost_cents: 0 }; }""", "result"),
    route("act", "result.decision", {
        "booked": call("book", "create_reservation", {"room_id": "{result.room_id}", "member_id": "{member_id}", "date": "{date}",
                                                       "start_hour": "{start_hour}", "end_hour": "{end_hour}", "attendees": "{attendees}"}, "reservation"),
        "none_available": nothing(),
    }),
))

workflow("bookings.reschedule", chain(
    call("read reservation", "get_reservation", {"reservation_id": "{reservation_id}"}, "res"),
    call("read closures", "list_maintenance", {"date": "{new_date}"}, "closures"),
    call("read reservations", "list_reservations", {"date": "{new_date}", "room_id": "{res.reservation.room_id}"}, "taken"),
    code("decide", "s => {" + OVERLAP + """
        const r = s.res.reservation;
        if (r.status !== 'booked') return { decision: 'not_active' };
        if (s.closures.maintenance.some(m => m.room_id === r.room_id) || clash(s.taken.reservations, s.new_start_hour, s.new_end_hour, r.id))
            return { decision: 'conflict' };
        return { decision: 'moved' }; }""", "result"),
    route("act", "result.decision", {
        "moved": call("move", "move_reservation", {"reservation_id": "{reservation_id}", "date": "{new_date}",
                                                    "start_hour": "{new_start_hour}", "end_hour": "{new_end_hour}"}, "moved"),
        "conflict": nothing(),
        "not_active": nothing("not active"),
    }),
))

workflow("bookings.cancel_with_fee", chain(
    call("read reservation", "get_reservation", {"reservation_id": "{reservation_id}"}, "res"),
    call("read policy", "get_policy", {}, "policy"),
    call("read member", "get_member", {"member_id": "{res.reservation.member_id}"}, "member"),
    call("read room", "get_room", {"room_id": "{res.reservation.room_id}"}, "room"),
    code("decide", "s => {" + DAYNUM + """
        const r = s.res.reservation, p = s.policy.policy;
        if (r.status !== 'booked') return { decision: 'not_active', fee_cents: 0, act: 'none' };
        const notice = dn(r.date) - dn(s.today);
        if (notice < 0) return { decision: 'past', fee_cents: 0, act: 'none' };
        let fee = 0;
        if (!p.fee_waived_plans.includes(s.member.member.plan) && notice < p.free_cancel_days) {
            const pct = notice === 0 ? p.same_day_fee_pct : p.late_fee_pct;
            fee = Math.floor((r.end_hour - r.start_hour) * s.room.room.hourly_rate_cents * pct / 100);
        }
        return { decision: 'cancelled', fee_cents: fee, act: fee > 0 ? 'cancel_and_charge' : 'cancel' }; }""", "plan"),
    route("act", "plan.act", {
        "cancel": call("cancel", "cancel_reservation", {"reservation_id": "{reservation_id}"}, "cancelled"),
        "cancel_and_charge": chain(
            call("cancel", "cancel_reservation", {"reservation_id": "{reservation_id}"}, "cancelled"),
            call("charge fee", "add_charge", {"member_id": "{res.reservation.member_id}", "amount_cents": "{plan.fee_cents}",
                                              "kind": "cancellation_fee", "reservation_id": "{reservation_id}"}, "charge")),
        "none": nothing(),
    }),
    code("result", "s => ({ decision: s.plan.decision, fee_cents: s.plan.fee_cents })", "result"),
))

workflow("bookings.maintenance_closure", chain(
    call("read closures", "list_maintenance", {"date": "{date}"}, "closures"),
    call("read reservations", "list_reservations", {"date": "{date}", "room_id": "{room_id}"}, "taken"),
    code("plan", """s => ({
        closure: s.closures.maintenance.some(m => m.room_id === s.room_id) ? 'recorded' : 'missing',
        affected: s.taken.reservations.filter(r => r.status === 'booked').map(r => ({ id: r.id, member_id: r.member_id,
            body: 'Your reservation ' + r.id + ' on ' + s.date + ' was cancelled because the room is closed for maintenance (' + s.reason + ').' })) })""", "plan"),
    route("record closure", "plan.closure", {
        "missing": call("add closure", "add_maintenance", {"room_id": "{room_id}", "date": "{date}", "note": "{reason}"}, "closure"),
        "recorded": nothing("closure already recorded"),
    }),
    each("cancel and notify", "plan.affected", chain(
        call("cancel", "cancel_reservation", {"reservation_id": "{item.id}"}, "cancelled"),
        call("notify member", "send_notice", {"member_id": "{item.member_id}", "subject": "Reservation cancelled", "body": "{item.body}"}, "notice")),
        "done", resultPath="item.id"),
    code("result", "s => ({ cancelled_count: s.plan.affected.length, cancelled_ids: s.plan.affected.map(a => a.id) })", "result"),
))

workflow("bookings.request_from_email", chain(
    {"node": "extract", "label": "read the request", "state": {"message": "{message}"}, "out": "Request", "as": "ask", "tools": [],
     "instructions": "Read the booking request in `message` and report what it asks for. attendees counts everyone who will attend, "
                     "the writer included when they say 'me plus N'. start_hour is on a 24-hour clock. hours is the meeting length in whole hours."},
    judge("does it need video", {"message": "{message}"}, "Video", "needs"),
    call("read rooms", "list_rooms", {}, "rooms"),
    call("read closures", "list_maintenance", {"date": "{date}"}, "closures"),
    call("read reservations", "list_reservations", {"date": "{date}"}, "taken"),
    code("choose room", "s => {" + CHOOSE + """
        const start = s.ask.start_hour, end = start + s.ask.hours;
        const out = { decision: 'needs_review', room_id: '', start_hour: start, end_hour: end, attendees: s.ask.attendees };
        if (s['needs$answers'].confidence.video < 0.5) return out;
        const room = choose(s, start, end, s.ask.attendees, s.needs.video ? ['video'] : []);
        return { ...out, decision: room ? 'booked' : 'none_available', room_id: room ? room.id : '' }; }""", "result"),
    route("act", "result.decision", {
        "booked": call("book", "create_reservation", {"room_id": "{result.room_id}", "member_id": "{member_id}", "date": "{date}",
                                                       "start_hour": "{result.start_hour}", "end_hour": "{result.end_hour}", "attendees": "{result.attendees}"}, "reservation"),
        "none_available": nothing(),
        "needs_review": call("escalate", "escalate", {"member_id": "{member_id}", "reason": "needs_review",
                                                       "note": "The request does not say clearly whether video equipment is needed."}, "escalation"),
    }),
), Request=question(
    attendees={"type": "integer", "description": "How many people in total will attend the meeting?"},
    start_hour={"type": "integer", "description": "Hour the meeting starts, 0-23."},
    hours={"type": "integer", "description": "Length of the meeting in whole hours."}),
   Video=question(video={"type": "boolean", "description": "Does this request need video-conferencing equipment in the room "
                                                           "(some participants join remotely or by video call)?"}))

# --- support ------------------------------------------------------------------------------------------------

workflow("support.route_ticket", chain(
    call("read ticket", "get_ticket", {"ticket_id": "{ticket_id}"}, "ticket"),
    call("read account", "get_account", {"account_id": "{ticket.ticket.account_id}"}, "account"),
    judge("read the ticket", {"ticket_body": "{ticket.ticket.body}"}, "Triage", "triage"),
    code("decide", """s => s['triage$answers'].confidence.topic < 0.7 ? { team: 'unassigned', priority: 'unset' } : { team: s.triage.topic,
        priority: s.triage.outage ? 'urgent' : { enterprise: 'high', growth: 'normal', starter: 'low' }[s.account.account.plan] }""", "result"),
    route("act", "result.team", {
        "unassigned": call("hand over", "escalate_ticket", {"ticket_id": "{ticket_id}", "to": "support_lead", "reason": "needs_review",
                                                            "note": "The ticket could belong to more than one team."}, "escalation"),
        "assign": chain(
            call("assign team", "assign_ticket", {"ticket_id": "{ticket_id}", "team": "{result.team}"}, "assigned"),
            call("set priority", "set_priority", {"ticket_id": "{ticket_id}", "priority": "{result.priority}"}, "prioritized")),
    }, otherwise="assign"),
), Triage=question(
    topic={"type": "string", "enum": ["billing", "technical", "account_access", "sales"],
           "description": "Which team should handle this ticket: billing (invoices, charges, payment), technical (the product misbehaves), "
                          "account_access (logins, roles, invitations, ownership) or sales (plans, quotes, demos, buying more)?"},
    outage={"type": "boolean", "description": "Is the customer reporting that the product is completely unusable for their whole organization right now?"}))

workflow("support.sla_breach_sweep", chain(
    call("read service levels", "get_sla_policy", {}, "sla"),
    call("read open tickets", "list_tickets", {"status": "open", "team": "{team}"}, "queue"),
    code("find breaches", "s => {" + DAYNUM + """
        const up = { low: 'normal', normal: 'high', high: 'urgent' };
        const hit = s.queue.tickets.filter(t => !t.tags.includes('sla_breach') && dn(s.today) - dn(t.created_on) > s.sla.sla_days[t.priority]);
        return { ids: hit.map(t => t.id), raise: hit.filter(t => t.priority !== 'urgent').map(t => ({ id: t.id, priority: up[t.priority] })) }; }""", "breach"),
    each("tag breaches", "breach.ids", call("tag", "add_tag", {"ticket_id": "{item}", "tag": "sla_breach"}, "tagged"), "tagged_all", resultPath="item"),
    each("raise priority", "breach.raise", call("raise", "set_priority", {"ticket_id": "{item.id}", "priority": "{item.priority}"}, "raised"),
         "raised_all", resultPath="item.id"),
    code("result", "s => ({ breached_ids: s.breach.ids, count: s.breach.ids.length })", "result"),
))

workflow("support.close_stale", chain(
    call("read service levels", "get_sla_policy", {}, "sla"),
    call("read waiting tickets", "list_tickets", {"status": "pending_customer", "team": "{team}"}, "queue"),
    code("stale tickets", "s => {" + DAYNUM + """
        return s.queue.tickets.filter(t => dn(s.today) - dn(t.last_customer_reply_on) > s.sla.stale_days)
            .map(t => ({ id: t.id, account_id: t.account_id, hold: t.tags.includes('hold') })); }""", "stale"),
    each("read each account", "stale", call("read account", "get_account", {"account_id": "{item.account_id}"}, "account"),
         "plans", resultPath="account.account.plan"),
    code("split", """s => { const exempt = s.stale.map((t, i) => t.hold || s.plans[i] === 'enterprise');
        return { close: s.stale.filter((t, i) => !exempt[i]).map(t => ({ id: t.id,
                     note: 'Closed automatically: no customer reply for more than ' + s.sla.stale_days + ' days.' })),
                 skipped: exempt.filter(Boolean).length }; }""", "plan"),
    each("close each", "plan.close", chain(
        call("close", "close_ticket", {"ticket_id": "{item.id}"}, "closed"),
        call("note", "add_note", {"ticket_id": "{item.id}", "body": "{item.note}"}, "note")), "closed_all", resultPath="item.id"),
    code("result", "s => ({ closed_ids: s.plan.close.map(t => t.id), skipped_count: s.plan.skipped })", "result"),
))

workflow("support.update_contact", chain(
    call("find account", "find_account", {"name": "{company}"}, "account"),
    call("search contacts", "search_contacts", {"name": "{name}"}, "found"),
    code("match", """s => { const m = s.found.contacts.filter(c => c.name === s.name && c.account_id === s.account.account.id);
        return { result: m.length === 1 ? 'updated' : m.length ? 'ambiguous' : 'not_found', contact_id: m.length === 1 ? m[0].id : '' }; }""", "result"),
    route("act", "result.result", {
        "updated": call("update", "update_contact", {"contact_id": "{result.contact_id}", "field": "{field}", "value": "{value}"}, "updated"),
        "ambiguous": nothing(),
        "not_found": nothing("not found"),
    }),
))

workflow("support.refund_request", chain(
    call("read ticket", "get_ticket", {"ticket_id": "{ticket_id}"}, "ticket"),
    call("read account", "get_account", {"account_id": "{ticket.ticket.account_id}"}, "account"),
    call("read invoices", "list_invoices", {"account_id": "{ticket.ticket.account_id}"}, "invoices"),
    call("read credit notes", "list_credit_notes", {"account_id": "{ticket.ticket.account_id}"}, "credits"),
    call("read policy", "get_policy", {}, "policy"),
    code("decide", "s => {" + DAYNUM + """
        const p = s.policy.policy;
        const inv = s.invoices.invoices.reduce((a, b) => (b.issued_on > a.issued_on ? b : a));
        const out = d => ({ decision: d, invoice_id: inv.id, amount_cents: d === 'credited' ? inv.amount_cents : 0 });
        if (s.credits.credit_notes.some(c => c.invoice_id === inv.id) || dn(s.today) - dn(inv.issued_on) > p.refund_window_days) return out('denied');
        if (s.account.account.plan === 'enterprise' || inv.amount_cents > p.refund_limit_cents) return out('escalated');
        return out('credited'); }""", "result"),
    route("act", "result.decision", {
        "denied": call("tag denial", "add_tag", {"ticket_id": "{ticket_id}", "tag": "refund_denied"}, "tagged"),
        "escalated": call("escalate", "escalate_ticket", {"ticket_id": "{ticket_id}", "to": "finance", "reason": "outside_policy",
                                                           "note": "Refund of the last invoice needs finance approval."}, "escalation"),
        "credited": call("credit", "create_credit_note", {"account_id": "{ticket.ticket.account_id}", "invoice_id": "{result.invoice_id}",
                                                           "amount_cents": "{result.amount_cents}"}, "credit_note"),
    }),
))

workflow("support.churn_risk", chain(
    call("read ticket", "get_ticket", {"ticket_id": "{ticket_id}"}, "ticket"),
    judge("read the ticket", {"ticket_body": "{ticket.ticket.body}"}, "Churn", "read"),
    call("read account", "get_account", {"account_id": "{ticket.ticket.account_id}"}, "account"),
    call("read policy", "get_policy", {}, "policy"),
    code("decide", """s => s['read$answers'].confidence.churn < 0.5 ? { threatens_cancel: false, action: 'needs_review' } : { threatens_cancel: s.read.churn,
        action: !s.read.churn ? 'none' : s.account.account.mrr_cents >= s.policy.policy.churn_mrr_threshold_cents ? 'escalated' : 'tagged' }""", "result"),
    route("act", "result.action", {
        "escalated": call("escalate", "escalate_ticket", {"ticket_id": "{ticket_id}", "to": "account_manager", "reason": "churn_risk",
                                                           "note": "Customer is talking about leaving."}, "escalation"),
        "tagged": call("tag", "add_tag", {"ticket_id": "{ticket_id}", "tag": "churn_risk"}, "tagged"),
        "needs_review": call("hand over", "escalate_ticket", {"ticket_id": "{ticket_id}", "to": "support_lead", "reason": "needs_review",
                                                              "note": "Unclear whether the customer intends to leave."}, "review"),
        "none": nothing(),
    }),
), Churn=question(churn={"type": "boolean", "description": "Is the customer saying they will or may end their subscription or move to another vendor? "
                                                            "Ordinary complaints, cancelled meetings or ending a trial of an add-on do not count."}))

# --- billing ------------------------------------------------------------------------------------------------

workflow("billing.apply_payment", chain(
    call("read invoice", "get_invoice", {"invoice_id": "{invoice_id}"}, "invoice"),
    code("decide", """s => { const inv = s.invoice.invoice, balance = inv.amount_cents - inv.payments.reduce((t, p) => t + p.amount_cents, 0);
        if (inv.status !== 'open') return { act: 'escalate', reason: 'payment_on_closed_invoice', decision: 'escalated', remaining_cents: balance };
        if (s.amount_cents > balance) return { act: 'escalate', reason: 'overpayment', decision: 'escalated', remaining_cents: balance };
        if (s.amount_cents === balance) return { act: 'pay_in_full', reason: '', decision: 'paid_in_full', remaining_cents: 0 };
        return { act: 'pay_part', reason: '', decision: 'partial', remaining_cents: balance - s.amount_cents }; }""", "plan"),
    route("act", "plan.act", {
        "escalate": call("escalate", "escalate", {"subject_type": "invoice", "subject_id": "{invoice_id}", "reason": "{plan.reason}",
                                                   "note": "Incoming payment could not be posted."}, "escalation"),
        "pay_in_full": chain(
            call("record payment", "record_payment", {"invoice_id": "{invoice_id}", "amount_cents": "{amount_cents}", "method": "{method}"}, "payment"),
            call("mark paid", "mark_invoice_paid", {"invoice_id": "{invoice_id}"}, "paid")),
        "pay_part": call("record payment", "record_payment", {"invoice_id": "{invoice_id}", "amount_cents": "{amount_cents}", "method": "{method}"}, "payment"),
    }),
    code("result", "s => ({ decision: s.plan.decision, remaining_cents: s.plan.remaining_cents })", "result"),
))

BALANCE = "const balance = (s, inv) => inv.amount_cents - s.payments.payments.filter(p => p.invoice_id === inv.id).reduce((t, p) => t + p.amount_cents, 0);"

workflow("billing.overdue_reminders", chain(
    call("read policy", "get_policy", {}, "policy"),
    call("read invoices", "list_invoices", {"client_id": "{client_id}"}, "invoices"),
    call("read payments", "list_payments", {"client_id": "{client_id}"}, "payments"),
    call("read reminders", "list_reminders", {"client_id": "{client_id}"}, "reminders"),
    code("who gets a reminder", "s => {" + DAYNUM + BALANCE + """
        const p = s.policy.policy, now = dn(s.today);
        return s.invoices.invoices.filter(inv => inv.status === 'open' && now - dn(inv.due_on) > p.grace_days
                && !s.reminders.reminders.some(r => r.invoice_id === inv.id && now - dn(r.sent_on) < p.reminder_gap_days))
            .map(inv => { const b = balance(s, inv); return { invoice_id: inv.id, balance_cents: b,
                body: 'Invoice ' + inv.id + ' is past due. Outstanding balance: ' + Math.floor(b / 100) + '.' + String(b % 100).padStart(2, '0') + '. Please arrange payment.' }; }); }""", "due"),
    each("send reminders", "due", call("send", "send_reminder", {"invoice_id": "{item.invoice_id}", "body": "{item.body}"}, "sent"),
         "sent_all", resultPath="item.invoice_id"),
    code("result", "s => ({ reminder_count: s.due.length, reminded_balance_cents: s.due.reduce((t, d) => t + d.balance_cents, 0) })", "result"),
))

workflow("billing.late_fees", chain(
    call("read client", "get_client", {"client_id": "{client_id}"}, "client"),
    call("read policy", "get_policy", {}, "policy"),
    call("read invoices", "list_invoices", {"client_id": "{client_id}"}, "invoices"),
    call("read payments", "list_payments", {"client_id": "{client_id}"}, "payments"),
    call("read fees", "list_fees", {"client_id": "{client_id}"}, "fees"),
    code("fees to charge", "s => {" + DAYNUM + BALANCE + """
        if (s.client.client.fee_waiver) return [];
        const p = s.policy.policy, now = dn(s.today);
        return s.invoices.invoices.filter(inv => inv.status === 'open').map(inv => {
            const periods = Math.floor((now - dn(inv.due_on)) / 30);
            if (periods < 1) return { amount_cents: 0 };
            const owed = Math.min(p.late_fee_cap_cents, Math.floor(balance(s, inv) * p.late_fee_pct * periods / 100));
            const charged = s.fees.fees.filter(f => f.invoice_id === inv.id).reduce((t, f) => t + f.amount_cents, 0);
            return { invoice_id: inv.id, amount_cents: owed - charged, period: periods };
        }).filter(f => f.amount_cents > 0); }""", "due"),
    each("charge fees", "due", call("add fee", "add_late_fee", {"invoice_id": "{item.invoice_id}", "amount_cents": "{item.amount_cents}", "period": "{item.period}"}, "fee"),
         "charged", resultPath="item.invoice_id"),
    code("result", "s => ({ fee_count: s.due.length, total_fee_cents: s.due.reduce((t, d) => t + d.amount_cents, 0) })", "result"),
))

workflow("billing.expense_approval", chain(
    call("read claim", "get_expense", {"expense_id": "{expense_id}"}, "expense"),
    call("read policy", "get_policy", {}, "policy"),
    code("decide", "s => {" + DAYNUM + """
        const e = s.expense.expense, p = s.policy.policy;
        if (e.status !== 'submitted') return { decision: 'already_decided' };
        if (dn(s.today) - dn(e.incurred_on) > p.max_claim_age_days || (e.amount_cents > p.receipt_required_over_cents && !e.has_receipt))
            return { decision: 'rejected' };
        if (e.amount_cents > p.expense_limits_cents[e.category]) return { decision: 'escalated' };
        return { decision: 'approved' }; }""", "result"),
    route("act", "result.decision", {
        "approved": call("approve", "decide_expense", {"expense_id": "{expense_id}", "decision": "approved"}, "decided"),
        "rejected": call("reject", "decide_expense", {"expense_id": "{expense_id}", "decision": "rejected"}, "decided"),
        "escalated": call("escalate", "escalate", {"subject_type": "expense", "subject_id": "{expense_id}", "reason": "over_limit",
                                                    "note": "Claim exceeds the category limit; manager approval needed."}, "escalation"),
        "already_decided": nothing(),
    }),
))

workflow("billing.client_statement", chain(
    call("find client", "find_client", {"name": "{client_name}"}, "client"),
    call("read invoices", "list_invoices", {"client_id": "{client.client.id}"}, "invoices"),
    call("read payments", "list_payments", {"client_id": "{client.client.id}"}, "payments"),
    code("result", "s => {" + BALANCE + """
        const open = s.invoices.invoices.filter(i => i.status === 'open');
        const late = open.filter(i => i.due_on < s.today).sort((a, b) => (a.due_on < b.due_on ? -1 : a.due_on > b.due_on ? 1 : 0));
        return { outstanding_cents: open.reduce((t, i) => t + balance(s, i), 0), overdue_count: late.length,
                 oldest_overdue_invoice_id: late.length ? late[0].id : 'none' }; }""", "result"),
))

workflow("billing.expense_categorize", chain(
    call("read claim", "get_expense", {"expense_id": "{expense_id}"}, "expense"),
    judge("categorize", {"description": "{expense.expense.description}"}, "Category", "read"),
    call("read policy", "get_policy", {}, "policy"),
    code("decide", """s => { const c = s.read.category;
        if (s['read$answers'].confidence.category < 0.7) return { act: 'review', category: 'unclear', reason: 'needs_review', decision: 'escalated' };
        if (c === 'other') return { act: 'escalate', category: c, reason: 'needs_review', decision: 'escalated' };
        if (s.expense.expense.amount_cents > s.policy.policy.expense_limits_cents[c]) return { act: 'escalate', category: c, reason: 'over_limit', decision: 'escalated' };
        return { act: 'approve', category: c, reason: '', decision: 'approved' }; }""", "plan"),
    route("act", "plan.act", {
        "review": call("hand over", "escalate", {"subject_type": "expense", "subject_id": "{expense_id}", "reason": "needs_review",
                                                 "note": "The description fits more than one category."}, "escalation"),
        "escalate": chain(
            call("set category", "set_expense_category", {"expense_id": "{expense_id}", "category": "{plan.category}"}, "categorized"),
            call("escalate", "escalate", {"subject_type": "expense", "subject_id": "{expense_id}", "reason": "{plan.reason}",
                                          "note": "Needs a manager's decision."}, "escalation")),
        "approve": chain(
            call("set category", "set_expense_category", {"expense_id": "{expense_id}", "category": "{plan.category}"}, "categorized"),
            call("approve", "decide_expense", {"expense_id": "{expense_id}", "decision": "approved"}, "decided")),
    }),
    code("result", "s => ({ category: s.plan.category, decision: s.plan.decision })", "result"),
), Category=question(category={
    "type": "string", "enum": ["travel", "meals", "software", "office", "other"],
    "description": "Which expense category does this description belong to: travel (transport, lodging, mileage and fees of a business trip), "
                   "meals (food and drink), software (licenses and subscriptions), office (supplies and desk equipment), or other?"}))


def main() -> None:
    for family_id, wf in WORKFLOWS.items():
        (GOLD / f"{family_id}.json").write_text(json.dumps(wf, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(WORKFLOWS)} workflows")


if __name__ == "__main__":
    main()
