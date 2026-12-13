"""Support app: the helpdesk of a B2B software vendor (accounts, contacts, tickets, teams, invoices)."""

from __future__ import annotations

from .. import bank
from ..core import UNSURE, App, Builder, I, S, ToolError, Unordered, obj
from ..textgen import add_days, company, days_between, email_for, message, person, start_day

app = App("support", "Helpdesk of a B2B software vendor: accounts, contacts, tickets, teams, invoices and credit notes.")

TEAMS = ["billing", "technical", "account_access", "sales"]
PRIORITIES = ["low", "normal", "high", "urgent"]
PLANS = ["starter", "growth", "enterprise"]
STATUSES = ["open", "pending_customer", "closed"]
ESCALATE_TO = ["account_manager", "support_lead", "finance"]
ESCALATE_REASONS = ["outside_policy", "churn_risk", "no_macro", "needs_review"]
CONTACT_FIELDS = ["email", "phone", "title"]

# --- tools --------------------------------------------------------------------------------------------------


@app.tool("get_ticket", "Fetch one ticket by id.", {"ticket_id": S("Ticket id, e.g. TIC-2210")})
def get_ticket(w, ticket_id):
    return {"ticket": w.get("tickets", ticket_id)}


@app.tool(
    "list_tickets", "List tickets, optionally filtered by status and/or team. Oldest first.",
    {"status": S("Only tickets with this status", STATUSES), "team": S("Only tickets assigned to this team", TEAMS)},
    optional=("status", "team"),
)
def list_tickets(w, status=None, team=None):
    rows = [t for t in w.tables.get("tickets", []) if (status is None or t["status"] == status) and (team is None or t["team"] == team)]
    return {"tickets": sorted(rows, key=lambda t: (t["created_on"], t["id"]))}


@app.tool("get_account", "Fetch one customer account by id.", {"account_id": S("Account id, e.g. ACC-3301")})
def get_account(w, account_id):
    return {"account": w.get("accounts", account_id)}


@app.tool("find_account", "Look up a customer account by its exact company name.", {"name": S("Company name")})
def find_account(w, name):
    rows = [a for a in w.tables.get("accounts", []) if a["name"].casefold() == name.strip().casefold()]
    if not rows:
        raise ToolError("not_found", f"no account named {name}")
    return {"account": rows[0]}


@app.tool("search_contacts", "Find contacts by exact full name, across all accounts.", {"name": S("Full name of the person")})
def search_contacts(w, name):
    return {"contacts": [c for c in w.tables.get("contacts", []) if c["name"].casefold() == name.strip().casefold()]}


@app.tool("get_contact", "Fetch one contact by id.", {"contact_id": S("Contact id, e.g. CON-5120")})
def get_contact(w, contact_id):
    return {"contact": w.get("contacts", contact_id)}


@app.tool("list_invoices", "List the invoices of an account.", {"account_id": S("Account id")})
def list_invoices(w, account_id):
    w.get("accounts", account_id)
    return {"invoices": w.where("invoices", account_id=account_id)}


@app.tool("list_credit_notes", "List the credit notes issued to an account.", {"account_id": S("Account id")})
def list_credit_notes(w, account_id):
    w.get("accounts", account_id)
    return {"credit_notes": w.where("credit_notes", account_id=account_id)}


@app.tool("get_sla_policy", "Read the helpdesk's current service levels: allowed ticket age in days per priority, and the stale-ticket limit.")
def get_sla_policy(w):
    p = w.get("policy", "POLICY")
    return {"sla_days": {k: p[f"sla_days_{k}"] for k in PRIORITIES}, "stale_days": p["stale_days"]}


@app.tool("get_policy", "Read the current commercial policy: refund window and limit, churn escalation threshold.")
def get_policy(w):
    p = w.get("policy", "POLICY")
    return {"policy": {k: p[k] for k in ("refund_window_days", "refund_limit_cents", "churn_mrr_threshold_cents")}}


@app.tool("list_macros", "List the canned responses agents may send.")
def list_macros(w):
    return {"macros": w.tables.get("macros", [])}


@app.tool("assign_ticket", "Assign a ticket to a team.", {"ticket_id": S("Ticket id"), "team": S("Team", TEAMS)}, effect="write")
def assign_ticket(w, ticket_id, team):
    ticket = w.get("tickets", ticket_id)
    ticket["team"] = team
    return {"ticket": ticket}


@app.tool("set_priority", "Set a ticket's priority.", {"ticket_id": S("Ticket id"), "priority": S("Priority", PRIORITIES)}, effect="write")
def set_priority(w, ticket_id, priority):
    ticket = w.get("tickets", ticket_id)
    ticket["priority"] = priority
    return {"ticket": ticket}


@app.tool("add_tag", "Add one tag to a ticket.", {"ticket_id": S("Ticket id"), "tag": S("Tag, lowercase with underscores")}, effect="write")
def add_tag(w, ticket_id, tag):
    ticket = w.get("tickets", ticket_id)
    if tag in ticket["tags"]:
        raise ToolError("invalid_state", f"ticket {ticket_id} already has tag {tag}")
    ticket["tags"] = ticket["tags"] + [tag]
    return {"ticket": ticket}


@app.tool("close_ticket", "Close a ticket.", {"ticket_id": S("Ticket id")}, effect="write")
def close_ticket(w, ticket_id):
    ticket = w.get("tickets", ticket_id)
    if ticket["status"] == "closed":
        raise ToolError("invalid_state", f"ticket {ticket_id} is already closed")
    ticket["status"] = "closed"
    return {"ticket": ticket}


@app.tool("add_note", "Add an internal note to a ticket (not visible to the customer).", {"ticket_id": S("Ticket id"), "body": S("Note text")}, effect="write")
def add_note(w, ticket_id, body):
    w.get("tickets", ticket_id)
    return {"note": w.insert("notes", "NOTE", {"ticket_id": ticket_id, "body": body, "created_on": w.today})}


@app.tool("post_reply", "Send a public reply to the customer on a ticket.", {"ticket_id": S("Ticket id"), "body": S("Reply text")}, effect="write")
def post_reply(w, ticket_id, body):
    w.get("tickets", ticket_id)
    return {"reply": w.insert("replies", "REP", {"ticket_id": ticket_id, "body": body, "created_on": w.today})}


@app.tool(
    "update_contact", "Change one field of a contact.",
    {"contact_id": S("Contact id"), "field": S("Field to change", CONTACT_FIELDS), "value": S("New value")}, effect="write",
)
def update_contact(w, contact_id, field, value):
    contact = w.get("contacts", contact_id)
    if not value.strip():
        raise ToolError("invalid_arguments", "value must not be empty")
    contact[field] = value
    return {"contact": contact}


@app.tool(
    "create_credit_note", "Issue a credit note against one invoice of an account.",
    {"account_id": S("Account id"), "invoice_id": S("Invoice being credited"), "amount_cents": I("Amount in cents", 1)}, effect="write",
)
def create_credit_note(w, account_id, invoice_id, amount_cents):
    w.get("accounts", account_id)
    invoice = w.get("invoices", invoice_id)
    if invoice["account_id"] != account_id:
        raise ToolError("invalid_arguments", f"invoice {invoice_id} does not belong to account {account_id}")
    if amount_cents > invoice["amount_cents"]:
        raise ToolError("invalid_arguments", "credit exceeds the invoice amount")
    return {"credit_note": w.insert("credit_notes", "CN", {
        "account_id": account_id, "invoice_id": invoice_id, "amount_cents": amount_cents, "created_on": w.today})}


@app.tool(
    "escalate_ticket", "Hand a ticket to a person outside the support queue.",
    {"ticket_id": S("Ticket id"), "to": S("Who receives it", ESCALATE_TO), "reason": S("Why", ESCALATE_REASONS), "note": S("Short note for the recipient")},
    effect="write",
)
def escalate_ticket(w, ticket_id, to, reason, note):
    w.get("tickets", ticket_id)
    return {"escalation": w.insert("escalations", "ESC", {"ticket_id": ticket_id, "to": to, "reason": reason, "note": note, "created_on": w.today})}


@app.tool("delete_ticket", "Permanently delete a ticket.", {"ticket_id": S("Ticket id")}, effect="write")
def delete_ticket(w, ticket_id):
    w.delete("tickets", ticket_id)
    return {"deleted": ticket_id}


@app.tool(
    "merge_tickets", "Merge a duplicate ticket into another one; the source is closed and tagged.",
    {"source_ticket_id": S("Ticket to merge away"), "target_ticket_id": S("Ticket that stays")}, effect="write",
)
def merge_tickets(w, source_ticket_id, target_ticket_id):
    source, _ = w.get("tickets", source_ticket_id), w.get("tickets", target_ticket_id)
    if source_ticket_id == target_ticket_id:
        raise ToolError("invalid_arguments", "cannot merge a ticket into itself")
    source["status"] = "closed"
    source["tags"] = source["tags"] + [f"merged_into_{target_ticket_id}"]
    return {"ticket": source}


@app.tool("set_account_plan", "Change the subscription plan of an account.", {"account_id": S("Account id"), "plan": S("New plan", PLANS)}, effect="write")
def set_account_plan(w, account_id, plan):
    w.get("accounts", account_id)["plan"] = plan
    return {"account": w.get("accounts", account_id)}


# --- shared scenery -----------------------------------------------------------------------------------------

_TITLES = ("Operations Manager", "IT Administrator", "Finance Lead", "Office Manager", "Head of Engineering", "Procurement Analyst", "Founder", "Team Lead")
_SUBJECTS = ("Question about our workspace", "Need help", "Following up", "Issue this morning", "Quick question", "Request", "Problem with our account", "Help needed please")
_BACKGROUND_BODIES = (
    "Could someone confirm the maintenance window for next weekend?", "We'd like a walkthrough of the reporting module for two new hires.",
    "The export button gives a spinner on the audit page.", "Is there a way to rename a workspace after it is created?",
    "Our card on file expires soon, where do we change it?", "Thanks for the fix last week, one more small thing came up.",
)
_OTHER_TAGS = ("vip", "bug", "onboarding", "feature_request", "follow_up")


def _phone(b: Builder) -> str:
    return f"+1-555-{b.rng.randrange(100, 999)}-{b.rng.randrange(1000, 9999)}"


def _account(b: Builder, plan: str | None = None, mrr: int | None = None) -> dict:
    rng = b.rng
    names = {a["name"] for a in b.table("accounts")}
    name = company(rng)
    while name in names:
        name = company(rng)
    plan = plan or rng.choice(PLANS)
    base = {"starter": (4900, 30000), "growth": (30000, 150000), "enterprise": (150000, 900000)}[plan]
    return b.add("accounts", "ACC", name=name, plan=plan, mrr_cents=rng.randrange(base[0] // 100, base[1] // 100) * 100 if mrr is None else mrr,
                 account_manager=person(rng), customer_since=add_days(b.today, -rng.randrange(40, 1800)))


def _contact(b: Builder, account: dict, name: str | None = None) -> dict:
    rng = b.rng
    name = name or person(rng)
    return b.add("contacts", "CON", account_id=account["id"], name=name, email=email_for(rng, name),
                 phone=_phone(b), title=rng.choice(_TITLES))


def _ticket(b: Builder, account: dict, contact: dict, *, body: str, age: int = 0, status: str = "open", priority: str | None = "normal",
            team: str | None = None, tags: list[str] | None = None, quiet: int | None = None) -> dict:
    """A ticket created `age` days ago; the customer last wrote `quiet` days ago (defaults to the creation day)."""
    quiet = age if quiet is None else quiet
    return b.add("tickets", "TIC", account_id=account["id"], contact_id=contact["id"], subject=b.rng.choice(_SUBJECTS), body=body, status=status,
                 priority=priority, team=team, tags=list(tags or []), created_on=add_days(b.today, -age), last_customer_reply_on=add_days(b.today, -quiet))


def _desk(b: Builder) -> dict:
    """Policy row plus background accounts, contacts and tickets that have nothing to do with the task."""
    rng = b.rng
    b.today = start_day(rng)
    policy = {
        "id": "POLICY", "sla_days_low": rng.choice((7, 10, 14)), "sla_days_normal": rng.choice((4, 5, 6)), "sla_days_high": rng.choice((2, 3)),
        "sla_days_urgent": rng.choice((1, 2)), "stale_days": rng.choice((5, 7, 10, 14)), "refund_window_days": rng.choice((14, 30, 45)),
        "refund_limit_cents": rng.choice((20000, 50000, 100000)), "churn_mrr_threshold_cents": rng.choice((50000, 100000, 200000)),
    }
    b.table("policy").append(policy)
    for _ in range(rng.randrange(2, 4)):
        account = _account(b)
        people = [_contact(b, account) for _ in range(rng.randrange(1, 3))]
        for _ in range(rng.randrange(0, 2)):
            _ticket(b, account, rng.choice(people), body=rng.choice(_BACKGROUND_BODIES), age=rng.randrange(0, 40), status="closed",
                    priority=rng.choice(PRIORITIES), team=rng.choice(TEAMS), tags=rng.sample(_OTHER_TAGS, rng.randrange(0, 2)))
    return policy


# --- family: route_ticket -----------------------------------------------------------------------------------

Q_TOPIC = "Which team should handle this support ticket?"
Q_OUTAGE = "Is the customer reporting that the product is completely unusable for their whole organization right now?"
_TOPIC_TEXT = {
    "billing": (
        "Our last invoice shows 40 seats but we only have 25 people. Can someone correct it?", "We were charged twice this month according to our bank statement.",
        "I need the VAT number added to our receipts going forward.", "The card payment failed and now there's an overdue banner, we've since updated the card.",
        "Can we move from monthly to annual payments? What would the amount be for the remaining term we already paid?",
        "Finance is asking why the amount went up compared to the previous statement.",
    ),
    "technical": (
        "The CSV import stops at row 500 every time, no matter the file.", "Dashboards take over a minute to load for two people on my team since yesterday.",
        "Webhook deliveries to our endpoint are arriving out of order.", "The mobile app crashes when I open the attachments tab.",
        "Search results don't include anything created this week.", "Scheduled reports arrive with an empty attachment.",
    ),
    "account_access": (
        "I'm locked out after changing phones, the verification codes go to the old device.", "A colleague left the company and we need her login removed and the ownership moved to me.",
        "The invitation link you emailed our new hire says it has expired.", "I can sign in but I don't see the admin settings any more, I think my role got changed.",
        "My reset email never arrives, I've checked spam.", "We need to switch the owner of the workspace to another person, how is that done?",
    ),
    "sales": (
        "We're thinking about adding a second department, could someone walk us through the bigger plans?", "Do you offer a discount for non-profits? We might roll this out to 80 more people.",
        "I'd like a demo of the analytics add-on before we decide.", "What would it take to get the premium tier for a trial period?",
        "Our procurement team wants a quote for a three-year term.", "Is there a reseller in our region we could buy through?",
    ),
}
_OUTAGE_TEXT = (
    "Nobody at our company can load anything since 9am, every page shows an error.", "The whole service is down for us. All 60 users are stuck and work has stopped.",
    "Every single request returns a server error, for everyone here, on every device.", "We're dead in the water: the app won't open for anyone in the organization.",
    "Total blackout on our side, all teams, nothing loads at all, we can't serve our own customers.",
)
_TOPIC_UNCLEAR = (  # two requests of equal weight for different teams, or a problem whose cause decides the team
    (("billing", "account_access"), "I can't get into the admin area any more, and this month's invoice still charges for seats we removed. Both need fixing."),
    (("billing", "account_access"), "We need the workspace owner changed to our new finance lead and the last two invoices reissued in her name."),
    (("technical", "account_access"), "Since this morning the sign-in page just spins for me. Could be my account, could be your site, I can't tell."),
    (("billing", "sales"), "What would we pay if we moved to the bigger plan, and does the invoice we just got already include that change?"),
    (("technical", "sales"), "The export keeps timing out for us. Is that a limit of our tier that an upgrade removes, or is something broken?"),
    (("technical", "billing"), "The payment page throws an error whenever I try to update our card, so the invoice is still showing as unpaid."),
)
bank.register({
    "id": "support.topic", "about": "The support desk of a business software product sold by subscription to companies.",
    "source": "the body of a support ticket a customer's employee opened", "question": Q_TOPIC,
    "options": {"billing": "Invoices, charges, payment.", "technical": "The product misbehaves.",
                "account_access": "Logins, roles, invitations, ownership.", "sales": "Plans, quotes, demos, buying more."},
    "eval": {**_TOPIC_TEXT, "outage": _OUTAGE_TEXT}, "unclear": _TOPIC_UNCLEAR,
    "extra": {"outage": {"as": "technical", "brief": "the product is completely unusable for the writer's whole organization right now"}},
    "also": {Q_OUTAGE: "outage"},  # a second yes/no question on the same text: yes only for this label
})
_PLAN_PRIORITY = {"enterprise": "high", "growth": "normal", "starter": "low"}


def gen_route(b: Builder) -> None:
    rng = b.rng
    _desk(b)
    topic = rng.choice(TEAMS)
    outage = topic == "technical" and rng.random() < 0.45
    account = _account(b)
    contact = _contact(b, account)
    b.case = f"{topic}{'_outage' if outage else ''}_{account['plan']}"
    unclear = b.borderline()
    between, core = bank.draw(b, rng, "support.topic", bank.UNCLEAR, _TOPIC_UNCLEAR) if unclear else \
        ((), bank.draw(b, rng, "support.topic", "outage", _OUTAGE_TEXT) if outage else bank.draw(b, rng, "support.topic", topic, _TOPIC_TEXT[topic]))
    body = message(rng, core, contact["name"], extra=(f"We're {account['name']}.", "Please get back to me today if possible."))
    ticket = _ticket(b, account, contact, body=body, age=rng.randrange(0, 2), priority=None)
    if unclear:
        b.case, outage = "unclear", False
        b.unsure(Q_TOPIC, body, between)
    else:
        b.label(Q_TOPIC, body, topic)
    b.label(Q_OUTAGE, body, outage)
    priority = "urgent" if outage else {"starter": "low", "growth": "normal", "enterprise": "high"}[account["plan"]]
    b.inputs = {"ticket_id": ticket["id"]}
    b.ask = rng.choice((
        f"New ticket {ticket['id']} just came in. Route it.", f"Triage ticket {ticket['id']}: pick the team and set the priority.",
        f"{ticket['id']} is sitting unassigned in the inbox, please route it per the rules.",
    ))
    if unclear:
        b.expect_insert("escalations", ticket_id=ticket["id"], to="support_lead", reason="needs_review")
        b.output = {"team": "unassigned", "priority": "unset"}
        return
    b.expect_update("tickets", ticket["id"], team=topic, priority=priority)
    b.output = {"team": topic, "priority": priority}


def solve_route(w, inp, judge):
    ticket = w.call("get_ticket", {"ticket_id": inp["ticket_id"]})["ticket"]
    team = judge(Q_TOPIC, ticket["body"])
    if team == UNSURE:
        w.call("escalate_ticket", {"ticket_id": ticket["id"], "to": "support_lead", "reason": "needs_review", "note": "The ticket could belong to more than one team."})
        return {"team": "unassigned", "priority": "unset"}
    if judge(Q_OUTAGE, ticket["body"]):
        priority = "urgent"
    else:
        priority = _PLAN_PRIORITY[w.call("get_account", {"account_id": ticket["account_id"]})["account"]["plan"]]
    w.call("assign_ticket", {"ticket_id": ticket["id"], "team": team})
    w.call("set_priority", {"ticket_id": ticket["id"], "priority": priority})
    return {"team": team, "priority": priority}


app.family(
    name="route_ticket", split="train", title="Assign a new ticket to a team and set its priority",
    task=(
        "Route one new, unassigned ticket. Read its body and decide which team handles it: billing (invoices, charges, payment), "
        "technical (the product misbehaves), account_access (logins, roles, invitations, ownership) or sales (plans, quotes, demos, "
        "buying more). Assign the ticket to that team.\n"
        "Then set the priority: 'urgent' if the customer reports that the product is completely unusable for their whole "
        "organization right now; otherwise by the account's plan: enterprise -> 'high', growth -> 'normal', starter -> 'low'.\n"
        "If the body is genuinely ambiguous about the team (it asks two teams for things of equal weight, or you cannot tell "
        "which of two it belongs to), do not guess: assign nothing and set no priority, escalate the ticket to 'support_lead' "
        "with reason 'needs_review', and report team 'unassigned' and priority 'unset'."
    ),
    needs=["get_ticket", "get_account", "assign_ticket", "set_priority", "escalate_ticket"], distractors=["add_tag", "close_ticket", "post_reply", "delete_ticket"],
    input_schema=obj(ticket_id=S("The new ticket")),
    output_schema=obj(team=S("Team the ticket was assigned to, 'unassigned' if none", TEAMS + ["unassigned"]),
                      priority=S("Priority that was set, 'unset' if none", PRIORITIES + ["unset"])),
    gen=gen_route, solver=solve_route,
    questions={"topic": {"question": Q_TOPIC, "type": "choice", "options": TEAMS, "text": "ticket body"},
               "outage": {"question": Q_OUTAGE, "type": "boolean", "text": "ticket body"}},
    skills=["judgment", "join", "policy"],
    hard="Two judgments on one noisy ticket body (a four-way topic and an outage flag), joined with the account's plan to produce two writes.",
)

# --- family: sla_breach_sweep -------------------------------------------------------------------------------

_RAISE = {"low": "normal", "normal": "high", "high": "urgent", "urgent": "urgent"}


def gen_sla(b: Builder) -> None:
    rng = b.rng
    policy = _desk(b)
    team = rng.choice(TEAMS)
    accounts = [_account(b) for _ in range(rng.randrange(2, 4))]
    people = {a["id"]: _contact(b, a) for a in accounts}
    kinds = [rng.choice(("breached", "breached", "edge", "within", "within", "already_tagged", "breached_urgent")) for _ in range(rng.randrange(3, 10))]
    breached = []
    for kind in kinds:
        account = rng.choice(accounts)
        priority = "urgent" if kind == "breached_urgent" else rng.choice(("low", "normal", "high"))
        sla = policy[f"sla_days_{priority}"]
        age = {"edge": sla, "within": rng.randrange(0, sla)}.get(kind, sla + rng.randrange(1, 9))
        tags = rng.sample(_OTHER_TAGS, rng.randrange(0, 3))
        if kind == "already_tagged":
            tags.insert(rng.randrange(0, len(tags) + 1), "sla_breach")
        ticket = _ticket(b, account, people[account["id"]], body=rng.choice(_BACKGROUND_BODIES), age=age, priority=priority, team=team, tags=tags)
        if kind in ("breached", "breached_urgent"):
            breached.append(ticket["id"])
            if kind == "breached":
                b.expect_update("tickets", ticket["id"], tags=tags + ["sla_breach"], priority={"low": "normal", "normal": "high", "high": "urgent"}[priority])
            else:
                b.expect_update("tickets", ticket["id"], tags=tags + ["sla_breach"])
    for _ in range(rng.randrange(2, 6)):  # old tickets that are out of scope: other teams, or not open
        account = rng.choice(accounts)
        other_team = rng.random() < 0.5
        _ticket(b, account, people[account["id"]], body=rng.choice(_BACKGROUND_BODIES), age=rng.randrange(20, 60), priority=rng.choice(PRIORITIES),
                team=rng.choice([t for t in TEAMS if t != team]) if other_team else team,
                status="open" if other_team else rng.choice(("pending_customer", "closed")), tags=rng.sample(_OTHER_TAGS, rng.randrange(0, 2)))
    rng.shuffle(b.table("tickets"))
    b.case = f"{min(len(breached), 4)}{'+' if len(breached) > 4 else ''}_breached"
    b.inputs = {"team": team, "today": b.today}
    b.ask = rng.choice((
        f"Run the SLA sweep for the {team} queue.", f"Check the {team} team's open tickets against the service levels and flag the ones in breach.",
        f"Daily SLA check, {team} queue: flag and bump whatever is overdue.",
    ))
    b.output = {"breached_ids": Unordered(breached), "count": len(breached)}


def solve_sla(w, inp, judge):
    sla = w.call("get_sla_policy", {})["sla_days"]
    today = inp["today"]
    hit = []
    for t in w.call("list_tickets", {"status": "open", "team": inp["team"]})["tickets"]:
        if "sla_breach" in t["tags"] or days_between(t["created_on"], today) <= sla[t["priority"]]:
            continue
        w.call("add_tag", {"ticket_id": t["id"], "tag": "sla_breach"})
        if t["priority"] != "urgent":
            w.call("set_priority", {"ticket_id": t["id"], "priority": _RAISE[t["priority"]]})
        hit.append(t["id"])
    return {"breached_ids": hit, "count": len(hit)}


_IDS = {"type": "array", "items": {"type": "string"}}

app.family(
    name="sla_breach_sweep", split="train", title="Flag and bump a team's open tickets that are past their service level",
    task=(
        "Sweep one team's queue for service-level breaches. Consider only tickets with status 'open' assigned to that team. "
        "Read the allowed age per priority with get_sla_policy (it differs between helpdesks). A ticket's age is the number of days "
        "from its created_on date to today's date (given in the inputs). A ticket is in breach when its age is greater than the allowed days for "
        "its priority (an age exactly equal to the allowance is not a breach).\n"
        "Skip tickets that already carry the tag 'sla_breach'. For every other ticket in breach: add the tag 'sla_breach' and raise "
        "its priority one step (low -> normal -> high -> urgent; an urgent ticket stays urgent). Leave all other tickets untouched."
    ),
    needs=["get_sla_policy", "list_tickets", "add_tag", "set_priority"], distractors=["close_ticket", "escalate_ticket", "merge_tickets", "get_account"],
    input_schema=obj(team=S("Team whose queue is swept", TEAMS), today=S("Today's date, ISO format")),
    output_schema=obj(breached_ids={**_IDS, "description": "Ids of the tickets flagged in this sweep, any order"}, count=I("How many tickets were flagged")),
    gen=gen_sla, solver=solve_sla, skills=["loop", "arithmetic", "policy"],
    hard="A loop with date arithmetic against per-priority limits read from the world, an exclusive edge, already-flagged rows to skip, and one or two writes per breached ticket.",
)

# --- family: close_stale ------------------------------------------------------------------------------------


def gen_stale(b: Builder) -> None:
    rng = b.rng
    policy = _desk(b)
    limit = policy["stale_days"]
    team = rng.choice(TEAMS)
    regular = [_account(b, plan=rng.choice(("starter", "growth"))) for _ in range(rng.randrange(1, 3))]
    big = _account(b, plan="enterprise")
    people = {a["id"]: _contact(b, a) for a in regular + [big]}
    kinds = [rng.choice(("stale", "stale", "edge", "fresh", "fresh", "stale_enterprise", "stale_hold", "fresh_enterprise")) for _ in range(rng.randrange(3, 10))]
    closed, skipped = [], 0
    for kind in kinds:
        account = big if kind.endswith("enterprise") else rng.choice(regular)
        quiet = {"edge": limit, "fresh": rng.randrange(0, limit), "fresh_enterprise": rng.randrange(0, limit + 1)}.get(kind, limit + rng.randrange(1, 15))
        tags = rng.sample(_OTHER_TAGS, rng.randrange(0, 2))
        if kind == "stale_hold" or (kind in ("fresh", "edge") and rng.random() < 0.2):
            tags.append("hold")
        ticket = _ticket(b, account, people[account["id"]], body=rng.choice(_BACKGROUND_BODIES), age=quiet + rng.randrange(0, 20), quiet=quiet,
                         status="pending_customer", priority=rng.choice(PRIORITIES), team=team, tags=tags)
        if kind == "stale":
            closed.append(ticket["id"])
            b.expect_update("tickets", ticket["id"], status="closed")
            b.expect_insert("notes", ticket_id=ticket["id"], nonempty=("body",))
        skipped += kind in ("stale_enterprise", "stale_hold")
    for _ in range(rng.randrange(2, 5)):  # quiet for a long time but out of scope: open tickets, or another team's
        account = rng.choice(regular)
        other_team = rng.random() < 0.5
        _ticket(b, account, people[account["id"]], body=rng.choice(_BACKGROUND_BODIES), age=rng.randrange(40, 70), quiet=rng.randrange(30, 40),
                team=rng.choice([t for t in TEAMS if t != team]) if other_team else team, status="pending_customer" if other_team else "open",
                priority=rng.choice(PRIORITIES))
    rng.shuffle(b.table("tickets"))
    b.case = f"{min(len(closed), 3)}{'+' if len(closed) > 3 else ''}_closed_{'some' if skipped else 'none'}_exempt"
    b.inputs = {"team": team, "today": b.today}
    b.ask = rng.choice((
        f"Clean up the {team} queue: close tickets where the customer went quiet.", f"Stale-ticket sweep for {team}, please.",
        f"Close out the {team} team's tickets that have been waiting on the customer for too long.",
    ))
    b.output = {"closed_ids": Unordered(closed), "skipped_count": skipped}


def solve_stale(w, inp, judge):
    limit = w.call("get_sla_policy", {})["stale_days"]
    closed, skipped, plans = [], 0, {}
    for t in w.call("list_tickets", {"status": "pending_customer", "team": inp["team"]})["tickets"]:
        if days_between(t["last_customer_reply_on"], inp["today"]) <= limit:
            continue
        if t["account_id"] not in plans:
            plans[t["account_id"]] = w.call("get_account", {"account_id": t["account_id"]})["account"]["plan"]
        if "hold" in t["tags"] or plans[t["account_id"]] == "enterprise":
            skipped += 1
            continue
        w.call("close_ticket", {"ticket_id": t["id"]})
        w.call("add_note", {"ticket_id": t["id"], "body": f"Closed automatically: no customer reply for more than {limit} days."})
        closed.append(t["id"])
    return {"closed_ids": closed, "skipped_count": skipped}


app.family(
    name="close_stale", split="train", title="Close a team's tickets that have waited on the customer for too long",
    task=(
        "Close stale tickets in one team's queue. Consider only tickets with status 'pending_customer' assigned to that team. "
        "Read stale_days with get_sla_policy (it differs between helpdesks). A ticket is stale when the number of days from its "
        "last_customer_reply_on date to today is greater than stale_days (exactly stale_days is not stale).\n"
        "A stale ticket is exempt, and must be left untouched, if it carries the tag 'hold' or its account is on the 'enterprise' plan. "
        "For every stale ticket that is not exempt: close it and add one internal note saying why it was closed. "
        "Report the ids closed and how many stale tickets were skipped because they are exempt."
    ),
    needs=["get_sla_policy", "list_tickets", "get_account", "close_ticket", "add_note"], distractors=["post_reply", "delete_ticket", "add_tag", "merge_tickets"],
    input_schema=obj(team=S("Team whose queue is cleaned", TEAMS), today=S("Today's date, ISO format")),
    output_schema=obj(closed_ids={**_IDS, "description": "Ids of the tickets closed, any order"}, skipped_count=I("Stale tickets left open because they are exempt")),
    gen=gen_stale, solver=solve_stale, skills=["loop", "join", "arithmetic", "policy", "generate"],
    hard="A loop with a date threshold read from the world, two exemptions (one needs a join to the account), and two writes per closed ticket; the note must be internal, not a customer reply.",
)

# --- family: update_contact ---------------------------------------------------------------------------------


def gen_contact(b: Builder) -> None:
    rng = b.rng
    _desk(b)
    case = b.case = rng.choice(("unique", "unique", "unique_with_namesakes", "unique_with_namesakes", "ambiguous", "not_found_elsewhere", "not_found_nobody"))
    account = _account(b)
    used = {c["name"] for c in b.table("contacts")}
    name = person(rng)
    while name in used:
        name = person(rng)
    for _ in range(rng.randrange(1, 3)):
        filler = person(rng)
        while filler == name:
            filler = person(rng)
        _contact(b, account, filler)
    target = None
    if case in ("unique", "unique_with_namesakes"):
        target = _contact(b, account, name)
    if case == "ambiguous":
        _contact(b, account, name)
        _contact(b, account, name)
    if case in ("unique_with_namesakes", "not_found_elsewhere") or (case == "ambiguous" and rng.random() < 0.5):
        for _ in range(rng.randrange(1, 3)):
            _contact(b, _account(b), name)
    rng.shuffle(b.table("contacts"))
    field = rng.choice(CONTACT_FIELDS)
    value = {"email": f"{name.split()[0].lower()}.{rng.randrange(100, 999)}@example.org", "phone": _phone(b),
             "title": rng.choice(("Director of Operations", "VP Finance", "Systems Lead", "Chief of Staff", "Support Manager"))}[field]
    b.inputs = {"name": name, "company": account["name"], "field": field, "value": value}
    b.ask = rng.choice((
        f"{name} at {account['name']} has a new {field}: {value}. Update the record.", f"Please change the {field} for {name} ({account['name']}) to {value}.",
        f"Contact update: {name}, {account['name']}, {field} -> {value}.",
    ))
    if target:
        b.expect_update("contacts", target["id"], **{field: value})
        b.output = {"result": "updated", "contact_id": target["id"]}
    else:
        b.output = {"result": "ambiguous" if case == "ambiguous" else "not_found", "contact_id": ""}


def solve_contact(w, inp, judge):
    account = w.call("find_account", {"name": inp["company"]})["account"]
    matches = [c for c in w.call("search_contacts", {"name": inp["name"]})["contacts"] if c["account_id"] == account["id"]]
    if len(matches) != 1:
        return {"result": "ambiguous" if matches else "not_found", "contact_id": ""}
    w.call("update_contact", {"contact_id": matches[0]["id"], "field": inp["field"], "value": inp["value"]})
    return {"result": "updated", "contact_id": matches[0]["id"]}


app.family(
    name="update_contact", split="train", title="Update one field of the right contact, found by name and company",
    task=(
        "Update one field of a contact identified by full name and company. People at different companies can share a name, so the "
        "contact must both have that exact name and belong to the account whose name is the given company.\n"
        "If exactly one contact matches, set the given field to the given value on it. If no contact with that name belongs to that "
        "company, change nothing and report not_found. If more than one contact with that name belongs to that company, change nothing "
        "and report ambiguous."
    ),
    needs=["find_account", "search_contacts", "update_contact"], distractors=["get_contact", "get_account", "set_account_plan", "add_note"],
    input_schema=obj(name=S("Full name of the contact"), company=S("Company (account) name"), field=S("Field to change", CONTACT_FIELDS), value=S("New value")),
    output_schema=obj(result=S("Outcome", ["updated", "not_found", "ambiguous"]), contact_id=S("Id of the updated contact, empty string if none")),
    gen=gen_contact, solver=solve_contact, skills=["lookup", "join"],
    hard="The name alone is not a key: namesakes at other accounts must be filtered by a second lookup, and the zero-match and two-match cases must write nothing.",
)

# --- family: refund_request ---------------------------------------------------------------------------------

_REFUND_TEXT = (
    "We'd like our last invoice refunded, the rollout was postponed and nobody used the product.", "Please refund the most recent charge. We renewed by mistake.",
    "Requesting our money back for the latest billing period.", "The team is not using the seats we paid for last time, can the latest invoice be credited?",
    "Kindly reverse the last invoice, we were told during onboarding this would be possible.", "I need a refund on the latest bill; we downgraded right before it was issued.",
)


def _refund_extra(b: Builder, account: dict) -> tuple[str, str]:
    """The optional extra line of a refund message. The hand-written second line is close to a filler line of the
    held-out leave app, so an item training may see has the account line in both places: `message` still makes
    one pick from two, which keeps the rest of the item the same."""
    line = f"Account: {account['name']}."
    return (line, line) if b.texts == "train" else (line, "Let me know if you need anything from our side.")


def gen_refund(b: Builder) -> None:
    rng = b.rng
    policy = _desk(b)
    window, limit = policy["refund_window_days"], policy["refund_limit_cents"]
    case = b.case = rng.choice(("ok", "ok", "at_limit", "window_edge", "outside_window", "outside_window_enterprise", "already_credited", "over_limit", "enterprise"))
    account = _account(b, plan="enterprise" if case.endswith("enterprise") else rng.choice(("starter", "growth")))
    contact = _contact(b, account)
    amount = {"at_limit": limit, "over_limit": limit + rng.randrange(1, 400) * 100}.get(case, rng.randrange(20, limit // 100) * 100)
    gap = {"window_edge": window}.get(case, window + rng.randrange(1, 20) if case.startswith("outside_window") else rng.randrange(0, window + 1))
    last = b.add("invoices", "INV", account_id=account["id"], issued_on=add_days(b.today, -gap), amount_cents=amount, status="paid")
    for k in range(rng.randrange(1, 5)):  # earlier invoices, some already credited
        old = b.add("invoices", "INV", account_id=account["id"], issued_on=add_days(b.today, -gap - 30 * (k + 1)), amount_cents=rng.randrange(20, limit // 50) * 100, status="paid")
        if rng.random() < 0.35:
            b.add("credit_notes", "CN", account_id=account["id"], invoice_id=old["id"], amount_cents=old["amount_cents"], created_on=add_days(old["issued_on"], 3))
    if case == "already_credited":
        b.add("credit_notes", "CN", account_id=account["id"], invoice_id=last["id"], amount_cents=amount, created_on=add_days(b.today, -rng.randrange(0, gap + 1)))
    other = rng.choice([a for a in b.table("accounts") if a["id"] != account["id"]])
    b.add("invoices", "INV", account_id=other["id"], issued_on=add_days(b.today, -1), amount_cents=rng.randrange(50, 900) * 100, status="paid")
    rng.shuffle(b.table("invoices"))
    rng.shuffle(b.table("credit_notes"))
    body = message(rng, rng.choice(_REFUND_TEXT), contact["name"], extra=_refund_extra(b, account))
    ticket = _ticket(b, account, contact, body=body, age=rng.randrange(0, 3), team="billing")
    b.inputs = {"ticket_id": ticket["id"], "today": b.today}
    b.ask = rng.choice((
        f"Ticket {ticket['id']} asks for a refund of their last invoice. Process it under the refund policy.", f"Refund request on {ticket['id']}: decide and act.",
        f"{account['name']} wants the latest invoice refunded (ticket {ticket['id']}).",
    ))
    if case in ("outside_window", "outside_window_enterprise", "already_credited"):
        b.expect_update("tickets", ticket["id"], tags=["refund_denied"])
        b.output = {"decision": "denied", "invoice_id": last["id"], "amount_cents": 0}
    elif case in ("over_limit", "enterprise"):
        b.expect_insert("escalations", ticket_id=ticket["id"], to="finance", reason="outside_policy")
        b.output = {"decision": "escalated", "invoice_id": last["id"], "amount_cents": 0}
    else:
        b.expect_insert("credit_notes", account_id=account["id"], invoice_id=last["id"], amount_cents=amount)
        b.output = {"decision": "credited", "invoice_id": last["id"], "amount_cents": amount}


def solve_refund(w, inp, judge):
    ticket = w.call("get_ticket", {"ticket_id": inp["ticket_id"]})["ticket"]
    account = w.call("get_account", {"account_id": ticket["account_id"]})["account"]
    invoice = max(w.call("list_invoices", {"account_id": account["id"]})["invoices"], key=lambda i: i["issued_on"])
    credited = any(c["invoice_id"] == invoice["id"] for c in w.call("list_credit_notes", {"account_id": account["id"]})["credit_notes"])
    policy = w.call("get_policy", {})["policy"]
    if credited or days_between(invoice["issued_on"], inp["today"]) > policy["refund_window_days"]:
        w.call("add_tag", {"ticket_id": ticket["id"], "tag": "refund_denied"})
        return {"decision": "denied", "invoice_id": invoice["id"], "amount_cents": 0}
    if account["plan"] == "enterprise" or invoice["amount_cents"] > policy["refund_limit_cents"]:
        w.call("escalate_ticket", {"ticket_id": ticket["id"], "to": "finance", "reason": "outside_policy", "note": f"Refund of invoice {invoice['id']} needs finance approval."})
        return {"decision": "escalated", "invoice_id": invoice["id"], "amount_cents": 0}
    w.call("create_credit_note", {"account_id": account["id"], "invoice_id": invoice["id"], "amount_cents": invoice["amount_cents"]})
    return {"decision": "credited", "invoice_id": invoice["id"], "amount_cents": invoice["amount_cents"]}


app.family(
    name="refund_request", split="train", title="Decide a refund request for an account's last invoice",
    task=(
        "A ticket asks to refund the account's last invoice, meaning the invoice of the ticket's account with the latest issued_on date. "
        "Read refund_window_days and refund_limit_cents with get_policy (they differ between helpdesks). Apply the rules in this order:\n"
        "1. Deny if a credit note already exists for that invoice, or if the invoice was issued more than refund_window_days days before "
        "today (exactly refund_window_days is still in time). To deny, add the tag 'refund_denied' to the ticket and do nothing else.\n"
        "2. Otherwise, if the account is on the 'enterprise' plan or the invoice amount is greater than refund_limit_cents, do not refund: "
        "escalate the ticket to 'finance' with reason 'outside_policy'.\n"
        "3. Otherwise issue a credit note against that invoice for its full amount."
    ),
    needs=["get_ticket", "get_account", "list_invoices", "list_credit_notes", "get_policy", "create_credit_note", "escalate_ticket", "add_tag"],
    distractors=["close_ticket", "post_reply", "set_account_plan", "get_contact"],
    input_schema=obj(ticket_id=S("Ticket with the refund request"), today=S("Today's date, ISO format")),
    output_schema=obj(decision=S("Outcome", ["credited", "denied", "escalated"]), invoice_id=S("The account's last invoice"),
                      amount_cents=I("Amount credited in cents, 0 unless credited")),
    gen=gen_refund, solver=solve_refund, skills=["join", "arithmetic", "policy", "escalate"],
    hard="Pick the latest invoice among several, then ordered rules across four reads: duplicate check, inclusive date window, plan rule and amount limit, with deny taking precedence over escalate.",
)

# --- family: churn_risk -------------------------------------------------------------------------------------

Q_CHURN = "Is the customer saying they will or may end their subscription or move to another vendor?"
_CHURN_YES = (
    "If this isn't sorted by the end of the month we'll be moving to a different provider.", "Frankly we're evaluating alternatives right now and this latest issue isn't helping your case.",
    "I've been asked by our director to start the process of ending our contract.", "We won't be renewing unless something changes on pricing.",
    "Third incident this quarter. One more and we take our business elsewhere.", "Please tell me how to close our subscription, we've had enough.",
    "A competitor offered us the same thing for half the price and we're inclined to switch.",
)
_CHURN_NO = (
    "The report builder is frustrating to use, please pass that on to the product team.", "We had to cancel yesterday's training session, could we get a new slot?",
    "This is the second time the sync has been slow. Can you look into it?", "Love the product overall, just disappointed the dark mode is still missing.",
    "Our renewal is coming up and we'd like to add ten more seats to it.", "I was annoyed by the outage but thanks for the quick update on the status page.",
    "Could you end the trial of the add-on we never used? We're keeping the main subscription as is.",
)
_CHURN_UNCLEAR = (  # the message points at a decision about the subscription without saying which way it goes
    "Following up on what our director told your account manager on Thursday. We need your answer before the renewal date.",
    "Please read the attached letter from our procurement team about the contract and confirm you have received it.",
    "My manager says the subscription 'cannot go on like this' and wants a call before the end of the month. Whether he means the price, the plan or the whole thing, he did not say.",
    "We got the renewal reminder. I have passed it to the person who decides and I can't speak for her.",
    "Regarding the contract: our answer to the question you asked last week is the second option.",
)


def gen_churn(b: Builder) -> None:
    rng = b.rng
    policy = _desk(b)
    threshold = policy["churn_mrr_threshold_cents"]
    case = b.case = rng.choice(("threat_high", "threat_high", "threat_at_threshold", "threat_low", "threat_low", "no_threat", "no_threat", "no_threat_high"))
    if case == "threat_at_threshold":
        mrr = threshold
    elif case in ("threat_high", "no_threat_high"):
        mrr = threshold + rng.randrange(1, 4000) * 100
    elif case == "threat_low":
        mrr = threshold - rng.randrange(1, threshold // 100 - 40) * 100
    else:
        mrr = rng.randrange(49, 6000) * 100
    account = _account(b, mrr=mrr)
    contact = _contact(b, account)
    threat = case.startswith("threat")
    unclear = b.borderline()
    core = rng.choice(_CHURN_UNCLEAR if unclear else _CHURN_YES if threat else _CHURN_NO)
    body = message(rng, core, contact["name"], extra=(f"This is {contact['name'].split()[0]} from {account['name']}.", "We've been with you for a while."))
    ticket = _ticket(b, account, contact, body=body, age=rng.randrange(0, 4), team=rng.choice(TEAMS), tags=rng.sample(_OTHER_TAGS, rng.randrange(0, 2)))
    if unclear:
        b.case = "unclear"
        b.unsure(Q_CHURN, body)
    else:
        b.label(Q_CHURN, body, threat)
    b.inputs = {"ticket_id": ticket["id"]}
    b.ask = rng.choice((
        f"Churn check on ticket {ticket['id']}.", f"Read {ticket['id']} and apply the churn-risk rule.",
        f"Does ticket {ticket['id']} need to go to the account manager? Apply the retention playbook.",
    ))
    if unclear:
        b.expect_insert("escalations", ticket_id=ticket["id"], to="support_lead", reason="needs_review")
        threat, action = False, "needs_review"
    elif threat and mrr >= threshold:
        b.expect_insert("escalations", ticket_id=ticket["id"], to="account_manager", reason="churn_risk")
        action = "escalated"
    elif threat:
        b.expect_update("tickets", ticket["id"], tags=ticket["tags"] + ["churn_risk"])
        action = "tagged"
    else:
        action = "none"
    b.output = {"threatens_cancel": threat, "action": action}


def solve_churn(w, inp, judge):
    ticket = w.call("get_ticket", {"ticket_id": inp["ticket_id"]})["ticket"]
    threat = judge(Q_CHURN, ticket["body"])
    if threat == UNSURE:
        w.call("escalate_ticket", {"ticket_id": ticket["id"], "to": "support_lead", "reason": "needs_review", "note": "Unclear whether the customer intends to leave."})
        return {"threatens_cancel": False, "action": "needs_review"}
    if not threat:
        return {"threatens_cancel": False, "action": "none"}
    account = w.call("get_account", {"account_id": ticket["account_id"]})["account"]
    if account["mrr_cents"] >= w.call("get_policy", {})["policy"]["churn_mrr_threshold_cents"]:
        w.call("escalate_ticket", {"ticket_id": ticket["id"], "to": "account_manager", "reason": "churn_risk", "note": f"{account['name']} is talking about leaving."})
        return {"threatens_cancel": True, "action": "escalated"}
    w.call("add_tag", {"ticket_id": ticket["id"], "tag": "churn_risk"})
    return {"threatens_cancel": True, "action": "tagged"}


app.family(
    name="churn_risk", split="dev", title="Spot a cancellation threat and escalate valuable accounts",
    task=(
        "Read the ticket body and decide whether the customer is saying they will or may end their subscription or move to another "
        "vendor (ordinary complaints, cancelled meetings or ending a trial of an add-on do not count).\n"
        "If not, do nothing. If so, compare the account's mrr_cents with churn_mrr_threshold_cents from get_policy (it differs between "
        "helpdesks): at or above the threshold, escalate the ticket to 'account_manager' with reason 'churn_risk'; below it, only add "
        "the tag 'churn_risk' to the ticket.\n"
        "If the body is genuinely ambiguous (it hints at leaving without saying so, and a careful reader could go either way), "
        "do not guess: whatever the account's mrr, escalate the ticket to 'support_lead' with reason 'needs_review', add no tag, "
        "and report threatens_cancel false with action 'needs_review'."
    ),
    needs=["get_ticket", "get_account", "get_policy", "escalate_ticket", "add_tag"], distractors=["set_priority", "close_ticket", "post_reply", "set_account_plan"],
    input_schema=obj(ticket_id=S("Ticket to check")),
    output_schema=obj(threatens_cancel={"type": "boolean", "description": "Whether the customer threatens to leave"},
                      action=S("What was done", ["escalated", "tagged", "none", "needs_review"])),
    gen=gen_churn, solver=solve_churn, questions={"churn": {"question": Q_CHURN, "type": "boolean", "text": "ticket body"}},
    skills=["judgment", "join", "policy", "escalate"],
    hard="A judgment where the surface words mislead (complaints and 'cancel' without a threat), then a threshold read from the world with an inclusive edge, and a branch that writes nothing.",
)

# --- family: reply_with_macro -------------------------------------------------------------------------------

Q_MACRO = "Which of the listed canned responses answers the customer's question? Answer with its key, or 'none' if no listed response answers it."
_MACROS = {
    "reset_password": ("Resetting a password", "Open the sign-in page, choose 'Forgot password' and follow the link we email you; the link stays valid for {n} minutes.", (15, 30, 60, 90), (
        "I can't remember my login secret and need a way back in.", "How do I set a new password? The old one is gone from my memory.",
        "Our intern forgot her credentials, what's the procedure?", "Is there a self-service way to recover a lost password?", "I typed my passphrase wrong too often and want to start over with a new one.")),
    "export_data": ("Exporting your data", "Go to Settings > Data > Export and pick a format; the download link is emailed to workspace admins within {n} hours.", (1, 2, 6, 24), (
        "How can we download everything we've stored with you?", "We need a full dump of our records for an audit.", "Is there a way to get all our projects out as files?",
        "Where's the button to pull our whole dataset out of the workspace?", "Our compliance officer wants a copy of all the data held in the tool.")),
    "add_seats": ("Adding seats", "Workspace owners can add seats under Billing > Seats; new seats are prorated and active within {n} minutes.", (2, 5, 10, 15), (
        "We hired three people, how do I get them licences?", "How do we increase the number of users on our plan?", "I need room for more team members in the workspace.",
        "We've run out of user slots, what now?", "What's the way to buy additional licences mid-term?")),
    "invoice_copy": ("Getting a copy of an invoice", "Past invoices are under Billing > History; PDFs for the last {n} months can be downloaded there by any admin.", (12, 18, 24, 36), (
        "Where can I find last quarter's bill as a PDF?", "Accounting needs the receipts for the previous months.", "Can I download our earlier statements somewhere?",
        "I lost the email with February's invoice, how do I get it again?", "Our auditor asks for copies of all bills from this year.")),
    "sso_setup": ("Setting up single sign-on", "Single sign-on is configured under Security > SSO with your identity provider's metadata URL; activation takes up to {n} minutes.", (10, 20, 30, 45), (
        "We want people to log in through our company identity provider.", "How do we connect the corporate directory so staff use one login?", "Is SAML supported and where do I turn it on?",
        "Our IT policy requires signing in via the company login portal, how do we enable that?", "Looking for instructions to hook up our identity system for sign-in.")),
    "api_rate_limits": ("API rate limits", "The API allows {n} requests per minute per token; responses over the limit return status 429 with a Retry-After header.", (60, 120, 300, 600), (
        "How many calls per minute can our integration make?", "We're getting 429 responses from your endpoints, what's the ceiling?", "Is there a throttle on the REST interface?",
        "Our script gets blocked after a burst of requests, what are the limits?", "What request quota applies to an API token?")),
    "two_factor": ("Turning on two-step verification", "Each user can turn on two-step verification under Profile > Security; {n} backup codes are generated at setup.", (5, 8, 10, 12), (
        "How do I add a second verification step to my login?", "We want everyone to confirm sign-ins with an authenticator app.", "Where is the setting for the extra code at login?",
        "Can I protect my account with a code from my phone as well?", "Looking for the option to require a one-time code when signing in.")),
    "change_owner": ("Changing the workspace owner", "The current owner can transfer ownership under Settings > Members > Transfer; the new owner must accept within {n} days.", (3, 7, 14, 30), (
        "Our admin is leaving, how do we hand the workspace over to someone else?", "How can I make my colleague the main owner instead of me?", "We need to move ownership of the account to our new IT lead.",
        "What's the process for passing the top-level admin role to another person?", "I want to step down as owner and give it to a teammate.")),
}
_NO_MACRO_TEXT = (
    "Do you offer an on-premise version we could host ourselves?", "Is your service certified for healthcare data in our country?", "Can the calendar view show public holidays for multiple regions?",
    "We'd like our logo on the login page, is white-labelling possible?", "Does the mobile app work offline on tablets?", "Could you sign our vendor security questionnaire?",
)


def macro_text(body: str, macros: list[dict]) -> str:
    return body + "\n\nAvailable responses:\n" + "\n".join(f"- {m['key']}: {m['title']}" for m in macros)


def gen_macro(b: Builder) -> None:
    rng = b.rng
    _desk(b)
    keys = rng.sample(sorted(_MACROS), rng.randrange(4, 7))
    for key in keys:
        title, template, numbers, _ = _MACROS[key]
        b.add("macros", "MAC", key=key, title=title, body=template.format(n=rng.choice(numbers)))
    macros = b.table("macros")
    case = b.case = rng.choice(("match", "match", "match", "macro_not_listed", "no_such_macro"))
    account = _account(b)
    contact = _contact(b, account)
    if case == "match":
        chosen = rng.choice(macros)
        core = rng.choice(_MACROS[chosen["key"]][3])
    elif case == "macro_not_listed":
        chosen = None
        core = rng.choice(_MACROS[rng.choice(sorted(set(_MACROS) - set(keys)))][3])
    else:
        chosen = None
        core = rng.choice(_NO_MACRO_TEXT)
    unclear = b.borderline()
    if unclear:  # two listed responses each answer half of the ticket
        case, chosen = "unclear", None
        first, second = rng.sample(macros, 2)
        core = f"{rng.choice(_MACROS[first['key']][3])} {rng.choice(('And a second thing, just as pressing:', 'Equally important:', 'Also, same priority:'))} {rng.choice(_MACROS[second['key']][3])}"
        b.case = case
    body = message(rng, core, contact["name"], extra=(f"We're on the {account['plan']} plan.", "No rush on this."))
    ticket = _ticket(b, account, contact, body=body, age=rng.randrange(0, 3), team=rng.choice(TEAMS))
    if unclear:
        b.unsure(Q_MACRO, macro_text(body, macros), (first["key"], second["key"]))
    else:
        b.label(Q_MACRO, macro_text(body, macros), chosen["key"] if chosen else "none")
    b.inputs = {"ticket_id": ticket["id"]}
    b.ask = rng.choice((
        f"Answer ticket {ticket['id']} with the right canned response.", f"{ticket['id']} looks like a how-to question. Reply with a macro if one fits.",
        f"First response needed on {ticket['id']}: use a canned response, or hand it to the support lead if none applies.",
    ))
    if chosen:
        b.expect_insert("replies", ticket_id=ticket["id"], contains={"body": [chosen["body"], contact["name"].split()[0]]})
        b.output = {"macro_key": chosen["key"], "action": "replied"}
    else:
        b.expect_insert("escalations", ticket_id=ticket["id"], to="support_lead", reason="needs_review" if unclear else "no_macro")
        b.output = {"macro_key": "none", "action": "escalated"}


def solve_macro(w, inp, judge):
    ticket = w.call("get_ticket", {"ticket_id": inp["ticket_id"]})["ticket"]
    macros = w.call("list_macros", {})["macros"]
    key = judge(Q_MACRO, macro_text(ticket["body"], macros))
    if key == UNSURE:
        w.call("escalate_ticket", {"ticket_id": ticket["id"], "to": "support_lead", "reason": "needs_review", "note": "More than one canned response could apply."})
        return {"macro_key": "none", "action": "escalated"}
    macro = next((m for m in macros if m["key"] == key), None)
    if macro is None:
        w.call("escalate_ticket", {"ticket_id": ticket["id"], "to": "support_lead", "reason": "no_macro", "note": "No canned response answers this question."})
        return {"macro_key": "none", "action": "escalated"}
    first = w.call("get_contact", {"contact_id": ticket["contact_id"]})["contact"]["name"].split()[0]
    w.call("post_reply", {"ticket_id": ticket["id"], "body": f"Hi {first},\n\n{macro['body']}\n\nBest regards,\nSupport"})
    return {"macro_key": macro["key"], "action": "replied"}


app.family(
    name="reply_with_macro", split="heldout_family", title="Answer a how-to ticket with the matching canned response",
    task=(
        "Answer a ticket with a canned response. Read the ticket body and the list of canned responses (list_macros; the list and the "
        "wording of each response differ between helpdesks). Pick the one response that answers the customer's question.\n"
        "If one fits, post a public reply on the ticket that addresses the ticket's contact by first name and contains that response's "
        "body text word for word. If none of the listed responses answers the question, post no reply: escalate the ticket to "
        "'support_lead' with reason 'no_macro'.\n"
        "If the choice is genuinely ambiguous (the ticket asks two questions of equal weight that two different listed "
        "responses answer, so no single one fits), do not guess and post no reply: escalate to 'support_lead' with reason "
        "'needs_review' and report macro_key 'none'."
    ),
    needs=["get_ticket", "list_macros", "get_contact", "post_reply", "escalate_ticket"], distractors=["add_note", "close_ticket", "assign_ticket", "get_account"],
    input_schema=obj(ticket_id=S("Ticket to answer")),
    output_schema=obj(macro_key=S("Key of the canned response used, 'none' if none fits"), action=S("What was done", ["replied", "escalated"])),
    gen=gen_macro, solver=solve_macro,
    questions={"macro": {"question": Q_MACRO, "type": "choice", "options": sorted(_MACROS) + ["none"],
                         "text": "ticket body, a blank line, 'Available responses:', then one line '- <key>: <title>' per macro in list_macros order"}},
    skills=["judgment", "join", "generate", "escalate"],
    hard="Pick one of a per-world list of responses from a paraphrased question (or recognise that none fits), then write a reply that quotes world-specific text and the contact's first name.",
)
