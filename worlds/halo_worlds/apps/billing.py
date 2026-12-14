"""Billing app: a finance back office (client invoices and payments, employee expense claims)."""

from __future__ import annotations

import datetime as dt

from .. import bank
from ..core import UNSURE, App, Builder, B, I, S, ToolError, obj
from ..textgen import add_days, company, days_between, email_for, message, person, start_day

app = App("billing", "Finance back office: client invoices, payments, late fees, reminders, and employee expense claims.")

EXPENSE_CATEGORIES = ["travel", "meals", "software", "office", "other"]
ESCALATION_REASONS = ["overpayment", "payment_on_closed_invoice", "over_limit", "needs_review", "dispute_unverified", "extension_denied", "wrong_amount"]
PAYMENT_METHODS = ["bank_transfer", "card", "check"]

# --- tools --------------------------------------------------------------------------------------------------


def _client_invoice_ids(w, client_id: str) -> set:
    w.get("clients", client_id)
    return {i["id"] for i in w.where("invoices", client_id=client_id)}


@app.tool("find_client", "Look up a client by exact company name.", {"name": S("Client company name")})
def find_client(w, name):
    rows = w.where("clients", name=name.strip())
    if not rows:
        raise ToolError("not_found", f"no client named {name}")
    return {"client": rows[0]}


@app.tool("get_client", "Fetch one client by id.", {"client_id": S("Client id, e.g. CL-2210")})
def get_client(w, client_id):
    return {"client": w.get("clients", client_id)}


@app.tool("list_invoices", "List every invoice of a client (all statuses), oldest due date first.", {"client_id": S("Client id")})
def list_invoices(w, client_id):
    w.get("clients", client_id)
    return {"invoices": sorted(w.where("invoices", client_id=client_id), key=lambda i: (i["due_on"], i["id"]))}


@app.tool("get_invoice", "Fetch one invoice together with the payments recorded against it.", {"invoice_id": S("Invoice id, e.g. INV-5120")})
def get_invoice(w, invoice_id):
    return {"invoice": {**w.get("invoices", invoice_id), "payments": w.where("payments", invoice_id=invoice_id)}}


@app.tool("list_payments", "List the payments recorded against all invoices of a client.", {"client_id": S("Client id")})
def list_payments(w, client_id):
    ids = _client_invoice_ids(w, client_id)
    return {"payments": [p for p in w.tables.get("payments", []) if p["invoice_id"] in ids]}


@app.tool("list_fees", "List the late fees charged on all invoices of a client.", {"client_id": S("Client id")})
def list_fees(w, client_id):
    ids = _client_invoice_ids(w, client_id)
    return {"fees": [f for f in w.tables.get("fees", []) if f["invoice_id"] in ids]}


@app.tool("list_reminders", "List the payment reminders sent for all invoices of a client.", {"client_id": S("Client id")})
def list_reminders(w, client_id):
    ids = _client_invoice_ids(w, client_id)
    return {"reminders": [r for r in w.tables.get("reminders", []) if r["invoice_id"] in ids]}


@app.tool("get_policy", "Read the current finance policy: grace periods, late fee settings, expense limits and dispute rules.")
def get_policy(w):
    return {"policy": w.get("policy", "POLICY")}


@app.tool("get_expense", "Fetch one expense claim.", {"expense_id": S("Expense claim id, e.g. EXP-3301")})
def get_expense(w, expense_id):
    return {"expense": w.get("expenses", expense_id)}


@app.tool("get_employee", "Fetch one employee.", {"employee_id": S("Employee id")})
def get_employee(w, employee_id):
    return {"employee": w.get("employees", employee_id)}


@app.tool("list_expenses", "List an employee's expense claims.", {"employee_id": S("Employee id")})
def list_expenses(w, employee_id):
    w.get("employees", employee_id)
    return {"expenses": w.where("expenses", employee_id=employee_id)}


@app.tool(
    "record_payment", "Record a payment received against an open invoice. Does not change the invoice status.",
    {"invoice_id": S("Invoice id"), "amount_cents": I("Amount received in cents", 1), "method": S("How it was paid", PAYMENT_METHODS)},
    effect="write",
)
def record_payment(w, invoice_id, amount_cents, method):
    invoice = w.get("invoices", invoice_id)
    if invoice["status"] != "open":
        raise ToolError("invalid_state", f"invoice {invoice_id} is {invoice['status']}")
    return {"payment": w.insert("payments", "PAY", {"invoice_id": invoice_id, "amount_cents": amount_cents, "method": method, "received_on": w.today})}


@app.tool("mark_invoice_paid", "Set an open invoice's status to 'paid'.", {"invoice_id": S("Invoice id")}, effect="write")
def mark_invoice_paid(w, invoice_id):
    invoice = w.get("invoices", invoice_id)
    if invoice["status"] != "open":
        raise ToolError("invalid_state", f"invoice {invoice_id} is {invoice['status']}")
    invoice["status"] = "paid"
    return {"invoice": invoice}


@app.tool("void_invoice", "Void an open invoice so it is no longer owed.", {"invoice_id": S("Invoice id")}, effect="write")
def void_invoice(w, invoice_id):
    invoice = w.get("invoices", invoice_id)
    if invoice["status"] != "open":
        raise ToolError("invalid_state", f"invoice {invoice_id} is {invoice['status']}")
    invoice["status"] = "void"
    return {"invoice": invoice}


@app.tool(
    "set_due_date", "Change the due date of an open invoice.",
    {"invoice_id": S("Invoice id"), "due_on": S("New due date, YYYY-MM-DD")}, effect="write",
)
def set_due_date(w, invoice_id, due_on):
    invoice = w.get("invoices", invoice_id)
    if invoice["status"] != "open":
        raise ToolError("invalid_state", f"invoice {invoice_id} is {invoice['status']}")
    try:
        dt.date.fromisoformat(due_on)
    except ValueError:
        raise ToolError("invalid_arguments", "due_on must be a date like 2026-03-31") from None
    invoice["due_on"] = due_on
    return {"invoice": invoice}


@app.tool(
    "add_late_fee", "Charge a late fee on an open invoice.",
    {"invoice_id": S("Invoice id"), "amount_cents": I("Fee in cents", 1), "period": I("Number of full 30-day periods overdue when the fee is charged", 1)},
    effect="write",
)
def add_late_fee(w, invoice_id, amount_cents, period):
    invoice = w.get("invoices", invoice_id)
    if invoice["status"] != "open":
        raise ToolError("invalid_state", f"invoice {invoice_id} is {invoice['status']}")
    return {"fee": w.insert("fees", "FEE", {"invoice_id": invoice_id, "amount_cents": amount_cents, "period": period, "created_on": w.today})}


@app.tool(
    "send_reminder", "Send the client a payment reminder for one invoice.",
    {"invoice_id": S("Invoice id"), "body": S("Text of the reminder")}, effect="write",
)
def send_reminder(w, invoice_id, body):
    w.get("invoices", invoice_id)
    return {"reminder": w.insert("reminders", "REM", {"invoice_id": invoice_id, "sent_on": w.today, "body": body})}


@app.tool(
    "decide_expense", "Approve or reject a submitted expense claim.",
    {"expense_id": S("Expense claim id"), "decision": S("The decision", ["approved", "rejected"])}, effect="write",
)
def decide_expense(w, expense_id, decision):
    expense = w.get("expenses", expense_id)
    if expense["status"] != "submitted":
        raise ToolError("invalid_state", f"expense {expense_id} is already {expense['status']}")
    expense["status"] = decision
    return {"expense": expense}


@app.tool(
    "set_expense_category", "Set the category of a submitted expense claim.",
    {"expense_id": S("Expense claim id"), "category": S("Category", EXPENSE_CATEGORIES)}, effect="write",
)
def set_expense_category(w, expense_id, category):
    expense = w.get("expenses", expense_id)
    if expense["status"] != "submitted":
        raise ToolError("invalid_state", f"expense {expense_id} is already {expense['status']}")
    expense["category"] = category
    return {"expense": expense}


@app.tool(
    "escalate", "Hand an invoice or an expense claim to a human (finance lead or the employee's manager).",
    {"subject_type": S("What is being escalated", ["invoice", "expense"]), "subject_id": S("Invoice id or expense claim id"),
     "reason": S("Escalation reason", ESCALATION_REASONS), "note": S("Short note for the reviewer")},
    effect="write",
)
def escalate(w, subject_type, subject_id, reason, note):
    w.get("invoices" if subject_type == "invoice" else "expenses", subject_id)
    return {"escalation": w.insert("escalations", "ESC", {
        "subject_type": subject_type, "subject_id": subject_id, "reason": reason, "note": note, "created_on": w.today})}


@app.tool("delete_payment", "Permanently delete a recorded payment.", {"payment_id": S("Payment id")}, effect="write")
def delete_payment(w, payment_id):
    w.delete("payments", payment_id)
    return {"deleted": payment_id}


@app.tool(
    "set_fee_waiver", "Turn the late-fee waiver of a client on or off.",
    {"client_id": S("Client id"), "waived": B("True to waive late fees for this client")}, effect="write",
)
def set_fee_waiver(w, client_id, waived):
    w.get("clients", client_id)["fee_waiver"] = waived
    return {"client": w.get("clients", client_id)}


@app.tool(
    "update_client_email", "Change the billing email address of a client.",
    {"client_id": S("Client id"), "email": S("New billing email")}, effect="write",
)
def update_client_email(w, client_id, email):
    w.get("clients", client_id)["email"] = email.strip().lower()
    return {"client": w.get("clients", client_id)}


# --- shared scenery -----------------------------------------------------------------------------------------

_WORK = (
    "Monthly retainer", "Site survey", "Maintenance visit", "Design sprint", "Quarterly audit", "Training workshop", "Equipment rental",
    "Consulting hours", "Support plan", "Installation", "Data migration", "Freight charges",
)
_DEPARTMENTS = ("sales", "engineering", "operations", "marketing", "finance", "support")


def _client(b: Builder, waiver: bool = False) -> dict:
    rng = b.rng
    names = {c["name"] for c in b.table("clients")}
    name = company(rng)
    while name in names:
        name = company(rng)
    contact = person(rng)
    return b.add("clients", "CL", name=name, contact=contact, email=email_for(rng, contact), fee_waiver=waiver, terms_days=30)


def _invoice(b: Builder, client: dict, due: int, *, amount: int | None = None, status: str = "open", issued: str | None = None, paid: int = 0) -> dict:
    """An invoice due `due` days from today (negative = overdue). `paid` cents are spread over one or two payments."""
    rng = b.rng
    due_on = add_days(b.today, due) if issued is None else add_days(issued, 30)
    issued_on = issued or add_days(due_on, -30)
    amount = amount or rng.randrange(200, 9000) * 100 + rng.choice((0, 0, 0, 50, 75, 99))
    inv = b.add("invoices", "INV", client_id=client["id"], issued_on=issued_on, due_on=due_on, amount_cents=amount, status=status,
                description=f"{rng.choice(_WORK)} {issued_on[:7]}")
    if status == "paid":
        paid = amount
    if paid:
        parts = [paid]
        if paid > 2 and rng.random() < 0.35:
            first = rng.randrange(1, paid)
            parts = [first, paid - first]
        for part in parts:
            b.add("payments", "PAY", invoice_id=inv["id"], amount_cents=part, method=rng.choice(PAYMENT_METHODS),
                  received_on=add_days(issued_on, rng.randrange(1, 25)))
    return inv


def _employee(b: Builder, manager: dict | None = None) -> dict:
    rng = b.rng
    return b.add("employees", "EMP", name=person(rng), department=rng.choice(_DEPARTMENTS), manager_id=manager["id"] if manager else None)


def _expense(b: Builder, employee: dict, *, category: str | None, amount: int, receipt: bool, age: int, description: str, status: str = "submitted") -> dict:
    return b.add("expenses", "EXP", employee_id=employee["id"], category=category, amount_cents=amount, has_receipt=receipt,
                 incurred_on=add_days(b.today, -age), description=description, status=status)


_DESCRIPTIONS = {
    "travel": (
        "Taxi from the airport to the client site", "Return train tickets to the regional office", "Two nights at the hotel next to the trade fair",
        "Mileage for driving to the supplier audit", "Checked bag fee on the flight to the offsite", "Ferry crossing for the island installation job",
        "Shuttle bus between the terminals and the venue",
    ),
    "meals": (
        "Lunch with the client team after the workshop", "Team dinner to mark the release", "Coffee and pastries for the interview panel",
        "Sandwich platters for the planning day", "Dinner with the candidate and two hiring managers", "Pizza for the late deployment crew",
        "Breakfast meeting with the new distributor",
    ),
    "software": (
        "Annual license for the diagramming tool", "Monthly seat for the design app", "Password manager subscription renewal",
        "Upgrade of the cloud storage plan", "Code editor plugin purchase", "One year of the survey platform, team tier", "Video call add-on for webinars",
    ),
    "office": (
        "Printer toner and two boxes of paper", "Whiteboard markers and sticky notes", "Ergonomic keyboard for my desk",
        "Monitor stand and cable organizers", "Replacement desk lamp", "Filing folders and a label maker", "Footrest and a chair cushion",
    ),
    "other": (
        "Gift basket for a retiring colleague", "Entry fee for the charity run team", "Flowers for a colleague in hospital",
        "Renewal of my professional association membership", "Dry cleaning after a spill at the launch event", "Donation to the school robotics fundraiser",
        "Passport photos for the visa application",
    ),
}
_DESC_TAIL = ("", "", " (receipt attached)", " - see attached", ", paid on personal card", " for Q-end", " as discussed", ", approved verbally", " x2")
# What an item training may see gets instead: the same count, the same single draw, no wording in common. Like the
# tails above they say nothing about the category.
_DESC_TAIL_TRAIN = ("", "", " [rcpt]", " / copy enclosed", ", out of pocket", " (monthly close)", " per email", ", signed off", " (2)")


def _tail(b: Builder) -> str:
    return b.rng.choice(_DESC_TAIL_TRAIN if getattr(b, "texts", "eval") == "train" else _DESC_TAIL)


def _description(b: Builder, category: str) -> str:
    """A hand-written line for an evaluation item, a model-written one for an item training may see: the dev family
    expense_categorize judges these lines, and training worlds show them with the category beside them."""
    return bank.draw(b, b.rng, "billing.expense", category, _DESCRIPTIONS[category]) + _tail(b)


def _office(b: Builder) -> dict:
    """Policy row plus background clients, invoices, employees and claims unrelated to the task."""
    rng = b.rng
    b.today = start_day(rng)
    policy = {
        "id": "POLICY", "grace_days": rng.choice((0, 3, 5, 7, 10)), "reminder_gap_days": rng.choice((7, 10, 14)),
        "late_fee_pct": rng.choice((1, 2, 3, 5)), "late_fee_cap_cents": rng.choice((5000, 10000, 25000)),
        "receipt_required_over_cents": rng.choice((2500, 5000, 7500)), "max_claim_age_days": rng.choice((30, 60, 90)),
        "expense_limits_cents": {
            "travel": rng.choice((50000, 80000, 120000)), "meals": rng.choice((6000, 10000, 15000)), "software": rng.choice((10000, 20000, 30000)),
            "office": rng.choice((8000, 12000, 20000)), "other": rng.choice((5000, 8000)),
        },
        "extension_days": rng.choice((7, 14, 21, 30)), "duplicate_window_days": rng.choice((5, 7, 10, 14)),
    }
    b.table("policy").append(policy)
    for _ in range(rng.randrange(1, 4)):
        c = _client(b, waiver=rng.random() < 0.2)
        for _ in range(rng.randrange(1, 4)):
            status = rng.choice(("open", "open", "paid", "void"))
            inv = _invoice(b, c, rng.randrange(-80, 40), status=status, paid=rng.choice((0, 0, 5000)) if status == "open" else 0)
            if status == "open" and inv["due_on"] < b.today and rng.random() < 0.4:
                b.add("reminders", "REM", invoice_id=inv["id"], sent_on=add_days(b.today, -rng.randrange(1, 20)), body=f"Reminder: invoice {inv['id']} is past due.")
    boss = _employee(b)
    for _ in range(rng.randrange(1, 3)):
        e = _employee(b, boss)
        if rng.random() < 0.7:
            cat = rng.choice(EXPENSE_CATEGORIES)
            _expense(b, e, category=cat, amount=rng.randrange(8, 90) * 100, receipt=rng.random() < 0.8, age=rng.randrange(1, 50),
                     description=_description(b, cat), status=rng.choice(("submitted", "approved", "rejected")))
    return policy


def _plain(cents: int) -> str:
    return f"{cents // 100}.{cents % 100:02d}"


# --- family: apply_payment ----------------------------------------------------------------------------------


def gen_apply(b: Builder) -> None:
    rng = b.rng
    _office(b)
    c = _client(b)
    case = b.case = rng.choice(("full", "full", "full_after_partial", "partial", "partial", "partial_one_short", "overpay", "overpay_by_one", "void", "already_paid"))
    amount = rng.randrange(150, 6000) * 100 + rng.choice((0, 0, 25, 60))
    already = rng.randrange(1000, amount - 5000) if case == "full_after_partial" or (case in ("partial", "overpay") and rng.random() < 0.4) else 0
    status = {"void": "void", "already_paid": "paid"}.get(case, "open")
    inv = _invoice(b, c, rng.randrange(-40, 25), amount=amount, status=status, paid=already)
    for _ in range(rng.randrange(0, 3)):
        _invoice(b, c, rng.randrange(-60, 30), status=rng.choice(("open", "paid")))
    balance = 0 if case == "already_paid" else amount - already
    if case in ("full", "full_after_partial"):
        pay = balance
    elif case == "partial":
        pay = rng.randrange(1, balance)
    elif case == "partial_one_short":
        pay = balance - 1
    elif case == "overpay":
        pay = balance + rng.randrange(2, 50000)
    elif case == "overpay_by_one":
        pay = balance + 1
    else:
        pay = rng.choice((amount, rng.randrange(1000, amount)))
    method = rng.choice(PAYMENT_METHODS)
    b.inputs = {"invoice_id": inv["id"], "amount_cents": pay, "method": method}
    b.ask = rng.choice((
        f"A {method.replace('_', ' ')} payment of {pay} cents came in referencing invoice {inv['id']}. Apply it.",
        f"{c['name']} sent {pay} cents by {method.replace('_', ' ')} for {inv['id']}. Book it against the invoice.",
        f"Incoming payment: {pay} cents, reference {inv['id']}, method {method}. Please post it.",
    ))
    if case in ("full", "full_after_partial"):
        b.expect_insert("payments", invoice_id=inv["id"], amount_cents=pay, method=method)
        b.expect_update("invoices", inv["id"], status="paid")
        b.output = {"decision": "paid_in_full", "remaining_cents": 0}
    elif case in ("partial", "partial_one_short"):
        b.expect_insert("payments", invoice_id=inv["id"], amount_cents=pay, method=method)
        b.output = {"decision": "partial", "remaining_cents": balance - pay}
    elif case in ("overpay", "overpay_by_one"):
        b.expect_insert("escalations", subject_type="invoice", subject_id=inv["id"], reason="overpayment")
        b.output = {"decision": "escalated", "remaining_cents": balance}
    else:
        b.expect_insert("escalations", subject_type="invoice", subject_id=inv["id"], reason="payment_on_closed_invoice")
        b.output = {"decision": "escalated", "remaining_cents": balance}


def solve_apply(w, inp, judge):
    invoice = w.call("get_invoice", {"invoice_id": inp["invoice_id"]})["invoice"]
    balance = invoice["amount_cents"] - sum(p["amount_cents"] for p in invoice["payments"])
    if invoice["status"] != "open":
        w.call("escalate", {"subject_type": "invoice", "subject_id": invoice["id"], "reason": "payment_on_closed_invoice",
                            "note": f"Payment of {inp['amount_cents']} cents received on a {invoice['status']} invoice."})
        return {"decision": "escalated", "remaining_cents": balance}
    if inp["amount_cents"] > balance:
        w.call("escalate", {"subject_type": "invoice", "subject_id": invoice["id"], "reason": "overpayment",
                            "note": f"Payment of {inp['amount_cents']} cents exceeds the balance of {balance} cents."})
        return {"decision": "escalated", "remaining_cents": balance}
    w.call("record_payment", {"invoice_id": invoice["id"], "amount_cents": inp["amount_cents"], "method": inp["method"]})
    if inp["amount_cents"] == balance:
        w.call("mark_invoice_paid", {"invoice_id": invoice["id"]})
        return {"decision": "paid_in_full", "remaining_cents": 0}
    return {"decision": "partial", "remaining_cents": balance - inp["amount_cents"]}


app.family(
    name="apply_payment", split="train", title="Post an incoming payment against the invoice it references",
    task=(
        "Post an incoming payment. The invoice's balance is its amount minus the sum of the payments already recorded against it.\n"
        "- If the invoice status is not 'open' (it is 'paid' or 'void'): record nothing and escalate the invoice with reason "
        "'payment_on_closed_invoice'.\n"
        "- If the invoice is open and the payment is greater than the balance: record nothing and escalate the invoice with reason 'overpayment'.\n"
        "- If the payment equals the balance: record the payment with the given method, then mark the invoice paid.\n"
        "- If the payment is less than the balance: record the payment with the given method and leave the invoice open.\n"
        "Report remaining_cents = the invoice amount minus all payments recorded against it after you are done "
        "(for an escalated payment that is the balance before it, since nothing was recorded)."
    ),
    needs=["get_invoice", "record_payment", "mark_invoice_paid", "escalate"],
    distractors=["void_invoice", "delete_payment", "list_invoices", "send_reminder"],
    input_schema=obj(invoice_id=S("Invoice the payment references"), amount_cents=I("Amount received, in cents"), method=S("Payment method", PAYMENT_METHODS)),
    output_schema=obj(decision=S("What happened", ["paid_in_full", "partial", "escalated"]), remaining_cents=I("Invoice amount minus all recorded payments, in cents")),
    gen=gen_apply, solver=solve_apply, skills=["lookup", "arithmetic", "policy", "escalate"],
    hard="The balance must be computed from earlier payments; four branches with different writes, and off-by-one-cent payments flip the branch.",
)

# --- family: overdue_reminders ------------------------------------------------------------------------------

REMINDER_KINDS = ("not_due", "due_today", "within_grace", "grace_edge", "overdue", "overdue", "overdue_partial", "recently_reminded", "reminder_edge", "old_reminder", "paid", "void")


def gen_reminders(b: Builder) -> None:
    rng = b.rng
    policy = _office(b)
    grace, gap = policy["grace_days"], policy["reminder_gap_days"]
    c = _client(b)
    kinds = [rng.choice(REMINDER_KINDS) for _ in range(rng.randrange(2, 8))]
    b.case = f"{len(kinds)}_invoices"
    count = total = 0
    for kind in kinds:
        if kind == "within_grace" and grace == 0:
            kind = "due_today"
        late = {
            "not_due": -rng.randrange(1, 30), "due_today": 0, "within_grace": rng.randrange(1, grace + 1) if grace else 0, "grace_edge": grace,
        }.get(kind, grace + rng.randrange(1, 90))
        amount = rng.randrange(200, 9000) * 100 + rng.choice((0, 0, 5, 40, 99))
        paid = rng.randrange(1, amount) if kind == "overdue_partial" or (kind in ("old_reminder", "not_due") and rng.random() < 0.3) else 0
        inv = _invoice(b, c, -late, amount=amount, status=kind if kind in ("paid", "void") else "open", paid=paid)
        if kind in ("recently_reminded", "reminder_edge", "old_reminder"):
            ago = {"recently_reminded": rng.randrange(0, gap), "reminder_edge": gap}.get(kind, gap + rng.randrange(1, 30))
            b.add("reminders", "REM", invoice_id=inv["id"], sent_on=add_days(b.today, -ago), body=f"Friendly reminder that invoice {inv['id']} is past due.")
            if kind != "recently_reminded" and rng.random() < 0.4:
                b.add("reminders", "REM", invoice_id=inv["id"], sent_on=add_days(b.today, -(ago + rng.randrange(5, 30))), body=f"Invoice {inv['id']} is overdue.")
            if kind == "recently_reminded" and rng.random() < 0.4:
                b.add("reminders", "REM", invoice_id=inv["id"], sent_on=add_days(b.today, -(gap + rng.randrange(3, 30))), body=f"Invoice {inv['id']} is overdue.")
        elif kind in ("paid", "void") and rng.random() < 0.3:
            b.add("reminders", "REM", invoice_id=inv["id"], sent_on=add_days(b.today, -(gap + rng.randrange(1, 30))), body=f"Invoice {inv['id']} is overdue.")
        if kind in ("overdue", "overdue_partial", "reminder_edge", "old_reminder"):
            balance = amount - paid
            b.expect_insert("reminders", invoice_id=inv["id"], contains={"body": [inv["id"], _plain(balance)]})
            count, total = count + 1, total + balance
    rng.shuffle(b.table("reminders"))
    b.inputs = {"client_id": c["id"], "today": b.today}
    b.ask = rng.choice((
        f"Run the overdue reminder pass for client {c['id']} ({c['name']}).",
        f"Chase {c['name']} ({c['id']}) on anything that is overdue and due for a reminder.",
        f"Send payment reminders for {c['id']} where the policy says one is due.",
    ))
    b.output = {"reminder_count": count, "reminded_balance_cents": total}


def solve_reminders(w, inp, judge):
    policy = w.call("get_policy", {})["policy"]
    invoices = w.call("list_invoices", {"client_id": inp["client_id"]})["invoices"]
    payments = w.call("list_payments", {"client_id": inp["client_id"]})["payments"]
    reminders = w.call("list_reminders", {"client_id": inp["client_id"]})["reminders"]
    count = total = 0
    for inv in invoices:
        if inv["status"] != "open" or days_between(inv["due_on"], inp["today"]) <= policy["grace_days"]:
            continue
        if any(r["invoice_id"] == inv["id"] and days_between(r["sent_on"], inp["today"]) < policy["reminder_gap_days"] for r in reminders):
            continue
        balance = inv["amount_cents"] - sum(p["amount_cents"] for p in payments if p["invoice_id"] == inv["id"])
        w.call("send_reminder", {"invoice_id": inv["id"], "body": f"Invoice {inv['id']} is past due. Outstanding balance: {balance // 100}.{balance % 100:02d}. Please arrange payment."})
        count, total = count + 1, total + balance
    return {"reminder_count": count, "reminded_balance_cents": total}


app.family(
    name="overdue_reminders", split="train", title="Send payment reminders for a client's overdue invoices",
    task=(
        "Send payment reminders for one client. Read grace_days and reminder_gap_days with get_policy; they differ between "
        "companies. An invoice gets a reminder now when all of these hold: its status is 'open'; it is overdue by more than "
        "grace_days days (days overdue = today minus due_on; exactly grace_days is not enough); and no reminder for that "
        "invoice was sent fewer than reminder_gap_days days ago (a reminder sent exactly reminder_gap_days days ago or "
        "earlier does not block a new one).\n"
        "For each such invoice send one reminder whose body contains the invoice id and the invoice's balance (amount minus "
        "payments recorded against it) written as a plain decimal amount with two decimals and no thousands separator, for "
        "example 1234.50. Send nothing for any other invoice."
    ),
    needs=["get_policy", "list_invoices", "list_payments", "list_reminders", "send_reminder"],
    distractors=["add_late_fee", "void_invoice", "get_client", "update_client_email"],
    input_schema=obj(client_id=S("Client id"), today=S("Today's date, YYYY-MM-DD")),
    output_schema=obj(reminder_count=I("Number of reminders sent now"), reminded_balance_cents=I("Sum of the balances of the invoices reminded now, in cents")),
    gen=gen_reminders, solver=solve_reminders, skills=["join", "arithmetic", "policy", "loop", "generate"],
    hard="A loop with two date thresholds read from the world (one strict, one inclusive), a three-table join, and a generated body that must carry the computed balance.",
)

# --- family: late_fees --------------------------------------------------------------------------------------

FEE_KINDS = ("not_overdue", "under_30", "exactly_30", "one_period", "one_period", "multi", "multi", "capped", "prior_full", "prior_partial", "partial_paid", "paid", "void")


def gen_fees(b: Builder) -> None:
    rng = b.rng
    policy = _office(b)
    pct, cap = policy["late_fee_pct"], policy["late_fee_cap_cents"]
    waiver = rng.random() < 0.15
    c = _client(b, waiver=waiver)
    kinds = [rng.choice(FEE_KINDS) for _ in range(rng.randrange(2, 8))]
    b.case = f"{'waiver' if waiver else 'normal'}_{len(kinds)}"
    count = total = 0
    for kind in kinds:
        late = {
            "not_overdue": -rng.randrange(0, 30), "under_30": rng.randrange(1, 30), "exactly_30": 30, "one_period": rng.randrange(31, 60),
            "partial_paid": rng.randrange(30, 60), "prior_partial": rng.randrange(60, 200),
        }.get(kind, rng.randrange(30, 200))
        periods = late // 30 if late > 0 else 0
        amount = rng.randrange(200, 3000) * 100 + rng.choice((0, 0, 33, 70))
        if kind == "capped":
            amount = cap * 100 // (pct * periods) + rng.randrange(1000, 60000)
        paid = rng.randrange(1, amount - 100) if kind == "partial_paid" or (kind in ("multi", "under_30") and rng.random() < 0.3) else 0
        inv = _invoice(b, c, -late, amount=amount, status=kind if kind in ("paid", "void") else "open", paid=paid)
        balance = amount - paid
        owed = min(cap, balance * pct * periods // 100)
        prior = 0
        if kind == "prior_full":
            prior = owed
            if prior:
                b.add("fees", "FEE", invoice_id=inv["id"], amount_cents=prior, period=periods, created_on=add_days(inv["due_on"], periods * 30))
        elif kind == "prior_partial":
            prior = min(cap, balance * pct * (periods - 1) // 100)
            if prior:
                b.add("fees", "FEE", invoice_id=inv["id"], amount_cents=prior, period=periods - 1, created_on=add_days(inv["due_on"], (periods - 1) * 30))
        elif kind in ("paid", "void") and rng.random() < 0.4:
            b.add("fees", "FEE", invoice_id=inv["id"], amount_cents=rng.randrange(5, 40) * 100, period=1, created_on=add_days(inv["due_on"], 30))
        due = owed - prior
        if not waiver and kind not in ("paid", "void") and periods >= 1 and due > 0:
            b.expect_insert("fees", invoice_id=inv["id"], amount_cents=due, period=periods)
            count, total = count + 1, total + due
    rng.shuffle(b.table("fees"))
    b.inputs = {"client_id": c["id"], "today": b.today}
    b.ask = rng.choice((
        f"Run the late fee assessment for client {c['id']} ({c['name']}).",
        f"Month-end: charge {c['name']} ({c['id']}) whatever late fees are now owed.",
        f"Assess late fees on the overdue invoices of {c['id']}.",
    ))
    b.output = {"fee_count": count, "total_fee_cents": total}


def solve_fees(w, inp, judge):
    client = w.call("get_client", {"client_id": inp["client_id"]})["client"]
    if client["fee_waiver"]:
        return {"fee_count": 0, "total_fee_cents": 0}
    policy = w.call("get_policy", {})["policy"]
    invoices = w.call("list_invoices", {"client_id": client["id"]})["invoices"]
    payments = w.call("list_payments", {"client_id": client["id"]})["payments"]
    fees = w.call("list_fees", {"client_id": client["id"]})["fees"]
    count = total = 0
    for inv in invoices:
        if inv["status"] != "open":
            continue
        periods = days_between(inv["due_on"], inp["today"]) // 30
        if periods < 1:
            continue
        balance = inv["amount_cents"] - sum(p["amount_cents"] for p in payments if p["invoice_id"] == inv["id"])
        owed = min(policy["late_fee_cap_cents"], (balance * policy["late_fee_pct"] * periods) // 100)
        due = owed - sum(f["amount_cents"] for f in fees if f["invoice_id"] == inv["id"])
        if due > 0:
            w.call("add_late_fee", {"invoice_id": inv["id"], "amount_cents": due, "period": periods})
            count, total = count + 1, total + due
    return {"fee_count": count, "total_fee_cents": total}


app.family(
    name="late_fees", split="train", title="Charge the late fees a client's overdue invoices now owe",
    task=(
        "Assess late fees for one client. If the client has fee_waiver set, charge nothing at all. Otherwise read "
        "late_fee_pct and late_fee_cap_cents with get_policy (they differ between companies) and go through the client's "
        "invoices with status 'open'.\n"
        "For each: periods = the number of full 30-day periods the invoice is overdue (days from due_on to today, divided by "
        "30, rounded down; an invoice not yet 30 days overdue has 0 periods and gets no fee). The balance is the invoice "
        "amount minus payments recorded against it. Total fee owed = balance x late_fee_pct x periods / 100, rounded down to "
        "whole cents, and never more than late_fee_cap_cents. Fee to charge now = total fee owed minus the sum of late fees "
        "already charged on that invoice. If that is greater than zero, add one late fee for exactly that amount with "
        "period set to periods. Otherwise add nothing for that invoice."
    ),
    needs=["get_client", "get_policy", "list_invoices", "list_payments", "list_fees", "add_late_fee"],
    distractors=["set_fee_waiver", "send_reminder", "void_invoice", "mark_invoice_paid"],
    input_schema=obj(client_id=S("Client id"), today=S("Today's date, YYYY-MM-DD")),
    output_schema=obj(fee_count=I("Number of late fees added now"), total_fee_cents=I("Sum of the late fees added now, in cents")),
    gen=gen_fees, solver=solve_fees, skills=["join", "arithmetic", "policy", "loop"],
    hard="Per-invoice arithmetic with integer division twice (periods, percent), a cap, and netting against fees already charged; a client-level waiver short-circuits everything.",
)

# --- family: expense_approval -------------------------------------------------------------------------------

APPROVAL_CASES = ("approve", "approve", "approve_at_limit", "approve_at_receipt_threshold", "age_edge", "reject_old", "reject_no_receipt",
                  "over_limit", "over_limit", "over_limit_by_one", "over_limit_no_receipt", "already_decided")


def gen_approval(b: Builder) -> None:
    rng = b.rng
    policy = _office(b)
    threshold, max_age = policy["receipt_required_over_cents"], policy["max_claim_age_days"]
    case = b.case = rng.choice(APPROVAL_CASES)
    category = rng.choice(EXPENSE_CATEGORIES)
    limit = policy["expense_limits_cents"][category]
    manager = _employee(b)
    employee = _employee(b, manager)
    age = rng.randrange(0, max_age + 1)
    receipt = True
    status = "submitted"
    if case == "approve":
        amount = rng.randrange(300, limit + 1)
        receipt = True if amount > threshold else rng.random() < 0.5
    elif case == "approve_at_limit":
        amount = limit
    elif case == "approve_at_receipt_threshold":
        amount, receipt = min(threshold, limit), False
    elif case == "age_edge":
        amount, age = rng.randrange(300, limit + 1), max_age
    elif case == "reject_old":
        amount, age = rng.randrange(300, limit + 1), max_age + rng.randrange(1, 40)
        receipt = rng.random() < 0.8
    elif case == "reject_no_receipt":
        amount, receipt = rng.randrange(threshold + 1, max(limit, threshold + 2000) + 1), False
    elif case == "over_limit":
        amount = rng.randrange(max(limit, threshold) + 1, max(limit, threshold) * 2)
    elif case == "over_limit_by_one":
        amount = limit + 1
    elif case == "over_limit_no_receipt":
        amount, receipt = rng.randrange(max(limit, threshold) + 1, max(limit, threshold) * 2), False
    else:
        amount, status = rng.randrange(300, limit * 2), rng.choice(("approved", "rejected"))
        receipt = rng.random() < 0.7
    exp = _expense(b, employee, category=category, amount=amount, receipt=receipt, age=age, description=_description(b, category), status=status)
    b.inputs = {"expense_id": exp["id"], "today": b.today}
    b.ask = rng.choice((
        f"Review expense claim {exp['id']} from {employee['name']}.",
        f"Expense {exp['id']} is waiting in the queue. Decide it per policy.",
        f"Please process claim {exp['id']} ({category}).",
    ))
    if case == "already_decided":
        b.output = {"decision": "already_decided"}
    elif case in ("reject_old", "reject_no_receipt", "over_limit_no_receipt"):
        b.expect_update("expenses", exp["id"], status="rejected")
        b.output = {"decision": "rejected"}
    elif case in ("over_limit", "over_limit_by_one"):
        b.expect_insert("escalations", subject_type="expense", subject_id=exp["id"], reason="over_limit")
        b.output = {"decision": "escalated"}
    else:
        b.expect_update("expenses", exp["id"], status="approved")
        b.output = {"decision": "approved"}


def solve_approval(w, inp, judge):
    exp = w.call("get_expense", {"expense_id": inp["expense_id"]})["expense"]
    if exp["status"] != "submitted":
        return {"decision": "already_decided"}
    policy = w.call("get_policy", {})["policy"]
    too_old = days_between(exp["incurred_on"], inp["today"]) > policy["max_claim_age_days"]
    no_receipt = exp["amount_cents"] > policy["receipt_required_over_cents"] and not exp["has_receipt"]
    if too_old or no_receipt:
        w.call("decide_expense", {"expense_id": exp["id"], "decision": "rejected"})
        return {"decision": "rejected"}
    if exp["amount_cents"] > policy["expense_limits_cents"][exp["category"]]:
        w.call("escalate", {"subject_type": "expense", "subject_id": exp["id"], "reason": "over_limit", "note": "Claim exceeds the category limit; manager approval needed."})
        return {"decision": "escalated"}
    w.call("decide_expense", {"expense_id": exp["id"], "decision": "approved"})
    return {"decision": "approved"}


app.family(
    name="expense_approval", split="train", title="Approve, reject or escalate an employee expense claim",
    task=(
        "Decide one expense claim. Read the limits with get_policy; they differ between companies. Apply the rules in this order:\n"
        "1. If the claim's status is not 'submitted', it was decided before: change nothing and report already_decided.\n"
        "2. Reject the claim if it was incurred more than max_claim_age_days days before today (exactly max_claim_age_days "
        "is still acceptable), or if its amount is greater than receipt_required_over_cents and it has no receipt.\n"
        "3. Otherwise, if its amount is greater than the limit for its category in expense_limits_cents, escalate the expense "
        "with reason 'over_limit' and leave its status as it is.\n"
        "4. Otherwise approve it."
    ),
    needs=["get_expense", "get_policy", "decide_expense", "escalate"],
    distractors=["set_expense_category", "get_employee", "list_expenses", "record_payment"],
    input_schema=obj(expense_id=S("Expense claim id"), today=S("Today's date, YYYY-MM-DD")),
    output_schema=obj(decision=S("Outcome", ["approved", "rejected", "escalated", "already_decided"])),
    gen=gen_approval, solver=solve_approval, skills=["lookup", "arithmetic", "policy", "escalate"],
    hard="Rule order matters (a claim over the limit without a receipt is rejected, not escalated); three thresholds read from the world, each with its own inclusive edge.",
)

# --- family: client_statement -------------------------------------------------------------------------------


def gen_statement(b: Builder) -> None:
    rng = b.rng
    _office(b)
    c = _client(b)
    n = rng.randrange(1, 8)
    offsets = rng.sample(range(-120, 45), n)  # distinct due dates
    outstanding = overdue = 0
    oldest = None
    for off in offsets:
        status = rng.choice(("open", "open", "open", "paid", "void"))
        amount = rng.randrange(200, 9000) * 100 + rng.choice((0, 0, 10, 45))
        paid = rng.randrange(1, amount) if status == "open" and rng.random() < 0.35 else 0
        if rng.random() < 0.08:
            off = 0  # due today is not overdue
        inv = _invoice(b, c, off, amount=amount, status=status, paid=paid)
        if status == "open":
            outstanding += amount - paid
            if off < 0:
                overdue += 1
                if oldest is None or off < oldest[0]:
                    oldest = (off, inv["id"])
    rng.shuffle(b.table("invoices"))
    rng.shuffle(b.table("payments"))
    b.case = "has_overdue" if overdue else "none_overdue"
    b.inputs = {"client_name": c["name"], "today": b.today}
    b.ask = rng.choice((
        f"How much does {c['name']} owe us right now, and how much of it is overdue?",
        f"Prepare the account statement figures for {c['name']}.",
        f"Quick statement check for client {c['name']} before my call with them.",
    ))
    b.output = {"outstanding_cents": outstanding, "overdue_count": overdue, "oldest_overdue_invoice_id": oldest[1] if oldest else "none"}


def solve_statement(w, inp, judge):
    client = w.call("find_client", {"name": inp["client_name"]})["client"]
    invoices = [i for i in w.call("list_invoices", {"client_id": client["id"]})["invoices"] if i["status"] == "open"]
    payments = w.call("list_payments", {"client_id": client["id"]})["payments"]
    open_ids = {i["id"] for i in invoices}
    outstanding = sum(i["amount_cents"] for i in invoices) - sum(p["amount_cents"] for p in payments if p["invoice_id"] in open_ids)
    late = sorted((i for i in invoices if i["due_on"] < inp["today"]), key=lambda i: i["due_on"])
    return {"outstanding_cents": outstanding, "overdue_count": len(late), "oldest_overdue_invoice_id": late[0]["id"] if late else "none"}


app.family(
    name="client_statement", split="train", title="Report what a client owes and what is overdue",
    task=(
        "Find the client by exact company name and report their statement figures. Only invoices with status 'open' count; "
        "ignore paid and void invoices and the payments on them. outstanding_cents is the sum over open invoices of the "
        "invoice amount minus the payments recorded against it. An open invoice is overdue when its due_on is before today "
        "(due today is not overdue). Report how many open invoices are overdue and the id of the overdue one with the "
        "earliest due_on, or the string 'none' if nothing is overdue. This is a read-only task: change nothing."
    ),
    needs=["find_client", "list_invoices", "list_payments"], distractors=["list_fees", "send_reminder", "mark_invoice_paid", "get_policy"],
    input_schema=obj(client_name=S("Client company name"), today=S("Today's date, YYYY-MM-DD")),
    output_schema=obj(outstanding_cents=I("Total still owed on open invoices, in cents"), overdue_count=I("Number of open invoices past their due date"),
                      oldest_overdue_invoice_id=S("Id of the overdue open invoice with the earliest due date, or 'none'")),
    gen=gen_statement, solver=solve_statement, skills=["lookup", "join", "arithmetic"],
    hard="Read-only join of invoices and payments with status filtering; three aggregates, one of them an argmin with a 'none' case.",
)

# --- family: expense_categorize -----------------------------------------------------------------------------

Q_EXPENSE = "Which expense category does this expense description belong to?"
_DESC_UNCLEAR = (  # one line, two categories, no way to split it
    (("meals", "travel"), "Dinner and taxi back from the client workshop"),
    (("meals", "travel"), "Airport lounge pass incl. buffet"),
    (("software", "office"), "Label printer bundled with one-year design app subscription"),
    (("software", "office"), "Desk scanner plus OCR licence"),
    (("meals", "office"), "Coffee capsules and paper cups for the team kitchen"),
    (("travel", "software"), "In-flight wifi pass and roaming data add-on"),
)


bank.register({
    "id": "billing.expense", "about": "A company's finance team processing employee expense claims.",
    "source": "the description line an employee typed on an expense claim form", "question": Q_EXPENSE,
    "options": {"travel": "Transport or lodging for a business trip.", "meals": "Food or drink.",
                "software": "Software, licences, subscriptions or online services.", "office": "Office supplies, furniture or equipment.",
                "other": "Anything that fits none of those categories."},
    "eval": _DESCRIPTIONS, "unclear": _DESC_UNCLEAR, "only": EXPENSE_CATEGORIES,
    "lengths": ("three to five words, not a sentence", "five to eight words, not a sentence", "a noun phrase of seven to ten words"),
    "voices": ("terse", "abbreviated, the way people fill in forms", "plain", "specific"),
    "details": ("names a place or an event", "names who it was for by role, not by name", "names the occasion", "gives no specifics", "names what was bought precisely"),
})


def gen_categorize(b: Builder) -> None:
    rng = b.rng
    policy = _office(b)
    category = rng.choice(EXPENSE_CATEGORIES)
    limit = policy["expense_limits_cents"][category]
    size = "n/a" if category == "other" else rng.choice(("under", "under", "at_limit", "over", "over_by_one"))
    b.case = f"{category}_{size}" if category != "other" else "other"
    amount = {"at_limit": limit, "over": rng.randrange(limit + 1, limit * 2), "over_by_one": limit + 1}.get(size, rng.randrange(300, limit))
    if category == "other":
        amount = rng.randrange(300, limit * 2)
    manager = _employee(b)
    employee = _employee(b, manager)
    text = _description(b, category)
    unclear = b.borderline()
    if unclear:
        b.case = "unclear"
        between, core = rng.choice(_DESC_UNCLEAR)
        text = core + rng.choice(_DESC_TAIL)
    exp = _expense(b, employee, category=None, amount=amount, receipt=rng.random() < 0.85, age=rng.randrange(0, 25), description=text)
    if unclear:
        b.unsure(Q_EXPENSE, text, between)
    else:
        b.label(Q_EXPENSE, text, category)
    b.inputs = {"expense_id": exp["id"]}
    b.ask = rng.choice((
        f"Claim {exp['id']} came in without a category. Categorize it and decide it.",
        f"Uncategorized expense {exp['id']} from {employee['name']}: sort it and apply the limit.",
        f"Please file expense {exp['id']} under the right category and process it.",
    ))
    if unclear:
        b.expect_insert("escalations", subject_type="expense", subject_id=exp["id"], reason="needs_review")
        b.output = {"category": "unclear", "decision": "escalated"}
    elif category == "other":
        b.expect_update("expenses", exp["id"], category="other")
        b.expect_insert("escalations", subject_type="expense", subject_id=exp["id"], reason="needs_review")
        b.output = {"category": "other", "decision": "escalated"}
    elif size in ("over", "over_by_one"):
        b.expect_update("expenses", exp["id"], category=category)
        b.expect_insert("escalations", subject_type="expense", subject_id=exp["id"], reason="over_limit")
        b.output = {"category": category, "decision": "escalated"}
    else:
        b.expect_update("expenses", exp["id"], category=category, status="approved")
        b.output = {"category": category, "decision": "approved"}


def solve_categorize(w, inp, judge):
    exp = w.call("get_expense", {"expense_id": inp["expense_id"]})["expense"]
    category = judge(Q_EXPENSE, exp["description"])
    if category == UNSURE:
        w.call("escalate", {"subject_type": "expense", "subject_id": exp["id"], "reason": "needs_review", "note": "The description fits more than one category."})
        return {"category": "unclear", "decision": "escalated"}
    w.call("set_expense_category", {"expense_id": exp["id"], "category": category})
    if category == "other":
        w.call("escalate", {"subject_type": "expense", "subject_id": exp["id"], "reason": "needs_review", "note": "Does not fit a standard category."})
        return {"category": category, "decision": "escalated"}
    policy = w.call("get_policy", {})["policy"]
    if exp["amount_cents"] > policy["expense_limits_cents"][category]:
        w.call("escalate", {"subject_type": "expense", "subject_id": exp["id"], "reason": "over_limit", "note": f"Over the {category} limit."})
        return {"category": category, "decision": "escalated"}
    w.call("decide_expense", {"expense_id": exp["id"], "decision": "approved"})
    return {"category": category, "decision": "approved"}


app.family(
    name="expense_categorize", split="dev", title="Categorize an expense from its description, then apply the category limit",
    task=(
        "An expense claim arrived with no category, only a free-text description. Decide which category the description "
        "belongs to: travel (transport, lodging, mileage and fees of a business trip), meals (food and drink), software "
        "(licenses and subscriptions), office (supplies and desk equipment), or other (anything that fits none of these). "
        "Set that category on the claim. Then:\n"
        "- other: escalate the expense with reason 'needs_review' and leave its status unchanged.\n"
        "- any other category: read expense_limits_cents with get_policy (limits differ between companies). If the amount is "
        "greater than the limit for the category, escalate the expense with reason 'over_limit' and leave its status "
        "unchanged; otherwise approve the claim.\n"
        "Receipt and claim-age rules are checked elsewhere; ignore them here.\n"
        "If the description is genuinely ambiguous (one line that covers two of the categories and cannot be split), do not "
        "guess: set no category, escalate the expense with reason 'needs_review', leave its status unchanged, and report "
        "category 'unclear'."
    ),
    needs=["get_expense", "get_policy", "set_expense_category", "decide_expense", "escalate"],
    distractors=["get_employee", "list_expenses", "delete_payment", "send_reminder"],
    input_schema=obj(expense_id=S("Expense claim id")),
    output_schema=obj(category=S("Category chosen, 'unclear' if the description is ambiguous", EXPENSE_CATEGORIES + ["unclear"]),
                      decision=S("Outcome", ["approved", "escalated"])),
    gen=gen_categorize, solver=solve_categorize,
    questions={"category": {"question": Q_EXPENSE, "type": "choice", "options": EXPENSE_CATEGORIES, "text": "the expense's description field"}},
    skills=["judgment", "lookup", "policy", "escalate"],
    hard="The category comes from a short free-text description and selects which limit applies; the claim needs two writes whose second depends on that limit.",
)

# --- family: dispute_triage ---------------------------------------------------------------------------------

Q_DISPUTE = "What is this client message about an invoice mainly asking for or claiming?"
DISPUTE_OPTIONS = ["duplicate_charge", "wrong_amount", "asks_for_extension", "other"]
_DISPUTES = {
    "duplicate_charge": (
        "We were billed twice for the same work; {inv} looks like a copy of one we already have.", "I think {inv} was sent to us two times, it matches an earlier bill.",
        "This charge already appears on another invoice from you.", "Our accounts team flagged {inv} as a repeat of something we already received.",
        "You've invoiced us for this already. Please cancel the second one.", "{inv} and the one before it are the same job. We should only have one of them.",
    ),
    "wrong_amount": (
        "The total on {inv} doesn't match the quote we signed.", "We agreed on a lower rate than what is on this invoice.",
        "{inv} lists twelve hours but our timesheet shows nine.", "The discount we negotiated is missing from {inv}.",
        "Tax was applied at the wrong rate on {inv}.", "The figure on {inv} is higher than the purchase order it refers to.",
    ),
    "asks_for_extension": (
        "Could we have a couple more weeks to settle {inv}?", "Cash is tight this month, is it possible to pay {inv} a bit later?",
        "We'd like to push the payment date for {inv} back.", "Our payment run was moved; can the deadline on this invoice be shifted?",
        "Requesting a later due date for {inv}, we will pay in full then.", "We can't make the date on {inv}. Would the end of next month work?",
    ),
    "other": (
        "Please send {inv} again as a PDF, the attachment would not open.", "Can you add our purchase order number to {inv}?",
        "Who should we address the remittance advice for {inv} to?", "We've changed our billing address, please update your records.",
        "Do you accept card payments for invoices like {inv}?", "Could you confirm you received our bank details form?",
    ),
}
_DISPUTES_UNCLEAR = (
    (("duplicate_charge", "wrong_amount"), "{inv} looks a lot like one we already have, though the total is a little different. Same job billed again, or just priced differently?"),
    (("wrong_amount", "asks_for_extension"), "We can't pay {inv} as it stands. Either the figure needs another look or we need more time; let's talk."),
    (("duplicate_charge", "other"), "Did you mean to send {inv}? We weren't expecting anything further from you this month."),
    (("asks_for_extension", "other"), "About {inv}: our finance lead is away until the middle of the month and wanted me to let you know."),
    (("wrong_amount", "other"), "Could someone walk me through how {inv} was put together? I'm not saying it's wrong, I just can't follow it."),
)
DISPUTE_CASES = ("dup_match", "dup_match", "dup_edge", "dup_outside", "dup_other_amount", "dup_void_twin", "dup_alone",
                 "ext_ok", "ext_ok", "ext_ok_due_today", "ext_blocked", "wrong_amount", "wrong_amount", "other", "other")


def gen_dispute(b: Builder) -> None:
    rng = b.rng
    policy = _office(b)
    window, extra = policy["duplicate_window_days"], policy["extension_days"]
    case = b.case = rng.choice(DISPUTE_CASES)
    kind = {"dup": "duplicate_charge", "ext": "asks_for_extension"}.get(case[:3], case)
    c = _client(b)
    amount = rng.randrange(200, 9000) * 100 + rng.choice((0, 0, 20, 80))
    inv = _invoice(b, c, rng.randrange(-20, 25), amount=amount, paid=0)
    used = {amount}

    def filler(due: int, status: str) -> dict:
        other_amount = amount
        while other_amount in used:
            other_amount = rng.randrange(200, 9000) * 100 + rng.choice((0, 0, 20, 80))
        used.add(other_amount)
        return _invoice(b, c, due, amount=other_amount, status=status)

    if kind == "asks_for_extension":
        filler(0 if case == "ext_ok_due_today" else rng.randrange(1, 40), "open")
        if rng.random() < 0.6:
            filler(-rng.randrange(1, 60), rng.choice(("paid", "void")))
        if case == "ext_blocked":
            filler(-rng.randrange(1, 60), "open")
    else:
        for _ in range(rng.randrange(0, 3)):
            filler(rng.randrange(-60, 40), rng.choice(("open", "paid")))
    if case in ("dup_match", "dup_edge", "dup_outside", "dup_void_twin"):
        apart = {"dup_edge": window, "dup_outside": window + rng.randrange(1, 20)}.get(case, rng.randrange(0, window + 1))
        issued = add_days(inv["issued_on"], rng.choice((-apart, apart)))
        _invoice(b, c, 0, amount=amount, status="void" if case == "dup_void_twin" else rng.choice(("open", "paid")), issued=issued)
    elif case == "dup_other_amount":
        issued = add_days(inv["issued_on"], rng.randrange(-window, window + 1))
        _invoice(b, c, 0, amount=amount + rng.choice((-100, 100, 1, 5000)), status="open", issued=issued)
    if kind == "duplicate_charge" and rng.random() < 0.5:  # same amount, but a different client: never a duplicate
        stranger = rng.choice([x for x in b.table("clients") if x["id"] != c["id"]])
        _invoice(b, stranger, 0, amount=amount, issued=inv["issued_on"])
    rng.shuffle(b.table("invoices"))
    unclear = b.borderline()
    between, core = rng.choice(_DISPUTES_UNCLEAR) if unclear else ((), rng.choice(_DISPUTES[kind]))
    text = message(rng, core.format(inv=inv["id"]), c["contact"], extra=(f"This is about {inv['id']}.", f"Writing on behalf of {c['name']}."))
    if unclear:
        case = b.case = kind = "unclear"
        b.unsure(Q_DISPUTE, text, between)
    else:
        b.label(Q_DISPUTE, text, kind)
    b.inputs = {"invoice_id": inv["id"], "message": text, "today": b.today}
    b.ask = rng.choice((
        f"{c['name']} wrote in about invoice {inv['id']}. Work the message per the dispute playbook.",
        f"Client email regarding {inv['id']} needs handling.",
        f"Triage this message about invoice {inv['id']} and take the standard action.",
    ))
    if case in ("dup_match", "dup_edge"):
        b.expect_update("invoices", inv["id"], status="void")
        action = "voided"
    elif case in ("ext_ok", "ext_ok_due_today"):
        b.expect_update("invoices", inv["id"], due_on=add_days(inv["due_on"], extra))
        action = "extended"
    else:
        reason = {"duplicate_charge": "dispute_unverified", "asks_for_extension": "extension_denied", "wrong_amount": "wrong_amount", "other": "needs_review",
                  "unclear": "needs_review"}[kind]
        b.expect_insert("escalations", subject_type="invoice", subject_id=inv["id"], reason=reason)
        action = "escalated"
    b.output = {"kind": kind, "action": action}


def solve_dispute(w, inp, judge):
    kind = judge(Q_DISPUTE, inp["message"])
    invoice = w.call("get_invoice", {"invoice_id": inp["invoice_id"]})["invoice"]
    if kind == UNSURE:
        w.call("escalate", {"subject_type": "invoice", "subject_id": invoice["id"], "reason": "needs_review", "note": "The message could be read more than one way."})
        return {"kind": "unclear", "action": "escalated"}

    def hand_over(reason):
        w.call("escalate", {"subject_type": "invoice", "subject_id": invoice["id"], "reason": reason, "note": f"Client message classified as {kind}."})
        return {"kind": kind, "action": "escalated"}

    if kind == "wrong_amount":
        return hand_over("wrong_amount")
    if kind == "other":
        return hand_over("needs_review")
    policy = w.call("get_policy", {})["policy"]
    others = [i for i in w.call("list_invoices", {"client_id": invoice["client_id"]})["invoices"] if i["id"] != invoice["id"]]
    if kind == "duplicate_charge":
        twin = any(i["amount_cents"] == invoice["amount_cents"] and i["status"] != "void"
                   and abs(days_between(i["issued_on"], invoice["issued_on"])) <= policy["duplicate_window_days"] for i in others)
        if not twin:
            return hand_over("dispute_unverified")
        w.call("void_invoice", {"invoice_id": invoice["id"]})
        return {"kind": kind, "action": "voided"}
    if any(i["status"] == "open" and i["due_on"] < inp["today"] for i in others):
        return hand_over("extension_denied")
    w.call("set_due_date", {"invoice_id": invoice["id"], "due_on": add_days(invoice["due_on"], policy["extension_days"])})
    return {"kind": kind, "action": "extended"}


app.family(
    name="dispute_triage", split="heldout_family", title="Triage a client's message about an invoice and resolve or escalate it",
    task=(
        "A client wrote about one of their open invoices. Decide what the message is mainly about, then act. Read "
        "duplicate_window_days and extension_days with get_policy; they differ between companies.\n"
        "- duplicate_charge (they say they were billed for the same thing twice): look at the client's other invoices. If "
        "another invoice of the same client has exactly the same amount, is not void, and was issued within "
        "duplicate_window_days days of this one (before or after; exactly duplicate_window_days apart counts), void this "
        "invoice. Otherwise escalate the invoice with reason 'dispute_unverified'.\n"
        "- asks_for_extension (they want more time to pay): if the client has any other invoice that is 'open' with a due_on "
        "before today, escalate the invoice with reason 'extension_denied'. Otherwise move this invoice's due date "
        "extension_days days later than its current due_on.\n"
        "- wrong_amount (they say the invoiced amount, rate, hours, discount or tax is wrong): escalate with reason 'wrong_amount'.\n"
        "- other (anything else): escalate with reason 'needs_review'.\n"
        "Take exactly one action. If the message is genuinely ambiguous (it could equally be two of these, or you cannot tell "
        "what it asks for), do not guess: escalate with reason 'needs_review' and report kind 'unclear'."
    ),
    needs=["get_invoice", "list_invoices", "get_policy", "void_invoice", "set_due_date", "escalate"],
    distractors=["mark_invoice_paid", "record_payment", "send_reminder", "set_fee_waiver"],
    input_schema=obj(invoice_id=S("The invoice the message is about"), message=S("The client's message, verbatim"), today=S("Today's date, YYYY-MM-DD")),
    output_schema=obj(kind=S("What the message is about, 'unclear' if it is ambiguous", DISPUTE_OPTIONS + ["unclear"]),
                      action=S("Action taken", ["voided", "extended", "escalated"])),
    gen=gen_dispute, solver=solve_dispute, questions={"kind": {"question": Q_DISPUTE, "type": "choice", "options": DISPUTE_OPTIONS, "text": "client message"}},
    skills=["judgment", "join", "policy", "escalate"],
    hard="A free-text judgment picks the branch, and two branches then need their own verification join over the client's other invoices (same amount within a date window; any other overdue open invoice) before a destructive write is allowed.",
)
