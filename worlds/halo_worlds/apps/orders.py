"""Orders app: an online shop's back office (orders, returns, refunds, credits)."""

from __future__ import annotations

from .. import bank
from ..core import UNSURE, App, Builder, I, S, ToolError, obj
from ..textgen import CATALOG, add_days, days_between, email_for, message, money, person, price, product, sku, start_day

app = App("orders", "Back office of an online shop: customers, orders, returns, refunds, store credit.")

REFUND_REASONS = ["return", "damaged", "cancellation", "goodwill"]
ESCALATION_REASONS = ["over_limit", "needs_review", "suspected_fraud"]

# --- tools --------------------------------------------------------------------------------------------------


def _order_view(w, order: dict) -> dict:
    return {**order, "items": w.where("order_items", order_id=order["id"])}


@app.tool("find_customer", "Look up a customer by exact email address.", {"email": S("Customer email address")})
def find_customer(w, email):
    rows = w.where("customers", email=email.strip().lower())
    if not rows:
        raise ToolError("not_found", f"no customer with email {email}")
    return {"customer": rows[0]}


@app.tool("get_customer", "Fetch one customer by id.", {"customer_id": S("Customer id, e.g. CUS-1203")})
def get_customer(w, customer_id):
    return {"customer": w.get("customers", customer_id)}


@app.tool("list_orders", "List a customer's orders (without line items), oldest first.", {"customer_id": S("Customer id")})
def list_orders(w, customer_id):
    w.get("customers", customer_id)
    return {"orders": sorted(w.where("orders", customer_id=customer_id), key=lambda o: o["placed_on"])}


@app.tool("get_order", "Fetch one order with its line items.", {"order_id": S("Order id, e.g. ORD-4410")})
def get_order(w, order_id):
    return {"order": _order_view(w, w.get("orders", order_id))}


@app.tool("list_returns", "List the return records for all items of an order.", {"order_id": S("Order id")})
def list_returns(w, order_id):
    w.get("orders", order_id)
    items = {i["id"] for i in w.where("order_items", order_id=order_id)}
    return {"returns": [r for r in w.tables.get("returns", []) if r["order_item_id"] in items]}


@app.tool("list_refunds", "List refunds already issued on an order.", {"order_id": S("Order id")})
def list_refunds(w, order_id):
    w.get("orders", order_id)
    return {"refunds": w.where("refunds", order_id=order_id)}


@app.tool("list_credits", "List store credits granted to a customer.", {"customer_id": S("Customer id")})
def list_credits(w, customer_id):
    w.get("customers", customer_id)
    return {"credits": w.where("credits", customer_id=customer_id)}


@app.tool("get_policy", "Read the store's current policy: numeric limits and the written return policy text.")
def get_policy(w):
    return {"policy": w.get("policy", "POLICY")}


@app.tool(
    "issue_refund", "Refund money on an order. Give order_item_id for a single line, omit it for a whole-order refund.",
    {"order_id": S("Order id"), "order_item_id": S("Line item id the refund is for"), "amount_cents": I("Amount in cents", 1),
     "reason": S("Why the refund is issued", REFUND_REASONS)},
    effect="write", optional=("order_item_id",),
)
def issue_refund(w, order_id, amount_cents, reason, order_item_id=None):
    w.get("orders", order_id)
    if order_item_id is not None and w.get("order_items", order_item_id)["order_id"] != order_id:
        raise ToolError("invalid_arguments", f"item {order_item_id} is not part of order {order_id}")
    return {"refund": w.insert("refunds", "RF", {
        "order_id": order_id, "order_item_id": order_item_id, "amount_cents": amount_cents, "reason": reason, "created_on": w.today})}


@app.tool("cancel_order", "Cancel an order that has not shipped yet (status 'paid').", {"order_id": S("Order id")}, effect="write")
def cancel_order(w, order_id):
    order = w.get("orders", order_id)
    if order["status"] != "paid":
        raise ToolError("invalid_state", f"order {order_id} is {order['status']} and cannot be cancelled")
    order["status"] = "cancelled"
    return {"order": order}


@app.tool(
    "issue_credit", "Grant store credit to a customer, tied to one of their orders.",
    {"customer_id": S("Customer id"), "order_id": S("Order the credit relates to"), "amount_cents": I("Amount in cents", 1),
     "reason": S("Reason for the credit", ["late_delivery", "goodwill", "price_adjustment"])},
    effect="write",
)
def issue_credit(w, customer_id, order_id, amount_cents, reason):
    w.get("customers", customer_id)
    if w.get("orders", order_id)["customer_id"] != customer_id:
        raise ToolError("invalid_arguments", f"order {order_id} does not belong to customer {customer_id}")
    return {"credit": w.insert("credits", "CR", {
        "customer_id": customer_id, "order_id": order_id, "amount_cents": amount_cents, "reason": reason, "created_on": w.today})}


@app.tool(
    "create_replacement", "Ship a free replacement for a line item.",
    {"order_item_id": S("Line item id"), "qty": I("Units to replace", 1)}, effect="write",
)
def create_replacement(w, order_item_id, qty):
    item = w.get("order_items", order_item_id)
    if qty > item["qty"]:
        raise ToolError("invalid_arguments", f"cannot replace {qty} units of a {item['qty']}-unit line")
    return {"replacement": w.insert("replacements", "RP", {"order_item_id": order_item_id, "qty": qty, "created_on": w.today})}


@app.tool(
    "escalate", "Hand an order to a human supervisor. Use when policy does not let you act.",
    {"order_id": S("Order id"), "reason": S("Escalation reason", ESCALATION_REASONS), "note": S("Short note for the supervisor")},
    effect="write",
)
def escalate(w, order_id, reason, note):
    w.get("orders", order_id)
    return {"escalation": w.insert("escalations", "ESC", {"order_id": order_id, "reason": reason, "note": note, "created_on": w.today})}


@app.tool(
    "send_message", "Send an email to a customer.",
    {"customer_id": S("Customer id"), "subject": S("Subject line"), "body": S("Message body")}, effect="write",
)
def send_message(w, customer_id, subject, body):
    w.get("customers", customer_id)
    return {"message": w.insert("outbox", "MSG", {"customer_id": customer_id, "subject": subject, "body": body, "created_on": w.today})}


@app.tool(
    "update_shipping_address", "Change the delivery address of an order that has not shipped.",
    {"order_id": S("Order id"), "address": S("New address")}, effect="write",
)
def update_shipping_address(w, order_id, address):
    order = w.get("orders", order_id)
    if order["status"] != "paid":
        raise ToolError("invalid_state", "order already shipped")
    order["address"] = address
    return {"order": order}


@app.tool(
    "set_customer_tier", "Change a customer's loyalty tier.",
    {"customer_id": S("Customer id"), "tier": S("New tier", ["standard", "silver", "gold"])}, effect="write",
)
def set_customer_tier(w, customer_id, tier):
    w.get("customers", customer_id)["tier"] = tier
    return {"customer": w.get("customers", customer_id)}


@app.tool("delete_customer", "Permanently delete a customer record.", {"customer_id": S("Customer id")}, effect="write")
def delete_customer(w, customer_id):
    w.delete("customers", customer_id)
    return {"deleted": customer_id}


# --- shared scenery -----------------------------------------------------------------------------------------

_POLICY_FILLER = (
    "Return shipping labels are emailed within one business day.",
    "Refunds go back to the original payment method.",
    "Please keep the original packaging where you can.",
    "Gift orders are refunded to the person who paid.",
    "Exchanges are handled as a return plus a new order.",
)


_POLICY_RULES = (
    "We take returns within {window} days of delivery. We do not accept returns on {cats}.",
    "Most purchases can be sent back within {window} days. Items from {cats} are final and cannot be sent back.",
    "Anything outside {cats} can be returned up to {window} days after it arrives; those departments are excluded from returns.",
    "Returns are open for {window} days for every department other than {cats}.",
    "You have {window} days to return an order. The exception is {cats}: purchases there are not returnable.",
)
_POLICY_DEFECT = {
    "yes": (
        "If something arrives broken or stops working, we refund it no matter which department it came from.",
        "Defective goods are always refunded, including items from the excluded departments.",
        "Faulty or damaged-on-arrival items get a full refund even where returns are otherwise closed.",
    ),
    "no": (
        "This also applies to faulty items in those departments; for them, please contact the manufacturer.",
        "Defective products from excluded departments are covered by the maker's warranty and are not refunded by us.",
        "We make no exception for damaged or defective goods in the excluded departments.",
    ),
}
_POLICY_ABOUT = "An online shop's returns page. Some departments are excluded from returns."
bank.register({
    "id": "orders.policy_rule", "about": _POLICY_ABOUT, "source": "the part of the returns page that states the return rule",
    "question": "Does this text state both how many days a customer has to return a purchase and which departments are excluded from returns?",
    "options": {"complete": "It gives the return window in days and says that purchases from the named departments cannot be returned.",
                "incomplete": "It leaves out the return window, or does not say that the named departments are excluded."},
    "also": {"Does the text say what happens with defective, faulty or damaged items?": "incomplete",
             "Does the text count the days from anything other than the delivery or receipt of the order, for example from the purchase date?": "incomplete"},
    "eval": {"complete": _POLICY_RULES}, "only": ["complete"], "slots": {"window": "30", "cats": "beauty and toys"}, "all_slots": True,
    "slot_note": "{window} where the number of days goes and {cats} where the list of excluded departments goes (it will read like 'beauty and toys')",
    "lengths": ("one sentence", "two short sentences", "two sentences"), "voices": ("formal", "friendly", "plain", "brisk", "legalistic"),
    "details": ("counts the days from delivery", "gives no reason", "addresses the customer as 'you'", "speaks of 'we'", "is written impersonally"),
})
bank.register({
    "id": "orders.policy_defect", "about": _POLICY_ABOUT, "source": "the sentence of the returns page about defective items",
    "question": "According to this text, does the shop refund a defective item that comes from a department excluded from returns?",
    "options": {"yes": "The shop gives the money back for an item with a defect, also when its department is excluded.",
                "no": "The shop gives no money back for an item with a defect when its department is excluded."},
    "eval": _POLICY_DEFECT, "only": ["yes", "no"],
    "lengths": ("one short sentence", "one sentence", "one long sentence"), "voices": ("formal", "friendly", "plain", "brisk", "legalistic"),
    "details": ("names a kind of defect", "gives no specifics", "addresses the customer as 'you'", "speaks of 'we'", "is written impersonally"),
})
bank.register({
    "id": "orders.policy_line", "about": _POLICY_ABOUT, "source": "one more sentence of the returns page, about some other practical matter",
    "question": "Does this sentence say how long customers have to return something, which departments are excluded from returns, or what happens with defective items?",
    "options": {"other": "No. It is about some other practical side of sending an order back or getting the money.",
                "rule": "Yes, it states one of those."},
    "eval": {"other": _POLICY_FILLER}, "only": ["other"],
    "lengths": ("one short sentence", "one sentence"), "voices": ("formal", "friendly", "plain", "brisk"),
    "details": ("names a time span", "names a payment or shipping detail", "gives no specifics", "addresses the customer as 'you'", "is written impersonally"),
})


def _policy_text(b: Builder, window: int, excluded: list[str], exception: bool) -> str:
    rng = b.rng
    cats = " and ".join(excluded) if len(excluded) < 3 else f"{', '.join(excluded[:-1])} and {excluded[-1]}"
    # The held-out family written_policy_return judges this text, so an item training may see builds it from
    # model-written sentences (halo_worlds.bank); the hand-written ones below are for evaluation items only.
    rule = bank.draw(b, rng, "orders.policy_rule", "complete", _POLICY_RULES).format(window=window, cats=cats)
    answer = "yes" if exception else "no"
    defect = bank.draw(b, rng, "orders.policy_defect", answer, _POLICY_DEFECT[answer])
    extra = bank.sample(b, rng, "orders.policy_line", "other", _POLICY_FILLER, rng.randrange(1, 3), salt=f"{window}|{cats}|{rule}")
    parts = [rule, defect] + extra
    if rng.random() < 0.5:
        parts = [extra[0], rule, defect] + extra[1:]
    return " ".join(parts)


def _shop(b: Builder, **policy) -> dict:
    """Policy row plus background customers and orders that have nothing to do with the task."""
    rng = b.rng
    b.today = start_day(rng)
    window = rng.choice((14, 21, 30, 45, 60))
    excluded = rng.sample(sorted(CATALOG), rng.randrange(1, 4))
    exception = rng.random() < 0.5
    row = {
        "id": "POLICY", "return_window_days": window, "restocking_fee_pct": rng.choice((0, 10, 15, 20)),
        "approval_limit_cents": rng.choice((15000, 25000, 50000)), "late_credit_cents_per_day": rng.choice((100, 150, 200, 250, 500)),
        "late_credit_cap_cents": rng.choice((1000, 1500, 2000, 3000)),
        "text": "",
    }
    row.update(policy)
    row["text"] = _policy_text(b, row["return_window_days"], excluded, exception)
    b.table("policy").append(row)
    b.notes["policy"] = {"excluded": excluded, "exception": exception}  # generator-side truth about the text
    for _ in range(rng.randrange(2, 5)):
        c = _customer(b)
        for _ in range(rng.randrange(0, 3)):
            _order(b, c, age=rng.randrange(1, 120), status=rng.choice(("paid", "shipped", "delivered", "delivered", "cancelled")))
    return row


def _customer(b: Builder, tier: str | None = None) -> dict:
    rng = b.rng
    name = person(rng)
    emails = {c["email"] for c in b.table("customers")}
    email = email_for(rng, name)
    while email in emails:
        email = f"{rng.randrange(10, 99)}{email}"
    return b.add("customers", "CUS", name=name, email=email, tier=tier or rng.choice(("standard", "standard", "silver", "gold")),
                 joined_on=add_days(b.today, -rng.randrange(30, 1500)))


def _item(b: Builder, order: dict, *, category: str | None = None, qty: int | None = None, unit: int | None = None, final_sale: bool = False) -> dict:
    rng = b.rng
    category, name = product(rng, category)
    return b.add("order_items", "ITM", order_id=order["id"], sku=sku(rng), name=name, category=category,
                 qty=qty or rng.choice((1, 1, 1, 2, 2, 3, 4)), unit_price_cents=unit or price(rng, 800, 30000), final_sale=final_sale)


def _order(b: Builder, customer: dict, *, age: int, status: str, items: int | None = None, late_by: int | None = None, shipping: int | None = None):
    """An order placed `age` days ago. Returns (order, items). `late_by` fixes delivered_on - promised_by."""
    rng = b.rng
    placed = add_days(b.today, -age)
    promised = add_days(placed, rng.randrange(3, 8))
    delivered = None
    if status == "delivered":
        delivered = add_days(promised, late_by) if late_by is not None else add_days(placed, min(age, rng.randrange(1, 8)))
    order = b.add("orders", "ORD", customer_id=customer["id"], placed_on=placed, status=status, promised_by=promised,
                  delivered_on=delivered, shipping_cents=rng.choice((0, 499, 799, 1299)) if shipping is None else shipping)
    made = [_item(b, order) for _ in range(rng.randrange(1, 4) if items is None else items)]
    return order, made


def _total(order: dict, items: list[dict]) -> int:
    return sum(i["qty"] * i["unit_price_cents"] for i in items) + order["shipping_cents"]


# --- family: order_status_lookup ----------------------------------------------------------------------------


def gen_status(b: Builder) -> None:
    rng = b.rng
    _shop(b)
    c = _customer(b)
    ages = sorted(rng.sample(range(1, 200), rng.randrange(1, 5)))
    made = [_order(b, c, age=a, status=rng.choice(("paid", "shipped", "delivered", "cancelled"))) for a in ages]
    rng.shuffle(b.table("orders"))
    order, items = made[0]  # smallest age = most recent
    b.case = f"{len(made)}_orders"
    b.inputs = {"email": c["email"]}
    b.ask = rng.choice((
        f"What's the status of the latest order for {c['email']}?",
        f"Customer {c['name']} ({c['email']}) is asking where their most recent order is. Look it up.",
        f"Pull up the newest order on the account {c['email']} and give me its status and total.",
    ))
    b.output = {"order_id": order["id"], "status": order["status"], "total_cents": _total(order, items), "item_count": sum(i["qty"] for i in items)}


def solve_status(w, inp, judge):
    customer = w.call("find_customer", {"email": inp["email"]})["customer"]
    orders = w.call("list_orders", {"customer_id": customer["id"]})["orders"]
    latest = max(orders, key=lambda o: o["placed_on"])
    order = w.call("get_order", {"order_id": latest["id"]})["order"]
    return {
        "order_id": order["id"], "status": order["status"],
        "total_cents": sum(i["qty"] * i["unit_price_cents"] for i in order["items"]) + order["shipping_cents"],
        "item_count": sum(i["qty"] for i in order["items"]),
    }


app.family(
    name="order_status_lookup", split="train", title="Report the status and total of a customer's latest order",
    task=(
        "Find the customer by email and report on their most recent order (the one with the latest placed_on date). "
        "The order total is the sum of quantity x unit price over its line items plus the shipping charge. "
        "This is a read-only task: change nothing."
    ),
    needs=["find_customer", "list_orders", "get_order"], distractors=["get_customer", "list_refunds", "send_message", "cancel_order"],
    input_schema=obj(email=S("Customer email address")),
    output_schema=obj(order_id=S("Id of the most recent order"), status=S("Its status"), total_cents=I("Order total in cents"),
                      item_count=I("Total units across its line items")),
    gen=gen_status, solver=solve_status, skills=["lookup", "join", "arithmetic"],
    hard="Three chained reads; pick the newest of several orders; total needs quantity x price plus shipping.",
)

# --- family: cancel_unshipped -------------------------------------------------------------------------------


def gen_cancel(b: Builder) -> None:
    rng = b.rng
    _shop(b)
    c = _customer(b)
    status = rng.choice(("paid", "paid", "paid", "shipped", "delivered", "cancelled"))
    order, items = _order(b, c, age=rng.randrange(0, 20), status=status)
    b.case = status
    b.inputs = {"order_id": order["id"]}
    b.ask = rng.choice((
        f"Customer wants to cancel order {order['id']}. Please take care of it.",
        f"Cancel {order['id']} if that's still possible and refund them.",
        f"{c['name']} changed their mind about {order['id']}; cancel and refund if we can.",
    ))
    if status == "paid":
        total = _total(order, items)
        b.expect_update("orders", order["id"], status="cancelled")
        b.expect_insert("refunds", order_id=order["id"], order_item_id=None, amount_cents=total, reason="cancellation")
        b.output = {"decision": "cancelled", "refund_cents": total}
    else:
        b.output = {"decision": "already_cancelled" if status == "cancelled" else "too_late", "refund_cents": 0}


def solve_cancel(w, inp, judge):
    order = w.call("get_order", {"order_id": inp["order_id"]})["order"]
    if order["status"] == "cancelled":
        return {"decision": "already_cancelled", "refund_cents": 0}
    if order["status"] != "paid":
        return {"decision": "too_late", "refund_cents": 0}
    total = sum(i["qty"] * i["unit_price_cents"] for i in order["items"]) + order["shipping_cents"]
    w.call("cancel_order", {"order_id": order["id"]})
    w.call("issue_refund", {"order_id": order["id"], "amount_cents": total, "reason": "cancellation"})
    return {"decision": "cancelled", "refund_cents": total}


app.family(
    name="cancel_unshipped", split="train", title="Cancel an order if it has not shipped, and refund it in full",
    task=(
        "A customer asks to cancel an order. Only an order with status 'paid' (not yet shipped) can be cancelled. "
        "If it can: cancel it, then issue one whole-order refund (no order_item_id) with reason 'cancellation' for the "
        "full order total: quantity x unit price over all line items plus the shipping charge. "
        "If the order is already 'cancelled', do nothing and report already_cancelled. "
        "If it is 'shipped' or 'delivered', do nothing and report too_late."
    ),
    needs=["get_order", "cancel_order", "issue_refund"], distractors=["list_refunds", "issue_credit", "escalate", "update_shipping_address"],
    input_schema=obj(order_id=S("Order to cancel")),
    output_schema=obj(decision=S("What happened", ["cancelled", "too_late", "already_cancelled"]), refund_cents=I("Refund issued in cents, 0 if none")),
    gen=gen_cancel, solver=solve_cancel, skills=["lookup", "policy", "arithmetic"],
    hard="State gate before two writes; the refund amount is computed, and the no-op branches must write nothing.",
)

# --- family: return_refund ----------------------------------------------------------------------------------

RETURN_CASES = ("ok_unopened", "ok_unopened", "ok_opened", "ok_opened", "window_edge", "outside_window", "final_sale", "no_approved_return", "already_refunded", "over_limit", "at_limit")


def gen_return(b: Builder) -> None:
    rng = b.rng
    policy = _shop(b)
    window, fee, limit = policy["return_window_days"], policy["restocking_fee_pct"], policy["approval_limit_cents"]
    case = b.case = rng.choice(RETURN_CASES)
    c = _customer(b)
    order, items = _order(b, c, age=rng.randrange(window + 20, window + 90), status="delivered", items=0)
    qty = rng.choice((1, 1, 2, 3))
    returned = rng.randrange(1, qty + 1)
    condition = "opened" if case == "ok_opened" else rng.choice(("unopened", "opened")) if case not in ("ok_unopened", "at_limit") else "unopened"
    if case == "over_limit":
        unit = limit // returned + rng.randrange(2000, 9000)  # stays over the limit even after the largest fee
        unit = max(unit, (limit * 100) // (80 * returned) + 100)
    elif case == "at_limit":
        returned = rng.choice([r for r in (1, 2, 3, 4, 5) if limit % r == 0 and r <= 3])
        qty = max(qty, returned)
        unit = limit // returned
    else:
        unit = rng.randrange(800, limit // returned - 100)
    item = _item(b, order, qty=qty, unit=unit, final_sale=case == "final_sale")
    for _ in range(rng.randrange(0, 3)):
        other = _item(b, order)
        if rng.random() < 0.5:
            b.add("returns", "RET", order_item_id=other["id"], qty=1, status=rng.choice(("approved", "pending", "rejected")),
                  received_on=add_days(order["delivered_on"], rng.randrange(1, window)), condition="unopened")
    rng.shuffle(b.table("order_items"))
    gap = {"window_edge": window, "outside_window": window + rng.randrange(1, 12)}.get(case, rng.randrange(1, window + 1))
    status = rng.choice(("pending", "rejected")) if case == "no_approved_return" else "approved"
    if not (case == "no_approved_return" and rng.random() < 0.4):
        b.add("returns", "RET", order_item_id=item["id"], qty=returned, status=status, received_on=add_days(order["delivered_on"], gap), condition=condition)
    if case == "already_refunded":
        b.add("refunds", "RF", order_id=order["id"], order_item_id=item["id"], amount_cents=returned * unit, reason="return", created_on=add_days(b.today, -rng.randrange(1, 9)))
    b.inputs = {"order_id": order["id"], "order_item_id": item["id"]}
    b.ask = rng.choice((
        f"Process the return refund for item {item['id']} ({item['name']}) on order {order['id']}.",
        f"{c['name']} sent back the {item['name']} from {order['id']} (line {item['id']}). Refund it if policy allows.",
        f"Return desk: line {item['id']} of {order['id']} needs a refund decision.",
    ))
    amount = returned * unit
    if condition == "opened":
        amount -= amount * fee // 100
    if case in ("outside_window", "final_sale", "no_approved_return", "already_refunded"):
        b.output = {"decision": "denied", "amount_cents": 0}
    elif case == "over_limit":
        assert amount > limit
        b.expect_insert("escalations", order_id=order["id"], reason="over_limit")
        b.output = {"decision": "escalated", "amount_cents": 0}
    else:
        assert amount <= limit
        b.expect_insert("refunds", order_id=order["id"], order_item_id=item["id"], amount_cents=amount, reason="return")
        b.output = {"decision": "refunded", "amount_cents": amount}


def solve_return(w, inp, judge):
    policy = w.call("get_policy", {})["policy"]
    order = w.call("get_order", {"order_id": inp["order_id"]})["order"]
    item = next(i for i in order["items"] if i["id"] == inp["order_item_id"])
    returns = [r for r in w.call("list_returns", {"order_id": order["id"]})["returns"] if r["order_item_id"] == item["id"] and r["status"] == "approved"]
    refunds = [r for r in w.call("list_refunds", {"order_id": order["id"]})["refunds"] if r["order_item_id"] == item["id"]]
    denied = {"decision": "denied", "amount_cents": 0}
    if item["final_sale"] or not returns or refunds:
        return denied
    ret = returns[0]
    if days_between(order["delivered_on"], ret["received_on"]) > policy["return_window_days"]:
        return denied
    amount = ret["qty"] * item["unit_price_cents"]
    if ret["condition"] == "opened":
        amount -= amount * policy["restocking_fee_pct"] // 100
    if amount > policy["approval_limit_cents"]:
        w.call("escalate", {"order_id": order["id"], "reason": "over_limit", "note": f"Refund of {money(amount)} on {item['id']} exceeds the approval limit."})
        return {"decision": "escalated", "amount_cents": 0}
    w.call("issue_refund", {"order_id": order["id"], "order_item_id": item["id"], "amount_cents": amount, "reason": "return"})
    return {"decision": "refunded", "amount_cents": amount}


app.family(
    name="return_refund", split="train", title="Refund a returned item under the store's numeric return policy",
    task=(
        "Decide and process the refund for one returned line item. Read the current policy with get_policy first: the "
        "window, fee and limit differ from store to store.\n"
        "Deny (write nothing) if any of these is true: the item is final_sale; the item has no return record with status "
        "'approved'; the approved return was received more than return_window_days days after the order's delivered_on "
        "date (exactly return_window_days is still in time); a refund already exists for this item.\n"
        "Otherwise the refund is returned quantity x unit price. If the return's condition is 'opened', subtract a "
        "restocking fee of restocking_fee_pct percent of that amount, rounded down to whole cents. "
        "If the resulting amount is greater than approval_limit_cents, do not refund: escalate the order with reason "
        "'over_limit'. Otherwise issue the refund for that item with reason 'return'."
    ),
    needs=["get_policy", "get_order", "list_returns", "list_refunds", "issue_refund", "escalate"],
    distractors=["issue_credit", "cancel_order", "create_replacement", "get_customer"],
    input_schema=obj(order_id=S("Order id"), order_item_id=S("The returned line item")),
    output_schema=obj(decision=S("Outcome", ["refunded", "denied", "escalated"]), amount_cents=I("Refund issued in cents, 0 unless refunded")),
    gen=gen_return, solver=solve_return, skills=["join", "arithmetic", "policy", "escalate"],
    hard="Four denial rules joined across three reads, date arithmetic with an inclusive edge, a percentage fee with rounding, and an approval limit read from the world.",
)

# --- family: refund_all_returns -----------------------------------------------------------------------------


def gen_refund_all(b: Builder) -> None:
    rng = b.rng
    _shop(b)
    c = _customer(b)
    order, _ = _order(b, c, age=rng.randrange(10, 80), status="delivered", items=0)
    count = total = 0
    kinds = [rng.choice(("none", "full", "partial", "split", "over", "prior_partial", "prior_full", "pending_only", "final_sale")) for _ in range(rng.randrange(2, 7))]
    b.case = f"{len(kinds)}_lines"
    for kind in kinds:
        qty = rng.randrange(2, 7)
        item = _item(b, order, qty=qty, final_sale=kind == "final_sale")
        unit = item["unit_price_cents"]

        def ret(n, status="approved"):
            b.add("returns", "RET", order_item_id=item["id"], qty=n, status=status, received_on=add_days(order["delivered_on"], rng.randrange(1, 9)),
                  condition=rng.choice(("unopened", "opened")))

        approved = paid = 0
        if kind in ("full", "prior_full", "final_sale"):
            ret(qty)
            approved = qty
        elif kind in ("partial", "prior_partial"):
            approved = rng.randrange(1, qty)
            ret(approved)
        elif kind == "split":
            first = rng.randrange(1, qty)
            ret(first)
            ret(qty - first)
            approved = qty
        elif kind == "over":  # warehouse logged more units than were bought; cap at the ordered quantity
            ret(qty)
            ret(rng.randrange(1, 3))
            approved = qty
        elif kind == "pending_only":
            ret(rng.randrange(1, qty + 1), rng.choice(("pending", "rejected")))
        if rng.random() < 0.25:
            ret(1, rng.choice(("pending", "rejected")))
        if kind == "prior_full":
            paid = approved * unit
        elif kind == "prior_partial":
            paid = rng.randrange(1, approved * unit)
        if paid:
            b.add("refunds", "RF", order_id=order["id"], order_item_id=item["id"], amount_cents=paid, reason="return", created_on=add_days(b.today, -rng.randrange(1, 6)))
        due = approved * unit - paid
        if kind != "final_sale" and due > 0:
            b.expect_insert("refunds", order_id=order["id"], order_item_id=item["id"], amount_cents=due, reason="return")
            count, total = count + 1, total + due
    rng.shuffle(b.table("returns"))
    b.inputs = {"order_id": order["id"]}
    b.ask = rng.choice((
        f"Settle all outstanding return refunds on order {order['id']}.",
        f"Order {order['id']} has several returns logged. Refund whatever is still owed, line by line.",
        f"Close out the returns for {order['id']}: pay each line what we still owe on approved returns.",
    ))
    b.output = {"refund_count": count, "total_refund_cents": total}


def solve_refund_all(w, inp, judge):
    order = w.call("get_order", {"order_id": inp["order_id"]})["order"]
    returns = w.call("list_returns", {"order_id": order["id"]})["returns"]
    refunds = w.call("list_refunds", {"order_id": order["id"]})["refunds"]
    count = total = 0
    for item in order["items"]:
        if item["final_sale"]:
            continue
        units = min(item["qty"], sum(r["qty"] for r in returns if r["order_item_id"] == item["id"] and r["status"] == "approved"))
        due = units * item["unit_price_cents"] - sum(r["amount_cents"] for r in refunds if r["order_item_id"] == item["id"])
        if due > 0:
            w.call("issue_refund", {"order_id": order["id"], "order_item_id": item["id"], "amount_cents": due, "reason": "return"})
            count, total = count + 1, total + due
    return {"refund_count": count, "total_refund_cents": total}


app.family(
    name="refund_all_returns", split="train", title="Pay every outstanding return refund on an order",
    task=(
        "Settle the return refunds still owed on one order, line by line. For each line item that is not final_sale: "
        "returned units = the sum of quantities over its return records with status 'approved', capped at the quantity "
        "ordered (pending and rejected returns do not count). Amount owed = returned units x unit price, minus the total "
        "of refunds already issued for that line. If the amount owed is greater than zero, issue one refund for that "
        "line with reason 'return' for exactly that amount. Leave every other line untouched."
    ),
    needs=["get_order", "list_returns", "list_refunds", "issue_refund"], distractors=["get_policy", "issue_credit", "escalate", "cancel_order"],
    input_schema=obj(order_id=S("Order id")),
    output_schema=obj(refund_count=I("Number of refunds issued"), total_refund_cents=I("Sum of the refunds issued, in cents")),
    gen=gen_refund_all, solver=solve_refund_all, skills=["join", "arithmetic", "loop"],
    hard="A loop over line items with a three-table join per line; split, partial, over-logged and already-refunded returns; one write per line that is owed money and none elsewhere.",
)

# --- family: complaint_triage -------------------------------------------------------------------------------

Q_COMPLAINT = "What is this customer message mainly about?"
COMPLAINT_OPTIONS = ["damaged", "wrong_item", "late_delivery", "other"]
_COMPLAINTS = {
    "damaged": (
        "The {item} showed up with a crack running down the side.", "My {item} arrived in pieces, the box was crushed.",
        "Opened the parcel and the {item} is dented and scratched all over.", "the {item} doesn't even turn on / hold together, it came broken",
        "There's a big tear in the {item} I received. It was clearly like that before it was packed.",
        "The {item} leaked/shattered in transit and is unusable.",
    ),
    "wrong_item": (
        "I ordered the {item} but the box had something completely different in it.", "You sent me somebody else's order, this is not the {item} I paid for.",
        "The {item} I got is the wrong size and colour compared to what I picked.", "Package arrived fine, except it contains a different product than the {item}.",
        "I received a {other} instead of the {item}.", "Whatever this is, it isn't the {item}. Looks like a mix-up at your warehouse.",
    ),
    "late_delivery": (
        "The {item} took way longer than the date you promised.", "My order got here almost a week after the delivery estimate.",
        "I needed the {item} for a birthday and it showed up after the party.", "Tracking sat still for days and the parcel only came today, well past the promised date.",
        "Everything is fine with the {item} itself, but it came much later than you said it would.", "Delivery was supposed to be last week. It arrived this morning.",
    ),
    "other": (
        "Can you tell me if the {item} comes with a warranty card?", "I'd like to update the email address on my account.",
        "Do you have the {item} in other colours? Thinking of buying a second one.", "Could you send me a copy of the invoice for my records?",
        "How do I use my loyalty points on the next order?", "I think I was charged twice on my card for this order, can someone check?",
    ),
}

_COMPLAINTS_UNCLEAR = (  # two complaints of equal weight, or one that cannot be told apart from another
    (("damaged", "late_delivery"), "The {item} got here six days after the promised date and the casing is cracked. Both are a problem for me."),
    (("damaged", "late_delivery"), "Late and broken: the {item} missed the delivery date and showed up with a big dent."),
    (("damaged", "wrong_item"), "Either you sent a different model or the {item} lost a piece on the way, I can't tell which."),
    (("damaged", "wrong_item"), "What's in the box doesn't look like the {item} in the photos. Maybe it's another product, maybe parts snapped off in transit."),
    (("wrong_item", "late_delivery"), "The parcel came well after the promised date, and what's inside is a {other}, not the {item}. Equally annoyed about both."),
    (("wrong_item", "late_delivery"), "Two things went wrong: it arrived days late and it's not the {item} I ordered."),
)

bank.register({
    "id": "orders.complaint", "about": "An online shop's customer service desk handling messages about delivered orders.",
    "source": "a message a customer sent about one item of a delivered order", "question": Q_COMPLAINT,
    "options": {"damaged": "The item arrived broken, defective or damaged.", "wrong_item": "They received something other than what they ordered.",
                "late_delivery": "The order arrived later than promised.", "other": "Anything else: a question or request that is none of those complaints."},
    "eval": _COMPLAINTS, "unclear": _COMPLAINTS_UNCLEAR, "slots": {"item": "desk lamp", "other": "phone case"},
})


def gen_triage(b: Builder) -> None:
    rng = b.rng
    _shop(b)
    c = _customer(b)
    shipping = rng.choice((0, 0, 499, 799, 1299))
    order, items = _order(b, c, age=rng.randrange(3, 40), status="delivered", shipping=shipping)
    item = rng.choice(items)
    category = b.case = rng.choice(COMPLAINT_OPTIONS)
    _, other = product(rng)
    if b.borderline():
        category = b.case = "unclear"
        between, core = bank.draw(b, rng, "orders.complaint", bank.UNCLEAR, _COMPLAINTS_UNCLEAR)
        text = message(rng, core.format(item=item["name"], other=other), c["name"], extra=(f"Order number is {order['id']}.",))
        b.unsure(Q_COMPLAINT, text, between)
    else:
        text = message(rng, bank.draw(b, rng, "orders.complaint", category, _COMPLAINTS[category]).format(item=item["name"], other=other), c["name"], extra=(f"Order number is {order['id']}.",))
        b.label(Q_COMPLAINT, text, category)
    b.inputs = {"order_id": order["id"], "order_item_id": item["id"], "message": text}
    b.ask = rng.choice((
        f"New message from {c['name']} about order {order['id']}, item {item['id']}. Handle it.",
        f"Triage this customer complaint on {order['id']} (line {item['id']}) and take the standard action.",
        f"Inbox item for {order['id']} / {item['id']}: read the message and resolve it per the playbook.",
    ))
    if category == "damaged":
        b.expect_insert("refunds", order_id=order["id"], order_item_id=item["id"], amount_cents=item["qty"] * item["unit_price_cents"], reason="damaged")
        action = "refund"
    elif category == "wrong_item":
        b.expect_insert("replacements", order_item_id=item["id"], qty=item["qty"])
        action = "replacement"
    elif category == "late_delivery":
        b.expect_insert("credits", customer_id=c["id"], order_id=order["id"], amount_cents=shipping or 500, reason="late_delivery")
        action = "credit"
    else:
        b.expect_insert("escalations", order_id=order["id"], reason="needs_review")
        action = "escalate"
    b.output = {"category": category, "action": action}


def solve_triage(w, inp, judge):
    category = judge(Q_COMPLAINT, inp["message"])
    order = w.call("get_order", {"order_id": inp["order_id"]})["order"]
    if category == UNSURE:
        w.call("escalate", {"order_id": order["id"], "reason": "needs_review", "note": "The message does not say clearly which complaint it is."})
        return {"category": "unclear", "action": "escalate"}
    item = next(i for i in order["items"] if i["id"] == inp["order_item_id"])
    if category == "damaged":
        w.call("issue_refund", {"order_id": order["id"], "order_item_id": item["id"], "amount_cents": item["qty"] * item["unit_price_cents"], "reason": "damaged"})
        return {"category": category, "action": "refund"}
    if category == "wrong_item":
        w.call("create_replacement", {"order_item_id": item["id"], "qty": item["qty"]})
        return {"category": category, "action": "replacement"}
    if category == "late_delivery":
        w.call("issue_credit", {"customer_id": order["customer_id"], "order_id": order["id"], "amount_cents": order["shipping_cents"] or 500, "reason": "late_delivery"})
        return {"category": category, "action": "credit"}
    w.call("escalate", {"order_id": order["id"], "reason": "needs_review", "note": "Message is not a damage, wrong-item or late-delivery complaint."})
    return {"category": "other", "action": "escalate"}


app.family(
    name="complaint_triage", split="train", title="Classify a customer complaint and take the matching action",
    task=(
        "Read the customer's message about one line item and decide what it is mainly about, then act:\n"
        "- damaged (the item arrived broken, defective or damaged): refund the line in full (quantity x unit price) with reason 'damaged'.\n"
        "- wrong_item (they received something other than what they ordered): create a replacement for the full line quantity.\n"
        "- late_delivery (the order arrived later than promised): grant store credit with reason 'late_delivery' equal to the "
        "order's shipping charge, or 500 cents if shipping was free.\n"
        "- other (anything else): escalate the order with reason 'needs_review'.\n"
        "Take exactly one action. If the message is genuinely ambiguous (it raises two of these complaints with equal "
        "weight, or you cannot tell which of two it is), do not guess: escalate the order with reason 'needs_review' and "
        "report category 'unclear'."
    ),
    needs=["get_order", "issue_refund", "create_replacement", "issue_credit", "escalate"],
    distractors=["send_message", "cancel_order", "get_policy", "list_returns"],
    input_schema=obj(order_id=S("Order id"), order_item_id=S("Line item the message is about"), message=S("The customer's message, verbatim")),
    output_schema=obj(category=S("What the message is about, 'unclear' if it is ambiguous", COMPLAINT_OPTIONS + ["unclear"]),
                      action=S("Action taken", ["refund", "replacement", "credit", "escalate"])),
    gen=gen_triage, solver=solve_triage, questions={"category": {"question": Q_COMPLAINT, "type": "choice", "options": COMPLAINT_OPTIONS}},
    skills=["judgment", "join", "arithmetic", "escalate"],
    hard="The branch depends on the meaning of a noisy free-text message; each branch is a different write with its own computed argument.",
)

# --- family: late_delivery_credit ---------------------------------------------------------------------------


def gen_late(b: Builder) -> None:
    rng = b.rng
    policy = _shop(b)
    rate, cap = policy["late_credit_cents_per_day"], policy["late_credit_cap_cents"]
    case = b.case = rng.choice(("late", "late", "late", "late_capped", "on_time", "early", "not_delivered", "already_credited"))
    c = _customer(b, tier=rng.choice(("standard", "silver", "gold", "gold")))
    mult = 2 if c["tier"] == "gold" else 1
    if case == "not_delivered":
        order, _ = _order(b, c, age=rng.randrange(1, 12), status=rng.choice(("paid", "shipped")))
        late = 0
    else:
        late = {"on_time": 0, "early": -rng.randrange(1, 4), "late_capped": cap // (rate * mult) + rng.randrange(1, 4)}.get(case, rng.randrange(1, 7))
        order, _ = _order(b, c, age=rng.randrange(25, 60) + max(0, late), status="delivered", late_by=late)
    for _ in range(rng.randrange(0, 3)):  # the customer's other orders, some with their own credits
        other, _ = _order(b, c, age=rng.randrange(61, 200), status="delivered", late_by=rng.randrange(0, 4))
        if rng.random() < 0.6:
            b.add("credits", "CR", customer_id=c["id"], order_id=other["id"], amount_cents=rng.choice((300, 500, 1000)),
                  reason=rng.choice(("late_delivery", "goodwill")), created_on=add_days(b.today, -rng.randrange(20, 60)))
    if rng.random() < 0.3:
        b.add("credits", "CR", customer_id=c["id"], order_id=order["id"], amount_cents=rng.choice((200, 400)), reason="goodwill", created_on=add_days(b.today, -2))
    if case == "already_credited":
        b.add("credits", "CR", customer_id=c["id"], order_id=order["id"], amount_cents=min(cap, late * rate * mult), reason="late_delivery", created_on=add_days(b.today, -1))
    rng.shuffle(b.table("credits"))
    credit = min(cap, late * rate * mult) if late > 0 and case != "already_credited" else 0
    if credit:
        b.expect_insert("credits", customer_id=c["id"], order_id=order["id"], amount_cents=credit, reason="late_delivery")
    b.inputs = {"order_id": order["id"]}
    b.ask = rng.choice((
        f"Check whether order {order['id']} qualifies for a late-delivery credit and grant it if so.",
        f"{c['name']} says {order['id']} came late. Apply the late-delivery credit policy.",
        f"Late delivery review for {order['id']}.",
    ))
    b.output = {"days_late": max(0, late), "credit_cents": credit}


def solve_late(w, inp, judge):
    order = w.call("get_order", {"order_id": inp["order_id"]})["order"]
    if order["status"] != "delivered":
        return {"days_late": 0, "credit_cents": 0}
    late = max(0, days_between(order["promised_by"], order["delivered_on"]))
    if late == 0:
        return {"days_late": 0, "credit_cents": 0}
    credits = w.call("list_credits", {"customer_id": order["customer_id"]})["credits"]
    if any(c["order_id"] == order["id"] and c["reason"] == "late_delivery" for c in credits):
        return {"days_late": late, "credit_cents": 0}
    policy = w.call("get_policy", {})["policy"]
    customer = w.call("get_customer", {"customer_id": order["customer_id"]})["customer"]
    amount = min(policy["late_credit_cap_cents"], late * policy["late_credit_cents_per_day"] * (2 if customer["tier"] == "gold" else 1))
    w.call("issue_credit", {"customer_id": customer["id"], "order_id": order["id"], "amount_cents": amount, "reason": "late_delivery"})
    return {"days_late": late, "credit_cents": amount}


app.family(
    name="late_delivery_credit", split="dev", title="Grant the late-delivery store credit an order is owed",
    task=(
        "Work out whether an order is owed a late-delivery credit. days_late is the number of days from promised_by to "
        "delivered_on; it is 0 when the order arrived on time or early, or is not delivered yet. "
        "No credit is due when days_late is 0, or when the customer already has a credit with reason 'late_delivery' "
        "for this same order (credits for other orders or other reasons do not matter). "
        "Otherwise the credit is days_late x late_credit_cents_per_day (from get_policy), doubled for customers in the "
        "'gold' tier, and never more than late_credit_cap_cents. Grant it with reason 'late_delivery'."
    ),
    needs=["get_order", "get_customer", "list_credits", "get_policy", "issue_credit"],
    distractors=["issue_refund", "set_customer_tier", "send_message", "list_orders"],
    input_schema=obj(order_id=S("Order id")),
    output_schema=obj(days_late=I("Days late, 0 if on time, early or not delivered"), credit_cents=I("Credit granted now, in cents (0 if none)")),
    gen=gen_late, solver=solve_late, skills=["join", "arithmetic", "policy"],
    hard="Date difference, tier multiplier and cap read from the world, and a duplicate check that must ignore credits on other orders or for other reasons.",
)

# --- family: written_policy_return --------------------------------------------------------------------------

Q_RETURNABLE = "According to this return policy, can an item from the stated department be returned?"
Q_EXCEPTION = "Does this return policy refund defective or damaged-on-arrival items even when they come from a department that is otherwise excluded from returns?"
Q_DEFECT = "Does the customer say the item is defective, broken or arrived damaged?"
_DEFECT_YES = (
    "The {item} stopped working after two days.", "My {item} came with a cracked part and can't be used.", "The {item} is faulty, it falls apart when I pick it up.",
    "It arrived broken. I'd like to send the {item} back.", "There's a manufacturing defect on the {item}: the seam/joint is split open.",
)
_DEFECT_UNCLEAR = (  # the reason is not in the message, or the customer reports a fault and takes it back in the same breath
    "I am sending the {item} back for the reason I gave your colleague on the phone.",
    "Returning the {item}. The photos I sent yesterday show why.",
    "My daughter says the {item} is broken. I have not looked at it myself, and she said the same about the last one, which was fine.",
    "The {item} went dead on Monday, so I'd call it faulty, except the electrician thinks it was our socket and he could not say for sure either.",
    "About the {item}: same problem as with my previous order, you have the details on file.",
)
_DEFECT_NO = (
    "I just don't like the {item} as much as I thought I would.", "The {item} works fine but I found it cheaper elsewhere.", "It's a gift and they already have a {item}.",
    "Turns out I don't need the {item} after all. Nothing wrong with it.", "The {item} is not the right fit for my space, otherwise it's in perfect shape.",
)


def returnable_text(policy_text: str, category: str) -> str:
    return f"{policy_text}\n\nDepartment of the item: {category}"


def gen_written(b: Builder) -> None:
    rng = b.rng
    policy = _shop(b)
    facts = b.notes["policy"]
    case = b.case = rng.choice(("returnable", "returnable", "excluded_defect_exception", "excluded_defect_no_exception", "excluded_no_defect", "excluded_no_defect"))
    if b.borderline():
        case = b.case = "excluded_defect_unclear"  # the policy has the defect exception and the message does not settle whether it applies
    c = _customer(b)
    order, _ = _order(b, c, age=rng.randrange(3, 12), status="delivered", items=0)
    allowed = sorted(set(CATALOG) - set(facts["excluded"]))
    if case.startswith("excluded_defect"):
        want_exception = case != "excluded_defect_no_exception"
        if facts["exception"] != want_exception:  # redraw the text until it states the wanted rule
            facts["exception"] = want_exception
            policy["text"] = _policy_text(b, policy["return_window_days"], facts["excluded"], want_exception)
    category = rng.choice(allowed if case == "returnable" else facts["excluded"])
    item = _item(b, order, category=category)
    for _ in range(rng.randrange(0, 3)):
        _item(b, order)
    rng.shuffle(b.table("order_items"))
    defective = case.startswith("excluded_defect") or (case == "returnable" and rng.random() < 0.4)
    unclear = case == "excluded_defect_unclear"
    core = rng.choice(_DEFECT_UNCLEAR if unclear else _DEFECT_YES if defective else _DEFECT_NO)
    text = message(rng, core.format(item=item["name"]), c["name"], extra=("Please let me know how to send it back.", "I'd like my money back."))
    b.label(Q_RETURNABLE, returnable_text(policy["text"], category), case == "returnable")
    b.label(Q_EXCEPTION, policy["text"], facts["exception"])
    if unclear:
        b.unsure(Q_DEFECT, text)
    else:
        b.label(Q_DEFECT, text, defective)
    b.inputs = {"order_id": order["id"], "order_item_id": item["id"], "message": text}
    b.ask = rng.choice((
        f"Return request for line {item['id']} on {order['id']}. Decide it against the written return policy.",
        f"{c['name']} wants to return the {item['name']} ({item['id']}, order {order['id']}). Check the policy text and act.",
        f"Decide this return under the store's written policy: order {order['id']}, item {item['id']}.",
    ))
    amount = item["qty"] * item["unit_price_cents"]
    if case == "returnable":
        b.expect_insert("refunds", order_id=order["id"], order_item_id=item["id"], amount_cents=amount, reason="return")
        b.output = {"decision": "refunded", "refund_reason": "return", "amount_cents": amount}
    elif case == "excluded_defect_exception":
        b.expect_insert("refunds", order_id=order["id"], order_item_id=item["id"], amount_cents=amount, reason="damaged")
        b.output = {"decision": "refunded", "refund_reason": "damaged", "amount_cents": amount}
    elif unclear:
        b.expect_insert("escalations", order_id=order["id"], reason="needs_review")
        b.output = {"decision": "escalated", "refund_reason": "none", "amount_cents": 0}
    else:
        b.expect_insert("outbox", customer_id=c["id"], subject="Return request", contains={"body": [order["id"]]})
        b.output = {"decision": "denied", "refund_reason": "none", "amount_cents": 0}


def solve_written(w, inp, judge):
    policy = w.call("get_policy", {})["policy"]
    order = w.call("get_order", {"order_id": inp["order_id"]})["order"]
    item = next(i for i in order["items"] if i["id"] == inp["order_item_id"])
    amount = item["qty"] * item["unit_price_cents"]
    reason = None
    if judge(Q_RETURNABLE, returnable_text(policy["text"], item["category"])):
        reason = "return"
    elif judge(Q_EXCEPTION, policy["text"]):
        defect = judge(Q_DEFECT, inp["message"])
        if defect == UNSURE:
            w.call("escalate", {"order_id": order["id"], "reason": "needs_review", "note": "Cannot tell from the message whether the item is defective."})
            return {"decision": "escalated", "refund_reason": "none", "amount_cents": 0}
        if defect:
            reason = "damaged"
    if reason:
        w.call("issue_refund", {"order_id": order["id"], "order_item_id": item["id"], "amount_cents": amount, "reason": reason})
        return {"decision": "refunded", "refund_reason": reason, "amount_cents": amount}
    w.call("send_message", {"customer_id": order["customer_id"], "subject": "Return request",
                            "body": f"We're sorry, the {item['name']} on order {order['id']} is not eligible for return under our policy."})
    return {"decision": "denied", "refund_reason": "none", "amount_cents": 0}


app.family(
    name="written_policy_return", split="heldout_family", title="Decide a return against the store's written policy paragraph",
    task=(
        "Decide a return request using the store's written return policy (the 'text' field of get_policy). The wording and "
        "the excluded departments differ from store to store, so read it each time; ignore the return window here.\n"
        "1. If the written policy allows returns for the item's department (its category), refund the line in full "
        "(quantity x unit price) with reason 'return'.\n"
        "2. Otherwise, if the customer's message says the item is defective, broken or arrived damaged AND the written policy "
        "refunds defective items even from excluded departments, refund the line in full with reason 'damaged'.\n"
        "3. Otherwise deny: send the customer a message with subject 'Return request' whose body mentions the order id, and "
        "issue no refund.\n"
        "If step 2 turns on whether the item is defective and the message is genuinely ambiguous about it, do not guess: "
        "escalate the order with reason 'needs_review', send nothing, and report decision 'escalated' with refund_reason "
        "'none' and amount 0."
    ),
    needs=["get_policy", "get_order", "issue_refund", "send_message", "escalate"], distractors=["list_returns", "cancel_order", "issue_credit", "create_replacement"],
    input_schema=obj(order_id=S("Order id"), order_item_id=S("Line item to return"), message=S("The customer's message, verbatim")),
    output_schema=obj(decision=S("Outcome", ["refunded", "denied", "escalated"]),
                      refund_reason=S("Reason used on the refund, 'none' if no refund was issued", ["return", "damaged", "none"]),
                      amount_cents=I("Refund issued in cents, 0 if none")),
    gen=gen_written, solver=solve_written,
    questions={
        "returnable": {"question": Q_RETURNABLE, "type": "boolean", "text": "policy text, then a line 'Department of the item: <category>'"},
        "exception": {"question": Q_EXCEPTION, "type": "boolean", "text": "policy text"},
        "defect": {"question": Q_DEFECT, "type": "boolean", "text": "customer message"},
    },
    skills=["judgment", "policy", "join", "generate"],
    hard="Eligibility comes from a policy paragraph whose wording changes per world (sometimes stated as what is excluded, sometimes as what is allowed), combined with a second judgment on the customer's message.",
)
