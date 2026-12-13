"""Inventory app: a distributor's warehouse and procurement back office (stock, suppliers, purchase orders)."""

from __future__ import annotations

from ..core import UNSURE, App, B, Builder, I, S, ToolError, Unordered, obj
from ..textgen import add_days, company, email_for, message, person, price, product, sku, start_day

app = App("inventory", "Warehouse and procurement back office: products, stock per warehouse, suppliers, purchase orders, transfers, adjustments.")

OPEN_PO = ("open", "confirmed", "partially_received")
REVIEW_REASONS = ["supplier_suspended", "price_change", "long_delay", "writeoff_over_limit", "needs_review", "other"]

_SUPPLIER_FILLER = (
    "We appreciate your business.", "Our sales desk is copied on this email.", "This message was sent from our order portal.",
    "Please forward this to whoever handles purchasing.", "Our warehouse is closed on public holidays.", "",
    "You can reach us on the usual number.", "Reference numbers are in the subject line.",
)

# --- tools --------------------------------------------------------------------------------------------------


def _po_view(w, po: dict) -> dict:
    return {**po, "lines": w.where("po_lines", po_id=po["id"])}


def _stock_row(w, product_id: str, warehouse_id: str) -> dict | None:
    rows = w.where("stock", product_id=product_id, warehouse_id=warehouse_id)
    return rows[0] if rows else None


def _add_stock(w, product_id: str, warehouse_id: str, qty: int) -> dict:
    row = _stock_row(w, product_id, warehouse_id)
    if row is None:
        return w.insert("stock", "STK", {"product_id": product_id, "warehouse_id": warehouse_id, "on_hand": qty, "reserved": 0, "b_stock": 0})
    row["on_hand"] += qty
    return row


@app.tool("lookup_product", "Find a product by its exact SKU code.", {"sku": S("SKU code, e.g. KTM-4821")})
def lookup_product(w, sku):
    rows = w.where("products", sku=sku.strip().upper())
    if not rows:
        raise ToolError("not_found", f"no product with SKU {sku}")
    return {"product": rows[0]}


@app.tool("list_stock_levels", "List a product's stock rows, one per warehouse that holds it.", {"product_id": S("Product id, e.g. PRD-2210")})
def list_stock_levels(w, product_id):
    w.get("products", product_id)
    return {"stock": w.where("stock", product_id=product_id)}


@app.tool("list_warehouse_stock", "List every stock row held in one warehouse (all products).", {"warehouse_id": S("Warehouse id, e.g. WH-3071")})
def list_warehouse_stock(w, warehouse_id):
    w.get("warehouses", warehouse_id)
    return {"stock": w.where("stock", warehouse_id=warehouse_id)}


@app.tool("get_warehouse", "Fetch one warehouse, including its capacity in units.", {"warehouse_id": S("Warehouse id")})
def get_warehouse(w, warehouse_id):
    return {"warehouse": w.get("warehouses", warehouse_id)}


@app.tool("get_warehouse_rules", "Read the company's current warehouse and procurement rules (limits and thresholds).")
def get_warehouse_rules(w):
    return {"rules": w.get("rules", "RULES")}


@app.tool("get_supplier", "Fetch one supplier by id.", {"supplier_id": S("Supplier id, e.g. SUP-1560")})
def get_supplier(w, supplier_id):
    return {"supplier": w.get("suppliers", supplier_id)}


@app.tool("list_supplier_products", "List the products bought from one supplier.", {"supplier_id": S("Supplier id")})
def list_supplier_products(w, supplier_id):
    w.get("suppliers", supplier_id)
    return {"products": w.where("products", supplier_id=supplier_id)}


@app.tool("list_purchase_orders", "List all purchase orders placed with one supplier, each with its lines.", {"supplier_id": S("Supplier id")})
def list_purchase_orders(w, supplier_id):
    w.get("suppliers", supplier_id)
    return {"purchase_orders": [_po_view(w, po) for po in w.where("purchase_orders", supplier_id=supplier_id)]}


@app.tool("get_purchase_order", "Fetch one purchase order with its lines.", {"po_id": S("Purchase order id, e.g. PO-7102")})
def get_purchase_order(w, po_id):
    return {"purchase_order": _po_view(w, w.get("purchase_orders", po_id))}


@app.tool(
    "order_product", "Raise a new purchase order with one line for a product, delivered to a warehouse. The supplier is the product's supplier.",
    {"product_id": S("Product id"), "warehouse_id": S("Warehouse the goods are delivered to"), "qty": I("Units to order", 1)}, effect="write",
)
def order_product(w, product_id, warehouse_id, qty):
    prod = w.get("products", product_id)
    w.get("warehouses", warehouse_id)
    supplier = w.get("suppliers", prod["supplier_id"])
    if prod["discontinued"]:
        raise ToolError("invalid_state", f"product {product_id} is discontinued")
    if supplier["status"] != "active":
        raise ToolError("invalid_state", f"supplier {supplier['id']} is {supplier['status']}")
    po = w.insert("purchase_orders", "PO", {
        "supplier_id": supplier["id"], "warehouse_id": warehouse_id, "status": "open", "ordered_on": w.today,
        "expected_on": add_days(w.today, supplier["lead_days"])})
    w.insert("po_lines", "POL", {"po_id": po["id"], "product_id": product_id, "qty_ordered": qty, "qty_received": 0, "unit_cost_cents": prod["unit_cost_cents"]})
    return {"purchase_order": _po_view(w, po)}


@app.tool(
    "receive_po_line", "Book received units against one purchase order line. Adds the units to stock at the order's warehouse.",
    {"po_line_id": S("Purchase order line id, e.g. POL-5521"), "qty": I("Units to accept", 1)}, effect="write",
)
def receive_po_line(w, po_line_id, qty):
    line = w.get("po_lines", po_line_id)
    po = w.get("purchase_orders", line["po_id"])
    if po["status"] not in OPEN_PO:
        raise ToolError("invalid_state", f"purchase order {po['id']} is {po['status']}")
    if qty > line["qty_ordered"] - line["qty_received"]:
        raise ToolError("invalid_arguments", f"only {line['qty_ordered'] - line['qty_received']} units are outstanding on {po_line_id}")
    line["qty_received"] += qty
    return {"line": line, "stock": _add_stock(w, line["product_id"], po["warehouse_id"], qty)}


@app.tool(
    "set_po_status", "Set the receiving status of a purchase order.",
    {"po_id": S("Purchase order id"), "status": S("New status", ["partially_received", "received"])}, effect="write",
)
def set_po_status(w, po_id, status):
    po = w.get("purchase_orders", po_id)
    if po["status"] == "cancelled":
        raise ToolError("invalid_state", f"purchase order {po_id} is cancelled")
    po["status"] = status
    return {"purchase_order": po}


@app.tool(
    "record_discrepancy", "Record a delivery discrepancy on a purchase order line.",
    {"po_line_id": S("Purchase order line id"), "kind": S("Kind of discrepancy", ["over_delivery", "wrong_product", "damaged_in_transit"]), "qty": I("Units affected", 1)},
    effect="write",
)
def record_discrepancy(w, po_line_id, kind, qty):
    w.get("po_lines", po_line_id)
    return {"discrepancy": w.insert("discrepancies", "DSC", {"po_line_id": po_line_id, "kind": kind, "qty": qty, "created_on": w.today})}


@app.tool(
    "move_stock", "Move units of a product from one warehouse to another.",
    {"product_id": S("Product id"), "from_warehouse_id": S("Source warehouse"), "to_warehouse_id": S("Destination warehouse"), "qty": I("Units to move", 1)},
    effect="write",
)
def move_stock(w, product_id, from_warehouse_id, to_warehouse_id, qty):
    w.get("products", product_id)
    w.get("warehouses", from_warehouse_id)
    w.get("warehouses", to_warehouse_id)
    if from_warehouse_id == to_warehouse_id:
        raise ToolError("invalid_arguments", "source and destination are the same warehouse")
    source = _stock_row(w, product_id, from_warehouse_id)
    if source is None or source["on_hand"] < qty:
        raise ToolError("invalid_state", f"warehouse {from_warehouse_id} does not hold {qty} units of {product_id}")
    source["on_hand"] -= qty
    _add_stock(w, product_id, to_warehouse_id, qty)
    return {"transfer": w.insert("transfers", "TRF", {
        "product_id": product_id, "from_warehouse_id": from_warehouse_id, "to_warehouse_id": to_warehouse_id, "qty": qty, "created_on": w.today})}


@app.tool(
    "adjust_stock", "Take units out of sellable stock: 'write_off' removes them, 'b_stock' moves them to the discounted B-stock count.",
    {"product_id": S("Product id"), "warehouse_id": S("Warehouse id"), "kind": S("Adjustment kind", ["write_off", "b_stock"]), "qty": I("Units", 1),
     "note": S("Short reason for the adjustment")},
    effect="write",
)
def adjust_stock(w, product_id, warehouse_id, kind, qty, note):
    w.get("products", product_id)
    w.get("warehouses", warehouse_id)
    row = _stock_row(w, product_id, warehouse_id)
    if row is None or row["on_hand"] < qty:
        raise ToolError("invalid_state", f"warehouse {warehouse_id} does not hold {qty} units of {product_id}")
    row["on_hand"] -= qty
    if kind == "b_stock":
        row["b_stock"] += qty
    return {"adjustment": w.insert("adjustments", "ADJ", {
        "product_id": product_id, "warehouse_id": warehouse_id, "kind": kind, "qty": qty, "note": note, "created_on": w.today})}


@app.tool(
    "push_expected_date", "Change the expected delivery date of a purchase order.",
    {"po_id": S("Purchase order id"), "expected_on": S("New expected date, YYYY-MM-DD")}, effect="write",
)
def push_expected_date(w, po_id, expected_on):
    po = w.get("purchase_orders", po_id)
    if po["status"] not in OPEN_PO:
        raise ToolError("invalid_state", f"purchase order {po_id} is {po['status']}")
    try:
        add_days(expected_on, 0)
    except ValueError:
        raise ToolError("invalid_arguments", "expected_on must be a YYYY-MM-DD date") from None
    po["expected_on"] = expected_on
    return {"purchase_order": po}


@app.tool("confirm_purchase_order", "Mark an open purchase order as confirmed by the supplier.", {"po_id": S("Purchase order id")}, effect="write")
def confirm_purchase_order(w, po_id):
    po = w.get("purchase_orders", po_id)
    if po["status"] != "open":
        raise ToolError("invalid_state", f"purchase order {po_id} is {po['status']}")
    po["status"] = "confirmed"
    return {"purchase_order": po}


@app.tool("cancel_purchase_order", "Cancel a purchase order that has not received any goods.", {"po_id": S("Purchase order id")}, effect="write")
def cancel_purchase_order(w, po_id):
    po = w.get("purchase_orders", po_id)
    if po["status"] not in ("open", "confirmed"):
        raise ToolError("invalid_state", f"purchase order {po_id} is {po['status']}")
    po["status"] = "cancelled"
    return {"purchase_order": po}


@app.tool(
    "flag_product", "Set a warning flag on a product.",
    {"product_id": S("Product id"), "flag": S("Which flag to set", ["supply_risk", "quality_hold"])}, effect="write",
)
def flag_product(w, product_id, flag):
    prod = w.get("products", product_id)
    prod[flag] = True
    return {"product": prod}


@app.tool(
    "request_review", "Send a case to the purchasing manager for a decision. Use when the rules do not let you act.",
    {"subject_id": S("Id of the supplier, product or purchase order the case is about"), "reason": S("Why a manager must decide", REVIEW_REASONS),
     "note": S("Short note for the manager")},
    effect="write",
)
def request_review(w, subject_id, reason, note):
    table = {"SUP": "suppliers", "PRD": "products", "PO": "purchase_orders"}.get(subject_id.split("-")[0])
    if table is None:
        raise ToolError("invalid_arguments", "subject_id must be a supplier, product or purchase order id")
    w.get(table, subject_id)
    return {"review": w.insert("reviews", "REV", {"subject_id": subject_id, "reason": reason, "note": note, "created_on": w.today})}


@app.tool(
    "set_reorder_point", "Change the stock level below which a product is reordered.",
    {"product_id": S("Product id"), "reorder_point": I("New reorder point in units", 0)}, effect="write",
)
def set_reorder_point(w, product_id, reorder_point):
    w.get("products", product_id)["reorder_point"] = reorder_point
    return {"product": w.get("products", product_id)}


@app.tool("delete_product", "Permanently delete a product from the catalogue.", {"product_id": S("Product id")}, effect="write")
def delete_product(w, product_id):
    w.delete("products", product_id)
    return {"deleted": product_id}


# --- shared scenery -----------------------------------------------------------------------------------------

_SITES = ("North Dock", "Riverside Depot", "Hillcrest Hub", "Eastgate Store", "Canal Yard", "Airport Annex", "Mill Lane Depot", "Southfield Hub", "Quayside Store", "Orchard Road Depot")
_CITIES = ("Ashford", "Brenton", "Calder", "Dunmere", "Elmsworth", "Farrow", "Glenhaven", "Hartwell")


def _warehouse(b: Builder) -> dict:
    rng = b.rng
    used = {w["name"] for w in b.table("warehouses")}
    return b.add("warehouses", "WH", name=rng.choice([s for s in _SITES if s not in used]), city=rng.choice(_CITIES), capacity_units=rng.randrange(40, 200) * 100)


def _supplier(b: Builder, status: str = "active") -> dict:
    rng = b.rng
    contact = person(rng)
    return b.add("suppliers", "SUP", name=company(rng), status=status, lead_days=rng.choice((3, 5, 7, 10, 14, 21)), contact_name=contact,
                 contact_email=email_for(rng, contact))


def _product(b: Builder, supplier: dict, **over) -> dict:
    rng = b.rng
    category, name = product(rng)
    used = {p["sku"] for p in b.table("products")}
    code = sku(rng)
    while code in used:
        code = sku(rng)
    row = {"sku": code, "name": name, "category": category, "supplier_id": supplier["id"], "unit_cost_cents": price(rng, 300, 12000),
           "reorder_point": rng.randrange(10, 150), "reorder_qty": rng.randrange(2, 30) * 10, "discontinued": False, "supply_risk": False, "quality_hold": False}
    row.update(over)
    return b.add("products", "PRD", **row)


def _stock(b: Builder, prod: dict, wh: dict, on_hand: int | None = None, reserved: int | None = None, b_stock: int | None = None) -> dict:
    rng = b.rng
    on_hand = rng.randrange(0, 400) if on_hand is None else on_hand
    reserved = rng.randrange(0, min(on_hand, 60) + 1) if reserved is None else reserved
    return b.add("stock", "STK", product_id=prod["id"], warehouse_id=wh["id"], on_hand=on_hand, reserved=reserved,
                 b_stock=rng.choice((0, 0, 0, rng.randrange(1, 12))) if b_stock is None else b_stock)


def _po(b: Builder, supplier: dict, wh: dict, status: str, lines: list[tuple], expected_in: int | None = None) -> tuple[dict, list[dict]]:
    """lines: (product, qty_ordered, qty_received)."""
    rng = b.rng
    ago = rng.randrange(1, 25)
    po = b.add("purchase_orders", "PO", supplier_id=supplier["id"], warehouse_id=wh["id"], status=status, ordered_on=add_days(b.today, -ago),
               expected_on=add_days(b.today, rng.randrange(2, 30) if expected_in is None else expected_in))
    made = [b.add("po_lines", "POL", po_id=po["id"], product_id=p["id"], qty_ordered=q, qty_received=r, unit_cost_cents=p["unit_cost_cents"]) for p, q, r in lines]
    return po, made


def _depot(b: Builder) -> list[dict]:
    """Rules row, warehouses, and background suppliers/products/stock/orders that the task does not concern."""
    rng = b.rng
    b.today = start_day(rng)
    b.table("rules").append({
        "id": "RULES", "writeoff_limit_cents": rng.choice((20000, 50000, 100000)), "max_fill_pct": rng.choice((80, 85, 90, 95)),
        "max_supplier_delay_days": rng.choice((7, 10, 14, 21)),
    })
    whs = [_warehouse(b) for _ in range(rng.randrange(2, 5))]
    for _ in range(rng.randrange(1, 4)):
        s = _supplier(b, rng.choice(("active", "active", "active", "suspended")))
        prods = [_product(b, s, discontinued=rng.random() < 0.15) for _ in range(rng.randrange(1, 4))]
        for p in prods:
            for wh in rng.sample(whs, rng.randrange(1, len(whs) + 1)):
                _stock(b, p, wh)
        if rng.random() < 0.6:
            status = rng.choice(("open", "confirmed", "partially_received", "received", "cancelled"))
            lines = []
            for p in rng.sample(prods, rng.randrange(1, len(prods) + 1)):
                q = rng.randrange(1, 12) * 10
                lines.append((p, q, {"received": q, "partially_received": rng.randrange(1, q)}.get(status, 0)))
            _po(b, s, rng.choice(whs), status, lines)
    return whs


# --- family: stock_lookup -----------------------------------------------------------------------------------


def gen_lookup(b: Builder) -> None:
    rng = b.rng
    whs = _depot(b)
    case = b.case = rng.choice(("below", "below", "at_point", "above", "above", "tie_top"))
    prod = _product(b, _supplier(b))
    held = rng.sample(whs, rng.randrange(2 if case == "tie_top" else 1, len(whs) + 1))
    levels = rng.sample(range(0, 500), len(held))  # distinct, so the largest is unique
    if case == "tie_top":
        levels[rng.randrange(1, len(levels))] = levels[0] = max(levels) + rng.randrange(0, 40)
    rows = [_stock(b, prod, wh, on_hand=n) for wh, n in zip(held, levels)]
    available = sum(r["on_hand"] - r["reserved"] for r in rows)
    prod["reorder_point"] = {"below": available + rng.randrange(1, 60), "at_point": available}.get(case, max(0, available - rng.randrange(1, 60)))
    top = max(levels)
    top_wh = min(r["warehouse_id"] for r in rows if r["on_hand"] == top)
    rng.shuffle(b.table("stock"))
    b.inputs = {"sku": prod["sku"]}
    b.ask = rng.choice((
        f"How much {prod['sku']} ({prod['name']}) can we still sell, and where is most of it?",
        f"Stock check on SKU {prod['sku']}, please.",
        f"Sales is asking about availability of {prod['sku']}. Look it up across all sites.",
    ))
    b.output = {"product_id": prod["id"], "available_units": available, "top_warehouse_id": top_wh, "below_reorder_point": case == "below"}


def solve_lookup(w, inp, judge):
    prod = w.call("lookup_product", {"sku": inp["sku"]})["product"]
    stock = w.call("list_stock_levels", {"product_id": prod["id"]})["stock"]
    available = 0
    best = None
    for row in stock:
        available += row["on_hand"] - row["reserved"]
        if best is None or (row["on_hand"], best["warehouse_id"]) > (best["on_hand"], row["warehouse_id"]):
            best = row
    return {"product_id": prod["id"], "available_units": available, "top_warehouse_id": best["warehouse_id"], "below_reorder_point": available < prod["reorder_point"]}


app.family(
    name="stock_lookup", split="heldout_family", title="Report a SKU's available stock across warehouses",
    task=(
        "Look up a product by SKU and report its stock position across all warehouses. "
        "available_units is the sum over the product's stock rows of on_hand minus reserved (ignore b_stock). "
        "top_warehouse_id is the warehouse whose stock row has the largest on_hand (not on_hand minus reserved); if several "
        "share the largest on_hand, the one whose warehouse id sorts first alphabetically. "
        "below_reorder_point is true only when available_units is strictly less than the product's reorder_point. "
        "This is a read-only task: change nothing."
    ),
    needs=["lookup_product", "list_stock_levels"], distractors=["list_warehouse_stock", "set_reorder_point", "order_product", "adjust_stock"],
    input_schema=obj(sku=S("SKU code of the product")),
    output_schema=obj(product_id=S("Id of the product"), available_units=I("Units on hand minus reserved, summed over warehouses"),
                      top_warehouse_id=S("Warehouse holding the most on_hand units"), below_reorder_point=B("Whether available_units is below the reorder point")),
    gen=gen_lookup, solver=solve_lookup, skills=["lookup", "join", "arithmetic"],
    hard="Two different aggregates over the same rows (sum of on_hand minus reserved, argmax of on_hand with a tie rule) and a strict threshold comparison.",
)

# --- family: reorder_low_stock ------------------------------------------------------------------------------

REORDER_KINDS = ("low", "low", "boundary", "ok", "discontinued_low", "open_po", "closed_po", "other_site_po", "no_row")


def gen_reorder(b: Builder) -> None:
    rng = b.rng
    whs = _depot(b)
    wh = rng.choice(whs)
    others = [x for x in whs if x["id"] != wh["id"]]
    suspended = rng.random() < 0.15
    supplier = _supplier(b, "suspended" if suspended else "active")
    kinds = [rng.choice(REORDER_KINDS) for _ in range(rng.randrange(2, 8))]
    ordered, cost = [], 0
    for kind in kinds:
        point = rng.randrange(20, 200)
        prod = _product(b, supplier, reorder_point=point, discontinued=kind == "discontinued_low")
        available = {"boundary": point, "ok": point + rng.randrange(1, 150)}.get(kind, rng.randrange(0, point))
        reserved = rng.randrange(0, 40)
        if kind != "no_row":
            _stock(b, prod, wh, on_hand=available + reserved, reserved=reserved)
        if kind == "no_row" or rng.random() < 0.4:  # plenty elsewhere does not count
            _stock(b, prod, rng.choice(others), on_hand=point + rng.randrange(50, 300))
        qty = rng.randrange(1, 9) * 10
        if kind == "open_po":
            status = rng.choice(OPEN_PO)
            _po(b, supplier, wh, status, [(prod, qty, rng.randrange(1, qty) if status == "partially_received" else 0)])
        elif kind == "closed_po":
            status = rng.choice(("received", "cancelled"))
            _po(b, supplier, wh, status, [(prod, qty, qty if status == "received" else 0)])
        elif kind == "other_site_po":
            _po(b, supplier, rng.choice(others), rng.choice(("open", "confirmed")), [(prod, qty, 0)])
        if kind in ("low", "closed_po", "other_site_po", "no_row") and not suspended:
            ordered.append(prod["id"])
            cost += prod["reorder_qty"] * prod["unit_cost_cents"]
            b.expect_insert("purchase_orders", supplier_id=supplier["id"], warehouse_id=wh["id"], status="open")
            b.expect_insert("po_lines", product_id=prod["id"], qty_ordered=prod["reorder_qty"], qty_received=0)
    for table in ("products", "stock", "purchase_orders"):
        rng.shuffle(b.table(table))
    b.case = "suspended" if suspended else f"{len(kinds)}_products_{'some' if ordered else 'none'}_due"
    if suspended:
        b.expect_insert("reviews", subject_id=supplier["id"], reason="supplier_suspended")
    b.inputs = {"supplier_id": supplier["id"], "warehouse_id": wh["id"]}
    b.ask = rng.choice((
        f"Run the replenishment check for {supplier['name']} ({supplier['id']}) at {wh['name']} ({wh['id']}).",
        f"Reorder whatever is running low from supplier {supplier['id']} for warehouse {wh['id']}.",
        f"Weekly restock for {wh['id']}: go through {supplier['id']}'s products and order what's due.",
    ))
    b.output = {"decision": "escalated" if suspended else "ordered" if ordered else "nothing_to_order",
                "ordered_product_ids": Unordered(ordered), "total_cost_cents": cost}


def solve_reorder(w, inp, judge):
    supplier = w.call("get_supplier", {"supplier_id": inp["supplier_id"]})["supplier"]
    if supplier["status"] == "suspended":
        w.call("request_review", {"subject_id": supplier["id"], "reason": "supplier_suspended", "note": "Replenishment is due but the supplier is suspended."})
        return {"decision": "escalated", "ordered_product_ids": [], "total_cost_cents": 0}
    products = w.call("list_supplier_products", {"supplier_id": supplier["id"]})["products"]
    here = {s["product_id"]: s for s in w.call("list_warehouse_stock", {"warehouse_id": inp["warehouse_id"]})["stock"]}
    covered = set()
    for po in w.call("list_purchase_orders", {"supplier_id": supplier["id"]})["purchase_orders"]:
        if po["warehouse_id"] == inp["warehouse_id"] and po["status"] in ("open", "confirmed", "partially_received"):
            covered.update(line["product_id"] for line in po["lines"])
    done, total = [], 0
    for p in products:
        row = here.get(p["id"])
        available = row["on_hand"] - row["reserved"] if row else 0
        if p["discontinued"] or p["id"] in covered or available >= p["reorder_point"]:
            continue
        w.call("order_product", {"product_id": p["id"], "warehouse_id": inp["warehouse_id"], "qty": p["reorder_qty"]})
        done.append(p["id"])
        total += p["reorder_qty"] * p["unit_cost_cents"]
    return {"decision": "ordered" if done else "nothing_to_order", "ordered_product_ids": done, "total_cost_cents": total}


app.family(
    name="reorder_low_stock", split="heldout_family", title="Reorder a supplier's products that are running low at one warehouse",
    task=(
        "Run the replenishment check for one supplier at one warehouse.\n"
        "If the supplier's status is 'suspended', order nothing: request a review with the supplier id as subject_id and "
        "reason 'supplier_suspended', and report escalated.\n"
        "Otherwise go through every product of the supplier. A product is due when all of these hold: it is not discontinued; "
        "its available units at this warehouse (on_hand minus reserved on its stock row there, 0 if it has no stock row there; "
        "stock in other warehouses does not count) are strictly less than its reorder_point; and no purchase order that "
        "delivers to this same warehouse with status 'open', 'confirmed' or 'partially_received' already has a line for it "
        "(received or cancelled orders, and orders for other warehouses, do not count). "
        "For each due product raise one purchase order to this warehouse for exactly its reorder_qty. "
        "total_cost_cents is the sum of reorder_qty x unit_cost_cents over the products ordered. "
        "Report ordered if at least one order was raised, otherwise nothing_to_order."
    ),
    needs=["get_supplier", "list_supplier_products", "list_warehouse_stock", "list_purchase_orders", "order_product", "request_review"],
    distractors=["set_reorder_point", "delete_product", "cancel_purchase_order", "move_stock"],
    input_schema=obj(supplier_id=S("Supplier whose products are checked"), warehouse_id=S("Warehouse being replenished")),
    output_schema=obj(decision=S("Outcome", ["ordered", "nothing_to_order", "escalated"]),
                      ordered_product_ids={"type": "array", "items": {"type": "string"}, "description": "Ids of the products ordered, any order (empty if none)"},
                      total_cost_cents=I("Total cost of the orders raised, in cents")),
    gen=gen_reorder, solver=solve_reorder, skills=["loop", "join", "arithmetic", "policy", "escalate"],
    hard="A loop over products with a three-way join (product, stock row at one site, open order lines at that site); missing stock rows, an exact threshold edge, closed or other-site orders that must not block, and a supplier gate that replaces all writes with one escalation.",
)

# --- family: receive_shipment -------------------------------------------------------------------------------


def gen_receive(b: Builder) -> None:
    rng = b.rng
    whs = _depot(b)
    wh = rng.choice(whs)
    supplier = _supplier(b)
    prior = rng.choice(("open", "confirmed", "confirmed", "partially_received"))
    specs = []
    for n in range(rng.randrange(1, 5)):
        qty = rng.randrange(5, 61)
        got = rng.randrange(0 if n else 1, qty) if prior == "partially_received" else 0
        specs.append((_product(b, supplier), qty, got))
    po, lines = _po(b, supplier, wh, prior, specs, expected_in=rng.randrange(-3, 4))
    kinds = [rng.choice(("full", "full", "short", "over", "skipped")) for _ in lines]
    if all(k == "skipped" for k in kinds):
        kinds[rng.randrange(len(kinds))] = rng.choice(("full", "short", "over"))
    received, accepted, discrepancies, complete = [], 0, 0, True
    for (prod, ordered, got), line, kind in zip(specs, lines, kinds):
        remaining = ordered - got
        has_row = rng.random() < 0.8
        old = rng.randrange(0, 200)
        if has_row:
            row = _stock(b, prod, wh, on_hand=old)
        if rng.random() < 0.4:
            _stock(b, prod, rng.choice([x for x in whs if x["id"] != wh["id"]]))
        if kind == "short" and remaining < 2:
            kind = "full"
        if kind == "skipped":
            complete = False
            continue
        extra = rng.randrange(1, 6) if kind == "over" else 0
        take = rng.randrange(1, remaining) if kind == "short" else remaining
        received.append({"po_line_id": line["id"], "qty": take + extra})
        accepted += take
        complete = complete and kind != "short"
        b.expect_update("po_lines", line["id"], qty_received=got + take)
        if has_row:
            b.expect_update("stock", row["id"], on_hand=old + take)
        else:
            b.expect_insert("stock", product_id=prod["id"], warehouse_id=wh["id"], on_hand=take)
        if extra:
            discrepancies += 1
            b.expect_insert("discrepancies", po_line_id=line["id"], kind="over_delivery", qty=extra)
    rng.shuffle(received)
    rng.shuffle(b.table("stock"))
    status = "received" if complete else "partially_received"
    b.expect_update("purchase_orders", po["id"], status=status)
    b.case = f"{status}_{'with' if discrepancies else 'no'}_overage"
    b.inputs = {"po_id": po["id"], "received": received}
    b.ask = rng.choice((
        f"A truck from {supplier['name']} just unloaded against {po['id']}. Book the delivery in.",
        f"Goods-in for purchase order {po['id']}: record what arrived.",
        f"Receive the delivery for {po['id']} at {wh['name']} using the counted quantities.",
    ))
    b.output = {"status": status, "units_accepted": accepted, "discrepancy_count": discrepancies}


def solve_receive(w, inp, judge):
    po = w.call("get_purchase_order", {"po_id": inp["po_id"]})["purchase_order"]
    outstanding = {line["id"]: line["qty_ordered"] - line["qty_received"] for line in po["lines"]}
    accepted = extras = 0
    for entry in inp["received"]:
        room = outstanding[entry["po_line_id"]]
        take = min(room, entry["qty"])
        if take > 0:
            w.call("receive_po_line", {"po_line_id": entry["po_line_id"], "qty": take})
            outstanding[entry["po_line_id"]] -= take
            accepted += take
        if entry["qty"] > take:
            w.call("record_discrepancy", {"po_line_id": entry["po_line_id"], "kind": "over_delivery", "qty": entry["qty"] - take})
            extras += 1
    status = "partially_received" if any(outstanding.values()) else "received"
    w.call("set_po_status", {"po_id": po["id"], "status": status})
    return {"status": status, "units_accepted": accepted, "discrepancy_count": extras}


app.family(
    name="receive_shipment", split="heldout_family", title="Book a delivery against a purchase order",
    task=(
        "A delivery for one purchase order has been counted; 'received' lists the units counted per purchase order line "
        "(lines not listed did not arrive). For each listed line: the outstanding quantity is qty_ordered minus qty_received "
        "(earlier deliveries may already have been booked). Accept the counted units up to the outstanding quantity by "
        "booking them with receive_po_line (this also adds them to stock at the order's warehouse). If more units were "
        "counted than were outstanding, accept only the outstanding quantity and record one discrepancy on that line with "
        "kind 'over_delivery' and qty equal to the excess. "
        "Afterwards set the purchase order status: 'received' if every line of the order (listed or not) now has "
        "qty_received equal to qty_ordered, otherwise 'partially_received'. "
        "units_accepted is the total number of units accepted in this delivery; discrepancy_count is the number of "
        "discrepancies recorded."
    ),
    needs=["get_purchase_order", "receive_po_line", "record_discrepancy", "set_po_status"],
    distractors=["adjust_stock", "cancel_purchase_order", "order_product", "list_stock_levels"],
    input_schema=obj(po_id=S("Purchase order the delivery is for"),
                     received={"type": "array", "description": "Counted units per line: objects {po_line_id, qty}",
                               "items": {"type": "object", "properties": {"po_line_id": {"type": "string"}, "qty": {"type": "integer"}}}}),
    output_schema=obj(status=S("Purchase order status after booking", ["received", "partially_received"]), units_accepted=I("Units accepted into stock"),
                      discrepancy_count=I("Number of over-delivery discrepancies recorded")),
    gen=gen_receive, solver=solve_receive, skills=["loop", "join", "arithmetic", "policy"],
    hard="A loop over a list input joined to order lines with earlier partial receipts; over-deliveries are capped and logged; the final status depends on every line, including ones that did not arrive.",
)

# --- family: transfer_stock ---------------------------------------------------------------------------------


def gen_transfer(b: Builder) -> None:
    rng = b.rng
    whs = _depot(b)
    src, dst = rng.sample(whs, 2)
    case = b.case = rng.choice(("ok", "ok", "ok_exact_available", "ok_exact_capacity", "ok_new_dest_row", "short_reserved", "short_plain", "no_source_row", "no_capacity", "no_capacity"))
    prod = _product(b, _supplier(b))
    qty = rng.randrange(5, 121)
    src_row = None
    if case == "short_reserved":  # enough on the shelf, but part of it is promised to customers
        free = rng.randrange(0, qty)
        on_hand = qty + rng.randrange(0, 30)
        src_row = _stock(b, prod, src, on_hand=on_hand, reserved=on_hand - free)
    elif case == "short_plain":
        src_row = _stock(b, prod, src, on_hand=rng.randrange(0, qty), reserved=0)
    elif case != "no_source_row":
        reserved = rng.randrange(0, 50)
        src_row = _stock(b, prod, src, on_hand=qty + reserved + (0 if case == "ok_exact_available" else rng.randrange(1, 150)), reserved=reserved)
    dst_row = None
    if case != "ok_new_dest_row" and rng.random() < 0.75:
        dst_row = _stock(b, prod, dst, on_hand=rng.randrange(0, 200))
    held = sum(r["on_hand"] for r in b.table("stock") if r["warehouse_id"] == dst["id"])
    pct = b.table("rules")[0]["max_fill_pct"]
    fits = -(-(held + qty) * 100 // pct)  # smallest capacity for which the transfer still fits
    if case == "no_capacity":
        dst["capacity_units"] = fits - rng.choice((1, 1, rng.randrange(2, 200)))
    elif case == "ok_exact_capacity":
        dst["capacity_units"] = fits
    elif case.startswith("ok"):
        dst["capacity_units"] = fits + rng.randrange(0, 4000)
    else:
        dst["capacity_units"] = fits + rng.randrange(-300, 3000)
    dst["capacity_units"] = max(1, dst["capacity_units"])  # fits >= 6, so a failing case still fails
    rng.shuffle(b.table("stock"))
    b.inputs = {"sku": prod["sku"], "from_warehouse_id": src["id"], "to_warehouse_id": dst["id"], "qty": qty}
    b.ask = rng.choice((
        f"Move {qty} units of {prod['sku']} from {src['name']} ({src['id']}) to {dst['name']} ({dst['id']}).",
        f"{dst['name']} is asking for {qty} x {prod['sku']} out of {src['id']}. Transfer it to {dst['id']} if the rules allow.",
        f"Stock transfer request: {qty} of {prod['sku']}, {src['id']} -> {dst['id']}.",
    ))
    if case.startswith("ok"):
        b.expect_update("stock", src_row["id"], on_hand=src_row["on_hand"] - qty)
        if dst_row:
            b.expect_update("stock", dst_row["id"], on_hand=dst_row["on_hand"] + qty)
        else:
            b.expect_insert("stock", product_id=prod["id"], warehouse_id=dst["id"], on_hand=qty)
        b.expect_insert("transfers", product_id=prod["id"], from_warehouse_id=src["id"], to_warehouse_id=dst["id"], qty=qty)
        b.output = {"result": "moved", "moved_units": qty}
    else:
        b.output = {"result": "no_capacity" if case == "no_capacity" else "insufficient_stock", "moved_units": 0}


def solve_transfer(w, inp, judge):
    prod = w.call("lookup_product", {"sku": inp["sku"]})["product"]
    levels = w.call("list_stock_levels", {"product_id": prod["id"]})["stock"]
    free = sum(r["on_hand"] - r["reserved"] for r in levels if r["warehouse_id"] == inp["from_warehouse_id"])
    if free < inp["qty"]:
        return {"result": "insufficient_stock", "moved_units": 0}
    rules = w.call("get_warehouse_rules", {})["rules"]
    dest = w.call("get_warehouse", {"warehouse_id": inp["to_warehouse_id"]})["warehouse"]
    held = sum(r["on_hand"] for r in w.call("list_warehouse_stock", {"warehouse_id": dest["id"]})["stock"])
    if (held + inp["qty"]) * 100 > dest["capacity_units"] * rules["max_fill_pct"]:
        return {"result": "no_capacity", "moved_units": 0}
    w.call("move_stock", {"product_id": prod["id"], "from_warehouse_id": inp["from_warehouse_id"], "to_warehouse_id": dest["id"], "qty": inp["qty"]})
    return {"result": "moved", "moved_units": inp["qty"]}


app.family(
    name="transfer_stock", split="heldout_family", title="Transfer stock between warehouses if source and destination allow it",
    task=(
        "Decide and carry out a stock transfer of qty units of one product between two warehouses. Check in this order:\n"
        "1. Source: the units free to move are on_hand minus reserved on the product's stock row at the source warehouse "
        "(0 if there is no such row). If that is less than qty, write nothing and report insufficient_stock.\n"
        "2. Destination: read max_fill_pct with get_warehouse_rules (it differs between companies). Let held be the sum of "
        "on_hand over every stock row in the destination warehouse, all products. The transfer fits only if "
        "(held + qty) x 100 is less than or equal to the destination's capacity_units x max_fill_pct. If it does not fit, "
        "write nothing and report no_capacity.\n"
        "3. Otherwise move the stock with move_stock and report moved.\n"
        "moved_units is qty when moved, else 0."
    ),
    needs=["lookup_product", "list_stock_levels", "get_warehouse_rules", "get_warehouse", "list_warehouse_stock", "move_stock"],
    distractors=["adjust_stock", "order_product", "request_review", "set_reorder_point"],
    input_schema=obj(sku=S("SKU code of the product"), from_warehouse_id=S("Source warehouse"), to_warehouse_id=S("Destination warehouse"), qty=I("Units to move")),
    output_schema=obj(result=S("Outcome", ["moved", "insufficient_stock", "no_capacity"]), moved_units=I("Units moved, 0 if none")),
    gen=gen_transfer, solver=solve_transfer, skills=["lookup", "join", "arithmetic", "policy"],
    hard="Two gates in a fixed order: reserved units reduce what may leave the source, and the destination check sums every product in that warehouse against a percentage of capacity read from the world; edges are exact.",
)

# --- family: supplier_notice --------------------------------------------------------------------------------

Q_NOTICE = "What is this supplier message about the purchase order mainly telling us?"
NOTICE_OPTIONS = ["delay", "cancellation", "price_change", "confirmation"]
Q_DELAY_DAYS = "By how many days does the supplier say the delivery will be later than originally planned? Answer with a whole number of days."
_NOTICES = {
    "delay": (
        "Our production line is backed up and {po} will ship {days} later than planned.",
        "Heads up: the container for {po} missed its vessel. Expect it {days} after the original date.",
        "We need to move the delivery of {po} back by {days}.",
        "Unfortunately {po} won't make the agreed date; please add {days} to the schedule.",
        "Customs is holding the goods for {po}. Realistic arrival is {days} behind the date we gave you.",
        "{po} is running behind, we're looking at {days} past the due date. Everything else stays as agreed.",
    ),
    "cancellation": (
        "We are unable to fulfil {po} and have to withdraw from it entirely.",
        "The goods on {po} are no longer made on our side, so we will not be shipping this order.",
        "Please treat {po} as void. We can't supply it.",
        "Because of a factory closure we're pulling out of {po}; nothing will ship.",
        "Regretfully we must call off {po}. You will need to source this elsewhere.",
        "We cannot deliver {po} at all, now or later. Apologies for the trouble.",
    ),
    "price_change": (
        "Raw material costs went up, so the unit cost on {po} will be {pct}% higher than quoted. Delivery is unaffected.",
        "We have to revise the quote for {po}: a new rate applies from this shipment onward.",
        "Please note a {pct}% surcharge is being added to {po}. The ship date stands.",
        "Our tariff schedule changed; the invoice for {po} will come in above the agreed figure.",
        "Starting with {po}, each unit is billed at our updated list rate rather than last quarter's.",
        "Freight rates jumped again, so we can't hold the old numbers on {po}. Revised figures attached.",
    ),
    "confirmation": (
        "{po} is received and scheduled; it will ship on the agreed date.",
        "Acknowledging {po}. Everything is in stock and on track.",
        "All good with {po}, quantities and date are as you requested.",
        "We've booked {po} into production, no changes on our end.",
        "Thanks for {po}. Accepted as written, at the quoted rates.",
        "Just confirming we have {po} and will deliver to the dock as planned.",
    ),
}
_NOTICES_UNCLEAR = (
    (("delay", "cancellation"), "We've hit a supply problem on {po}. It will either ship late or not at all; we'll know more next week."),
    (("delay", "confirmation"), "{po} is scheduled and we'll do our best to hold the date, though our carrier has warned of possible disruption."),
    (("price_change", "confirmation"), "{po} is accepted. Our rates are under review and may or may not affect this shipment."),
    (("cancellation", "price_change"), "At the quoted rate we can't see a way to supply {po}. Let us know how you'd like to proceed."),
    (("delay", "price_change"), "Getting {po} out on the agreed date would mean air freight at extra cost; otherwise it goes by sea. Your call."),
)
_DAY_WORDS = {1: ("one day", "a day"), 2: ("two days",), 3: ("three days",), 4: ("four days",), 5: ("five days",), 7: ("a week", "one week", "seven days"),
              10: ("ten days",), 14: ("two weeks", "a fortnight"), 21: ("three weeks",), 28: ("four weeks",)}


def _days_text(b: Builder, days: int) -> str:
    plain = f"{days} day{'' if days == 1 else 's'}"
    if days in _DAY_WORDS and b.rng.random() < 0.6:
        return b.rng.choice(_DAY_WORDS[days])
    return plain


def gen_notice(b: Builder) -> None:
    rng = b.rng
    whs = _depot(b)
    limit = b.table("rules")[0]["max_supplier_delay_days"]
    case = b.case = rng.choice(("delay", "delay", "delay_at_limit", "delay_too_long", "cancellation", "cancellation", "price_change", "confirmation", "confirmation"))
    kind = "delay" if case.startswith("delay") else case
    supplier = _supplier(b)
    prods = [_product(b, supplier) for _ in range(rng.randrange(1, 4))]
    for p in prods:
        _stock(b, p, rng.choice(whs))
    status = "open" if kind == "confirmation" else rng.choice(("open", "confirmed"))
    po, _ = _po(b, supplier, rng.choice(whs), status, [(p, rng.randrange(1, 15) * 10, 0) for p in prods], expected_in=rng.randrange(2, 30))
    if rng.random() < 0.5:  # an older order with the same supplier that the message is not about
        _po(b, supplier, rng.choice(whs), rng.choice(("received", "confirmed")), [(rng.choice(prods), 20, 0)])
    days = {"delay": rng.randrange(1, limit + 1), "delay_at_limit": limit, "delay_too_long": limit + rng.choice((1, 1, rng.randrange(2, 15)))}.get(case, 0)
    unclear = b.borderline()
    between, core = rng.choice(_NOTICES_UNCLEAR) if unclear else ((), rng.choice(_NOTICES[kind]))
    core = core.format(po=po["id"], days=_days_text(b, days), pct=rng.randrange(3, 19))
    text = message(rng, core, supplier["contact_name"], extra=("Let us know if you have questions.", f"This concerns your order with {supplier['name']}.", "Sorry for the short notice."), filler=_SUPPLIER_FILLER)
    if unclear:
        case = b.case = kind = "unclear"
        b.unsure(Q_NOTICE, text, between)
    else:
        b.label(Q_NOTICE, text, kind)
    if kind == "delay":
        b.label(Q_DELAY_DAYS, text, days)
    b.inputs = {"po_id": po["id"], "message": text}
    b.ask = rng.choice((
        f"{supplier['name']} wrote in about {po['id']}. Read it and update the order accordingly.",
        f"Supplier email on purchase order {po['id']}: process it per the procurement playbook.",
        f"Handle this message from {supplier['contact_name']} at {supplier['name']} regarding {po['id']}.",
    ))
    expected_on, action = po["expected_on"], "escalated"
    if unclear:
        b.expect_insert("reviews", subject_id=po["id"], reason="needs_review")
    elif case in ("delay", "delay_at_limit"):
        expected_on, action = add_days(po["expected_on"], days), "date_pushed"
        b.expect_update("purchase_orders", po["id"], expected_on=expected_on)
    elif case == "delay_too_long":
        b.expect_insert("reviews", subject_id=po["id"], reason="long_delay")
    elif kind == "cancellation":
        action = "cancelled"
        b.expect_update("purchase_orders", po["id"], status="cancelled")
        for p in prods:
            b.expect_update("products", p["id"], supply_risk=True)
    elif kind == "price_change":
        b.expect_insert("reviews", subject_id=po["id"], reason="price_change")
    else:
        action = "confirmed"
        b.expect_update("purchase_orders", po["id"], status="confirmed")
    b.output = {"kind": kind, "action": action, "expected_on": expected_on}


def solve_notice(w, inp, judge):
    kind = judge(Q_NOTICE, inp["message"])
    po = w.call("get_purchase_order", {"po_id": inp["po_id"]})["purchase_order"]
    out = {"kind": kind, "action": "escalated", "expected_on": po["expected_on"]}
    if kind == UNSURE:
        w.call("request_review", {"subject_id": po["id"], "reason": "needs_review", "note": "The supplier's message could be read more than one way."})
        return {**out, "kind": "unclear"}
    if kind == "delay":
        days = int(judge(Q_DELAY_DAYS, inp["message"]))
        if days > w.call("get_warehouse_rules", {})["rules"]["max_supplier_delay_days"]:
            w.call("request_review", {"subject_id": po["id"], "reason": "long_delay", "note": f"Supplier announced a {days}-day delay."})
            return out
        new = add_days(po["expected_on"], days)
        w.call("push_expected_date", {"po_id": po["id"], "expected_on": new})
        return {"kind": kind, "action": "date_pushed", "expected_on": new}
    if kind == "cancellation":
        w.call("cancel_purchase_order", {"po_id": po["id"]})
        for product_id in sorted({line["product_id"] for line in po["lines"]}):
            w.call("flag_product", {"product_id": product_id, "flag": "supply_risk"})
        return {**out, "action": "cancelled"}
    if kind == "price_change":
        w.call("request_review", {"subject_id": po["id"], "reason": "price_change", "note": "Supplier announced a price change on this order."})
        return out
    w.call("confirm_purchase_order", {"po_id": po["id"]})
    return {**out, "action": "confirmed"}


app.family(
    name="supplier_notice", split="heldout_family", title="Act on a supplier's message about a purchase order",
    task=(
        "Read a supplier's message about one purchase order, decide what it is mainly telling us, and act:\n"
        "- delay (the goods will arrive later than planned): work out how many days later. If that number is greater than "
        "max_supplier_delay_days from get_warehouse_rules (the limit differs between companies; exactly the limit is still "
        "fine), change nothing on the order and request a review with the purchase order id as subject_id and reason "
        "'long_delay'. Otherwise push the order's expected_on date later by that many days.\n"
        "- cancellation (the supplier will not deliver the order at all): cancel the purchase order and set the "
        "'supply_risk' flag on every product that appears on its lines.\n"
        "- price_change (the supplier is charging more than agreed): change nothing on the order; request a review with the "
        "purchase order id as subject_id and reason 'price_change'.\n"
        "- confirmation (the supplier accepts the order as placed): mark the purchase order confirmed.\n"
        "The action is date_pushed, cancelled, confirmed, or escalated (for any review). expected_on in the output is "
        "the order's expected date after your action (unchanged unless you pushed it).\n"
        "If the message is genuinely ambiguous (it leaves open which of two of these it is), do not guess: change nothing on "
        "the order, request a review with the purchase order id as subject_id and reason 'needs_review', and report kind "
        "'unclear' with action escalated."
    ),
    needs=["get_purchase_order", "get_warehouse_rules", "push_expected_date", "cancel_purchase_order", "flag_product", "request_review", "confirm_purchase_order"],
    distractors=["set_po_status", "order_product", "delete_product", "get_supplier"],
    input_schema=obj(po_id=S("Purchase order the message is about"), message=S("The supplier's message, verbatim")),
    output_schema=obj(kind=S("What the message is about, 'unclear' if it is ambiguous", NOTICE_OPTIONS + ["unclear"]), action=S("Action taken", ["date_pushed", "cancelled", "confirmed", "escalated"]),
                      expected_on=S("Expected delivery date of the order after the action, YYYY-MM-DD")),
    gen=gen_notice, solver=solve_notice,
    questions={
        "kind": {"question": Q_NOTICE, "type": "choice", "options": NOTICE_OPTIONS, "text": "supplier message"},
        "delay_days": {"question": Q_DELAY_DAYS, "type": "integer", "text": "supplier message (asked only when the kind is delay)"},
    },
    skills=["judgment", "extract", "arithmetic", "policy", "loop", "escalate"],
    hard="A four-way branch on the meaning of a noisy email; the delay branch needs a number extracted from prose ('a fortnight'), date arithmetic and a limit read from the world; cancellation fans out to one write per product on the order.",
)

# --- family: damage_writeoff --------------------------------------------------------------------------------

Q_UNSELLABLE = "According to this inspection note, are the damaged units unfit to be sold at all (even at a discount)?"
_NOTE_UNSELLABLE = (
    "Pallet tipped in the aisle; {n} units of {item} crushed beyond repair.",
    "Water got into the cartons. The {item} inside are mouldy and can't go out to anyone.",
    "{n} x {item}: casing shattered, internal parts exposed. Scrap.",
    "Forklift tine went straight through the boxes. Contents destroyed, {n} units.",
    "Leak from a drum on the rack above; these {item} are contaminated and have to be disposed of.",
    "Dropped from the top rack. All {n} fail the basic function test, not fit for any sales channel.",
)
_NOTE_SELLABLE = (
    "Outer cartons are scuffed and dented but the {item} inside test fine.",
    "Shrink wrap torn and labels smudged on {n} units; the product itself is untouched and can be sold once rewrapped.",
    "Minor cosmetic scratches on the {item}. Works perfectly, could go out at a discount.",
    "Boxes got wet on one corner and dried out. Contents checked and OK, packaging just looks rough.",
    "Retail box crushed on {n} units of {item}, item intact and fully working.",
    "Small paint chips only on {n} units. Functionally sound; fine for the outlet shelf.",
)
_NOTE_UNCLEAR = (
    "Cartons of {item} soaked through on the lower tier; not opened yet, contents untested.",
    "{n} units of {item} took a knock when the rack shifted. No visible damage, function not checked.",
    "Pallet of {item} dropped about a metre. Some may be fine, some may not; needs a proper test.",
    "Seal broken on {n} x {item}. Can't tell from the outside whether the product is affected.",
)
_NOTE_TAIL = ("Photos attached.", "Checked at the returns bench.", "Found during the morning walk-round.", "Reported by the night shift.", "Bay cleared and taped off.", "", "")


def gen_damage(b: Builder) -> None:
    rng = b.rng
    whs = _depot(b)
    limit = b.table("rules")[0]["writeoff_limit_cents"]
    case = b.case = rng.choice(("write_off", "write_off", "write_off_at_limit", "over_limit", "over_limit", "b_stock", "b_stock", "b_stock_high_value"))
    if case == "write_off_at_limit":
        units = rng.choice((1, 2, 4, 5, 8, 10, 20, 25))
        unit_cost = limit // units
    else:
        units = rng.randrange(1, 21)
        if case in ("over_limit", "b_stock_high_value"):
            unit_cost = limit // units + rng.choice((1, rng.randrange(2, 4000)))
        elif case == "write_off":
            unit_cost = rng.randrange(max(50, limit // units // 20), limit // units + 1)
        else:
            unit_cost = price(rng, 300, 12000)
    prod = _product(b, _supplier(b), unit_cost_cents=unit_cost)
    wh = rng.choice(whs)
    on_hand, seconds = units + rng.choice((0, rng.randrange(1, 250))), rng.choice((0, 0, rng.randrange(1, 15)))
    row = _stock(b, prod, wh, on_hand=on_hand, b_stock=seconds)
    for other in whs:
        if other["id"] != wh["id"] and rng.random() < 0.4:
            _stock(b, prod, other)
    rng.shuffle(b.table("stock"))
    unsellable = not case.startswith("b_stock")
    unclear = b.borderline()
    note = rng.choice(_NOTE_UNCLEAR if unclear else _NOTE_UNSELLABLE if unsellable else _NOTE_SELLABLE).format(n=units, item=prod["name"])
    note = " ".join(p for p in (rng.choice(("", "", "Insp. note:", f"{wh['name']}, bay {rng.randrange(1, 40)}:")), note, rng.choice(_NOTE_TAIL)) if p)
    if unclear:
        b.case = "unclear"
        b.unsure(Q_UNSELLABLE, note)
    else:
        b.label(Q_UNSELLABLE, note, unsellable)
    b.inputs = {"sku": prod["sku"], "warehouse_id": wh["id"], "units": units, "note": note}
    b.ask = rng.choice((
        f"Damage report from {wh['name']} ({wh['id']}): {units} units of {prod['sku']}. Deal with the stock.",
        f"Inspector flagged {units} x {prod['sku']} at {wh['id']} as damaged. Process per the write-off rules.",
        f"Handle the damaged-goods note for {prod['sku']} in warehouse {wh['id']}.",
    ))
    value = units * unit_cost
    if unclear:
        b.expect_insert("reviews", subject_id=prod["id"], reason="needs_review")
        unsellable, action = False, "needs_review"
    elif not unsellable:
        b.expect_update("stock", row["id"], on_hand=on_hand - units, b_stock=seconds + units)
        b.expect_insert("adjustments", product_id=prod["id"], warehouse_id=wh["id"], kind="b_stock", qty=units)
        action = "b_stock"
    elif case == "over_limit":
        assert value > limit
        b.expect_insert("reviews", subject_id=prod["id"], reason="writeoff_over_limit")
        action = "escalated"
    else:
        assert value <= limit
        b.expect_update("stock", row["id"], on_hand=on_hand - units)
        b.expect_insert("adjustments", product_id=prod["id"], warehouse_id=wh["id"], kind="write_off", qty=units)
        action = "written_off"
    b.output = {"unsellable": unsellable, "action": action, "value_cents": value}


def solve_damage(w, inp, judge):
    prod = w.call("lookup_product", {"sku": inp["sku"]})["product"]
    value = inp["units"] * prod["unit_cost_cents"]
    unsellable = judge(Q_UNSELLABLE, inp["note"])
    if unsellable == UNSURE:
        w.call("request_review", {"subject_id": prod["id"], "reason": "needs_review", "note": "The inspection note does not say whether the units can still be sold."})
        return {"unsellable": False, "action": "needs_review", "value_cents": value}
    if not unsellable:
        w.call("adjust_stock", {"product_id": prod["id"], "warehouse_id": inp["warehouse_id"], "kind": "b_stock", "qty": inp["units"], "note": "Cosmetic damage, moved to B-stock."})
        return {"unsellable": False, "action": "b_stock", "value_cents": value}
    if value > w.call("get_warehouse_rules", {})["rules"]["writeoff_limit_cents"]:
        w.call("request_review", {"subject_id": prod["id"], "reason": "writeoff_over_limit", "note": f"Write-off of {inp['units']} units exceeds the limit."})
        return {"unsellable": True, "action": "escalated", "value_cents": value}
    w.call("adjust_stock", {"product_id": prod["id"], "warehouse_id": inp["warehouse_id"], "kind": "write_off", "qty": inp["units"], "note": "Damaged beyond sale."})
    return {"unsellable": True, "action": "written_off", "value_cents": value}


app.family(
    name="damage_writeoff", split="heldout_family", title="Write off, downgrade or escalate damaged units from an inspector's note",
    task=(
        "An inspector reports damaged units of one product at one warehouse. Read the note and decide whether the units are "
        "unsellable (cannot be sold at all, even at a discount) or still sellable with cosmetic or packaging damage. "
        "value_cents is always units x the product's unit_cost_cents.\n"
        "- Still sellable: move the units to B-stock with adjust_stock kind 'b_stock', whatever their value. Action b_stock.\n"
        "- Unsellable and value_cents is less than or equal to writeoff_limit_cents (from get_warehouse_rules; the limit "
        "differs between companies): remove the units with adjust_stock kind 'write_off'. Action written_off.\n"
        "- Unsellable and value_cents is greater than the limit: do not touch the stock; request a review with the product "
        "id as subject_id and reason 'writeoff_over_limit'. Action escalated.\n"
        "If the note is genuinely ambiguous about whether the units can still be sold (for example, they have not been "
        "opened or tested), do not guess and do not touch the stock: request a review with the product id as subject_id and "
        "reason 'needs_review', and report unsellable false with action needs_review."
    ),
    needs=["lookup_product", "get_warehouse_rules", "adjust_stock", "request_review"],
    distractors=["delete_product", "flag_product", "move_stock", "list_stock_levels"],
    input_schema=obj(sku=S("SKU code of the damaged product"), warehouse_id=S("Warehouse where the damage was found"), units=I("Number of damaged units"),
                     note=S("The inspector's note, verbatim")),
    output_schema=obj(unsellable=B("Whether the note says the units cannot be sold at all"), action=S("Action taken", ["written_off", "b_stock", "escalated", "needs_review"]),
                      value_cents=I("units x unit cost, in cents")),
    gen=gen_damage, solver=solve_damage,
    questions={"unsellable": {"question": Q_UNSELLABLE, "type": "boolean", "text": "inspector note"}},
    skills=["judgment", "lookup", "arithmetic", "policy", "escalate"],
    hard="The branch depends on a terse inspector's note; the value limit read from the world applies only to the unsellable branch (high-value B-stock must not escalate), with an exact at-limit edge.",
)
