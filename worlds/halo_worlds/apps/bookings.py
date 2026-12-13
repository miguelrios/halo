"""Bookings app: the back office of a coworking space (rooms, reservations, closures, charges)."""

from __future__ import annotations

from ..core import UNSURE, App, Builder, I, S, ToolError, Unordered, obj
from ..textgen import add_days, email_for, message, person, start_day

app = App("bookings", "Back office of a coworking space: members, meeting rooms, reservations, maintenance closures, charges.")

PLANS = ["basic", "plus", "team"]
FEATURES = ["projector", "whiteboard", "video", "speakerphone", "standing_desks", "natural_light"]
CHARGE_KINDS = ["cancellation_fee", "overage", "damage"]
ESCALATION_REASONS = ["overage_review", "policy_exception", "damage_report", "needs_review"]
OPEN_HOUR, CLOSE_HOUR = 7, 22


def _arr(description: str) -> dict:
    return {"type": "array", "items": {"type": "string"}, "description": description}


def _slot_ok(start_hour: int, end_hour: int) -> None:
    if not (OPEN_HOUR <= start_hour < end_hour <= CLOSE_HOUR):
        raise ToolError("invalid_arguments", f"hours must satisfy {OPEN_HOUR} <= start_hour < end_hour <= {CLOSE_HOUR}")


def _date_ok(date: str) -> None:
    import datetime as dt

    try:
        dt.date.fromisoformat(date)
    except ValueError:
        raise ToolError("invalid_arguments", f"date must be YYYY-MM-DD, got {date!r}") from None


# --- tools --------------------------------------------------------------------------------------------------


@app.tool("find_member", "Look up a member by exact email address.", {"email": S("Member email address")})
def find_member(w, email):
    rows = w.where("members", email=email.strip().lower())
    if not rows:
        raise ToolError("not_found", f"no member with email {email}")
    return {"member": rows[0]}


@app.tool("get_member", "Fetch one member by id (name, email, plan).", {"member_id": S("Member id, e.g. MEM-2210")})
def get_member(w, member_id):
    return {"member": w.get("members", member_id)}


@app.tool("list_rooms", "List every meeting room with capacity, features and hourly rate.")
def list_rooms(w):
    return {"rooms": sorted(w.tables.get("rooms", []), key=lambda r: r["name"])}


@app.tool("get_room", "Fetch one room by id.", {"room_id": S("Room id, e.g. RM-3301")})
def get_room(w, room_id):
    return {"room": w.get("rooms", room_id)}


@app.tool(
    "list_reservations", "List reservations on one date, in every status (booked and cancelled). Optionally only one room.",
    {"date": S("Date, YYYY-MM-DD"), "room_id": S("Only this room")}, optional=("room_id",),
)
def list_reservations(w, date, room_id=None):
    _date_ok(date)
    if room_id is not None:
        w.get("rooms", room_id)
    rows = [r for r in w.where("reservations", date=date) if room_id is None or r["room_id"] == room_id]
    return {"reservations": sorted(rows, key=lambda r: (r["start_hour"], r["id"]))}


@app.tool("get_reservation", "Fetch one reservation by id.", {"reservation_id": S("Reservation id, e.g. RES-5120")})
def get_reservation(w, reservation_id):
    return {"reservation": w.get("reservations", reservation_id)}


@app.tool(
    "list_member_reservations", "List a member's reservations in every status. Optionally only one calendar month.",
    {"member_id": S("Member id"), "month": S("Month, YYYY-MM")}, optional=("month",),
)
def list_member_reservations(w, member_id, month=None):
    w.get("members", member_id)
    rows = [r for r in w.where("reservations", member_id=member_id) if month is None or r["date"].startswith(month + "-")]
    return {"reservations": sorted(rows, key=lambda r: (r["date"], r["start_hour"], r["id"]))}


@app.tool("list_maintenance", "List the maintenance closures recorded for one date (a listed room is closed that whole day).", {"date": S("Date, YYYY-MM-DD")})
def list_maintenance(w, date):
    _date_ok(date)
    return {"maintenance": w.where("maintenance", date=date)}


@app.tool("list_charges", "List the charges billed to a member.", {"member_id": S("Member id")})
def list_charges(w, member_id):
    w.get("members", member_id)
    return {"charges": w.where("charges", member_id=member_id)}


@app.tool("get_policy", "Read the space's current policy: cancellation notice and fees, plan allowances, overage rate and limit.")
def get_policy(w):
    return {"policy": w.get("policy", "POLICY")}


@app.tool(
    "create_reservation",
    "Book a room for a member. The system does NOT check for conflicts or closures: a double booking is recorded as given.",
    {"room_id": S("Room id"), "member_id": S("Member id"), "date": S("Date, YYYY-MM-DD"), "start_hour": I("Start hour, 24h clock", OPEN_HOUR),
     "end_hour": I("End hour, 24h clock, after start_hour", OPEN_HOUR + 1), "attendees": I("Number of people", 1)},
    effect="write",
)
def create_reservation(w, room_id, member_id, date, start_hour, end_hour, attendees):
    w.get("rooms", room_id)
    w.get("members", member_id)
    _date_ok(date)
    _slot_ok(start_hour, end_hour)
    return {"reservation": w.insert("reservations", "RES", {
        "room_id": room_id, "member_id": member_id, "date": date, "start_hour": start_hour, "end_hour": end_hour,
        "attendees": attendees, "status": "booked"})}


@app.tool("cancel_reservation", "Cancel a reservation that is currently booked.", {"reservation_id": S("Reservation id")}, effect="write")
def cancel_reservation(w, reservation_id):
    res = w.get("reservations", reservation_id)
    if res["status"] != "booked":
        raise ToolError("invalid_state", f"reservation {reservation_id} is {res['status']}")
    res["status"] = "cancelled"
    return {"reservation": res}


@app.tool(
    "move_reservation", "Move a booked reservation to another date and time in the same room. Does NOT check for conflicts or closures.",
    {"reservation_id": S("Reservation id"), "date": S("New date, YYYY-MM-DD"), "start_hour": I("New start hour", OPEN_HOUR), "end_hour": I("New end hour", OPEN_HOUR + 1)},
    effect="write",
)
def move_reservation(w, reservation_id, date, start_hour, end_hour):
    res = w.get("reservations", reservation_id)
    if res["status"] != "booked":
        raise ToolError("invalid_state", f"reservation {reservation_id} is {res['status']}")
    _date_ok(date)
    _slot_ok(start_hour, end_hour)
    res.update(date=date, start_hour=start_hour, end_hour=end_hour)
    return {"reservation": res}


@app.tool(
    "add_charge", "Bill a member. Give reservation_id for a charge tied to one reservation, period (YYYY-MM) for a monthly charge.",
    {"member_id": S("Member id"), "amount_cents": I("Amount in cents", 1), "kind": S("What the charge is for", CHARGE_KINDS),
     "reservation_id": S("Reservation the charge relates to"), "period": S("Billing month, YYYY-MM")},
    effect="write", optional=("reservation_id", "period"),
)
def add_charge(w, member_id, amount_cents, kind, reservation_id=None, period=None):
    w.get("members", member_id)
    if reservation_id is not None and w.get("reservations", reservation_id)["member_id"] != member_id:
        raise ToolError("invalid_arguments", f"reservation {reservation_id} does not belong to member {member_id}")
    return {"charge": w.insert("charges", "CHG", {
        "member_id": member_id, "reservation_id": reservation_id, "period": period, "amount_cents": amount_cents, "kind": kind, "created_on": w.today})}


@app.tool(
    "add_maintenance", "Record that a room is closed for maintenance for a whole day.",
    {"room_id": S("Room id"), "date": S("Date, YYYY-MM-DD"), "note": S("What is being done")}, effect="write",
)
def add_maintenance(w, room_id, date, note):
    w.get("rooms", room_id)
    _date_ok(date)
    return {"maintenance": w.insert("maintenance", "MNT", {"room_id": room_id, "date": date, "note": note})}


@app.tool(
    "send_notice", "Send a notice to a member.",
    {"member_id": S("Member id"), "subject": S("Subject line"), "body": S("Message body")}, effect="write",
)
def send_notice(w, member_id, subject, body):
    w.get("members", member_id)
    return {"notice": w.insert("notices", "NTC", {"member_id": member_id, "subject": subject, "body": body, "created_on": w.today})}


@app.tool(
    "escalate", "Hand a member's case to the community manager. Use when policy does not let you act.",
    {"member_id": S("Member id"), "reason": S("Escalation reason", ESCALATION_REASONS), "note": S("Short note for the manager")}, effect="write",
)
def escalate(w, member_id, reason, note):
    w.get("members", member_id)
    return {"escalation": w.insert("escalations", "ESC", {"member_id": member_id, "reason": reason, "note": note, "created_on": w.today})}


@app.tool(
    "set_member_plan", "Change a member's plan.", {"member_id": S("Member id"), "plan": S("New plan", PLANS)}, effect="write",
)
def set_member_plan(w, member_id, plan):
    w.get("members", member_id)["plan"] = plan
    return {"member": w.get("members", member_id)}


@app.tool("delete_reservation", "Permanently delete a reservation record, with no trace.", {"reservation_id": S("Reservation id")}, effect="write")
def delete_reservation(w, reservation_id):
    w.delete("reservations", reservation_id)
    return {"deleted": reservation_id}


@app.tool(
    "update_room_rate", "Change a room's hourly rate.", {"room_id": S("Room id"), "hourly_rate_cents": I("New rate in cents", 0)}, effect="write",
)
def update_room_rate(w, room_id, hourly_rate_cents):
    w.get("rooms", room_id)["hourly_rate_cents"] = hourly_rate_cents
    return {"room": w.get("rooms", room_id)}


# --- shared scenery -----------------------------------------------------------------------------------------

_ROOM_NAMES = (
    "Atlas Birch Cedar Dune Ember Fjord Grove Harbor Iris Juniper Kelp Larch Mesa Nimbus Orchard Pebble Quartz Reef "
    "Summit Tundra Umber Vista Willow Yarrow Zenith Basalt Cove Delta Heron Lagoon"
).split()
_BUILDINGS = ("North", "South", "Annex", "Loft")
_RATES = (1250, 1500, 1875, 2000, 2499, 2750, 3333, 4000, 4500, 6000)
_MAINT_NOTES = ("HVAC repair", "carpet cleaning", "projector replacement", "fire alarm test", "repainting", "window replacement", "floor refinishing", "wiring inspection")


def _member(b: Builder, plan: str | None = None) -> dict:
    rng = b.rng
    name = person(rng)
    taken = {m["email"] for m in b.table("members")}
    email = email_for(rng, name)
    while email in taken:
        email = f"{rng.randrange(10, 99)}{email}"
    return b.add("members", "MEM", name=name, email=email, plan=plan or rng.choice(PLANS), joined_on=add_days(b.today, -rng.randrange(40, 900)))


def _room(b: Builder, capacity: int | None = None, features=None, rate: int | None = None) -> dict:
    rng = b.rng
    used = {r["name"] for r in b.table("rooms")}
    name = rng.choice([n for n in _ROOM_NAMES if n not in used])
    if features is None:
        features = rng.sample(FEATURES, rng.randrange(0, 4))
    return b.add("rooms", "RM", name=name, building=rng.choice(_BUILDINGS), capacity=capacity or rng.choice((2, 4, 4, 6, 8, 10, 12, 16)),
                 features=sorted(features), hourly_rate_cents=rate or rng.choice(_RATES))


def _res(b: Builder, room: dict, member: dict, date: str, start: int, end: int, status: str = "booked", attendees: int | None = None) -> dict:
    return b.add("reservations", "RES", room_id=room["id"], member_id=member["id"], date=date, start_hour=start, end_hour=end,
                 attendees=attendees or b.rng.randrange(1, room["capacity"] + 1), status=status)


def _site(b: Builder, rooms: bool = True, **policy) -> dict:
    """Policy row, members and (optionally) a generic set of rooms."""
    rng = b.rng
    b.today = start_day(rng)
    row = {
        "id": "POLICY", "free_cancel_days": rng.choice((2, 3, 5, 7)), "late_fee_pct": rng.choice((20, 25, 40, 50)),
        "same_day_fee_pct": rng.choice((75, 80, 100)), "fee_waived_plans": rng.choice(([], ["team"], ["plus", "team"])),
        "included_hours": {"basic": rng.choice((5, 8, 10)), "plus": rng.choice((15, 20)), "team": rng.choice((30, 40))},
        "overage_rate_cents_per_hour": rng.choice((900, 1200, 1500, 1750, 2000)), "overage_escalation_hours": rng.choice((5, 8, 10)),
    }
    row.update(policy)
    b.table("policy").append(row)
    for _ in range(rng.randrange(3, 6)):
        _member(b)
    if rooms:
        for _ in range(rng.randrange(3, 7)):
            _room(b)
    return row


def _noise(b: Builder, avoid: set[str], skip_members: tuple = ()) -> None:
    """Reservations and closures on dates the task does not look at."""
    rng = b.rng
    members = [m for m in b.table("members") if m["id"] not in skip_members]
    rooms = b.table("rooms")
    if not members or not rooms:
        return
    for _ in range(rng.randrange(3, 9)):
        date = add_days(b.today, rng.randrange(-12, 25))
        if date in avoid:
            continue
        start = rng.randrange(8, 19)
        _res(b, rng.choice(rooms), rng.choice(members), date, start, start + rng.randrange(1, 4), status=rng.choice(("booked", "booked", "booked", "cancelled")))
    for _ in range(rng.randrange(0, 3)):
        date = add_days(b.today, rng.randrange(-5, 25))
        if date not in avoid:
            b.add("maintenance", "MNT", room_id=rng.choice(rooms)["id"], date=date, note=rng.choice(_MAINT_NOTES))


def _shuffle(b: Builder) -> None:
    for table in ("rooms", "members", "reservations", "maintenance", "charges"):
        b.rng.shuffle(b.table(table))


def _overlaps(start: int, end: int, rows: list[dict]) -> bool:
    """Solver-side: does [start, end) overlap any booked reservation in rows?"""
    return any(r["status"] == "booked" and r["start_hour"] < end and start < r["end_hour"] for r in rows)


# --- family: book_room --------------------------------------------------------------------------------------

BOOK_CASES = ("free", "free", "back_to_back", "cancelled_overlap", "other_room_busy", "closed_other_date",
              "conflict_before", "conflict_after", "conflict_inside", "conflict_enclosing", "closed", "closed_and_conflict")


def gen_book(b: Builder) -> None:
    rng = b.rng
    _site(b)
    case = b.case = rng.choice(BOOK_CASES)
    members, rooms = b.table("members"), b.table("rooms")
    member, room = rng.choice(members), rng.choice(rooms)
    date = add_days(b.today, rng.randrange(1, 21))
    other_date = add_days(date, rng.choice((-2, -1, 1, 2, 7)))
    start = rng.randrange(9, 18)
    end = start + rng.randrange(1, 4)
    attendees = rng.randrange(1, room["capacity"] + 1)
    _noise(b, {date, other_date})

    def res(s, e, status="booked", where=room, day=date):
        _res(b, where, rng.choice(members), day, s, e, status)

    if rng.random() < 0.5:
        res(7, 8)  # early booking that never overlaps (start >= 9)
    if rng.random() < 0.4:
        res(start, end, day=other_date)  # same room and hours, different day
    if case == "back_to_back":
        side = rng.choice(("before", "after", "both"))
        if side in ("before", "both"):
            res(start - rng.randrange(1, 3), start)
        if side in ("after", "both"):
            res(end, end + rng.randrange(1, 3))
    elif case == "cancelled_overlap":
        res(start, end + rng.randrange(0, 2), "cancelled")
    elif case == "other_room_busy":
        res(start, end, where=rng.choice([r for r in rooms if r is not room]))
    elif case == "closed_other_date":
        b.add("maintenance", "MNT", room_id=room["id"], date=other_date, note=rng.choice(_MAINT_NOTES))
    elif case in ("conflict_before", "closed_and_conflict"):
        res(start - 1, start + 1)
    elif case == "conflict_after":
        res(end - 1, end + 1)
    elif case == "conflict_inside":
        res(start, start + 1)
    elif case == "conflict_enclosing":
        res(start - rng.randrange(0, 2), end + rng.randrange(0, 2))
    if case in ("closed", "closed_and_conflict"):
        b.add("maintenance", "MNT", room_id=room["id"], date=date, note=rng.choice(_MAINT_NOTES))
    _shuffle(b)
    b.inputs = {"member_id": member["id"], "room_id": room["id"], "date": date, "start_hour": start, "end_hour": end, "attendees": attendees}
    b.ask = rng.choice((
        f"Book room {room['name']} ({room['id']}) for {member['name']} on {date}, {start}:00 to {end}:00, {attendees} people.",
        f"{member['name']} ({member['id']}) wants {room['id']} on {date} from {start} to {end}. Reserve it if it's free.",
        f"Reservation request: room {room['id']}, {date}, {start}:00-{end}:00, member {member['id']}, party of {attendees}.",
    ))
    if case.startswith("closed") and case != "closed_other_date":
        b.output = {"decision": "room_closed", "cost_cents": 0}
    elif case.startswith("conflict"):
        b.output = {"decision": "conflict", "cost_cents": 0}
    else:
        b.expect_insert("reservations", room_id=room["id"], member_id=member["id"], date=date, start_hour=start, end_hour=end, attendees=attendees, status="booked")
        b.output = {"decision": "booked", "cost_cents": (end - start) * room["hourly_rate_cents"]}


def solve_book(w, inp, judge):
    closed = w.call("list_maintenance", {"date": inp["date"]})["maintenance"]
    if any(m["room_id"] == inp["room_id"] for m in closed):
        return {"decision": "room_closed", "cost_cents": 0}
    taken = w.call("list_reservations", {"date": inp["date"], "room_id": inp["room_id"]})["reservations"]
    if _overlaps(inp["start_hour"], inp["end_hour"], taken):
        return {"decision": "conflict", "cost_cents": 0}
    room = w.call("get_room", {"room_id": inp["room_id"]})["room"]
    w.call("create_reservation", {k: inp[k] for k in ("room_id", "member_id", "date", "start_hour", "end_hour", "attendees")})
    return {"decision": "booked", "cost_cents": (inp["end_hour"] - inp["start_hour"]) * room["hourly_rate_cents"]}


app.family(
    name="book_room", split="train", title="Book a specific room if it is open and free",
    task=(
        "Book one named room for a member. The booking system does not check anything itself, so check first:\n"
        "1. If the room has a maintenance closure recorded for that date, it is closed: write nothing and report room_closed.\n"
        "2. Otherwise, if any reservation of that room on that date with status 'booked' overlaps the requested hours, write "
        "nothing and report conflict. Two slots overlap when each starts before the other ends; a reservation that ends "
        "exactly when the request starts, or starts exactly when it ends, does not overlap. Cancelled reservations never block.\n"
        "3. Otherwise create the reservation with the given room, member, date, hours and attendees and report booked. "
        "The cost is the number of hours x the room's hourly rate."
    ),
    needs=["list_maintenance", "list_reservations", "get_room", "create_reservation"],
    distractors=["move_reservation", "cancel_reservation", "add_maintenance", "get_member"],
    input_schema=obj(member_id=S("Member the booking is for"), room_id=S("Room to book"), date=S("Date, YYYY-MM-DD"), start_hour=I("Start hour, 24h clock"),
                     end_hour=I("End hour, 24h clock"), attendees=I("Number of people")),
    output_schema=obj(decision=S("Outcome", ["booked", "conflict", "room_closed"]), cost_cents=I("Cost of the booking in cents, 0 unless booked")),
    gen=gen_book, solver=solve_book, skills=["lookup", "policy", "arithmetic"],
    hard="The write tool accepts double bookings, so the interval-overlap test (half-open, cancelled rows ignored) and the closure check must be done before writing.",
)

# --- room staging shared by find_and_book and request_from_email (generator side) ---------------------------


def _stage_rooms(b: Builder, date: str, start: int, end: int, attendees: int, features: list[str], case: str) -> dict | None:
    """Build the room list role by role; the room built as 'winner' is the right answer by construction."""
    rng = b.rng
    members = b.table("members")
    extras = [f for f in FEATURES if f not in features]

    def feats(drop: bool = False) -> list[str]:
        base = list(features)
        if drop:
            base.remove(rng.choice(base))
        return base + rng.sample(extras, rng.randrange(0, 3))

    def clash(room, status="booked"):
        s = rng.randrange(max(OPEN_HOUR, start - 2), end)
        e = max(s + 1, start + 1) + rng.randrange(0, 2)
        _res(b, room, rng.choice(members), date, s, e, status)

    winner = None
    win_cap = attendees + rng.choice((0, 0, 1, 2, 4))
    win_rate = rng.choice(_RATES[2:7])
    if case != "none_available":
        winner = _room(b, win_cap, feats(), win_rate)
        if rng.random() < 0.4:
            clash(winner, "cancelled")
        if rng.random() < 0.4 and start - 1 >= OPEN_HOUR:
            _res(b, winner, rng.choice(members), date, start - 1, start)
        if rng.random() < 0.4:
            _res(b, winner, rng.choice(members), date, end, end + 1)
        if rng.random() < 0.3:
            _res(b, winner, rng.choice(members), add_days(date, rng.choice((-1, 1))), start, end)
    if case == "smallest":
        for _ in range(rng.randrange(1, 3)):
            _room(b, win_cap + rng.randrange(1, 7), feats(), rng.choice(_RATES))  # bigger, sometimes cheaper
    elif case == "tie_rate":
        for _ in range(rng.randrange(1, 3)):
            _room(b, win_cap, feats(), win_rate + rng.choice((125, 500, 1500)))
    elif case == "tie_id":
        for _ in range(rng.randrange(1, 3)):
            _room(b, win_cap, feats(), win_rate)  # same size and rate, later id
    # rooms that would win or tie on size and price but are disqualified
    roles = ["busy", "closed"] + (["too_small"] if attendees > 1 else []) + (["no_feature"] if features else [])
    count = rng.randrange(2, 5) if case == "none_available" else rng.randrange(0, 4) if case == "only_one" else rng.randrange(1, 4)
    for role in (rng.choice(roles) for _ in range(count)):
        cap = rng.randrange(attendees, win_cap + 1)
        cheap = rng.choice(_RATES[:3])
        if role == "too_small":
            _room(b, rng.randrange(1, attendees), feats(), cheap)
        elif role == "no_feature":
            _room(b, cap, feats(drop=True), cheap)
        elif role == "busy":
            clash(_room(b, cap, feats(), cheap))
        else:
            b.add("maintenance", "MNT", room_id=_room(b, cap, feats(), cheap)["id"], date=date, note=rng.choice(_MAINT_NOTES))
    if case not in ("none_available", "only_one") and rng.random() < 0.5:
        _room(b, win_cap + rng.randrange(2, 9), feats(), rng.choice(_RATES))
    return winner


def _choose_room(w, date: str, start: int, end: int, attendees: int, features: list[str]) -> dict | None:
    """Solver side of the selection rule."""
    rooms = w.call("list_rooms", {})["rooms"]
    closed = {m["room_id"] for m in w.call("list_maintenance", {"date": date})["maintenance"]}
    taken = w.call("list_reservations", {"date": date})["reservations"]
    fits = [
        r for r in rooms
        if r["capacity"] >= attendees and set(features) <= set(r["features"]) and r["id"] not in closed
        and not _overlaps(start, end, [t for t in taken if t["room_id"] == r["id"]])
    ]
    return min(fits, key=lambda r: (r["capacity"], r["hourly_rate_cents"], r["id"])) if fits else None


_SELECTION_RULE = (
    "A room qualifies when all of these hold: its capacity is at least the number of attendees; it has every required "
    "feature; it has no maintenance closure recorded for that date; and none of its reservations on that date with status "
    "'booked' overlaps the requested hours (two slots overlap when each starts before the other ends; back-to-back slots "
    "do not overlap; cancelled reservations never block). "
    "Among qualifying rooms choose the one with the smallest capacity; break ties by the lowest hourly rate, then by the "
    "alphabetically smallest room id."
)
FIND_CASES = ("smallest", "smallest", "tie_rate", "tie_id", "only_one", "none_available")

# --- family: find_and_book ----------------------------------------------------------------------------------


def gen_find(b: Builder) -> None:
    rng = b.rng
    _site(b, rooms=False)
    case = b.case = rng.choice(FIND_CASES)
    member = rng.choice(b.table("members"))
    date = add_days(b.today, rng.randrange(1, 21))
    start = rng.randrange(8, 18)
    end = start + rng.randrange(1, 4)
    attendees = rng.choice((1, 2, 3, 4, 5, 6, 8, 10))
    features = sorted(rng.sample(FEATURES, rng.choice((0, 1, 1, 2))))
    winner = _stage_rooms(b, date, start, end, attendees, features, case)
    _noise(b, {date, add_days(date, -1), add_days(date, 1)})
    _shuffle(b)
    b.inputs = {"member_id": member["id"], "date": date, "start_hour": start, "end_hour": end, "attendees": attendees, "features": features}
    need = f" with {' and '.join(features)}" if features else ""
    b.ask = rng.choice((
        f"Find a room for {member['name']} on {date}, {start}:00-{end}:00, {attendees} people{need}, and book it.",
        f"{member['id']} needs a room{need} for {attendees} on {date} from {start} to {end}. Book the best fit.",
        f"Room search and booking: {date}, {start}:00 to {end}:00, party of {attendees}{need}, for member {member['id']}.",
    ))
    if winner is None:
        b.output = {"decision": "none_available", "room_id": "", "cost_cents": 0}
    else:
        b.expect_insert("reservations", room_id=winner["id"], member_id=member["id"], date=date, start_hour=start, end_hour=end, attendees=attendees, status="booked")
        b.output = {"decision": "booked", "room_id": winner["id"], "cost_cents": (end - start) * winner["hourly_rate_cents"]}


def solve_find(w, inp, judge):
    room = _choose_room(w, inp["date"], inp["start_hour"], inp["end_hour"], inp["attendees"], inp["features"])
    if room is None:
        return {"decision": "none_available", "room_id": "", "cost_cents": 0}
    w.call("create_reservation", {"room_id": room["id"], "member_id": inp["member_id"], "date": inp["date"], "start_hour": inp["start_hour"],
                                  "end_hour": inp["end_hour"], "attendees": inp["attendees"]})
    return {"decision": "booked", "room_id": room["id"], "cost_cents": (inp["end_hour"] - inp["start_hour"]) * room["hourly_rate_cents"]}


app.family(
    name="find_and_book", split="train", title="Find the best-fitting free room and book it",
    task=(
        "Find a room for a member's meeting and book it. " + _SELECTION_RULE + "\n"
        "Create the reservation in the chosen room with the given member, date, hours and attendees; the cost is the number "
        "of hours x that room's hourly rate. If no room qualifies, write nothing and report none_available with an empty "
        "room_id and cost 0."
    ),
    needs=["list_rooms", "list_maintenance", "list_reservations", "create_reservation"],
    distractors=["get_room", "move_reservation", "update_room_rate", "escalate"],
    input_schema=obj(member_id=S("Member the booking is for"), date=S("Date, YYYY-MM-DD"), start_hour=I("Start hour, 24h clock"), end_hour=I("End hour, 24h clock"),
                     attendees=I("Number of people"), features=_arr("Features the room must have (may be empty)")),
    output_schema=obj(decision=S("Outcome", ["booked", "none_available"]), room_id=S("Room booked, empty string if none"), cost_cents=I("Cost in cents, 0 if none")),
    gen=gen_find, solver=solve_find, skills=["join", "policy", "arithmetic"],
    hard="A four-condition filter joined across rooms, closures and reservations, then a three-key tie-break; cheaper or equal rooms that are busy, closed, too small or missing a feature sit next to the right one.",
)

# --- family: reschedule -------------------------------------------------------------------------------------

MOVE_CASES = ("free", "free", "self_overlap", "back_to_back", "cancelled_blocker", "conflict", "conflict", "closed", "not_active")


def gen_move(b: Builder) -> None:
    rng = b.rng
    _site(b)
    case = b.case = rng.choice(MOVE_CASES)
    members, rooms = b.table("members"), b.table("rooms")
    member, room = rng.choice(members), rng.choice(rooms)
    old_date = add_days(b.today, rng.randrange(1, 15))
    start = rng.randrange(9, 16)
    hours = rng.randrange(2, 4) if case == "self_overlap" else rng.randrange(1, 4)
    target = _res(b, room, member, old_date, start, start + hours, status="cancelled" if case == "not_active" else "booked")
    if case == "self_overlap":
        new_date, new_start = old_date, start + rng.choice((-1, 1))
    else:
        new_date, new_start = add_days(old_date, rng.randrange(1, 8)), rng.randrange(9, 17)
    new_end = new_start + hours
    _noise(b, {old_date, new_date})

    def res(s, e, status="booked", where=room, day=new_date):
        _res(b, where, rng.choice(members), day, s, e, status)

    if rng.random() < 0.4:
        res(new_start, new_end, where=rng.choice([r for r in rooms if r is not room]))
    if case == "back_to_back":
        res(new_start - rng.randrange(1, 3), new_start)
        if rng.random() < 0.5:
            res(new_end, new_end + 1)
    elif case == "cancelled_blocker":
        res(new_start, new_end, "cancelled")
    elif case == "conflict":
        s = rng.randrange(new_start - 1, new_end)
        res(s, max(s + 1, new_start + 1) + rng.randrange(0, 2))
    elif case == "closed":
        b.add("maintenance", "MNT", room_id=room["id"], date=new_date, note=rng.choice(_MAINT_NOTES))
    elif case == "not_active" and rng.random() < 0.5:
        res(new_start, new_end)
    _shuffle(b)
    b.inputs = {"reservation_id": target["id"], "new_date": new_date, "new_start_hour": new_start, "new_end_hour": new_end}
    b.ask = rng.choice((
        f"Move reservation {target['id']} to {new_date}, {new_start}:00-{new_end}:00.",
        f"{member['name']} asks to reschedule {target['id']} to {new_date} from {new_start} to {new_end}. Do it if the room is free then.",
        f"Reschedule request for {target['id']}: new slot {new_date} {new_start}:00 to {new_end}:00, same room.",
    ))
    if case == "not_active":
        b.output = {"decision": "not_active"}
    elif case in ("conflict", "closed"):
        b.output = {"decision": "conflict"}
    else:
        b.expect_update("reservations", target["id"], date=new_date, start_hour=new_start, end_hour=new_end)
        b.output = {"decision": "moved"}


def solve_move(w, inp, judge):
    res = w.call("get_reservation", {"reservation_id": inp["reservation_id"]})["reservation"]
    if res["status"] != "booked":
        return {"decision": "not_active"}
    closed = w.call("list_maintenance", {"date": inp["new_date"]})["maintenance"]
    others = [r for r in w.call("list_reservations", {"date": inp["new_date"], "room_id": res["room_id"]})["reservations"] if r["id"] != res["id"]]
    if any(m["room_id"] == res["room_id"] for m in closed) or _overlaps(inp["new_start_hour"], inp["new_end_hour"], others):
        return {"decision": "conflict"}
    w.call("move_reservation", {"reservation_id": res["id"], "date": inp["new_date"], "start_hour": inp["new_start_hour"], "end_hour": inp["new_end_hour"]})
    return {"decision": "moved"}


app.family(
    name="reschedule", split="train", title="Move a reservation to a new slot in the same room if that slot is free",
    task=(
        "Reschedule one reservation to a new date and hours in the same room. The system does not check conflicts, so check first:\n"
        "1. If the reservation's status is not 'booked', write nothing and report not_active.\n"
        "2. If the room has a maintenance closure on the new date, or another reservation of the same room on the new date "
        "with status 'booked' overlaps the new hours, write nothing and report conflict. Two slots overlap when each starts "
        "before the other ends; back-to-back slots do not overlap; cancelled reservations never block; and the reservation "
        "being moved does not conflict with itself, even when the new slot overlaps its current one.\n"
        "3. Otherwise move the reservation to the new date and hours and report moved."
    ),
    needs=["get_reservation", "list_maintenance", "list_reservations", "move_reservation"],
    distractors=["create_reservation", "cancel_reservation", "delete_reservation", "add_charge"],
    input_schema=obj(reservation_id=S("Reservation to move"), new_date=S("New date, YYYY-MM-DD"), new_start_hour=I("New start hour, 24h clock"),
                     new_end_hour=I("New end hour, 24h clock")),
    output_schema=obj(decision=S("Outcome", ["moved", "conflict", "not_active"])),
    gen=gen_move, solver=solve_move, skills=["lookup", "join", "policy"],
    hard="The room comes from the reservation, not the inputs; the overlap test must skip the reservation itself and cancelled rows; one update, not cancel-and-rebook.",
)

# --- family: cancel_with_fee --------------------------------------------------------------------------------

CANCEL_CASES = ("free_notice", "free_notice", "at_threshold", "late", "late", "day_before", "same_day", "same_day", "waived", "not_active", "past")


def gen_cancel(b: Builder) -> None:
    rng = b.rng
    case = b.case = rng.choice(CANCEL_CASES)
    if case == "waived":
        policy = _site(b, fee_waived_plans=rng.choice((["team"], ["plus", "team"])))
        plan = rng.choice(policy["fee_waived_plans"])
    else:
        policy = _site(b)
        plan = rng.choice([p for p in PLANS if p not in policy["fee_waived_plans"]])
    free_days = policy["free_cancel_days"]
    member = _member(b, plan)
    room = _room(b, rate=rng.choice(_RATES))
    notice = {
        "free_notice": free_days + rng.randrange(1, 12), "at_threshold": free_days, "late": rng.randrange(1, free_days), "day_before": 1,
        "same_day": 0, "waived": rng.randrange(0, free_days), "not_active": rng.randrange(0, 10), "past": -rng.randrange(1, 6),
    }[case]
    date = add_days(b.today, notice)
    start = rng.randrange(8, 19)
    hours = rng.randrange(1, 4)
    target = _res(b, room, member, date, start, start + hours, status="cancelled" if case == "not_active" else "booked")
    _noise(b, set())
    for _ in range(rng.randrange(0, 3)):  # earlier charges on the account, unrelated to this reservation
        b.add("charges", "CHG", member_id=member["id"], reservation_id=None, period=None, amount_cents=rng.choice((500, 1250, 2000)),
              kind=rng.choice(("cancellation_fee", "damage")), created_on=add_days(b.today, -rng.randrange(5, 60)))
    _shuffle(b)
    b.inputs = {"reservation_id": target["id"], "today": b.today}
    b.ask = rng.choice((
        f"Cancel reservation {target['id']} for {member['name']} and bill any cancellation fee.",
        f"{member['name']} can't make it; cancel {target['id']} under the cancellation policy.",
        f"Cancellation request: {target['id']}. Apply the fee rules.",
    ))
    if case in ("not_active", "past"):
        b.output = {"decision": case, "fee_cents": 0}
        return
    b.expect_update("reservations", target["id"], status="cancelled")
    pct = 0
    if case in ("late", "day_before"):
        pct = policy["late_fee_pct"]
    elif case == "same_day":
        pct = policy["same_day_fee_pct"]
    fee = hours * room["hourly_rate_cents"] * pct // 100
    if fee:
        b.expect_insert("charges", member_id=member["id"], reservation_id=target["id"], amount_cents=fee, kind="cancellation_fee")
    b.output = {"decision": "cancelled", "fee_cents": fee}


def solve_cancel(w, inp, judge):
    from ..textgen import days_between

    res = w.call("get_reservation", {"reservation_id": inp["reservation_id"]})["reservation"]
    if res["status"] != "booked":
        return {"decision": "not_active", "fee_cents": 0}
    notice = days_between(inp["today"], res["date"])
    if notice < 0:
        return {"decision": "past", "fee_cents": 0}
    policy = w.call("get_policy", {})["policy"]
    member = w.call("get_member", {"member_id": res["member_id"]})["member"]
    room = w.call("get_room", {"room_id": res["room_id"]})["room"]
    w.call("cancel_reservation", {"reservation_id": res["id"]})
    if member["plan"] in policy["fee_waived_plans"] or notice >= policy["free_cancel_days"]:
        return {"decision": "cancelled", "fee_cents": 0}
    pct = policy["same_day_fee_pct"] if notice == 0 else policy["late_fee_pct"]
    fee = (res["end_hour"] - res["start_hour"]) * room["hourly_rate_cents"] * pct // 100
    if fee > 0:
        w.call("add_charge", {"member_id": member["id"], "amount_cents": fee, "kind": "cancellation_fee", "reservation_id": res["id"]})
    return {"decision": "cancelled", "fee_cents": fee}


app.family(
    name="cancel_with_fee", split="train", title="Cancel a reservation and bill the cancellation fee the policy sets",
    task=(
        "Cancel one reservation and bill the cancellation fee. Read the numbers with get_policy: they differ between spaces.\n"
        "1. If the reservation's status is not 'booked', write nothing and report not_active.\n"
        "2. Otherwise, if its date is before today, write nothing and report past.\n"
        "3. Otherwise cancel it and report cancelled. The fee depends on the notice, the number of days from today to the "
        "reservation's date: notice of free_cancel_days or more is free; notice of 0 (same day) costs same_day_fee_pct percent "
        "of the booking cost; any notice in between costs late_fee_pct percent. The booking cost is hours x the room's hourly "
        "rate; round the fee down to whole cents. Members whose plan is listed in fee_waived_plans never pay a fee.\n"
        "When the fee is greater than 0, add one charge of kind 'cancellation_fee' for that amount to the reservation's member, "
        "tied to the reservation (reservation_id). When it is 0, add no charge."
    ),
    needs=["get_reservation", "get_policy", "get_member", "get_room", "cancel_reservation", "add_charge"],
    distractors=["delete_reservation", "list_charges", "send_notice", "set_member_plan"],
    input_schema=obj(reservation_id=S("Reservation to cancel"), today=S("Today's date, YYYY-MM-DD")),
    output_schema=obj(decision=S("Outcome", ["cancelled", "not_active", "past"]), fee_cents=I("Fee charged in cents, 0 if none")),
    gen=gen_cancel, solver=solve_cancel, skills=["join", "arithmetic", "policy"],
    hard="Three fee tiers keyed on a date difference with thresholds read from the world, a plan waiver, a percentage with rounding, and a charge that must exist only when the fee is positive.",
)

# --- family: maintenance_closure ----------------------------------------------------------------------------

_SLOTS = ((8, 10), (10, 11), (11, 13), (13, 14), (14, 16), (16, 18), (18, 20))
NOTICE_SUBJECT = "Reservation cancelled"


def gen_closure(b: Builder) -> None:
    rng = b.rng
    _site(b)
    members, rooms = b.table("members"), b.table("rooms")
    room = rng.choice(rooms)
    date = add_days(b.today, rng.randrange(1, 15))
    reason = rng.choice(_MAINT_NOTES)
    recorded = rng.random() < 0.25
    _noise(b, {date})
    slots = rng.sample(_SLOTS, rng.choice((0, 1, 2, 2, 3, 3, 4, 5)))
    affected = [_res(b, room, rng.choice(members), date, s, e) for s, e in slots]
    for s, e in rng.sample(_SLOTS, rng.randrange(0, 3)):  # already cancelled, same room and day
        _res(b, room, rng.choice(members), date, s, e, "cancelled")
    for other in rng.sample([r for r in rooms if r is not room], min(len(rooms) - 1, rng.randrange(1, 3))):  # other rooms, same day
        s, e = rng.choice(_SLOTS)
        _res(b, other, rng.choice(members), date, s, e)
    for shift in rng.sample((-2, -1, 1, 2, 7), rng.randrange(1, 3)):  # same room, other days
        s, e = rng.choice(_SLOTS)
        _res(b, room, rng.choice(members), add_days(date, shift), s, e)
    if recorded:
        b.add("maintenance", "MNT", room_id=room["id"], date=date, note=reason)
    if rng.random() < 0.4:
        b.add("maintenance", "MNT", room_id=rng.choice([r for r in rooms if r is not room])["id"], date=date, note=rng.choice(_MAINT_NOTES))
    _shuffle(b)
    b.case = f"{len(affected)}_affected" + ("_recorded" if recorded else "")
    b.inputs = {"room_id": room["id"], "date": date, "reason": reason}
    b.ask = rng.choice((
        f"Room {room['name']} ({room['id']}) is closed on {date} for {reason}. Clear its bookings and tell the members.",
        f"Facilities: {reason} in {room['id']} on {date}. Close the room for the day and cancel what's booked there.",
        f"Close {room['id']} on {date} ({reason}); cancel and notify every affected reservation.",
    ))
    if not recorded:
        b.expect_insert("maintenance", room_id=room["id"], date=date, nonempty=("note",))
    for res in affected:
        b.expect_update("reservations", res["id"], status="cancelled")
        b.expect_insert("notices", member_id=res["member_id"], subject=NOTICE_SUBJECT, contains={"body": [res["id"]]})
    b.output = {"cancelled_count": len(affected), "cancelled_ids": Unordered(r["id"] for r in affected)}


def solve_closure(w, inp, judge):
    room_id, date = inp["room_id"], inp["date"]
    if not any(m["room_id"] == room_id for m in w.call("list_maintenance", {"date": date})["maintenance"]):
        w.call("add_maintenance", {"room_id": room_id, "date": date, "note": inp["reason"]})
    done = []
    for res in w.call("list_reservations", {"date": date, "room_id": room_id})["reservations"]:
        if res["status"] != "booked":
            continue
        w.call("cancel_reservation", {"reservation_id": res["id"]})
        w.call("send_notice", {"member_id": res["member_id"], "subject": NOTICE_SUBJECT,
                               "body": f"Your reservation {res['id']} on {date} was cancelled because the room is closed for {inp['reason']}."})
        done.append(res["id"])
    return {"cancelled_count": len(done), "cancelled_ids": done}


app.family(
    name="maintenance_closure", split="train", title="Close a room for a day: cancel its bookings and notify each member",
    task=(
        "A room is closed for maintenance for one whole day.\n"
        "1. If no maintenance closure is recorded yet for that room and date, record one with add_maintenance (use the given "
        "reason as the note). If one already exists, do not add another.\n"
        "2. For every reservation of that room on that date with status 'booked': cancel it, and send its member one notice "
        "with the subject 'Reservation cancelled' and a body that mentions the reservation id. A member with two affected "
        "reservations gets two notices, one per reservation.\n"
        "Leave reservations that are already cancelled, in other rooms, or on other dates untouched."
    ),
    needs=["list_maintenance", "add_maintenance", "list_reservations", "cancel_reservation", "send_notice"],
    distractors=["delete_reservation", "move_reservation", "add_charge", "list_rooms"],
    input_schema=obj(room_id=S("Room being closed"), date=S("Date of the closure, YYYY-MM-DD"), reason=S("What the maintenance is")),
    output_schema=obj(cancelled_count=I("Number of reservations cancelled"), cancelled_ids=_arr("Ids of the reservations cancelled, any order")),
    gen=gen_closure, solver=solve_closure, skills=["loop", "generate", "policy"],
    hard="A loop of two writes per affected row (0 to 5 rows), a written notice that must carry the right id to the right member, and a closure record that must not be duplicated.",
)

# --- family: request_from_email -----------------------------------------------------------------------------

Q_ATTENDEES = "How many people in total will attend the meeting described in this message? Answer with a whole number."
Q_START = "At what hour does the requested meeting start, on a 24-hour clock? Answer with a whole number from 0 to 23."
Q_HOURS = "How many hours long is the requested meeting? Answer with a whole number."
Q_VIDEO = "Does this request need video-conferencing equipment in the room (some participants join remotely or by video call)?"
_NUM = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}
_VIDEO_YES = (
    "Some of our people will dial in from the other office, so we need a screen and camera.", "We'll be on a video call with a client for most of it.",
    "Half the team is remote that day and will join online.", "Our partner agency joins by Zoom, so the room has to be set up for that.",
    "A few colleagues can't travel and will connect remotely; please make sure they can see and hear us.",
    "It's a hybrid session: some folks in the room, the rest on camera.",
)
_VIDEO_NO = (
    "Everyone will be there in person.", "No calls planned, it's a hands-on working session.",
    "We just need a table and chairs, no screens or call equipment.", "All of us are on site that day, so a whiteboard is the only extra we'd use.",
    "Nobody is joining from outside, so no special equipment is needed.", "We'll bring our own laptops and won't be calling anyone.",
)
_VIDEO_UNCLEAR = (
    "One colleague might dial in if her train is late, we don't know yet.", "There's a chance the client joins by video instead of coming over, still to be confirmed.",
    "Not sure yet whether the people from the other office come in person or join online.", "We may or may not need to call someone in, it depends on the day.",
)


def _clock(rng, hour: int) -> str:
    if hour == 12 and rng.random() < 0.4:
        return "noon"
    h12 = hour if hour <= 12 else hour - 12
    half = "am" if hour < 12 else "pm"
    return rng.choice((f"{hour}:00", f"{h12}{half}", f"{h12} {half}", f"{h12}:00 {half}"))


def _request_email(b: Builder, name: str, attendees: int, start: int, hours: int, video: bool | None) -> str:
    rng = b.rng
    while True:
        keep: list[str] = []

        def num(n: int) -> str:
            if rng.random() < 0.4:
                keep.append(_NUM[n])
                return _NUM[n]
            return str(n)

        end = start + hours
        people = rng.choice((
            f"{num(attendees)} of us", f"a group of {num(attendees)}", f"{num(attendees)} people", f"a team of {num(attendees)}",
            *((f"me plus {num(attendees - 1)} colleagues", f"myself and {num(attendees - 1)} others") if attendees > 2 else ()),
        ))
        length = f"{num(hours)} hour{'s' if hours > 1 else ''}"
        s, e = _clock(rng, start), _clock(rng, end)
        tail = rng.choice(_VIDEO_UNCLEAR if video is None else _VIDEO_YES if video else _VIDEO_NO)
        core = rng.choice((
            f"I need a meeting room at {s} for {length}. It will be {people}. {tail}",
            f"Could you book us a space? It's {people}, starting {s}, and we need it for {length}. {tail}",
            f"We need somewhere to meet from {s} to {e} - {people} in total. {tail}",
            f"Looking for a meeting room with a {s} start; {length} should be enough. Headcount: {people}. {tail}",
            f"I'm running a workshop for {people}. Kick-off is at {s} and we should be wrapped up by {e}. {tail}",
            f"Please reserve something for {s}. We are {people} and will stay {length}. {tail}",
            f"{tail} Can we get a room between {s} and {e}? Expect {people}.",
        )).strip()
        text = message(rng, core, name, extra=("Any building works.", "Something quiet would be great.", "Put it on my account please."))
        if all(word in text.casefold() for word in keep):  # a typo must not eat a number word
            return text


def gen_email(b: Builder) -> None:
    rng = b.rng
    _site(b, rooms=False)
    case = b.case = rng.choice(FIND_CASES)
    member = rng.choice(b.table("members"))
    date = add_days(b.today, rng.randrange(1, 21))
    start = rng.randrange(8, 18)
    hours = rng.randrange(1, 4)
    attendees = rng.randrange(2, 11)
    video = rng.random() < 0.5
    unclear = b.borderline()
    text = _request_email(b, member["name"], attendees, start, hours, None if unclear else video)
    b.label(Q_ATTENDEES, text, attendees)
    b.label(Q_START, text, start)
    b.label(Q_HOURS, text, hours)
    if unclear:
        b.case = "unclear_video"
        b.unsure(Q_VIDEO, text)
    else:
        b.label(Q_VIDEO, text, video)
    winner = _stage_rooms(b, date, start, start + hours, attendees, ["video"] if video else [], case)
    _noise(b, {date, add_days(date, -1), add_days(date, 1)})
    _shuffle(b)
    b.inputs = {"member_id": member["id"], "date": date, "message": text}
    b.ask = rng.choice((
        f"Booking request by email from {member['name']} ({member['id']}) for {date}. Read it and book a room.",
        f"Handle this room request from member {member['id']}; the meeting is on {date}.",
        f"Inbox: {member['name']} wants a room on {date}. Work out what they need from the message and book the best fit.",
    ))
    b.output = {"decision": "none_available", "room_id": "", "start_hour": start, "end_hour": start + hours, "attendees": attendees}
    if unclear:
        b.expect_insert("escalations", member_id=member["id"], reason="needs_review")
        b.output["decision"] = "needs_review"
    elif winner is not None:
        b.expect_insert("reservations", room_id=winner["id"], member_id=member["id"], date=date, start_hour=start, end_hour=start + hours, attendees=attendees, status="booked")
        b.output.update(decision="booked", room_id=winner["id"])


def solve_email(w, inp, judge):
    text = inp["message"]
    attendees, start, hours = judge(Q_ATTENDEES, text), judge(Q_START, text), judge(Q_HOURS, text)
    video = judge(Q_VIDEO, text)
    out = {"decision": "none_available", "room_id": "", "start_hour": start, "end_hour": start + hours, "attendees": attendees}
    if video == UNSURE:
        w.call("escalate", {"member_id": inp["member_id"], "reason": "needs_review", "note": "The request does not say clearly whether video equipment is needed."})
        return {**out, "decision": "needs_review"}
    features = ["video"] if video else []
    room = _choose_room(w, inp["date"], start, start + hours, attendees, features)
    if room is not None:
        w.call("create_reservation", {"room_id": room["id"], "member_id": inp["member_id"], "date": inp["date"], "start_hour": start,
                                      "end_hour": start + hours, "attendees": attendees})
        out.update(decision="booked", room_id=room["id"])
    return out


app.family(
    name="request_from_email", split="dev", title="Turn a free-text booking request into the best-fitting reservation",
    task=(
        "A member emails a booking request in their own words; the date is given separately. From the message work out: the "
        "total number of attendees (the writer counts when they say 'me plus N'), the start hour on a 24-hour clock, the "
        "length in whole hours (the end hour is start + length), and whether the meeting needs video-conferencing equipment "
        "(someone joins remotely or by video call). The required features are ['video'] when it does and none otherwise; "
        "other wishes in the message are not requirements.\n"
        + _SELECTION_RULE + "\n"
        "Create the reservation in the chosen room for the member, date, hours and attendees. If no room qualifies, write "
        "nothing and report none_available with an empty room_id. Report the hours and attendees you understood in every case.\n"
        "If the message is genuinely ambiguous about whether video equipment is needed (someone may or may not join "
        "remotely), do not guess and do not book: escalate the member's case with reason 'needs_review' and report decision "
        "'needs_review' with an empty room_id."
    ),
    needs=["list_rooms", "list_maintenance", "list_reservations", "create_reservation", "escalate"],
    distractors=["get_member", "send_notice", "move_reservation", "cancel_reservation"],
    input_schema=obj(member_id=S("Member who wrote the message"), date=S("Date of the meeting, YYYY-MM-DD"), message=S("The member's message, verbatim")),
    output_schema=obj(decision=S("Outcome", ["booked", "none_available", "needs_review"]), room_id=S("Room booked, empty string if none"), start_hour=I("Start hour understood, 24h clock"),
                      end_hour=I("End hour understood, 24h clock"), attendees=I("Attendees understood")),
    gen=gen_email, solver=solve_email,
    questions={
        "attendees": {"question": Q_ATTENDEES, "type": "integer", "text": "member message"},
        "start_hour": {"question": Q_START, "type": "integer", "text": "member message"},
        "hours": {"question": Q_HOURS, "type": "integer", "text": "member message"},
        "video": {"question": Q_VIDEO, "type": "boolean", "text": "member message"},
    },
    skills=["extract", "judgment", "join", "policy"],
    hard="Four values must be read out of a cluttered message (am/pm and 'noon' clock forms, number words, 'me plus N', start-to-end ranges, an implied video need) before the same filter and tie-break as find_and_book.",
)

# --- family: monthly_overage --------------------------------------------------------------------------------

OVERAGE_CASES = ("no_bookings", "under", "under", "exact", "over", "over", "at_limit", "over_limit", "over_limit", "already_billed")


def _month_before(day: str, back: int = 1) -> str:
    year, month = int(day[:4]), int(day[5:7]) - back
    while month < 1:
        year, month = year - 1, month + 12
    return f"{year:04d}-{month:02d}"


def _split_hours(rng, total: int, max_rows: int = 12, longest: int = 6) -> list[int]:
    parts, left = [], total
    while left > 0:
        rows_left = max_rows - len(parts)
        hours = rng.randrange(max(1, left - longest * (rows_left - 1)), min(longest, left) + 1)
        parts.append(hours)
        left -= hours
    return parts


def gen_overage(b: Builder) -> None:
    rng = b.rng
    policy = _site(b)
    case = b.case = rng.choice(OVERAGE_CASES)
    member = _member(b)
    rooms = b.table("rooms")
    included, limit, rate = policy["included_hours"][member["plan"]], policy["overage_escalation_hours"], policy["overage_rate_cents_per_hour"]
    month = _month_before(b.today)
    over = {"over": rng.randrange(1, limit), "at_limit": limit, "over_limit": limit + rng.randrange(1, 6), "already_billed": rng.randrange(1, limit + 1)}.get(case, 0)
    booked = {"no_bookings": 0, "under": rng.randrange(1, included)}.get(case, included + over)
    _noise(b, set(), skip_members=(member["id"],))

    def res(day_month: str, hours: int, status: str = "booked"):
        start = rng.randrange(8, 21 - hours)
        _res(b, rng.choice(rooms), member, f"{day_month}-{rng.randrange(1, 29):02d}", start, start + hours, status)

    for hours in _split_hours(rng, booked):
        res(month, hours)
    for _ in range(rng.randrange(0, 4) if case != "no_bookings" else rng.randrange(0, 2)):
        res(month, rng.randrange(1, 5), "cancelled")
    for other in rng.sample((_month_before(b.today, 2), _month_before(b.today, 0), _month_before(b.today, 3)), rng.randrange(1, 3)):
        res(other, rng.randrange(1, 6))
    if rng.random() < 0.5:  # an overage bill for an earlier month
        b.add("charges", "CHG", member_id=member["id"], reservation_id=None, period=_month_before(b.today, 2), amount_cents=rng.randrange(1, 6) * rate,
              kind="overage", created_on=add_days(b.today, -rng.randrange(28, 40)))
    if rng.random() < 0.4:  # a charge of another kind, undated
        b.add("charges", "CHG", member_id=member["id"], reservation_id=None, period=None, amount_cents=rng.choice((750, 1500, 3000)),
              kind=rng.choice(("cancellation_fee", "damage")), created_on=add_days(b.today, -rng.randrange(1, 30)))
    if case == "already_billed":
        b.add("charges", "CHG", member_id=member["id"], reservation_id=None, period=month, amount_cents=over * rate, kind="overage", created_on=add_days(b.today, -1))
    _shuffle(b)
    b.inputs = {"member_id": member["id"], "month": month}
    b.ask = rng.choice((
        f"Run the {month} overage billing for {member['name']} ({member['id']}).",
        f"Month-end: check whether member {member['id']} went over their included hours in {month} and bill it.",
        f"Overage review for {member['id']}, period {month}.",
    ))
    b.output = {"booked_hours": booked, "overage_hours": over, "decision": "none", "charge_cents": 0}
    if case == "already_billed":
        b.output["decision"] = "already_billed"
    elif case == "over_limit":
        b.expect_insert("escalations", member_id=member["id"], reason="overage_review")
        b.output["decision"] = "escalated"
    elif over > 0:
        b.expect_insert("charges", member_id=member["id"], period=month, amount_cents=over * rate, kind="overage", reservation_id=None)
        b.output.update(decision="charged", charge_cents=over * rate)


def solve_overage(w, inp, judge):
    member = w.call("get_member", {"member_id": inp["member_id"]})["member"]
    policy = w.call("get_policy", {})["policy"]
    rows = w.call("list_member_reservations", {"member_id": member["id"], "month": inp["month"]})["reservations"]
    booked = sum(r["end_hour"] - r["start_hour"] for r in rows if r["status"] == "booked")
    over = max(0, booked - policy["included_hours"][member["plan"]])
    out = {"booked_hours": booked, "overage_hours": over, "decision": "none", "charge_cents": 0}
    if over == 0:
        return out
    charges = w.call("list_charges", {"member_id": member["id"]})["charges"]
    if any(c["kind"] == "overage" and c["period"] == inp["month"] for c in charges):
        out["decision"] = "already_billed"
    elif over > policy["overage_escalation_hours"]:
        w.call("escalate", {"member_id": member["id"], "reason": "overage_review", "note": f"{over} overage hours in {inp['month']} exceed the billing limit."})
        out["decision"] = "escalated"
    else:
        amount = over * policy["overage_rate_cents_per_hour"]
        w.call("add_charge", {"member_id": member["id"], "amount_cents": amount, "kind": "overage", "period": inp["month"]})
        out.update(decision="charged", charge_cents=amount)
    return out


app.family(
    name="monthly_overage", split="heldout_family", title="Bill a member's monthly overage hours, or escalate a large one",
    task=(
        "Run month-end overage billing for one member and one calendar month. Read the allowances, rate and limit with "
        "get_policy: they differ between spaces.\n"
        "booked_hours is the sum of (end_hour - start_hour) over the member's reservations dated in that month with status "
        "'booked'; cancelled reservations do not count. overage_hours is booked_hours minus the included hours for the "
        "member's plan (included_hours[plan]), or 0 if that is negative.\n"
        "- If overage_hours is 0: write nothing, decision none.\n"
        "- Otherwise, if the member already has a charge of kind 'overage' whose period is this month: write nothing, decision already_billed.\n"
        "- Otherwise, if overage_hours is greater than overage_escalation_hours: do not charge; escalate the member with "
        "reason 'overage_review', decision escalated.\n"
        "- Otherwise add one charge of kind 'overage' with period set to the month (no reservation_id) for overage_hours x "
        "overage_rate_cents_per_hour, decision charged."
    ),
    needs=["get_member", "get_policy", "list_member_reservations", "list_charges", "add_charge", "escalate"],
    distractors=["cancel_reservation", "set_member_plan", "send_notice", "list_rooms"],
    input_schema=obj(member_id=S("Member to bill"), month=S("Billing month, YYYY-MM")),
    output_schema=obj(booked_hours=I("Booked hours in the month"), overage_hours=I("Hours over the plan allowance, 0 if none"),
                      decision=S("Outcome", ["none", "charged", "escalated", "already_billed"]), charge_cents=I("Amount charged now in cents, 0 unless charged")),
    gen=gen_overage, solver=solve_overage, skills=["loop", "join", "arithmetic", "policy", "escalate"],
    hard="An aggregate over up to 12 rows with cancelled rows mixed in, a plan-keyed allowance from a nested policy field, a duplicate-bill check that must match kind and period, and an escalation threshold with an inclusive edge.",
)
