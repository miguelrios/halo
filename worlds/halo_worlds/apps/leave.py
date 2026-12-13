"""Leave app: a people-operations desk for time off (balances, requests, public holidays, team coverage)."""

from __future__ import annotations

from ..core import UNSURE, App, B, Builder, I, S, ToolError, Unordered, obj
from ..textgen import add_days, days_between, email_for, message, person, start_day, weekday

app = App("leave", "People operations: staff, teams, leave balances, time-off requests, public holidays and referrals to HR.")

COUNTRIES = ["NL", "PT", "CA"]
LEAVE_TYPES = ["annual", "sick", "unpaid"]
DECISION_REASONS = ["ok", "short_notice", "insufficient_balance"]
REFERRAL_REASONS = ["long_absence", "team_coverage", "needs_review", "other"]

_STAFF_FILLER = (
    "Sent from my phone.", "Apologies for the late notice.", "Sorry for the short message.", "Let me know if you need anything else from me.",
    "I couldn't find the right form on the intranet.", "", "My calendar is up to date.", "Thanks for handling this.",
)

# --- tools --------------------------------------------------------------------------------------------------


def _date(value: str, name: str) -> str:
    try:
        return add_days(value, 0)
    except (ValueError, TypeError):
        raise ToolError("invalid_arguments", f"{name} must be a YYYY-MM-DD date") from None


def _annual(w, employee_id: str) -> dict:
    rows = w.where("balances", employee_id=employee_id, leave_type="annual")
    if not rows:
        raise ToolError("invalid_state", f"{employee_id} has no annual leave balance")
    return rows[0]


@app.tool("get_staff_member", "Fetch one staff member: name, team, country, hire date.", {"employee_id": S("Staff member id, e.g. EMP-2310")})
def get_staff_member(w, employee_id):
    return {"employee": w.get("employees", employee_id)}


@app.tool("get_team", "Fetch one team, including who leads it.", {"team_id": S("Team id, e.g. TEAM-4102")})
def get_team(w, team_id):
    return {"team": w.get("teams", team_id)}


@app.tool("list_team_members", "List every staff member of one team.", {"team_id": S("Team id")})
def list_team_members(w, team_id):
    w.get("teams", team_id)
    return {"employees": w.where("employees", team_id=team_id)}


@app.tool("get_leave_policy", "Read the company's current leave policy (notice period, limits, carry-over cap, team coverage).")
def get_leave_policy(w):
    return {"policy": w.get("policy", "POLICY")}


@app.tool("list_leave_balances", "List a staff member's leave balances, one row per leave type they have.", {"employee_id": S("Staff member id")})
def list_leave_balances(w, employee_id):
    w.get("employees", employee_id)
    return {"balances": w.where("balances", employee_id=employee_id)}


@app.tool("list_leave_requests", "List every leave request of one staff member, whatever its status.", {"employee_id": S("Staff member id")})
def list_leave_requests(w, employee_id):
    w.get("employees", employee_id)
    return {"requests": w.where("leave_requests", employee_id=employee_id)}


@app.tool("list_team_leave", "List the leave requests of every member of one team, whatever their status.", {"team_id": S("Team id")})
def list_team_leave(w, team_id):
    w.get("teams", team_id)
    members = {e["id"] for e in w.where("employees", team_id=team_id)}
    return {"requests": [r for r in w.tables.get("leave_requests", []) if r["employee_id"] in members]}


@app.tool("get_leave_request", "Fetch one leave request.", {"request_id": S("Leave request id, e.g. LR-5120")})
def get_leave_request(w, request_id):
    return {"request": w.get("leave_requests", request_id)}


@app.tool("list_public_holidays", "List the public holidays of one country.", {"country": S("Country code", COUNTRIES)})
def list_public_holidays(w, country):
    return {"holidays": w.where("holidays", country=country)}


@app.tool(
    "decide_leave_request", "Approve or deny a pending leave request. Approving annual leave deducts the request's days from the annual balance.",
    {"request_id": S("Leave request id"), "decision": S("The decision", ["approved", "denied"]), "reason": S("Reason recorded with the decision", DECISION_REASONS)},
    effect="write",
)
def decide_leave_request(w, request_id, decision, reason):
    req = w.get("leave_requests", request_id)
    if req["status"] != "pending":
        raise ToolError("invalid_state", f"leave request {request_id} is {req['status']}")
    if decision == "approved" and req["leave_type"] == "annual":
        _annual(w, req["employee_id"])["days_remaining"] -= req["days"]
    req.update(status=decision, decision_reason=reason, decided_on=w.today)
    return {"request": req}


@app.tool("cancel_leave_request", "Cancel a pending or approved leave request. Does not change any balance.", {"request_id": S("Leave request id")}, effect="write")
def cancel_leave_request(w, request_id):
    req = w.get("leave_requests", request_id)
    if req["status"] not in ("pending", "approved"):
        raise ToolError("invalid_state", f"leave request {request_id} is {req['status']}")
    req["status"] = "cancelled"
    return {"request": req}


@app.tool(
    "credit_leave_days", "Give days back to a staff member's annual leave balance.",
    {"employee_id": S("Staff member id"), "days": I("Days to add", 1)}, effect="write",
)
def credit_leave_days(w, employee_id, days):
    w.get("employees", employee_id)
    row = _annual(w, employee_id)
    row["days_remaining"] += days
    return {"balance": row, "adjustment": w.insert("adjustments", "ADJ", {"employee_id": employee_id, "leave_type": "annual", "kind": "credit", "days": days, "created_on": w.today})}


@app.tool(
    "forfeit_leave_days", "Remove days from a staff member's annual leave balance (unused days that may not be carried over).",
    {"employee_id": S("Staff member id"), "days": I("Days to remove", 1)}, effect="write",
)
def forfeit_leave_days(w, employee_id, days):
    w.get("employees", employee_id)
    row = _annual(w, employee_id)
    if days > row["days_remaining"]:
        raise ToolError("invalid_arguments", f"{employee_id} has only {row['days_remaining']} annual days")
    row["days_remaining"] -= days
    return {"balance": row, "adjustment": w.insert("adjustments", "ADJ", {"employee_id": employee_id, "leave_type": "annual", "kind": "forfeit", "days": days, "created_on": w.today})}


@app.tool(
    "log_leave", "Create a leave request on a staff member's behalf. Does not change any balance.",
    {"employee_id": S("Staff member id"), "leave_type": S("Leave type", LEAVE_TYPES), "start_on": S("First day off, YYYY-MM-DD"), "end_on": S("Last day off, YYYY-MM-DD"),
     "days": I("Working days in the range", 1), "status": S("Status the request starts in", ["pending", "approved"])},
    effect="write",
)
def log_leave(w, employee_id, leave_type, start_on, end_on, days, status):
    w.get("employees", employee_id)
    if _date(start_on, "start_on") > _date(end_on, "end_on"):
        raise ToolError("invalid_arguments", "start_on is after end_on")
    approved = status == "approved"
    return {"request": w.insert("leave_requests", "LR", {
        "employee_id": employee_id, "leave_type": leave_type, "start_on": start_on, "end_on": end_on, "days": days, "status": status,
        "requested_on": w.today, "decision_reason": "ok" if approved else None, "decided_on": w.today if approved else None})}


@app.tool(
    "refer_to_hr", "Hand a case to an HR partner for a decision. Use when the rules do not let you act.",
    {"subject_id": S("Id of the leave request or staff member the case is about"), "reason": S("Why HR must decide", REFERRAL_REASONS), "note": S("Short note for HR")},
    effect="write",
)
def refer_to_hr(w, subject_id, reason, note):
    table = {"EMP": "employees", "LR": "leave_requests"}.get(subject_id.split("-")[0])
    if table is None:
        raise ToolError("invalid_arguments", "subject_id must be a staff member or leave request id")
    w.get(table, subject_id)
    return {"review": w.insert("reviews", "REV", {"subject_id": subject_id, "reason": reason, "note": note, "created_on": w.today})}


@app.tool("delete_leave_request", "Permanently delete a leave request from the record.", {"request_id": S("Leave request id")}, effect="write")
def delete_leave_request(w, request_id):
    w.delete("leave_requests", request_id)
    return {"deleted": request_id}


@app.tool("set_staff_team", "Move a staff member to another team.", {"employee_id": S("Staff member id"), "team_id": S("New team id")}, effect="write")
def set_staff_team(w, employee_id, team_id):
    w.get("teams", team_id)
    w.get("employees", employee_id)["team_id"] = team_id
    return {"employee": w.get("employees", employee_id)}


@app.tool(
    "add_public_holiday", "Add a public holiday to a country's calendar.",
    {"country": S("Country code", COUNTRIES), "date": S("Date of the holiday, YYYY-MM-DD"), "name": S("Name of the holiday")}, effect="write",
)
def add_public_holiday(w, country, date, name):
    return {"holiday": w.insert("holidays", "HOL", {"country": country, "date": _date(date, "date"), "name": name})}


# --- shared scenery -----------------------------------------------------------------------------------------

_TEAMS = ("Platform", "Payroll", "Field Service", "Design", "Customer Care", "Procurement", "Data", "Facilities", "Legal", "Quality", "Training", "Web")
_HOLIDAYS = ("Founders' Day", "Spring Holiday", "Harvest Day", "Midwinter Day", "Liberation Day", "Civic Day", "Remembrance Day", "Labour Day")


def _working(b: Builder, country: str, start: str, end: str) -> int:
    off = {h["date"] for h in b.table("holidays") if h["country"] == country}
    days = (add_days(start, i) for i in range(days_between(start, end) + 1))
    return sum(1 for d in days if weekday(d) < 5 and d not in off)


def _holiday(b: Builder, country: str, date: str) -> dict | None:
    if any(h["country"] == country and h["date"] == date for h in b.table("holidays")):
        return None
    return b.add("holidays", "HOL", country=country, date=date, name=b.rng.choice(_HOLIDAYS))


def _balance(b: Builder, emp: dict, leave_type: str) -> dict:
    return next(r for r in b.table("balances") if r["employee_id"] == emp["id"] and r["leave_type"] == leave_type)


def _team(b: Builder, size: int) -> tuple[dict, list[dict]]:
    rng = b.rng
    used = {t["name"] for t in b.table("teams")}
    team = b.add("teams", "TEAM", name=rng.choice([t for t in _TEAMS if t not in used]), lead_id=None)
    members = []
    for _ in range(size):
        name = person(rng)
        emp = b.add("employees", "EMP", name=name, email=email_for(rng, name), team_id=team["id"], country=rng.choice(COUNTRIES),
                    hired_on=add_days(b.today, -rng.randrange(40, 3000)), carryover_exempt=False)
        b.add("balances", "BAL", employee_id=emp["id"], leave_type="annual", days_remaining=rng.randrange(0, 26))
        b.add("balances", "BAL", employee_id=emp["id"], leave_type="sick", days_remaining=rng.randrange(0, 11))
        members.append(emp)
    team["lead_id"] = rng.choice(members)["id"]
    return team, members


def _request(b: Builder, emp: dict, leave_type: str, start: str, end: str, status: str, stretch: bool = True) -> dict:
    """A leave request. With `stretch`, the range grows until it holds at least one working day."""
    rng = b.rng
    while stretch and _working(b, emp["country"], start, end) < 1:
        end = add_days(end, 1)
    asked = add_days(min(start, b.today), -rng.randrange(1, 30))
    decided = status in ("approved", "denied")
    return b.add("leave_requests", "LR", employee_id=emp["id"], leave_type=leave_type, start_on=start, end_on=end, days=_working(b, emp["country"], start, end),
                 status=status, requested_on=asked, decision_reason={"approved": "ok", "denied": rng.choice(DECISION_REASONS[1:])}.get(status),
                 decided_on=add_days(asked, rng.randrange(0, 2)) if decided else None)


def _org(b: Builder) -> dict:
    """Policy row, public holidays, and background teams with balances and requests that the task does not concern."""
    rng = b.rng
    b.today = start_day(rng)
    policy = {"id": "POLICY", "notice_days": rng.choice((3, 5, 7, 14)), "max_consecutive_days": rng.choice((10, 15, 20)),
              "carryover_cap_days": rng.choice((3, 5, 8, 10)), "min_team_present": rng.choice((1, 2, 2, 3))}
    b.table("policy").append(policy)
    for country in COUNTRIES:
        for _ in range(rng.randrange(1, 4)):
            _holiday(b, country, add_days(b.today, rng.randrange(-40, 80)))
    for _ in range(rng.randrange(1, 3)):
        _, members = _team(b, rng.randrange(2, 5))
        for emp in members:
            if rng.random() < 0.5:
                start = add_days(b.today, rng.randrange(-30, 50))
                _request(b, emp, rng.choice(LEAVE_TYPES), start, add_days(start, rng.randrange(0, 8)), rng.choice(("pending", "approved", "approved", "denied", "cancelled")))
    return policy


def _mix(b: Builder) -> None:
    for table in ("employees", "balances", "leave_requests", "holidays"):
        b.rng.shuffle(b.table(table))


# --- family: leave_cost_lookup ------------------------------------------------------------------------------

QUOTE_CASES = ("plain", "plain", "holiday_inside", "holiday_inside", "holiday_on_weekend", "other_country_holiday", "exact_balance", "insufficient", "insufficient", "weekend_only")


def gen_quote(b: Builder) -> None:
    rng = b.rng
    _org(b)
    _, members = _team(b, rng.randrange(2, 5))
    emp = rng.choice(members)
    case = b.case = rng.choice(QUOTE_CASES)
    start = add_days(b.today, rng.randrange(2, 45))
    if case == "weekend_only":
        start = add_days(start, (5 - weekday(start)) % 7)
        end = add_days(start, 1)
    else:
        end = add_days(start, rng.randrange(6, 15) if case in ("holiday_inside", "holiday_on_weekend", "other_country_holiday") else rng.randrange(0, 15))
    span = [add_days(start, i) for i in range(days_between(start, end) + 1)]
    if case == "holiday_inside":
        _holiday(b, emp["country"], rng.choice([d for d in span if weekday(d) < 5]))
    elif case == "holiday_on_weekend":
        _holiday(b, emp["country"], rng.choice([d for d in span if weekday(d) >= 5]))
    elif case == "other_country_holiday":
        _holiday(b, rng.choice([c for c in COUNTRIES if c != emp["country"]]), rng.choice([d for d in span if weekday(d) < 5]))
    working = _working(b, emp["country"], start, end)
    pending = 0
    later = add_days(end, rng.randrange(20, 60))
    for _ in range(rng.randrange(0, 3)):
        pending += _request(b, emp, "annual", later, add_days(later, rng.randrange(0, 6)), "pending")["days"]
        later = add_days(later, rng.randrange(10, 30))
    for leave_type, status in rng.sample((("annual", "approved"), ("annual", "cancelled"), ("annual", "denied"), ("unpaid", "pending"), ("sick", "pending")), rng.randrange(1, 4)):
        _request(b, emp, leave_type, later, add_days(later, rng.randrange(0, 6)), status)
        later = add_days(later, rng.randrange(10, 30))
    if case == "insufficient" and working == 0:
        case = b.case = "exact_balance"
    balance = {"exact_balance": working + pending, "insufficient": working + pending - rng.randrange(1, working + 1) if working else 0}.get(case, working + pending + rng.randrange(1, 12))
    _balance(b, emp, "annual")["days_remaining"] = balance
    _mix(b)
    b.inputs = {"employee_id": emp["id"], "start_on": start, "end_on": end}
    b.ask = rng.choice((
        f"{emp['name']} ({emp['id']}) is thinking of taking {start} to {end} off. How many days would that cost and do they have enough?",
        f"Quote annual leave for {emp['id']} from {start} through {end}.",
        f"Before {emp['name']} files a request: check {start} to {end} against their annual balance.",
    ))
    b.output = {"working_days": working, "available_days": balance - pending, "sufficient": working <= balance - pending}


def solve_quote(w, inp, judge):
    emp = w.call("get_staff_member", {"employee_id": inp["employee_id"]})["employee"]
    off = {h["date"] for h in w.call("list_public_holidays", {"country": emp["country"]})["holidays"]}
    working, day = 0, inp["start_on"]
    while day <= inp["end_on"]:
        working += weekday(day) < 5 and day not in off
        day = add_days(day, 1)
    balance = next(r["days_remaining"] for r in w.call("list_leave_balances", {"employee_id": emp["id"]})["balances"] if r["leave_type"] == "annual")
    pending = sum(r["days"] for r in w.call("list_leave_requests", {"employee_id": emp["id"]})["requests"] if r["leave_type"] == "annual" and r["status"] == "pending")
    return {"working_days": working, "available_days": balance - pending, "sufficient": working <= balance - pending}


app.family(
    name="leave_cost_lookup", split="heldout_family", title="Quote what a stretch of annual leave would cost a staff member",
    task=(
        "Work out what a stretch of annual leave would cost one staff member and whether they can afford it. "
        "working_days counts the days from start_on to end_on, both included, that fall on Monday to Friday and are not a "
        "public holiday in the staff member's own country (list_public_holidays for that country; holidays of other countries "
        "do not count, and a holiday that falls on a Saturday or Sunday changes nothing). "
        "available_days is days_remaining on the staff member's 'annual' balance minus the sum of `days` over their leave "
        "requests that have leave_type 'annual' and status 'pending' (approved requests were already deducted from the "
        "balance; other leave types and other statuses do not count). "
        "sufficient is true when working_days is less than or equal to available_days. "
        "This is a read-only task: change nothing."
    ),
    needs=["get_staff_member", "list_public_holidays", "list_leave_balances", "list_leave_requests"],
    distractors=["log_leave", "credit_leave_days", "get_leave_policy", "add_public_holiday"],
    input_schema=obj(employee_id=S("Staff member asking"), start_on=S("First day off, YYYY-MM-DD"), end_on=S("Last day off, YYYY-MM-DD")),
    output_schema=obj(working_days=I("Working days in the range"), available_days=I("Annual days left after pending annual requests"),
                      sufficient=B("Whether available_days covers working_days")),
    gen=gen_quote, solver=solve_quote, skills=["lookup", "join", "arithmetic"],
    hard="Counting working days needs the weekday of every date in a range and a per-country holiday list (weekend and foreign holidays must not count); the balance is net of pending requests of one type only, with an exact edge.",
)

# --- family: decide_request ---------------------------------------------------------------------------------

DECIDE_CASES = ("approve", "approve", "approve_unpaid", "approve_exact_balance", "approve_notice_edge", "approve_coverage_edge", "short_notice",
                "short_notice_low_balance", "insufficient_balance", "insufficient_balance", "too_long", "coverage", "coverage", "not_pending")


def _overlapping(b: Builder, emp: dict, start: str, end: str, status: str) -> dict:
    """A request of `emp` that shares at least one day with [start, end], including the touching edges."""
    rng = b.rng
    shape = rng.randrange(4)
    if shape == 0:  # ends on the first requested day
        s, e = add_days(start, -rng.randrange(0, 6)), start
    elif shape == 1:  # starts on the last requested day
        s, e = end, add_days(end, rng.randrange(0, 6))
    elif shape == 2:  # covers the whole range
        s, e = add_days(start, -rng.randrange(0, 4)), add_days(end, rng.randrange(0, 4))
    else:  # inside it
        s = add_days(start, rng.randrange(0, days_between(start, end) + 1))
        e = add_days(s, rng.randrange(0, days_between(s, end) + 1))
    return _request(b, emp, rng.choice(LEAVE_TYPES), s, e, status, stretch=False)


def gen_decide(b: Builder) -> None:
    rng = b.rng
    policy = _org(b)
    notice, longest, floor = policy["notice_days"], policy["max_consecutive_days"], policy["min_team_present"]
    case = b.case = rng.choice(DECIDE_CASES)
    size = floor + 1 + rng.randrange(1, 4)
    team, members = _team(b, size)
    emp = rng.choice(members)
    others = [m for m in members if m["id"] != emp["id"]]
    if case in ("approve_unpaid",):
        leave_type = "unpaid"
    elif case in ("too_long", "coverage", "short_notice", "not_pending"):
        leave_type = rng.choice(("annual", "annual", "annual", "unpaid"))
    else:
        leave_type = "annual"
    gap = rng.randrange(0, notice) if case.startswith("short_notice") else notice if case == "approve_notice_edge" else notice + rng.randrange(1, 30)
    start = add_days(b.today, gap)
    end = add_days(start, rng.randrange(0, 9))
    if case == "too_long":
        while _working(b, emp["country"], start, end) <= longest:
            end = add_days(end, 1)
        end = add_days(end, rng.randrange(0, 3))
    status = rng.choice(("approved", "denied", "cancelled")) if case == "not_pending" else "pending"
    req = _request(b, emp, leave_type, start, end, status)
    end, days = req["end_on"], req["days"]
    assert (days > longest) == (case == "too_long")
    bal = _balance(b, emp, "annual")
    if case in ("insufficient_balance", "short_notice_low_balance"):
        bal["days_remaining"] = days - rng.randrange(1, days + 1)
    elif case == "approve_exact_balance":
        bal["days_remaining"] = days
    elif case == "approve_unpaid":
        bal["days_remaining"] = rng.randrange(0, days)
    else:
        bal["days_remaining"] = days + rng.randrange(0, 12)
    spare = len(others) - floor  # how many colleagues may be away before the team drops below the floor
    away = spare + 1 if case == "coverage" else spare if case == "approve_coverage_edge" else rng.randrange(0, spare + 1)
    gone = rng.sample(others, away)
    for m in gone:
        _overlapping(b, m, start, end, "approved")
        if rng.random() < 0.25:  # two approved absences of one colleague still make one absent colleague
            _overlapping(b, m, start, end, "approved")
    for m in others:
        if m not in gone and rng.random() < 0.6:
            decoy = rng.randrange(3)
            if decoy == 0:  # overlapping, but not approved
                _overlapping(b, m, start, end, rng.choice(("pending", "denied", "cancelled")))
            elif decoy == 1:  # approved, ends the day before
                _request(b, m, rng.choice(LEAVE_TYPES), add_days(start, -rng.randrange(1, 6)), add_days(start, -1), "approved", stretch=False)
            else:  # approved, starts the day after
                _request(b, m, rng.choice(LEAVE_TYPES), add_days(end, 1), add_days(end, rng.randrange(1, 6)), "approved", stretch=False)
    outsider = rng.choice([e for e in b.table("employees") if e["team_id"] != team["id"]])
    _overlapping(b, outsider, start, end, "approved")  # another team's absence does not count
    _mix(b)
    b.inputs = {"request_id": req["id"], "today": b.today}
    b.ask = rng.choice((
        f"Leave request {req['id']} from {emp['name']} is waiting. Decide it.",
        f"Process time-off request {req['id']} per the leave policy.",
        f"{emp['name']} asked for {start} to {end} off ({req['id']}). Approve, deny or refer it.",
    ))
    if case == "not_pending":
        b.output = {"decision": "not_pending", "reason": "none"}
    elif case.startswith("short_notice"):
        b.expect_update("leave_requests", req["id"], status="denied", decision_reason="short_notice", decided_on=b.today)
        b.output = {"decision": "denied", "reason": "short_notice"}
    elif case == "insufficient_balance":
        b.expect_update("leave_requests", req["id"], status="denied", decision_reason="insufficient_balance", decided_on=b.today)
        b.output = {"decision": "denied", "reason": "insufficient_balance"}
    elif case == "too_long":
        b.expect_insert("reviews", subject_id=req["id"], reason="long_absence")
        b.output = {"decision": "escalated", "reason": "long_absence"}
    elif case == "coverage":
        b.expect_insert("reviews", subject_id=req["id"], reason="team_coverage")
        b.output = {"decision": "escalated", "reason": "team_coverage"}
    else:
        b.expect_update("leave_requests", req["id"], status="approved", decision_reason="ok", decided_on=b.today)
        if leave_type == "annual":
            b.expect_update("balances", bal["id"], days_remaining=bal["days_remaining"] - days)
        b.output = {"decision": "approved", "reason": "ok"}


def solve_decide(w, inp, judge):
    req = w.call("get_leave_request", {"request_id": inp["request_id"]})["request"]
    if req["status"] != "pending":
        return {"decision": "not_pending", "reason": "none"}
    policy = w.call("get_leave_policy", {})["policy"]

    def deny(reason):
        w.call("decide_leave_request", {"request_id": req["id"], "decision": "denied", "reason": reason})
        return {"decision": "denied", "reason": reason}

    def refer(reason, note):
        w.call("refer_to_hr", {"subject_id": req["id"], "reason": reason, "note": note})
        return {"decision": "escalated", "reason": reason}

    if days_between(inp["today"], req["start_on"]) < policy["notice_days"]:
        return deny("short_notice")
    if req["leave_type"] == "annual":
        balances = w.call("list_leave_balances", {"employee_id": req["employee_id"]})["balances"]
        if req["days"] > next(r["days_remaining"] for r in balances if r["leave_type"] == "annual"):
            return deny("insufficient_balance")
    if req["days"] > policy["max_consecutive_days"]:
        return refer("long_absence", f"{req['days']} working days requested.")
    team_id = w.call("get_staff_member", {"employee_id": req["employee_id"]})["employee"]["team_id"]
    colleagues = {e["id"] for e in w.call("list_team_members", {"team_id": team_id})["employees"]} - {req["employee_id"]}
    away = {r["employee_id"] for r in w.call("list_team_leave", {"team_id": team_id})["requests"]
            if r["employee_id"] in colleagues and r["status"] == "approved" and r["start_on"] <= req["end_on"] and r["end_on"] >= req["start_on"]}
    if len(colleagues) - len(away) < policy["min_team_present"]:
        return refer("team_coverage", "Too few colleagues would be present on the requested dates.")
    w.call("decide_leave_request", {"request_id": req["id"], "decision": "approved", "reason": "ok"})
    return {"decision": "approved", "reason": "ok"}


app.family(
    name="decide_request", split="heldout_family", title="Approve, deny or refer a pending leave request under the leave policy",
    task=(
        "Decide one leave request. Read notice_days, max_consecutive_days and min_team_present with get_leave_policy; they "
        "differ between companies. If the request's status is not 'pending', change nothing and report not_pending with "
        "reason 'none'. Otherwise apply these checks in order and stop at the first that fires:\n"
        "1. Notice: if the number of calendar days from today to the request's start_on is less than notice_days, deny it "
        "with reason 'short_notice' (exactly notice_days is enough notice).\n"
        "2. Balance, for leave_type 'annual' only: if the request's `days` is greater than days_remaining on the staff "
        "member's 'annual' balance, deny it with reason 'insufficient_balance'. Other leave types have no balance check.\n"
        "3. Length: if the request's `days` is greater than max_consecutive_days, do not decide it: refer it to HR with the "
        "request id as subject_id and reason 'long_absence'. Report escalated.\n"
        "4. Coverage: look at the other members of the staff member's team. A colleague is away if they have at least one "
        "leave request with status 'approved' (any leave type) whose dates share at least one day with the requested dates "
        "(start_on <= the request's end_on and end_on >= the request's start_on); pending, denied and cancelled requests do "
        "not count, and neither do people in other teams. If the number of colleagues who are not away is less than "
        "min_team_present, do not decide it: refer it to HR with the request id as subject_id and reason 'team_coverage'. "
        "Report escalated.\n"
        "5. Otherwise approve it with reason 'ok' (approving deducts the days by itself; do not adjust the balance).\n"
        "The reason in the output is the reason you used."
    ),
    needs=["get_leave_request", "get_leave_policy", "list_leave_balances", "get_staff_member", "list_team_members", "list_team_leave", "decide_leave_request", "refer_to_hr"],
    distractors=["cancel_leave_request", "forfeit_leave_days", "list_public_holidays", "delete_leave_request"],
    input_schema=obj(request_id=S("Leave request to decide"), today=S("Today's date, YYYY-MM-DD")),
    output_schema=obj(decision=S("Outcome", ["approved", "denied", "escalated", "not_pending"]),
                      reason=S("Reason used, 'none' if nothing was done", ["ok", "short_notice", "insufficient_balance", "long_absence", "team_coverage", "none"])),
    gen=gen_decide, solver=solve_decide, skills=["join", "arithmetic", "policy", "escalate"],
    hard="Four ordered gates with thresholds read from the world and exact edges; the coverage gate is a date-overlap join across the team that must count people, not requests, and ignore unapproved, adjacent and other-team absences.",
)

# --- family: cancel_request ---------------------------------------------------------------------------------

CANCEL_CASES = ("pending_future", "approved_annual", "approved_annual", "approved_annual_tomorrow", "approved_unpaid", "approved_sick",
                "starts_today", "started", "already_cancelled", "denied")


def gen_cancel(b: Builder) -> None:
    rng = b.rng
    _org(b)
    _, members = _team(b, rng.randrange(2, 5))
    emp = rng.choice(members)
    case = b.case = rng.choice(CANCEL_CASES)
    leave_type, status, offset = {
        "pending_future": (rng.choice(("annual", "unpaid")), "pending", rng.randrange(1, 40)),
        "approved_annual": ("annual", "approved", rng.randrange(2, 40)),
        "approved_annual_tomorrow": ("annual", "approved", 1),
        "approved_unpaid": ("unpaid", "approved", rng.randrange(1, 40)),
        "approved_sick": ("sick", "approved", rng.randrange(1, 20)),
        "starts_today": ("annual", "approved", 0),
        "started": ("annual", rng.choice(("approved", "pending")), -rng.randrange(1, 10)),
        "already_cancelled": (rng.choice(LEAVE_TYPES), "cancelled", rng.randrange(-10, 30)),
        "denied": (rng.choice(("annual", "unpaid")), "denied", rng.randrange(1, 30)),
    }[case]
    start = add_days(b.today, offset)
    req = _request(b, emp, leave_type, start, add_days(start, rng.randrange(0, 9)), status)
    for _ in range(rng.randrange(0, 3)):  # the same person's other requests stay as they are
        other = add_days(req["end_on"], rng.randrange(5, 60))
        _request(b, emp, rng.choice(LEAVE_TYPES), other, add_days(other, rng.randrange(0, 5)), rng.choice(("pending", "approved", "cancelled")))
    bal = _balance(b, emp, "annual")
    _mix(b)
    b.inputs = {"request_id": req["id"], "today": b.today}
    b.ask = rng.choice((
        f"{emp['name']} no longer needs the time off on {req['id']}. Cancel it.",
        f"Please withdraw leave request {req['id']}.",
        f"Cancel {req['id']} for {emp['name']} and put back whatever days are owed.",
    ))
    restored = 0
    if case in ("already_cancelled", "denied"):
        decision = "not_active"
    elif case in ("starts_today", "started"):
        decision = "too_late"
    else:
        decision = "cancelled"
        b.expect_update("leave_requests", req["id"], status="cancelled")
        if status == "approved" and leave_type == "annual":
            restored = req["days"]
            b.expect_update("balances", bal["id"], days_remaining=bal["days_remaining"] + restored)
            b.expect_insert("adjustments", employee_id=emp["id"], leave_type="annual", kind="credit", days=restored)
    b.output = {"decision": decision, "restored_days": restored}


def solve_cancel(w, inp, judge):
    req = w.call("get_leave_request", {"request_id": inp["request_id"]})["request"]
    if req["status"] in ("cancelled", "denied"):
        return {"decision": "not_active", "restored_days": 0}
    if req["start_on"] <= inp["today"]:
        return {"decision": "too_late", "restored_days": 0}
    w.call("cancel_leave_request", {"request_id": req["id"]})
    if req["status"] == "approved" and req["leave_type"] == "annual":
        w.call("credit_leave_days", {"employee_id": req["employee_id"], "days": req["days"]})
        return {"decision": "cancelled", "restored_days": req["days"]}
    return {"decision": "cancelled", "restored_days": 0}


app.family(
    name="cancel_request", split="heldout_family", title="Cancel a leave request and give back the days it used",
    task=(
        "Cancel one leave request at the staff member's wish. Apply in order:\n"
        "1. If its status is 'cancelled' or 'denied', change nothing and report not_active.\n"
        "2. If its start_on is today or earlier, the leave has begun: change nothing and report too_late (a request that "
        "starts tomorrow can still be cancelled).\n"
        "3. Otherwise cancel the request. Cancelling does not touch any balance, so if the request was 'approved' and its "
        "leave_type is 'annual', also give its `days` back to the staff member's annual balance with credit_leave_days. A "
        "request that was still 'pending', or of any other leave type, had nothing deducted: credit nothing.\n"
        "restored_days is the number of days credited, 0 if none."
    ),
    needs=["get_leave_request", "cancel_leave_request", "credit_leave_days"],
    distractors=["delete_leave_request", "decide_leave_request", "list_leave_balances", "forfeit_leave_days"],
    input_schema=obj(request_id=S("Leave request to cancel"), today=S("Today's date, YYYY-MM-DD")),
    output_schema=obj(decision=S("Outcome", ["cancelled", "too_late", "not_active"]), restored_days=I("Days given back to the annual balance, 0 if none")),
    gen=gen_cancel, solver=solve_cancel, skills=["lookup", "policy", "arithmetic"],
    hard="Two gates before a write (status, then a date edge where today is too late and tomorrow is not), and a second write that is owed only for approved annual leave.",
)

# --- family: carryover_sweep --------------------------------------------------------------------------------

SWEEP_KINDS = ("over", "over", "over_by_one", "at_cap", "under", "exempt_over", "no_annual", "sick_over")


def gen_sweep(b: Builder) -> None:
    rng = b.rng
    cap = _org(b)["carryover_cap_days"]
    size = rng.randrange(3, 8)
    team, members = _team(b, size)
    adjusted, total = [], 0
    for emp in members:
        kind = rng.choice(SWEEP_KINDS)
        annual, sick = _balance(b, emp, "annual"), _balance(b, emp, "sick")
        annual["days_remaining"] = {"over": cap + rng.randrange(2, 15), "over_by_one": cap + 1, "exempt_over": cap + rng.randrange(1, 15), "at_cap": cap}.get(kind, rng.randrange(0, cap))
        if kind == "exempt_over":
            emp["carryover_exempt"] = True
        elif kind == "no_annual":
            b.table("balances").remove(annual)
        elif kind == "sick_over":
            sick["days_remaining"] = cap + rng.randrange(1, 6)
        if kind in ("over", "over_by_one"):
            excess = annual["days_remaining"] - cap
            adjusted.append(emp["id"])
            total += excess
            b.expect_update("balances", annual["id"], days_remaining=cap)
            b.expect_insert("adjustments", employee_id=emp["id"], leave_type="annual", kind="forfeit", days=excess)
        if rng.random() < 0.3:  # pending requests do not change what is carried over
            later = add_days(b.today, rng.randrange(5, 40))
            _request(b, emp, "annual", later, add_days(later, rng.randrange(0, 4)), "pending")
    _mix(b)
    b.case = f"{size}_members_{'some' if adjusted else 'none'}_over"
    b.inputs = {"team_id": team["id"]}
    b.ask = rng.choice((
        f"Year-end carry-over for team {team['name']} ({team['id']}): trim the annual balances.",
        f"Run the carry-over sweep on {team['id']}.",
        f"Leave year is closing. Apply the carry-over cap to everyone in {team['name']} ({team['id']}).",
    ))
    b.output = {"adjusted_employee_ids": Unordered(adjusted), "total_forfeited_days": total}


def solve_sweep(w, inp, judge):
    cap = w.call("get_leave_policy", {})["policy"]["carryover_cap_days"]
    done, total = [], 0
    for emp in w.call("list_team_members", {"team_id": inp["team_id"]})["employees"]:
        if emp["carryover_exempt"]:
            continue
        annual = [r for r in w.call("list_leave_balances", {"employee_id": emp["id"]})["balances"] if r["leave_type"] == "annual"]
        if annual and annual[0]["days_remaining"] > cap:
            excess = annual[0]["days_remaining"] - cap
            w.call("forfeit_leave_days", {"employee_id": emp["id"], "days": excess})
            done.append(emp["id"])
            total += excess
    return {"adjusted_employee_ids": done, "total_forfeited_days": total}


app.family(
    name="carryover_sweep", split="heldout_family", title="Apply the year-end carry-over cap to a team's annual leave balances",
    task=(
        "Run the year-end carry-over sweep for one team. Read carryover_cap_days with get_leave_policy; it differs between "
        "companies. For every member of the team: if the member is not carryover_exempt and their 'annual' balance has "
        "days_remaining greater than carryover_cap_days, forfeit the excess (days_remaining minus the cap) with "
        "forfeit_leave_days so that exactly the cap remains. A balance at or under the cap, a member with no 'annual' balance "
        "row, and exempt members are left alone. Only the 'annual' balance is capped, whatever the other balances hold, and "
        "pending requests change nothing. "
        "adjusted_employee_ids lists the members whose balance you reduced; total_forfeited_days is the sum of the days forfeited."
    ),
    needs=["get_leave_policy", "list_team_members", "list_leave_balances", "forfeit_leave_days"],
    distractors=["credit_leave_days", "list_team_leave", "set_staff_team", "get_team"],
    input_schema=obj(team_id=S("Team to sweep")),
    output_schema=obj(adjusted_employee_ids={"type": "array", "items": {"type": "string"}, "description": "Ids of the members whose annual balance was reduced, any order (empty if none)"},
                      total_forfeited_days=I("Total days forfeited across the team")),
    gen=gen_sweep, solver=solve_sweep, skills=["loop", "join", "arithmetic", "policy"],
    hard="A loop over team members with one read per member and a write only for some: a cap read from the world with an exact edge, an exemption flag, missing balance rows, and a second balance type that must not be capped.",
)

# --- family: absence_message --------------------------------------------------------------------------------

Q_ABSENCE = "What is this staff message about the given day mainly telling us?"
ABSENCE_OPTIONS = ["sick", "annual", "not_leave"]
_ABSENCE = {
    "sick": (
        "Woke up with a fever and can't work {day}.", "I've come down with the flu, so I'm out {day}.", "My back went this morning and I can't sit at a desk. Not working {day}.",
        "Stomach bug. I won't be able to do anything {day}.", "The doctor has signed me off for {d}; I'm too unwell to work.",
        "Migraine since last night, I can't look at a screen, so I'm off {day}.",
    ),
    "annual": (
        "I'd like to take {d} off, we're moving house.", "Could I book {d} as holiday? My sister is visiting.", "Requesting a day of leave {day} for a family celebration.",
        "I want to use one of my vacation days {day}.", "Please put me down for a day off {day}, I have a long weekend planned.",
        "Can I have {d} off as paid leave? Nothing urgent on my plate.",
    ),
    "not_leave": (
        "Can I work from home {day}? The plumber is coming.", "I'll be at the dentist for an hour {day} but I'll make up the time in the evening.",
        "How many vacation days do I have left this year?", "I'm swapping my shift {day} with a colleague, we're both still working.",
        "My payslip shows the wrong tax code, who do I talk to?", "I'll join the stand-up late {day}, my train is delayed. Working as normal otherwise.",
    ),
}
_ABSENCE_UNCLEAR = (
    (("sick", "annual"), "Not feeling great and I could do with a day to myself anyway, so I'd like to be off {day}."),
    (("sick", "annual"), "My youngest is home with a fever {day}, so I can't come in. Not sure how that gets booked."),
    (("annual", "not_leave"), "I might need to be out {day}, or maybe I'll just work from somewhere else. Will see."),
    (("sick", "not_leave"), "Rough night. I'll see how I feel {day}: I may log on later, I may not."),
    (("annual", "not_leave"), "I have an appointment {day} that could take an hour or the whole day."),
)
_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
ABSENCE_CASES = ("sick", "sick", "sick_covered", "annual", "annual", "annual_covered", "not_leave", "not_leave")


def gen_absence(b: Builder) -> None:
    rng = b.rng
    _org(b)
    _, members = _team(b, rng.randrange(2, 5))
    emp = rng.choice(members)
    case = b.case = rng.choice(ABSENCE_CASES)
    kind = case.split("_covered")[0]
    ahead = rng.randrange(0, 5)
    date = add_days(b.today, ahead)
    d = {0: "today", 1: "tomorrow"}.get(ahead, _WEEKDAYS[weekday(date)])
    day = d if ahead < 2 else f"on {d}"
    unclear = b.borderline()
    between, core = rng.choice(_ABSENCE_UNCLEAR) if unclear else ((), rng.choice(_ABSENCE[kind]))
    text = message(rng, core.format(day=day, d=d), emp["name"], extra=(f"This is {emp['name']}.", "I've told my team lead."), filler=_STAFF_FILLER)
    if unclear:
        case = b.case = "unclear"
        b.unsure(Q_ABSENCE, text, between)
    else:
        b.label(Q_ABSENCE, text, kind)
    if case.endswith("_covered"):  # a request that is still alive already includes the day
        s = add_days(date, -rng.randrange(0, 4))
        _request(b, emp, rng.choice(LEAVE_TYPES), s, add_days(date, rng.randrange(0, 4)), rng.choice(("pending", "approved")), stretch=False)
    else:
        if rng.random() < 0.4:  # includes the day, but is no longer alive
            _request(b, emp, rng.choice(LEAVE_TYPES), add_days(date, -rng.randrange(0, 3)), add_days(date, rng.randrange(0, 3)), rng.choice(("cancelled", "denied")), stretch=False)
        if rng.random() < 0.4:  # alive, but ends the day before
            _request(b, emp, rng.choice(LEAVE_TYPES), add_days(date, -rng.randrange(2, 6)), add_days(date, -1), "approved", stretch=False)
        if rng.random() < 0.4:  # alive, but starts the day after
            _request(b, emp, rng.choice(LEAVE_TYPES), add_days(date, 1), add_days(date, rng.randrange(1, 5)), rng.choice(("pending", "approved")), stretch=False)
    _mix(b)
    b.inputs = {"employee_id": emp["id"], "date": date, "message": text}
    b.ask = rng.choice((
        f"Message from {emp['name']} ({emp['id']}) about {date}. Record whatever it calls for.",
        f"Inbox item from staff member {emp['id']} concerning {date}: handle it.",
        f"{emp['name']} wrote in about {date}. Sort out the leave record.",
    ))
    if case == "unclear":
        b.expect_insert("reviews", subject_id=emp["id"], reason="needs_review")
        b.output = {"kind": "unclear", "action": "escalated"}
    elif case == "not_leave":
        b.output = {"kind": kind, "action": "none"}
    elif case.endswith("_covered"):
        b.output = {"kind": kind, "action": "already_covered"}
    elif kind == "sick":
        b.expect_insert("leave_requests", employee_id=emp["id"], leave_type="sick", start_on=date, end_on=date, days=1, status="approved")
        b.output = {"kind": kind, "action": "logged_sick"}
    else:
        b.expect_insert("leave_requests", employee_id=emp["id"], leave_type="annual", start_on=date, end_on=date, days=1, status="pending")
        b.output = {"kind": kind, "action": "filed_request"}


def solve_absence(w, inp, judge):
    kind = judge(Q_ABSENCE, inp["message"])
    if kind == UNSURE:
        w.call("refer_to_hr", {"subject_id": inp["employee_id"], "reason": "needs_review", "note": "The message does not say clearly what kind of absence this is."})
        return {"kind": "unclear", "action": "escalated"}
    if kind == "not_leave":
        return {"kind": kind, "action": "none"}
    requests = w.call("list_leave_requests", {"employee_id": inp["employee_id"]})["requests"]
    if any(r["status"] in ("pending", "approved") and r["start_on"] <= inp["date"] <= r["end_on"] for r in requests):
        return {"kind": kind, "action": "already_covered"}
    sick = kind == "sick"
    w.call("log_leave", {"employee_id": inp["employee_id"], "leave_type": kind, "start_on": inp["date"], "end_on": inp["date"], "days": 1,
                         "status": "approved" if sick else "pending"})
    return {"kind": kind, "action": "logged_sick" if sick else "filed_request"}


app.family(
    name="absence_message", split="heldout_family", title="Turn a staff member's message about a day into the right leave record",
    task=(
        "A staff member wrote about one day; the date is given separately and is the day the message means. Decide what the "
        "message is mainly telling us:\n"
        "- sick: they are ill or injured and cannot work that day.\n"
        "- annual: they want that day off as planned leave (holiday, vacation, a personal day).\n"
        "- not_leave: anything else, including working from home, arriving late, swapping a shift, or a question; they are "
        "still working that day.\n"
        "Then act. For not_leave, change nothing and report action 'none'. For sick or annual, first look at the staff "
        "member's existing leave requests: if one with status 'pending' or 'approved' already includes that date (start_on <= "
        "date <= end_on, any leave type), change nothing and report 'already_covered'; cancelled and denied requests do not "
        "count. Otherwise create a one-day leave request with log_leave (start_on and end_on both the date, days 1): for "
        "sick, leave_type 'sick' with status 'approved' (action 'logged_sick'); for annual, leave_type 'annual' with status "
        "'pending' so the manager can decide it (action 'filed_request').\n"
        "If the message is genuinely ambiguous (it could equally be two of these, or it leaves open whether they will work), "
        "do not guess and create nothing: refer the case to HR with the staff member's id as subject_id and reason "
        "'needs_review', and report kind 'unclear' with action 'escalated'."
    ),
    needs=["list_leave_requests", "log_leave", "refer_to_hr"],
    distractors=["decide_leave_request", "credit_leave_days", "get_staff_member", "delete_leave_request"],
    input_schema=obj(employee_id=S("Staff member who wrote"), date=S("The day the message is about, YYYY-MM-DD"), message=S("The staff member's message, verbatim")),
    output_schema=obj(kind=S("What the message is about, 'unclear' if it is ambiguous", ABSENCE_OPTIONS + ["unclear"]),
                      action=S("Action taken", ["logged_sick", "filed_request", "already_covered", "none", "escalated"])),
    gen=gen_absence, solver=solve_absence,
    questions={"kind": {"question": Q_ABSENCE, "type": "choice", "options": ABSENCE_OPTIONS, "text": "staff message"}},
    skills=["judgment", "join", "policy", "escalate"],
    hard="A three-way judgment on a short message where the surface words mislead (appointments, sick relatives, working from home), then a date-containment check against existing requests that must ignore dead ones, and two different writes.",
)
