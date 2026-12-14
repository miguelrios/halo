"""Contamination audit: how close composed train families come to the hand-written dev and held-out families.

Four measures, each over every (composed, dev or held-out) pair:
- tools: names the two families share. Held-out apps must share none with any composed app.
- task text: Jaccard similarity of word 5-grams of the two task descriptions.
- message text: a judged text of a composed family that also occurs in an item of the other family.
- procedure shape: Jaccard similarity of coarse signatures (reads, filters, aggregates, arithmetic, what the checks
  turn on, writes, number of outcomes), so a held-out procedure cannot reappear under new nouns unnoticed. Over the
  limit against a held-out family is a failure; against a dev family it is listed for a human to read.

    python -m halo_worlds.compose.audit          # prints the report, exit 1 over a limit
"""

from __future__ import annotations

import re
import sys

MAX_TASK_SIMILARITY = 0.10
HELDOUT_APPS = ("inventory", "leave")


def shingles(text: str, n: int = 5) -> set[tuple]:
    words = re.findall(r"[a-z0-9_']+", text.lower())
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def similarity(a: str, b: str) -> float:
    x, y = shingles(a), shingles(b)
    return len(x & y) / max(1, len(x | y))


# --- procedure shape -------------------------------------------------------------------------------------------
#
# A coarse signature of what a procedure does, in one vocabulary for both kinds of family: where it starts, what it
# reads, how it filters, aggregates and computes, what its checks turn on, and what it writes. For a composed family
# it is derived from the plan. The dev and held-out families are hand-written code, so theirs is annotated here by
# reading each task text. Two families with the same business logic under different nouns get the same signature.

CURATED_SHAPES = {
    "orders.late_delivery_credit": "start:id read:parent read:rules read:other_rows arith:days arith:product arith:min gate:date gate:exists gate:state "
                                   "write:insert outcomes:3",
    "bookings.request_from_email": "start:id extract judge:input in:date read:all_rows read:other_rows filter:cmp filter:tag filter:exists filter:overlap "
                                   "agg:best gate:agg write:insert write:escalate outcomes:3",
    "support.churn_risk": "start:id read:parent read:rules judge:field gate:judged gate:threshold write:escalate write:update_target outcomes:4",
    "billing.expense_categorize": "start:id read:rules judge:field gate:judged gate:threshold write:update_target write:escalate outcomes:4",
    "orders.written_policy_return": "start:id read:policy_text judge:input judge:policy_text gate:judged arith:product write:insert write:message "
                                    "write:escalate outcomes:4",
    "bookings.monthly_overage": "start:id in:month read:children read:rules read:other_rows filter:eq filter:date agg:sum arith:diff arith:max arith:product "
                                "gate:agg gate:exists gate:threshold write:insert write:escalate outcomes:4",
    "support.reply_with_macro": "start:id read:parent read:all_rows judge:field judge:pick_from_list gate:judged write:message write:escalate outcomes:3",
    "billing.dispute_triage": "start:id judge:input in:today read:rules read:other_rows filter:eq filter:date filter:cmp gate:judged gate:exists "
                              "write:update_target write:escalate arith:days outcomes:5+",
    "inventory.stock_lookup": "start:find read:children agg:sum arith:diff agg:best gate:none write:none outcomes:1",
    "inventory.reorder_low_stock": "start:two_ids read:children read:other_rows read:all_rows filter:eq filter:cmp filter:exists arith:diff arith:product "
                                   "agg:sum agg:ids gate:state write:per_child write:insert write:escalate outcomes:3",
    "inventory.receive_shipment": "start:id in:list read:children arith:diff arith:min agg:sum agg:count write:per_child write:insert write:update_target "
                                  "gate:agg outcomes:2",
    "inventory.transfer_stock": "start:two_ids in:amount read:rules read:all_rows agg:sum arith:diff arith:product gate:input gate:threshold gate:agg "
                                "write:update_target outcomes:3",
    "inventory.supplier_notice": "start:id judge:input extract read:rules read:children gate:judged gate:threshold arith:days write:update_target "
                                 "write:per_child write:escalate outcomes:5+",
    "inventory.damage_writeoff": "start:two_ids in:amount judge:input read:rules arith:product gate:judged gate:threshold write:update_target write:escalate "
                                 "outcomes:4",
    "leave.leave_cost_lookup": "start:id in:date read:parent read:all_rows read:other_rows filter:eq filter:date agg:sum agg:count arith:working_days arith:diff "
                               "gate:none write:none outcomes:1",
    "leave.decide_request": "start:id in:today read:parent read:rules read:other_rows read:all_rows filter:eq filter:overlap agg:count arith:days gate:state "
                            "gate:date gate:threshold gate:agg write:update_target write:escalate outcomes:5+",
    "leave.cancel_request": "start:id in:today gate:state gate:date write:update_target write:update_parent outcomes:3",
    "leave.carryover_sweep": "start:id read:children read:other_rows read:rules filter:eq filter:cmp arith:diff agg:sum agg:ids write:per_child gate:none "
                             "outcomes:1",
    "leave.absence_message": "start:id in:date judge:input read:other_rows filter:in filter:date gate:judged gate:exists write:insert write:escalate "
                             "outcomes:5+",
}
MAX_SHAPE_SIMILARITY = 0.75


def shape(family) -> frozenset:
    """The signature of a composed family, from its plan."""
    from .engine import CMP, walk

    plan, spec = family.plan, family.plan.spec
    out = {f"start:{plan.via}"}
    out |= {"read:parent"} if plan.parent() else set()
    out |= {"read:children"} if plan.kids else set()
    out |= {"read:rules"} if plan.uses("r") else set()
    out |= {f"judge:{plan.topic['on'][0]}"} if plan.topic else set()
    out |= {"in:today"} if plan.uses("in", "today") else set()
    out |= {"in:amount"} if plan.extra else set()

    def kinds(e) -> set:
        seen = {part[0] for part in walk(plan.expand(e))}
        got = set()
        if "j" in seen:
            got.add("judged")
        if seen & {"count", "sum", "best", "ids"}:
            got.add("agg")
        if seen & {"has", "lacks"}:
            got.add("tag")
        if seen & {"days", "before", "after", "onbefore", "onafter"}:
            got.add("date")
        if any(part[0] == "in" and part[1] != "today" for part in walk(plan.expand(e))):
            got.add("input")
        if "r" in seen and not got & {"date"}:
            got.add("threshold")
        if not got:
            got.add("state" if seen & {"==", "!=", "in_", "nin"} else "cmp")
        return got

    if plan.qualifies:
        for word in kinds(plan.qualifies):
            out.add("filter:" + {"state": "eq", "threshold": "cmp", "input": "cmp"}.get(word, word))
    everything = [part[0] for top in plan.exprs() for part in walk(plan.expand(top))]
    out |= {f"agg:{k}" for k in ("count", "sum", "best", "ids") if k in everything}
    out |= {f"arith:{name}" for k, name in (("pct", "pct"), ("min", "min"), ("max", "max"), ("days", "days"), ("*", "product"), ("-", "diff")) if k in everything}
    real = [g for g in plan.gates if g[1] != ("unsure",)]
    for _, cond, _ in real:
        out |= {f"gate:{word}" for word in kinds(cond)}
    out |= set() if real else {"gate:none"}
    writes = [(a, False) for _, calls in plan.outcomes() for a, _ in calls] + [(a, True) for a, _ in plan.each]
    for action, per_child in writes:
        act = spec.actions[action]
        if per_child:
            out.add("write:per_child")
        if act.get("insert") and "reason" in act["params"]:
            out.add("write:escalate")
        elif act.get("insert"):
            out.add("write:insert")
        if not per_child and (act.get("set") or act.get("add") or act.get("tag")):
            out.add("write:update_target" if act["on"] == plan.target else "write:update_parent")
    out |= set() if writes else {"write:none"}
    n = len({label for label, _ in plan.outcomes()})
    out.add(f"outcomes:{n if n < 5 else '5+'}")
    return frozenset(out)


def shape_pairs() -> list[tuple]:
    """(similarity, composed id, curated id) for every pair, closest first. Similarity is Jaccard over signature features."""
    from halo_worlds import compose

    curated = {name: frozenset(text.split()) for name, text in CURATED_SHAPES.items()}
    pairs = []
    for f in compose.composed(vetted=False):
        mine = shape(f)
        pairs += [(len(mine & theirs) / len(mine | theirs), f.id, name) for name, theirs in curated.items()]
    return sorted(pairs, reverse=True)


def audit(seeds: range = range(40)) -> dict:
    import halo_worlds
    from halo_worlds import compose

    ours = compose.composed(vetted=False)
    theirs = [f for f in halo_worlds.families() if f.split in ("dev", "heldout_family")]
    heldout_tools = {t for app in halo_worlds.APPS if app.name in HELDOUT_APPS for t in app.tools}
    our_tools = {t for spec in compose.SPECS for t in spec.app.tools}
    their_texts = {row["text"] for f in theirs for seed in seeds for row in f.sample(seed).labels}
    our_texts = {text for spec in compose.SPECS for topic in spec.topics.values()
                 for texts in [t for _, t in topic["options"].values()] + [[t for _, t in topic["unclear"]]] for text in texts}
    shapes = shape_pairs()
    dev = {f.id for f in theirs if f.split == "dev"}
    held = [pair for pair in shapes if pair[2] not in dev]
    pairs = sorted(((similarity(a.task, b.task), a.id, b.id) for a in ours for b in theirs), reverse=True)
    reworded = sorted(((similarity(a.task_paraphrase, b.task), a.id, b.id) for a in ours if a.task_paraphrase for b in theirs), reverse=True)
    return {
        "composed": len(ours), "compared_with": len(theirs),
        "shared_heldout_tools": sorted(our_tools & heldout_tools),
        "shared_tools_with_dev": sorted({t for a in ours for b in theirs if b.split == "dev" for t in set(a.needs) & set(b.needs)}),
        "shared_messages": sorted(text for text in our_texts if any(text in other for other in their_texts)),
        "max_task_similarity": pairs[0][0] if pairs else 0.0, "closest": pairs[:5],
        "paraphrases": sum(1 for a in ours if a.task_paraphrase),
        "max_paraphrase_similarity": reworded[0][0] if reworded else 0.0, "closest_paraphrases": reworded[:3],
        "max_shape_similarity_heldout": held[0][0] if held else 0.0, "closest_shapes_heldout": held[:5],
        "dev_shape_matches": [pair for pair in shapes if pair[2] in dev and pair[0] > MAX_SHAPE_SIMILARITY],  # reported, not a failure
        "unannotated": sorted({f.id for f in theirs} ^ set(CURATED_SHAPES)),
    }


def problems(report: dict) -> list[str]:
    out = []
    if report["shared_heldout_tools"]:
        out.append(f"tools shared with a held-out app: {report['shared_heldout_tools']}")
    if report["shared_tools_with_dev"]:
        out.append(f"tools shared with a dev family: {report['shared_tools_with_dev']}")
    if report["shared_messages"]:
        out.append(f"messages shared with a dev or held-out item: {report['shared_messages'][:3]}")
    if report["max_task_similarity"] > MAX_TASK_SIMILARITY:
        out.append(f"task text too close: {report['closest'][0]}")
    if report.get("max_paraphrase_similarity", 0.0) > MAX_TASK_SIMILARITY:
        out.append(f"paraphrased task text too close: {report['closest_paraphrases'][0]}")
    if report["max_shape_similarity_heldout"] > MAX_SHAPE_SIMILARITY:
        out.append(f"procedure shape too close to a held-out family: {report['closest_shapes_heldout'][0]}")
    if report["unannotated"]:
        out.append(f"dev or held-out families without a shape annotation (or stale ones): {report['unannotated']}")
    return out


if __name__ == "__main__":
    result = audit()
    for key, value in result.items():
        print(f"{key}: {value}")
    bad = problems(result)
    print("\n".join(bad) or "clean", file=sys.stderr)
    sys.exit(1 if bad else 0)
