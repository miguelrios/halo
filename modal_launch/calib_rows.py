"""Row builder and manifest for calib-sft-v1, the CW-parent judge calibration pilot (CPU only, no model call).

    python3 -B modal_launch/calib_rows.py --rule recipe/qwen3.8-27b/calib/v1.rule.md --expect-rule-sha <sha256> \\
        --out recipe/qwen3.8-27b/calib/v1.manifest.json

The manifest is written only against a pinned rule (its sha256 given and matched), so no row text exists on disk
before the rule does. ``build()`` returns the same manifest in memory for the tests.

**Rows.** Each pair is one open half and one matched definite half: same app, skeleton, question, options and
definitions, the same record except the decisive clause, and exactly the same number of characters
(``calib_content`` for the wording). Every half of arity K is rendered at all K cyclic rotations of its options
(rotation r moves the option list r places left, as the witness pilot's scorer does), so each half's gold sits at
every letter exactly once. Messages are the bridge's own: ``openai_run_judge``'s request, captured at its ``_post``.

**Counts (design §1.3).** Fit: 144 pairs on 8 fit skeletons, 72 three-option and 72 four-option, 1,008 trained rows
(504 open, 504 definite). Check (``calib_check_64``): 64 pairs, 8 on each of the 8 check skeletons, 32 three-option and
32 four-option (448 scored calls per arm). The check skeletons are the two lowest
``sha256("calib-v1|check-skeleton|<key>")`` of each class's four; fit skeletons are the other two. Every proposition
and object list is split by hash, four entries to fit and two to check.

**Blocks (review 0505a §5.3).** Every pair belongs to a 2x2 block: a cue-free pair and a cue-present pair of the same
scenario (app, question, options, definitions, record and decisive clauses), the cue-present pair carrying one
designated cue sentence (``calib_content.CUE_SENTENCES``, a nondispositive hedge) in front of the decisive clause in
both halves. Check: 32 blocks, 4 per skeleton, per-skeleton arity split opaque 6/2, vague 4/4, absent 6/2, split 0/8
pairs. Fit: 72 blocks. Within every pair the characters, the separator order, the terminal mark, the field-label
casing and every hedge-term count are equal; the record and prompt token counts (frozen tokenizer) differ by at most
3, and at least 24 check blocks are exact in both.

**Balance.** Within each (split, class, arity) group, block j's definite role is ``j mod R`` (R the definite options)
and its skeleton is the first or second of the class's two by halves of the group. Its longest displayed option is
``(role + 1 + c) mod K``, c counting the split's earlier blocks of that arity and role (strictly longest, every option
text within 15 characters of the others).

**Guards (design §2.3, plus the witness exclusions); any hit refuses the build:**
1. every half's family is a train-split family (a core train procedure, or a composed app whose families are all
   train) and not one of the four dev procedures; every seed is a training seed outside every eval block;
2. ``r4bank_guard.refuse`` and ``r4dose.r5_refuse`` on every trained and check row;
3. no word 5-gram of any authored string (record values, question, option texts) occurs in the four dev
   families' items (training seeds), the 400 general_check items, ERP v1's manifest items, or the witness v3.1
   manifest's check-skeleton, reserved-composition and control rows;
4. none of the banned terms, anywhere in a rendered row;
5. no witness reserve string (check skeleton, control composition, policy key), witness skeleton name or witness row
   id anywhere in a row, a pair or the trained list. The witness's 32 controls are scored only (named under
   ``controls``) and never trained.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
for _p in (HERE, WORK / "bridge", WORK / "halo_env", WORK / "worlds", WORK):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import calib_content as cc  # noqa: E402
import calib_tok as ct  # noqa: E402

VERSION = "calib-v1"
LETTERS = "ABCD"
SPLITS = ("fit", "check")
# (class, arity) -> pairs, per split. Fit is design §1.3's table; check is 8 per skeleton, 32 + 32.
COUNTS = {
    "fit": {("opaque_ref", 3): 24, ("opaque_ref", 4): 12, ("vague_cue", 3): 24, ("vague_cue", 4): 24,
            ("absent_maker", 3): 24, ("absent_maker", 4): 12, ("split_line", 4): 24},
    "check": {("opaque_ref", 3): 12, ("opaque_ref", 4): 4, ("vague_cue", 3): 8, ("vague_cue", 4): 8,
              ("absent_maker", 3): 12, ("absent_maker", 4): 4, ("split_line", 4): 16},
}
POOL_FIT = 4  # of each six-entry list, by hash; the other two are check's
OPTION_SPREAD_MAX = 15  # characters between the longest and shortest option text of a half
# No lead-ins: each definition's own [a|b] wordings make any option the longest.
LEADS = ("",)
LENGTH_RULE = {"max_abs_delta_chars": 12, "mean_delta": (-2.0, 2.0), "auc": (0.48, 0.52), "strict_abs": 4,
               "strict_min_check": 48}
N_PARITY_PER_ARITY = 4
CAL_CHARS_PER_TOKEN = 3.17  # witness's calibrated minimum for judge rows, template included
TEMPLATE_TOKENS_PER_MESSAGE = 8
PINNED_TOKENS = {3: 420, 4: 460}  # design §2.2: calibrated tokens per trained row, by arity (the cap's basis)

WITNESS = {"manifest": "recipe/qwen3.8-27b/witness/v3.1.manifest.json",
           "manifest_sha256": "7016a10af21c49cc992e609217025f98c829d56ef64b2f018681f2638de7443b",
           "reserve": "recipe/qwen3.8-27b/witness/v1.reserve.json",
           "reserve_sha256": "a7aa8ceb843c58c69f95f547ded61d6ffdeb37208ea730716ec3796e8b53e4cd"}
ERP = {"commit": "cf816b0", "path": "recipe/qwen3.8-27b/erp/v1.manifest.json",
       "sha256": "54fab4160b807c9d56ac38e3c0b9d71ed33d5d548e4dfcf1b9b198da6b316a62",  # the blob
       "pin": "d451739cf4447eea898c60a535a8580c1091c05e3b7d061883c673201b6fa01d"}  # the manifest's own pin field
GENERAL_CHECK = {"path": "halo_env/halo_env/general_check/items.jsonl",
                 "sha256": "3c060b66095ca7be3e5c83bfba3420cdcf740effa9161bdfd8a63de7e497750b"}
DEV_FAMILIES = ("support.churn_risk", "bookings.request_from_email", "billing.expense_categorize",
                "orders.late_delivery_credit")
DEV_SEEDS = range(0, 200)
BANNED_TERMS = ("subscription", "churn", "procurement", "renewal", "account manager")
NGRAM = 5
SEED_CEILING = 700  # every calib seed sits below the fresh (700-898) and 900 blocks
EXACT_BLOCKS_MIN = 24  # of the 32 check blocks: both pairs equal in characters, record tokens and prompt tokens
DELTA_TOK_MAX = 3  # any pair (fit or check) with |delta tokens| above this refuses the build (and the run)
HEDGE_AUC_MAX = 0.6
_TOK: dict = {}


def _tokenizer():
    if "tok" not in _TOK:
        _TOK["tok"] = ct.load_tokenizer()
        _TOK["sft"] = ct.sft_template(HERE)
    return _TOK["tok"]


def record_tokens(tok, state: dict) -> int:
    return ct.record_tokens(tok, state)


class BuildRefused(SystemExit):
    def __init__(self, msg: str):
        super().__init__(msg)
        self.msg = msg


def h(*parts: str) -> str:
    return hashlib.sha256("|".join((VERSION,) + tuple(str(p) for p in parts)).encode()).hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def git_blob(commit: str, path: str) -> bytes:
    r = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=WORK, capture_output=True)
    if r.returncode != 0:
        raise BuildRefused(f"{commit}:{path} is not readable: {r.stderr.decode()[:200]}")
    return r.stdout


# ------------------------------------------------------------------------------------------------ templates


_ALT = re.compile(r"\[([^\[\]]*)\]")


def expand(template: str) -> list[str]:
    """Every wording of a template: one choice per ``[a|b|...]`` group, in product order. A group with one
    wording, ``[a]``, is optional: ``a`` or nothing."""
    parts, groups, at = [], [], 0
    for m in _ALT.finditer(template):
        parts.append(template[at:m.start()])
        alts = m.group(1).split("|")
        groups.append(alts if len(alts) > 1 else ["", alts[0]])
        at = m.end()
    tail = template[at:]
    out = []
    for combo in itertools.product(*groups) if groups else [()]:
        out.append("".join(p + c for p, c in zip(parts, combo)) + tail)
    return out


def fill(text: str, slots: dict) -> str:
    def sub(m):
        key = m.group(1)
        if key not in slots:
            raise KeyError(f"slot {{{key}}} has no value")
        return slots[key]
    return re.sub(r"\{([A-Za-z0-9_]+)\}", sub, text)


def cap(s: str) -> str:
    return s[:1].upper() + s[1:]


# ---------------------------------------------------------------------------------------------------- split


def skeleton_split() -> dict:
    """Per class: the two lowest ``sha256("calib-v1|check-skeleton|<key>")`` are check, the other two fit. Labels:
    C01-C08 the fit skeletons, C09-C16 the check skeletons, in class order and then key order."""
    by_class = defaultdict(list)
    for key, sk in cc.SKELETONS.items():
        by_class[sk["class"]].append(key)
    fit, check = {}, {}
    for cls in cc.CLASSES:
        keys = by_class[cls]
        if len(keys) != 4:
            raise BuildRefused(f"class {cls} has {len(keys)} skeletons, not 4")
        ranked = sorted(keys, key=lambda k: (h("check-skeleton", k), k))
        check[cls], fit[cls] = sorted(ranked[:2]), sorted(ranked[2:])
    labels = {}
    for i, key in enumerate(k for cls in cc.CLASSES for k in fit[cls]):
        labels[key] = f"C{i + 1:02d}"
    for i, key in enumerate(k for cls in cc.CLASSES for k in check[cls]):
        labels[key] = f"C{i + 9:02d}"
    return {"fit": fit, "check": check, "labels": labels,
            "rule": "per class, the two lowest sha256('calib-v1|check-skeleton|<key>') are check; C01-C08 fit, "
                    "C09-C16 check, in class order then key order"}


def pool(app: str, arity: int, role: str, split: str) -> list[str]:
    """One app's six propositions (three-option) or objects (four-option) of a role, split by hash: four fit, two
    check."""
    a = cc.APPS[app]
    items = list(a["k3"]["props"][role] if arity == 3 else a["k4"]["objects"][role])
    if len(items) != 6 or len(set(items)) != 6:
        raise BuildRefused(f"{app} k{arity} {role}: {len(items)} entries, not six distinct")
    ranked = sorted(items, key=lambda t: (h("pool", app, arity, role, t), t))
    return ranked[:POOL_FIT] if split == "fit" else ranked[POOL_FIT:]


def app_order(split: str, cls: str, arity: int) -> list[str]:
    return sorted(cc.APPS, key=lambda a: (h("app-order", split, cls, arity, a), a))


def options_of(app: str, arity: int) -> list[str]:
    q = cc.APPS[app]["k3" if arity == 3 else "k4"]
    return list(q["names"]) + ["unclear"]


# ---------------------------------------------------------------------------------------------------- pairs


def plan(split: str) -> list[dict]:
    """Every block slot of a split (two pairs each: cue-free and cue-present): class, arity, skeleton, app, definite
    role, longest option, aux bit and the designated cue sentence of its cue-present pair."""
    sk = skeleton_split()[split]
    out = []
    turn: dict = defaultdict(int)  # per (arity, definite role): the longest option cycles over every position
    for (cls, arity), n in COUNTS[split].items():
        R = arity - 1
        skels = sk[cls]
        apps = app_order(split, cls, arity)
        nb = n // 2
        slots = []
        for j in range(nb):
            bid = f"calib/{split}/{cls}/k{arity}/{j:02d}"
            c = turn[(arity, j % R)]
            turn[(arity, j % R)] += 1
            slots.append({"pair": bid, "block": bid, "split": split, "class": cls, "arity": arity,
                          "skeleton": skels[0] if j < nb // 2 else skels[1],
                          "def_role": j % R, "longest": (j % R + 1 + c) % arity,
                          "aux": int(h("aux", bid)[:8], 16) % 2,
                          "cue": cc.CUE_SENTENCES[int(h("cue", bid)[:8], 16) % len(cc.CUE_SENTENCES)]})
        for j, s in enumerate(sorted(slots, key=lambda s: h("app", s["pair"]))):
            s["app"] = apps[j % len(apps)]
        out += slots
    return out


# ------------------------------------------------------------------------------------------------- style and cues


def style_of(text: str) -> dict:
    """A clause's nonsemantic rendering: its separator order (every punctuation mark between words, in order), its
    terminal mark,
    and the casing of a leading field label ("Item:", "Decision by party:")."""
    marks = "".join(ch for i, ch in enumerate(text) if not ch.isalnum() and not ch.isspace()
                    and not (ch in "-'.’" and 0 < i < len(text) - 1 and text[i - 1].isalnum()
                             and text[i + 1].isalnum()))  # word-internal marks (M-1042, adjuster's, 20.50) are not separators
    t = text.rstrip()
    label = re.match(r"^([A-Za-z][A-Za-z ]{0,30}?):", text)
    return {"separators": marks, "terminal": t[-1:] if t and not t[-1].isalnum() else "",
            "label_case": "".join("U" if w[:1].isupper() else "l" for w in label.group(1).split()) if label else ""}


def term_counts(text: str, terms=None) -> dict[str, int]:
    low = text.lower()
    return {t: len(re.findall(r"(?<![\w'])" + re.escape(t) + r"(?![\w'])", low)) for t in (terms or cc.HEDGE_TERMS)}


def cue_clause(clause: str, cue: str | None) -> str:
    return clause if cue is None else f"{cue} {clause}"


def _cycle(counter: dict, key: tuple, items: list[str]) -> str:
    i = counter[key]
    counter[key] += 1
    return items[i % len(items)]


def _clause_candidates(s: dict, slots: dict, b_choices: list[str] | None) -> tuple[list[tuple], list[tuple]]:
    sk = cc.SKELETONS[s["skeleton"]]
    defs = [(fill(t, slots), None) for t in expand(sk["def"])]
    opens = []
    for t in expand(sk["open"]):
        for b in (b_choices or [None]):
            opens.append((fill(t, {**slots, **({"B": b} if b is not None else {})}), b))
    return defs, opens


def clause_candidates(s: dict, slots: dict, b_choices: list[str] | None) -> list[tuple[str, str, str | None]]:
    """Every (definite, open, second object) wording pair with exactly the same characters, the same nonsemantic
    style (``style_of``) and the same hedge-term counts, in hash order. None is a template to fix, never a row to
    drop."""
    defs, opens = _clause_candidates(s, slots, b_choices)
    by_key: dict = defaultdict(list)
    for o, b in opens:
        by_key[(len(o), json.dumps(style_of(o), sort_keys=True), json.dumps(term_counts(o)))].append((o, b))
    out = []
    for d, _ in defs:
        for o, b in by_key.get((len(d), json.dumps(style_of(d), sort_keys=True), json.dumps(term_counts(d))), []):
            out.append((h("clause", s["pair"], d, o), d, o, b))
    if not out:
        raise BuildRefused(f"{s['pair']} ({s['skeleton']}): no wording pair matches in length, style and hedge counts")
    return [(d, o, b) for _, d, o, b in sorted(out)]


def definition_wordings(app: str, arity: int) -> dict[str, list[tuple[str, str]]]:
    """Every wording of each option's definition, as (lead-in, wording): its own ``[a|b]`` wordings, each with or
    without one of the neutral lead-ins ``LEADS``."""
    q = cc.APPS[app]["k3" if arity == 3 else "k4"]
    return {n: [(lead, d) for d in expand(q["defs"][n]) for lead in LEADS] for n in options_of(app, arity)}


def choose_definitions(s: dict) -> dict:
    """One wording per option definition, so the slot's designated option text is strictly the longest and every
    option text is within ``OPTION_SPREAD_MAX`` characters of every other. Wordings without a lead-in come first,
    then the lowest hash."""
    names = options_of(s["app"], s["arity"])
    words = definition_wordings(s["app"], s["arity"])

    def size(n, w):
        return len(f"{n}: {w[0]}{w[1]}")

    def pref(n, w):
        return (w[0] != "", h("defs", s["pair"], n, w[0] + w[1]))

    target = names[s["longest"]]
    for wt in sorted(words[target], key=lambda w: pref(target, w)):
        top = size(target, wt)
        chosen = {target: wt}
        for n in names:
            if n == target:
                continue
            ok = [w for w in words[n] if top - OPTION_SPREAD_MAX <= size(n, w) < top]
            if not ok:
                break
            chosen[n] = min(ok, key=lambda w: pref(n, w))
        else:
            return {n: chosen[n][0] + chosen[n][1] for n in names}
    raise BuildRefused(f"{s['pair']} ({s['app']} k{s['arity']}): no definition wording makes option "
                       f"{target!r} strictly longest within {OPTION_SPREAD_MAX} characters")


def record(s: dict, entity_values: dict, clause: str, who: str) -> dict:
    a = cc.APPS[s["app"]]
    placement = cc.SKELETONS[s["skeleton"]]["placement"]
    ent = dict(entity_values)
    if placement == "note":
        return {a["entity"]: ent, "note": clause}
    if placement == "message":
        return {a["entity"]: ent, "message": {"from": who, "text": clause}}
    if placement == "history":
        lines = list(cc.HISTORY_LINES)
        i = int(h("hist", s["block"])[:8], 16)
        return {a["entity"]: ent, "history": [lines[i % 6], clause, lines[(i // 6) % 6 if (i // 6) % 6 != i % 6
                                                                        else (i % 6 + 1) % 6]]}
    if placement == "form":
        ent["details"] = clause
        return {a["entity"]: ent}
    raise BuildRefused(f"unknown placement {placement}")


TOKEN_SEARCH_MAX = 600  # clause candidates tried per block for equal record tokens, in hash order


def build_pairs(split: str, tok=None) -> list[dict]:
    """The pairs of a split, two per block (cue-free, then cue-present), with their clauses, definitions and records
    (no rendering). Among the block's eligible clause pairs (``clause_candidates``), the first in hash order whose
    record-token counts match in both cue conditions; else the smallest total token difference."""
    tok = tok if tok is not None else _tokenizer()
    used: dict = defaultdict(int)
    pairs = []
    for s in plan(split):
        app, arity = s["app"], s["arity"]
        a = cc.APPS[app]
        names = options_of(app, arity)
        hv = int(h("slots", s["pair"])[:12], 16)
        people = list(cc.PEOPLE)
        holder = people[hv % 20]
        who = people[(hv // 20) % 20] if people[(hv // 20) % 20] != holder else people[(hv // 20 + 1) % 20]
        who2 = next(p for p in people[(hv // 400) % 20:] + people if p not in (holder, who))
        party = a["party"][(hv // 8000) % 2]
        slots = {"doc": a["doc"][(hv // 16000) % 2], "party": party, "Party": cap(party),
                 "event": a["event"][(hv // 32000) % 2], "who": who, "who2": who2,
                 "day": cc.DAYS[(hv // 64000) % 5], "ref": f"M-{1000 + (hv // 320000) % 9000}",
                 "Office": cc.OFFICES[(hv // 10**10) % 4], "Reports": cc.REPORTS[(hv // 10**11) % 4]}
        role = names[s["def_role"]]
        b_choices = None
        if arity == 3:
            p = _cycle(used, (app, 3, role), pool(app, 3, role, split))
            other = names[1 - s["def_role"]]
            q = _cycle(used, (app, 3, other), pool(app, 3, other, split))
            slots.update({"P": p, "Pcap": cap(p)})
            first_is_gold = s["aux"] == 0
            slots.update({"X": p if first_is_gold else q, "Y": q if first_is_gold else p,
                          "nth": cc.NTH[0 if first_is_gold else 1]})
            between = sorted([role, other], key=names.index)
            content = {"prop": p, "other_prop": q}
        else:
            unit = a["k4"]["unit"]
            obj = _cycle(used, (app, 4, role), pool(app, 4, role, split))
            other = names[(s["def_role"] + 1 + s["aux"]) % 3]
            p = f"the {unit} is {obj}"
            slots.update({"P": p, "Pcap": cap(p), "A": obj, "unit": unit})
            b_pool = pool(app, 4, other, split)
            if s["class"] == "split_line":
                b_choices = b_pool
            else:
                ob = _cycle(used, (app, 4, other), b_pool)
                first_is_gold = s["aux"] == 0
                x, y = (obj, ob) if first_is_gold else (ob, obj)
                slots.update({"X": f"the {unit} is {x}", "Y": f"it is {y}", "nth": cc.NTH[0 if first_is_gold else 1],
                              "B": ob})
            between = sorted([role, other], key=names.index)
            content = {"object": obj, "other_category": other}
        defs = choose_definitions(s)
        ent = {"id": f"{a['prefix']}-{1000 + hv % 9000}", a["person"]: holder,
               a["date"]: cc.DATES[(hv // 9000) % len(cc.DATES)],
               a["amount"]: f"{20 + hv % 1980}.{(hv // 7) % 100:02d}", "status": a["status"][(hv // 11) % 2]}
        cands = clause_candidates(s, slots, b_choices)
        best = None
        for n_try, (dcl, ocl, bb) in enumerate(cands[:TOKEN_SEARCH_MAX]):
            deltas = []
            for cue in (None, s["cue"]):
                deltas.append(record_tokens(tok, record(s, ent, cue_clause(ocl, cue), who))
                              - record_tokens(tok, record(s, ent, cue_clause(dcl, cue), who)))
            key = (sum(abs(x) for x in deltas), n_try)
            if best is None or key < best[0]:
                best = (key, dcl, ocl, bb, deltas)
            if key[0] == 0:
                break
        (_, tried), dcl, ocl, bb, deltas = best
        if bb is not None:
            content["other_object"] = bb
        elif arity == 4 and "B" in slots:
            content["other_object"] = slots["B"]
        q = a["k3" if arity == 3 else "k4"]
        for cue, tag, dtok in ((None, "n", deltas[0]), (s["cue"], "c", deltas[1])):
            pid = f"{s['block']}/{tag}"
            common = {"pair": pid, "block": s["block"], "cue": cue, "split": split, "class": s["class"],
                      "arity": arity, "app": app, "family": a["families"][arity], "skeleton": s["skeleton"],
                      "question": q["question"], "options": names, "definitions": defs, "longest": names[s["longest"]]}
            dc, oc = cue_clause(dcl, cue), cue_clause(ocl, cue)
            d = {**common, "id": pid + "/D", "half": "definite", "gold": role, "state": record(s, ent, dc, who),
                 "clause": dc}
            o = {**common, "id": pid + "/O", "half": "open", "gold": "unclear", "between": between,
                 "state": record(s, ent, oc, who), "clause": oc}
            pairs.append({**{k: s[k] for k in ("split", "class", "arity", "app", "skeleton", "def_role", "longest",
                                                 "aux", "block")},
                          "pair": pid, "cue": cue, "family": a["families"][arity], "def_gold": role,
                          "between": between, "content": dict(content), "delta_chars": len(oc) - len(dc),
                          "delta_tokens_record": dtok, "clause_candidates": len(cands), "token_search_tried": tried + 1,
                          "halves": [d, o]})
    return pairs


# ------------------------------------------------------------------------------------------------- rendering


class Renderer:
    """The bridge's judge request for one choice question, captured at ``_post`` (no server, no model)."""

    def __init__(self):
        from agentrun_bridge import openai as bo

        self.bo = bo
        self.sent: list[dict] = []

        def fake_post(base_url, body, api_key, timeout, retries=2, path="/chat/completions"):
            self.sent.append(body)
            return {"choices": [{"message": {"content": "A"}, "logprobs": {"content": [{
                "token": "A", "logprob": 0.0, "top_logprobs": [{"token": x, "logprob": -1.0} for x in LETTERS]}]}}],
                "usage": {}}

        self.fake_post = fake_post

    def messages(self, state: dict, question: str, criteria: dict) -> list[dict]:
        request = {"questions": {"q": {"type": "choice", "instructions": question, "criteria": dict(criteria)}},
                   "state": state}
        real = self.bo._post
        self.bo._post = self.fake_post
        self.sent.clear()
        try:
            self.bo.openai_run_judge("http://renderer.invalid/v1", "Qwen/Qwen3.8-27B", fallback="error",
                                     workers=1)(request)
        finally:
            self.bo._post = real
        if len(self.sent) != 1:
            raise BuildRefused(f"the bridge sent {len(self.sent)} bodies for one question")
        msgs = self.sent[0]["messages"]
        if msgs[0] != {"role": "system", "content": self.bo.JUDGE_SYSTEM}:
            raise BuildRefused("the bridge's system message is not JUDGE_SYSTEM")
        return [dict(m) for m in msgs]


def rotations(half: dict, renderer: Renderer) -> list[dict]:
    """Every cyclic rotation of a half's options (rotation r moves the list r places left), rendered by the
    bridge with the same record and question."""
    names = half["options"]
    out = []
    for r in range(len(names)):
        rot = names[r:] + names[:r]
        crit = {n: half["definitions"][n] for n in rot}
        msgs = renderer.messages(half["state"], half["question"], crit)
        labels = list(LETTERS[:len(rot)])
        out.append({"id": f"{half['id']}/r{r}", "half": half["id"], "rotation": r, "options": rot,
                    "texts": [f"{n}: {crit[n]}" for n in rot], "labels": labels,
                    "gold_letter": labels[rot.index(half["gold"])], "messages": msgs})
    return out


def cal_tokens(messages: list[dict]) -> int:
    chars = sum(len(m["content"]) for m in messages)
    return math.ceil(chars / CAL_CHARS_PER_TOKEN) + TEMPLATE_TOKENS_PER_MESSAGE * len(messages)


# ------------------------------------------------------------------------------------------------- statistics


def auc(pos: list[float], neg: list[float]) -> float:
    """P(a random open is longer than a random definite), ties counted half."""
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return wins / (len(pos) * len(neg))


def length_stats(pairs: list[dict], renderer_rows: dict[str, list[dict]]) -> dict:
    """Per split: rendered rotation-0 user-message lengths of each half, the per-pair difference (open minus
    definite), its mean, the length-only AUC, and the strict |delta| <= 4 subset."""
    out = {}
    for split in SPLITS:
        ps = [p for p in pairs if p["split"] == split]
        lo, ld, deltas = [], [], []
        for p in ps:
            d, o = p["halves"]
            nd = len(renderer_rows[d["id"]][0]["messages"][1]["content"])
            no = len(renderer_rows[o["id"]][0]["messages"][1]["content"])
            ld.append(nd)
            lo.append(no)
            deltas.append(no - nd)
        out[split] = {"pairs": len(ps), "max_abs_delta_chars": max(abs(x) for x in deltas),
                      "mean_delta_chars": sum(deltas) / len(deltas), "auc_length_open": auc(lo, ld),
                      "strict_subset": sum(1 for x in deltas if abs(x) <= LENGTH_RULE["strict_abs"]),
                      "mean_chars_open": sum(lo) / len(lo), "mean_chars_definite": sum(ld) / len(ld),
                      "delta_tokens_est_max": max(abs(math.ceil(a / CAL_CHARS_PER_TOKEN) -
                                                      math.ceil(b / CAL_CHARS_PER_TOKEN)) for a, b in zip(lo, ld)),
                      "tokens_note": "estimated at 3.17 characters per token; no tokenizer is read here"}
    return out


def check_lengths(stats: dict) -> list[str]:
    bad = []
    for split, s in stats.items():
        if s["max_abs_delta_chars"] > LENGTH_RULE["max_abs_delta_chars"]:
            bad.append(f"{split}: a pair differs by {s['max_abs_delta_chars']} characters")
        lo, hi = LENGTH_RULE["mean_delta"]
        if not lo <= s["mean_delta_chars"] <= hi:
            bad.append(f"{split}: mean delta {s['mean_delta_chars']:.3f} outside [{lo}, {hi}]")
        lo, hi = LENGTH_RULE["auc"]
        if not lo <= s["auc_length_open"] <= hi:
            bad.append(f"{split}: length AUC {s['auc_length_open']:.4f} outside [{lo}, {hi}]")
        if s["delta_tokens_est_max"] > 3:
            bad.append(f"{split}: an estimated token difference of {s['delta_tokens_est_max']}")
    if stats["check"]["strict_subset"] < LENGTH_RULE["strict_min_check"]:
        bad.append(f"check: only {stats['check']['strict_subset']} pairs within 4 characters")
    return bad


def option_length_stats(pairs: list[dict]) -> dict:
    """Per (split, class, arity): how often each option position is the longest, and the share of halves whose
    gold is the longest option."""
    out = {}
    for p in pairs:
        key = f"{p['split']}/{p['class']}/k{p['arity']}"
        e = out.setdefault(key, {"longest_by_option": Counter(), "gold_longest": {"definite": 0, "open": 0},
                                 "pairs": 0, "max_spread": 0})
        e["pairs"] += 1
        names = p["halves"][0]["options"]
        e["longest_by_option"][names.index(p["halves"][0]["longest"])] += 1
        lens = [len(f"{n}: {p['halves'][0]['definitions'][n]}") for n in names]
        e["max_spread"] = max(e["max_spread"], max(lens) - min(lens))
        for half in p["halves"]:
            if half["gold"] == half["longest"]:
                e["gold_longest"][half["half"]] += 1
    for e in out.values():
        e["longest_by_option"] = {str(k): v for k, v in sorted(e["longest_by_option"].items())}
    return out


def letter_counts(trained: list[dict]) -> dict:
    """Gold letters of the trained rows by arity, and by arity and half."""
    out = {}
    for r in trained:
        a = str(len(r["labels"]))
        out.setdefault(a, Counter())[r["gold_letter"]] += 1
        out.setdefault(f"{a}/{r['half_kind']}", Counter())[r["gold_letter"]] += 1
    return {k: dict(sorted(v.items())) for k, v in sorted(out.items())}


def letter_uniform(counts: dict) -> bool:
    for k, c in counts.items():
        arity = int(k.split("/")[0])
        if sorted(c) != list(LETTERS[:arity]) or len(set(c.values())) != 1:
            return False
    return True


def hedge_features(half: dict) -> list[int]:
    return list(term_counts(json.dumps(half["state"], ensure_ascii=False)).values())


def hedge_auc(halves: list[dict], steps: int = 400) -> dict:
    """A bag-of-words classifier on the hedge terms alone (counts in the record), fit in sample by logistic
    regression to tell opens from definites: its AUC, and each term's own AUC. Equal counts within every pair make
    every score tie across a pair, so the AUC is 0.5 whatever the fit."""
    import numpy as np

    X = np.array([hedge_features(hf) for hf in halves], dtype=float)
    y = np.array([1.0 if hf["half"] == "open" else 0.0 for hf in halves])
    Xb = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(Xb.shape[1])
    for _ in range(steps):
        z = 1 / (1 + np.exp(-(Xb @ w)))
        w -= 0.5 * Xb.T @ (z - y) / len(y)
    score = Xb @ w

    def auc_of(v):
        return auc([float(a) for a, t in zip(v, y) if t == 1], [float(a) for a, t in zip(v, y) if t == 0])

    per = {t: auc_of(X[:, i]) for i, t in enumerate(cc.HEDGE_TERMS) if X[:, i].any()}
    return {"auc": auc_of(score), "per_term": per, "terms": list(cc.HEDGE_TERMS), "halves": len(halves)}


def style_audit(pairs: list[dict]) -> list[str]:
    """Every pair whose decisive clauses differ in separator order, terminal mark or field-label casing, or whose
    records differ in any hedge-term count."""
    out = []
    for p in pairs:
        d, o = p["halves"]
        sd, so = style_of(d["clause"]), style_of(o["clause"])
        for k in ("separators", "terminal", "label_case"):
            if sd[k] != so[k]:
                out.append(f"{p['pair']}: {k} {sd[k]!r} vs {so[k]!r}")
        if hedge_features(d) != hedge_features(o):
            out.append(f"{p['pair']}: hedge counts differ")
    return out


# ------------------------------------------------------------------------------------------------- guards


def authored_units(half: dict) -> list[str]:
    """Every string a half's author wrote: the record's string values, the question and the option texts."""
    out = []

    def walk(v):
        if isinstance(v, str):
            out.append(v)
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
    walk(half["state"])
    out.append(half["question"])
    out += [f"{n}: {half['definitions'][n]}" for n in half["options"]]
    return out


def ngram_index(texts: dict[str, list[str]]) -> dict[tuple, str]:
    from halo_env.decontam import ngrams, normalize

    index = {}
    for source, items in texts.items():
        for t in items:
            for g in ngrams(normalize(t), NGRAM):
                if len(g) == NGRAM:
                    index.setdefault(g, source)
    return index


def ngram_hits(halves: list[dict], index: dict[tuple, str]) -> list[str]:
    from halo_env.decontam import ngrams, normalize

    out = []
    for half in halves:
        for unit in authored_units(half):
            for g in ngrams(normalize(unit), NGRAM):
                if g in index:
                    out.append(f"{half['id']}: 5-gram {' '.join(g)!r} occurs in {index[g]}")
    return out


def reference_texts() -> dict[str, list[str]]:
    """The texts no authored 5-gram may share, each source pinned by hash."""
    import halo_worlds
    from halo_env import dataset

    refs: dict[str, list[str]] = {}
    for fid in DEV_FAMILIES:
        fam = halo_worlds.get(fid)
        if fam.split != "dev":
            raise BuildRefused(f"{fid} is not a dev family ({fam.split})")
        texts = [fam.describe()]
        for seed in DEV_SEEDS:
            if not dataset.is_training_seed(seed) or dataset.eval_block_of(seed) is not None:
                raise BuildRefused(f"dev reference seed {seed} is not a training seed")
            inst = fam.sample(seed)
            texts.append(inst.request)
            texts.append(json.dumps(inst.initial_snapshot(), ensure_ascii=False))
            texts += [lab["text"] for lab in inst.labels]
        refs[f"dev:{fid}"] = texts
    gc = (WORK / GENERAL_CHECK["path"]).read_bytes()
    if sha256_bytes(gc) != GENERAL_CHECK["sha256"]:
        raise BuildRefused("general_check items are not the pinned file")
    refs["general_check"] = [ln for ln in gc.decode().split("\n") if ln.strip()]
    if len(refs["general_check"]) != 400:
        raise BuildRefused(f"general_check has {len(refs['general_check'])} items, not 400")
    erp = git_blob(ERP["commit"], ERP["path"])
    if sha256_bytes(erp) != ERP["sha256"] or ERP["pin"] not in erp.decode():
        raise BuildRefused("ERP v1's manifest is not the pinned blob")
    refs["erp_v1"] = [json.dumps(it, ensure_ascii=False) for it in json.loads(erp)["items"]]
    w = witness_inputs()
    refs["witness"] = [json.dumps(w["manifest"]["rows"][rid], ensure_ascii=False) for rid in w["excluded_rows"]]
    return refs


def witness_inputs() -> dict:
    """The witness v3.1 manifest and reserve, by hash, and the rows calib must never train on or echo: every row of
    a reserved check skeleton or control composition, and the 32 controls."""
    mb = (WORK / WITNESS["manifest"]).read_bytes()
    if sha256_bytes(mb) != WITNESS["manifest_sha256"]:
        raise BuildRefused("the witness manifest is not v3.1's pinned bytes")
    rb = (WORK / WITNESS["reserve"]).read_bytes()
    if sha256_bytes(rb) != WITNESS["reserve_sha256"]:
        raise BuildRefused("the witness reserve is not the pinned file")
    m, reserve = json.loads(mb), json.loads(rb)
    if m["reserve_sha256"] != WITNESS["reserve_sha256"]:
        raise BuildRefused("the witness manifest names another reserve")
    skel = set(reserve["check_skeletons"])
    comps = set(reserve["control_compositions"])
    controls = list(m["controls"]["ids"])
    excluded = sorted(rid for rid, r in m["rows"].items()
                      if rid.split("/")[1] in skel or "/".join(rid.split("/")[:3]) in comps or rid in controls)
    strings = sorted(skel | comps | set(reserve["policy_keys"]) | set(m["split"]["check_skeletons"])
                     | set(m["split"]["fit_skeletons"]) | set(m["rows"]))
    return {"manifest": m, "reserve": reserve, "controls": controls, "excluded_rows": excluded, "strings": strings}


def reserve_hits(text: str, strings: list[str]) -> list[str]:
    return [s for s in strings if s in text]


def split_guard(halves: list[dict]) -> list[str]:
    import halo_worlds
    from halo_worlds import compose
    from halo_env import dataset

    out = []
    for half in halves:
        fid = half["family"]
        if fid.startswith("compose:"):
            app = fid.split(":", 1)[1]
            fams = compose.composed(app)
            if not fams or any(f.split != "train" for f in fams):
                out.append(f"{half['id']}: composed app {app} is not train-only")
        else:
            if fid in DEV_FAMILIES:
                out.append(f"{half['id']}: {fid} is a dev family")
            elif halo_worlds.get(fid).split != "train":
                out.append(f"{half['id']}: {fid} is split {halo_worlds.get(fid).split}")
        seed = half["seed"]
        if not dataset.is_training_seed(seed) or dataset.eval_block_of(seed) is not None:
            out.append(f"{half['id']}: seed {seed} is not a training seed outside the eval blocks")
        if not 0 <= int(seed) < SEED_CEILING:
            out.append(f"{half['id']}: seed {seed} is not below {SEED_CEILING} (fresh and 900 blocks are never used)")
    return out


def banned_hits(rows: list[dict]) -> list[str]:
    pat = re.compile(r"\b(" + "|".join(re.escape(t) for t in BANNED_TERMS) + r")\b", re.I)
    out = []
    for r in rows:
        m = pat.search(json.dumps(r["messages"], ensure_ascii=False))
        if m:
            out.append(f"{r['id']}: banned term {m.group(1)!r}")
    return out


def bank_guards(rows: list[dict]) -> dict:
    """r4bank_guard.refuse and r4dose.r5_refuse on the rows as trained or scored (id, messages, seed, source)."""
    from halo_env import r4bank_guard

    sys.path.insert(0, str(WORK / "recipe"))
    import r4dose

    plain = [{"id": r["id"], "messages": r["messages"], "seed": r["seed"], "source": VERSION} for r in rows]
    try:
        r4bank_guard.refuse(plain)
        r4dose.r5_refuse(plain)
    except r4bank_guard.Refused as e:
        raise BuildRefused(f"bank guard: {e}") from None
    return {"rows": len(plain), "r4bank_guard": "refuse: 0 conflicts", "r5_refuse": "0 conflicts",
            "r4bank_manifest_sha256": sha256_bytes(Path(r4bank_guard.MANIFEST).read_bytes())}


# ------------------------------------------------------------------------------------------------- manifest


def assemble(pairs_by_split: dict[str, list[dict]], renderer: Renderer | None = None) -> dict:
    """Rows, rotations, trained list and check panel from the pairs (no guard)."""
    renderer = renderer or Renderer()
    pairs = pairs_by_split["fit"] + pairs_by_split["check"]
    seed = 0
    halves, rots = {}, {}
    for p in pairs:
        for half in p["halves"]:
            half["seed"] = seed
            seed += 1
            halves[half["id"]] = half
            rots[half["id"]] = rotations(half, renderer)
    trained = []
    for p in pairs_by_split["fit"]:
        for half in p["halves"]:
            for r in rots[half["id"]]:
                trained.append({**r, "seed": half["seed"], "half_kind": half["half"], "class": half["class"],
                                "app": half["app"], "skeleton": half["skeleton"],
                                "messages": r["messages"] + [{"role": "assistant", "content": r["gold_letter"]}]})
    trained.sort(key=lambda r: (h("order", r["id"]), r["id"]))
    tok = _tokenizer()
    for p in pairs:
        d, o = p["halves"]
        p["delta_tokens_prompt"] = (ct.prompt_tokens(tok, _TOK["sft"], rots[o["id"]][0]["messages"])
                                    - ct.prompt_tokens(tok, _TOK["sft"], rots[d["id"]][0]["messages"]))
    check = [{"pair": p["pair"], "block": p["block"], "cue": "present" if p["cue"] else "free", "arity": p["arity"],
              "class": p["class"], "skeleton": p["skeleton"], "app": p["app"],
              "definite": p["halves"][0]["id"], "open": p["halves"][1]["id"], "def_gold": p["def_gold"],
              "delta_chars": p["delta_chars"], "delta_tokens_record": p["delta_tokens_record"],
              "delta_tokens_prompt": p["delta_tokens_prompt"]} for p in pairs_by_split["check"]]
    blocks = []
    for split in SPLITS:
        by: dict = defaultdict(list)
        for p in pairs_by_split[split]:
            by[p["block"]].append(p)
        for bid in sorted(by):
            ps = by[bid]
            exact = all(p["delta_chars"] == 0 and p["delta_tokens_record"] == 0 and p["delta_tokens_prompt"] == 0
                        for p in ps)
            blocks.append({"block": bid, "split": split, "class": ps[0]["class"], "arity": ps[0]["arity"],
                           "skeleton": ps[0]["skeleton"], "cue": next(p["cue"] for p in ps if p["cue"]),
                           "pairs": [p["pair"] for p in ps], "exact": exact,
                           "halves": [hf["id"] for p in ps for hf in p["halves"]]})
    fit_halves = [hf for p in pairs_by_split["fit"] for hf in p["halves"]]
    parity = []
    for arity in (3, 4):
        cand = sorted((hf["id"] for hf in fit_halves if hf["arity"] == arity), key=lambda i: (h("parity", i), i))
        parity += cand[:N_PARITY_PER_ARITY]
    return {"pairs": pairs, "halves": halves, "rotations": rots, "trained": trained, "check": check,
            "parity": parity, "blocks": blocks}


def build(with_guards: bool = True) -> dict:
    """The whole manifest in memory. Refuses (``BuildRefused``) on any count, balance, length or guard failure."""
    split = skeleton_split()
    pairs_by_split = {s: build_pairs(s) for s in SPLITS}
    a = assemble(pairs_by_split)
    pairs, halves, rots, trained = a["pairs"], a["halves"], a["rotations"], a["trained"]
    problems = []
    # counts
    for s in SPLITS:
        got = Counter((p["class"], p["arity"]) for p in pairs_by_split[s])
        if dict(got) != COUNTS[s]:
            problems.append(f"{s}: pair counts {dict(got)} differ from {COUNTS[s]}")
    n_open = sum(1 for r in trained if r["half_kind"] == "open")
    if len(trained) != 1008 or n_open != 504:
        problems.append(f"trained rows {len(trained)} (open {n_open}), not 1008 (504)")
    if len(a["check"]) != 64 or sum(1 for c in a["check"] if c["arity"] == 3) != 32:
        problems.append("check is not 64 pairs, 32 of them three-option")
    calls = sum(2 * c["arity"] for c in a["check"])
    if calls != 448:
        problems.append(f"check calls {calls}, not 448")
    cblocks = [b for b in a["blocks"] if b["split"] == "check"]
    per_sk = Counter(b["skeleton"] for b in cblocks)
    if len(cblocks) != 32 or set(per_sk.values()) != {4}:
        problems.append(f"check blocks {len(cblocks)} ({dict(per_sk)}), not 4 on each of 8 skeletons")
    exact = sum(b["exact"] for b in cblocks)
    if exact < EXACT_BLOCKS_MIN:
        problems.append(f"only {exact} of 32 check blocks are exact-length (characters and tokens), not {EXACT_BLOCKS_MIN}")
    for p in pairs:
        if p["delta_chars"] != 0:
            problems.append(f"{p['pair']}: delta chars {p['delta_chars']}")
        if max(abs(p["delta_tokens_record"]), abs(p["delta_tokens_prompt"])) > DELTA_TOK_MAX:
            problems.append(f"{p['pair']}: delta tokens {p['delta_tokens_record']}/{p['delta_tokens_prompt']}")
    style = style_audit(pairs)
    if style:
        problems.append(f"style audit: {len(style)} pairs, e.g. {style[0]}")
    hedge = hedge_auc([hf for p in pairs_by_split["fit"] for hf in p["halves"]])
    if hedge["auc"] > HEDGE_AUC_MAX:
        problems.append(f"hedge-term classifier AUC {hedge['auc']:.3f} over {HEDGE_AUC_MAX}")
    # disjointness
    fit_sk = {p["skeleton"] for p in pairs_by_split["fit"]}
    chk_sk = {p["skeleton"] for p in pairs_by_split["check"]}
    if fit_sk & chk_sk or fit_sk != {k for v in split["fit"].values() for k in v} or \
            chk_sk != {k for v in split["check"].values() for k in v}:
        problems.append("fit and check skeletons are not the split's, or overlap")
    fit_texts = {v for p in pairs_by_split["fit"] for k, v in p["content"].items() if k != "other_category"}
    for p in pairs_by_split["check"]:
        shared = [v for k, v in p["content"].items() if k != "other_category" and v in fit_texts]
        if shared:
            problems.append(f"{p['pair']}: check content {shared[0]!r} also occurs in a fit pair")
    if set(a["parity"]) & {i for c in a["check"] for i in (c["definite"], c["open"])}:
        problems.append("a parity row is a check half")
    # letters
    letters = letter_counts(trained)
    if not letter_uniform(letters):
        problems.append(f"trained letters are not uniform: {letters}")
    # lengths
    lstats = length_stats(pairs, rots)
    problems += check_lengths(lstats)
    ostats = option_length_stats(pairs)
    if any(e["max_spread"] > OPTION_SPREAD_MAX for e in ostats.values()):
        problems.append("an option spread exceeds 15 characters")
    tok = _tokenizer()
    real = ct.token_lengths(tok, _TOK["sft"], [{"messages": r["messages"]} for r in trained])
    tokens = {"trained_real": sum(real), "trained_min": min(real), "trained_max": max(real),
              "trained_estimate": ct.estimate([{"messages": r["messages"]} for r in trained]),
              "pinned_basis": sum(PINNED_TOKENS[len(r["labels"])] for r in trained),
              "note": "real: the frozen tokenizer and the SFT template, every trained row with its answer; estimate: "
                      "characters / 3.17 + 8 per message (offline label only)"}
    if tokens["trained_real"] > tokens["pinned_basis"]:
        problems.append(f"trained tokens {tokens['trained_real']} exceed the pinned basis {tokens['pinned_basis']}")
    g = ct.length_guard([{"id": r["id"], "messages": r["messages"]} for r in trained], real)
    if g:
        problems.append(f"slot length guard would refuse: {g}")
    if problems:
        raise BuildRefused("; ".join(problems[:6]))
    w = witness_inputs()
    m = {
        "kind": "calib-pilot-manifest", "version": VERSION,
        "leak": False,  # the real arm, said explicitly (a missing flag is refused, never read as real)
        "split": split,
        "counts": {s: {f"{c}/k{k}": n for (c, k), n in COUNTS[s].items()} for s in SPLITS},
        "pairs": [{k: v for k, v in p.items() if k != "halves"} | {"definite": p["halves"][0]["id"],
                                                                    "open": p["halves"][1]["id"]} for p in pairs],
        "halves": {i: {k: v for k, v in hf.items()} for i, hf in sorted(halves.items())},
        "rotations": {i: rots[i] for i in sorted(rots) if halves[i]["split"] == "check"},
        "trained": [{k: r[k] for k in ("id", "half", "rotation", "gold_letter", "seed", "messages")} for r in trained],
        "check": a["check"],
        "blocks": a["blocks"],
        "exact_blocks": {"check": exact, "of": 32, "min": EXACT_BLOCKS_MIN},
        "delta_tokens": {s2: dict(sorted(Counter(f"{p['delta_tokens_record']}/{p['delta_tokens_prompt']}"
                                                for p in pairs_by_split[s2]).items())) for s2 in SPLITS},
        "style_audit": {"pairs": len(pairs), "problems": 0,
                        "features": ["separator order", "terminal mark", "field-label casing", "hedge-term counts"]},
        "hedge_auc": hedge,
        "cues": {"terms": list(cc.CUE_TERMS), "sentences": list(cc.CUE_SENTENCES), "hedge_terms": list(cc.HEDGE_TERMS)},
        "tokenizer": {"repo": ct.TOKENIZER_REPO, "revision": ct.TOKENIZER_REVISION, "files": ct.TOKENIZER_FILES,
                      "sft_template": ct.SFT_TEMPLATE_REL,
                      "sft_template_sha256": sha256_bytes((HERE / ct.SFT_TEMPLATE_REL).read_bytes())},
        "parity_rows": a["parity"],
        "controls": {"source": WITNESS["manifest"], "manifest_sha256": WITNESS["manifest_sha256"],
                     "ids": w["controls"], "use": "scored at rotation 0 for C4 and C9; never trained"},
        "retention": {"rows": [], "ruling": "calibration rows only: no retention rows in either fit"},
        "letters": letters, "letter_uniform": True,
        "lengths": lstats, "option_lengths": ostats, "tokens": tokens,
        "sources": {"witness": WITNESS, "erp": ERP, "general_check": GENERAL_CHECK, "dev_families": list(DEV_FAMILIES),
                    "dev_seeds": [DEV_SEEDS.start, DEV_SEEDS.stop], "content": "modal_launch/calib_content.py"},
    }
    if with_guards:
        m["guard"] = run_guards(m, w)
    return m


def positive_control(m: dict) -> dict:
    """The positive-control manifest: this manifest unchanged but ``leak: true`` (the real one says false), plus S's
    own rows, the check items themselves (every half at every cyclic rotation with its gold letter;
    ``calib_pilot.positive_control_rows``) with their real token counts. Everything else (check, controls, parity rows,
    oracle inputs) is the calib manifest's. Never promotable."""
    import copy

    import calib_pilot as cp

    if m.get("leak") is not False:
        raise BuildRefused(f"positive control: built from the real manifest (leak false), not leak "
                           f"{m.get('leak', '<absent>')!r}")
    rows = cp.positive_control_rows(m)
    tok = _tokenizer()
    bodies = [{"id": r["id"], "messages": r["messages"]} for r in rows]
    real = ct.token_lengths(tok, _TOK["sft"], bodies)
    g = ct.length_guard(bodies, real)
    if g:
        raise BuildRefused(f"positive control: slot length guard would refuse: {g}")
    out = copy.deepcopy(m)
    out.update({"leak": True, "student_rows": rows,
                "student_tokens": {"trained_real": sum(real), "trained_min": min(real), "trained_max": max(real),
                                   "trained_estimate": ct.estimate(bodies), "rows": len(rows)},
                "positive_control": {"what": "S trains on the check items (gold letters, every rotation); every other "
                                             "field is the calib manifest's", "expectation": "POSITIVE-CONTROL-PASS",
                                     "promotable": False, "phases": ["fast"]}})
    return out


def run_guards(m: dict, w: dict | None = None) -> dict:
    w = w or witness_inputs()
    halves = list(m["halves"].values())
    rows = [{"id": r["id"], "messages": r["messages"], "seed": r["seed"]} for r in m["trained"]]
    rows += [{"id": r["id"], "messages": r["messages"], "seed": m["halves"][r["half"]]["seed"]}
             for rs in m["rotations"].values() for r in rs]
    found = {"split_and_seeds": split_guard(halves), "banned_terms": banned_hits(rows)}
    index = ngram_index(reference_texts())
    found["ngram5"] = ngram_hits(halves, index)
    scope = json.dumps({k: m[k] for k in ("halves", "rotations", "trained", "check", "pairs", "parity_rows")},
                       ensure_ascii=False)
    found["witness_strings"] = reserve_hits(scope, w["strings"])
    bad = {k: v for k, v in found.items() if v}
    if bad:
        k, v = next(iter(bad.items()))
        raise BuildRefused(f"leakage guard {k}: {len(v)} hits, first {v[0]}")
    banks = bank_guards(rows)
    return {"split_and_seeds": 0, "banned_terms": 0, "ngram5": 0, "witness_strings": 0, "bank": banks,
            "ngram_sources": sorted({v for v in index.values()}), "ngram_index_size": len(index)}


def dumps(m: dict) -> str:
    return json.dumps(m, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rule", required=True)
    ap.add_argument("--expect-rule-sha", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--positive-control", action="store_true",
                    help="write the positive-control (leak) manifest: S trains on the check items")
    args = ap.parse_args(argv)
    rule = (WORK / args.rule).read_bytes()
    if sha256_bytes(rule) != args.expect_rule_sha:
        raise BuildRefused(f"{args.rule} is not the pinned rule")
    m = build()
    m["rule"] = {"path": args.rule, "sha256": args.expect_rule_sha}
    if args.positive_control:
        m = positive_control(m)
    out = WORK / args.out
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(dumps(m), encoding="utf-8")
    tmp.replace(out)
    print(f"wrote {args.out} sha256 {sha256_bytes(out.read_bytes())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
