"""Aggregates of label-audit.json for publication (evidence E59): counts only, no world/question ids, texts or paths."""
import collections, json, re, sys

src = json.load(open(sys.argv[1]))
c, hits = src["counts"], src["hits"]

def name(h):  # family.question with the variant suffix dropped: "gen.<app>.<procedure>.<question>"
    return f"{h['family'].split('__', 1)[0]}.{h['qkey']}"

pats = collections.defaultdict(list)
for h in hits:
    pats[name(h)].append(h)
confs = [h["ba4_conf"] for h in hits]
out = {
    "source": "label_audit.py over the development-eval teacher replay (BA4 vs 1017 teacher, 8 draws)",
    "questions_scanned": c["questions"],
    "ambiguous_questions": c["ambiguous"],
    "clear_questions": c["clear"],
    "clear_ba4_matches_label": c["ba4_right"],
    "clear_teacher_matches_label": c["teacher_right"],
    "clear_teacher_unanimous": c["teacher_unanimous"],
    "agree_against_label": c["agree_against_label"],
    "agree_against_label_teacher_unanimous": c["agree_against_label_unanimous"],
    "both_wrong_on_clear": c["both_wrong"],
    "agree_against_label_ba4_conf_min": min(confs),
    "agree_against_label_ba4_conf_max": max(confs),
    "agree_against_label_run_passed": sum(1 for h in hits if h["run_passed"]),
    "patterns": {
        k: {
            "questions": len(v),
            "by_session": dict(sorted(collections.Counter(f"ss{h['session']}" for h in v).items())),
            "label_vs_both_answer": dict(collections.Counter(f"{h['label']}->{h['both']}" for h in v)),
            "ba4_conf_min": min(h["ba4_conf"] for h in v),
            "ba4_conf_max": max(h["ba4_conf"] for h in v),
        } for k, v in sorted(pats.items(), key=lambda kv: -len(kv[1]))
    },
}
text = json.dumps(out, indent=2) + "\n"
# leak guard: no path, no variant-suffixed family id, no seed-like long number, no string longer than the source line
assert "/" not in text.replace("label_audit.py", "") or False, "path-like"
assert "__" not in text, "variant family id"
assert not re.search(r"\d{5,}", text), "id-like number"
assert all(len(s) <= 100 for s in re.findall(r'"([^"]*)"', text)), "long string"
assert sum(p["questions"] for p in out["patterns"].values()) == c["agree_against_label"]
open(sys.argv[2], "w").write(text)
