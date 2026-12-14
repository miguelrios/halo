"""8-gram overlap between the 280 replay prompts (DOSE3 stage-1 rows, published at aa6b8b4f) and the benchmark
texts we have on disk in committed files. Reads `git show <sha>:<path>` on exact fence-checked paths.
Writes counts only (no benchmark or prompt text) to the JSON on stdout; prints the most common shared 8-grams to
stderr for a human check of whether hits are instruction templates.

Tokens: lowercase \\w+ words. An 8-gram is 8 consecutive tokens. "Template" 8-grams are those that occur in at least
TEMPLATE_MIN distinct items of the same benchmark set (shared boilerplate such as IFEval's constraint phrasing)."""
import json, re, subprocess, sys, collections

REPO = sys.argv[1]
FENCE = ("sealed", "heldout", "fresh", "gold", "session__", "r5_wf")
N, TEMPLATE_MIN = 8, 5


def show(sha, p):
    assert not any(t in p for t in FENCE), p
    return subprocess.run(["git", "-C", REPO, "show", f"{sha}:{p}"], check=True, capture_output=True, text=True).stdout


def strings(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from strings(v)
    elif isinstance(o, list):
        for v in o:
            yield from strings(v)


def grams(text):
    t = re.findall(r"\w+", text.lower())
    return {tuple(t[i:i + N]) for i in range(len(t) - N + 1)}


def norm(text):
    return " ".join(re.findall(r"\w+", text.lower()))


# replay prompts: user turns of the 280 self-replay rows; tool schemas kept apart
replay, replay_tools, replay_ids = [], [], []
for line in show("aa6b8b4f", "recipe/qwen3.8-27b/data/dose3/messages.jsonl").splitlines():
    d = json.loads(line)
    if d.get("source") != "self-replay":
        continue
    replay_ids.append(d["id"])
    replay.append(" ".join(m["content"] for m in d["messages"] if m["role"] == "user" and isinstance(m.get("content"), str)))
    replay_tools.append(" ".join(strings(d.get("tools"))) if d.get("tools") not in (None, "null") else "")
assert len(replay) == 280, len(replay)
R = [grams(t) for t in replay]
RT = [grams(t) for t in replay_tools]
R_all = set().union(*R)
RT_all = set().union(*RT)
R_norm = {norm(t) for t in replay}

PROMPT_FIELDS = ("prompt", "question", "problem", "options", "choices", "messages")
FUNC_FIELDS = ("function", "functions")

SOURCES = {
    # Halo's general check: the item texts behind our IFEval / MMLU / GSM8K / BFCL general-check numbers
    "general_check": ("f4b288ceb", "halo_env/halo_env/general_check/items.jsonl"),
    # the guard panel's item bank
    "guard_panel_bank": ("bd75e20bb", "bench/panel/items-v2.jsonl"),
}

out = {"method": {"n": N, "tokens": "lowercase \\w+ words", "template_min_items": TEMPLATE_MIN,
                  "replay_prompts": len(replay), "replay_ids_prefixes": sorted(collections.Counter(i.split("/")[1] for i in replay_ids).items())},
       "sources": {}, "sets": {}}

for src, (sha, path) in SOURCES.items():
    full = subprocess.run(["git", "-C", REPO, "rev-parse", sha], check=True, capture_output=True, text=True).stdout.strip()
    raw = show(sha, path)
    out["sources"][src] = {"commit": full[:12], "path": path, "items": len(raw.splitlines())}
    by_set = collections.defaultdict(list)
    for line in raw.splitlines():
        d = json.loads(line)
        cat = d.get("category")
        ds = d.get("source", {}).get("dataset") if isinstance(d.get("source"), dict) else None
        name = f"{src}/{ds or cat}"
        ptext = " ".join(s for f in PROMPT_FIELDS if f in d for s in strings(d[f]))
        ftext = " ".join(s for f in FUNC_FIELDS if f in d for s in strings(d[f]))
        by_set[name].append((d["id"], ptext, ftext))
    for name, items in sorted(by_set.items()):
        G = [grams(p) for _, p, _ in items]
        F = [grams(f) for _, _, f in items]
        df = collections.Counter(g for s in G for g in s)
        template = {g for g, c in df.items() if c >= TEMPLATE_MIN}
        hit_items = [i for i, s in enumerate(G) if s & R_all]
        hit_items_nt = [i for i, s in enumerate(G) if (s - template) & R_all]
        cover = [len(s & R_all) / len(s) for s in G if s]
        rep_hit = [j for j, r in enumerate(R) if r & set().union(*G)]
        rep_hit_nt = [j for j, r in enumerate(R) if r & (set().union(*G) - template)]
        exact = sum(1 for _, p, _ in items if norm(p) and norm(p) in R_norm)
        fhit = [i for i, s in enumerate(F) if s & RT_all] if any(F) else []
        shared = collections.Counter(g for s in G for g in (s & R_all))
        out["sets"][name] = {
            "items": len(items),
            "items_with_any_shared_8gram": len(hit_items),
            "items_with_shared_non_template_8gram": len(hit_items_nt),
            "items_half_or_more_8grams_in_replay": sum(1 for c in cover if c >= 0.5),
            "max_item_coverage": round(max(cover), 4) if cover else None,
            "replay_prompts_with_any_shared_8gram": len(rep_hit),
            "replay_prompts_with_shared_non_template_8gram": len(rep_hit_nt),
            "exact_normalised_duplicates": exact,
            "template_8grams_in_set": len(template),
            "items_whose_function_schemas_share_an_8gram_with_replay_tool_schemas": len(fhit) if any(F) else None,
            "max_function_schema_coverage": round(max(len(F[i] & RT_all) / len(F[i]) for i in fhit), 4) if fhit else None,
        }
        fshared = collections.Counter(g for i in fhit for g in (F[i] & RT_all))
        for g, c in fshared.most_common(4):
            print(f"   schema {c:4d} items  {' '.join(g)}", file=sys.stderr)
        if shared:
            print(f"== {name}: top shared 8-grams (template={TEMPLATE_MIN}+ items)", file=sys.stderr)
            for g, c in shared.most_common(8):
                print(f"   {c:4d} items  {'T' if g in template else '-'}  {' '.join(g)}", file=sys.stderr)

# confirm the general-check item ids are the ones BA4's committed general check scored
rec = "results/bakeoff/Qwen-Qwen3.8-27B/brier-anchor-4-read-child/gencheck-s123/general_check__Qwen-Qwen3.8-27B/items.jsonl"
rec_ids = {json.loads(l)["id"] for l in show("02c9279a", rec).splitlines() if l.strip()}
gc_ids = {json.loads(l)["id"] for l in show("f4b288ceb", "halo_env/halo_env/general_check/items.jsonl").splitlines()}
out["general_check_ids_match_ba4_record_02c9279a"] = {"record_ids": len(rec_ids), "item_ids": len(gc_ids),
                                                     "record_minus_items": len(rec_ids - gc_ids), "items_minus_record": len(gc_ids - rec_ids)}
out["not_on_disk"] = {"When2Call": "committed records hold prompt hashes only, no text",
                      "BFCL act-or-hold twins": "committed files hold item ids and hashes only, no text",
                      "full IFEval / GSM8K / BFCL beyond the general-check sample": "no local copy"}
json.dump(out, sys.stdout, indent=1)
