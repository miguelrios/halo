"""Summary of a judge-capture replay (``halo_env.replay --arms js``) against the stored evals it replayed.

    python bridge/experiments/judge_replay/summarize.py --replay results/judge-replay/base6 --stored <stored trajectory files> \
        --out results/judge-replay/base6.summary

Counts items, runs, judge and extract calls, and captured judge calls (which must equal the judge-call counter), per
stored file. Lists every replayed episode whose reward differs from the stored one, with the unseen runs passed on
each side and the stored episode's repair turns (a stored episode that needed a repair turn carries the ladder's
repair cost; a replay of its final script is a first reply). Counts runs whose pass differs, matched by (seed, role).
Numbers only; no reading.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()[1:] if line.strip()]


def _runs_by_key(record: dict) -> dict[tuple, dict]:
    return {(run["seed"], run["role"]): run for run in record.get("runs") or []}


def summarize(replay: str, stored: list[str]) -> dict:
    replay_json = json.loads(Path(f"{replay}.js.json").read_text())
    replay_traj = {line["id"]: line for line in _lines(Path(f"{replay}.js.trajectories.jsonl"))}
    episodes = {e["id"]: e for e in replay_json["episodes"]}
    per_file: dict[str, Counter] = defaultdict(Counter)
    differs, run_diffs = [], Counter()
    for path in map(Path, stored):
        stem = path.name.removesuffix(".trajectories.jsonl")
        stored_eps = {e["id"]: e for e in json.loads(path.with_name(stem + ".json").read_text())["episodes"]}
        stored_traj = {line["id"]: line for line in _lines(path)}
        counts = per_file[path.name]
        for source_id, s_ep in stored_eps.items():
            rid = f"{stem}/{source_id}"
            if rid not in episodes:
                counts["not_replayed"] += 1
                continue
            r_ep, r_rec = episodes[rid], replay_traj[rid]["record"]
            s_rec = stored_traj[source_id]["record"]
            counts["items"] += 1
            for run in r_rec.get("runs") or []:
                c = run.get("counters") or {}
                counts["runs"] += 1
                counts["judge_calls"] += int(c.get("judge_calls", 0))
                counts["extract_calls"] += int(c.get("model_calls", 0))
                counts["captured_judge_calls"] += len(run.get("judge_calls") or [])
                counts["captured_judge_errors"] += sum("error" in j for j in run.get("judge_calls") or [])
                counts[f"run_{run['status']}"] += 1
            for run in s_rec.get("runs") or []:
                counts["stored_runs"] += 1
                counts["stored_judge_calls"] += int((run.get("counters") or {}).get("judge_calls", 0))
            s_runs, r_runs = _runs_by_key(s_rec), _runs_by_key(r_rec)
            for key in set(s_runs) | set(r_runs):
                a, b = s_runs.get(key), r_runs.get(key)
                if a is None or b is None:
                    run_diffs["missing_on_one_side"] += 1
                elif bool(a["passed"]) != bool(b["passed"]):
                    run_diffs["stored_pass_replay_fail" if a["passed"] else "stored_fail_replay_pass"] += 1
            if s_ep.get("reward") != r_ep.get("reward"):
                unseen = lambda rec: sum(bool(r["passed"]) for r in rec.get("runs") or [] if r["role"] == "unseen")  # noqa: E731
                differs.append({"id": rid, "family_id": s_ep.get("family_id") or s_rec.get("family_id"),
                                "stored_reward": s_ep.get("reward"), "replay_reward": r_ep.get("reward"),
                                "stored_solved": s_ep.get("solved"), "replay_solved": r_ep.get("solved"),
                                "stored_unseen_passed": unseen(s_rec), "replay_unseen_passed": unseen(r_rec),
                                "stored_repair_turns": s_rec.get("repair_turns"),
                                "stored_final_stage": s_rec.get("final_stage"), "replay_stage": (r_ep.get("compile") or {}).get("stage")})
    total = Counter()
    for counts in per_file.values():
        total.update(counts)
    return {"replay": replay, "meta": {k: replay_json["meta"].get(k) for k in ("node_adapters", "node_model", "judge_adapter", "wall_s")},
            "per_file": {k: dict(v) for k, v in per_file.items()}, "total": dict(total), "run_pass_differs": dict(run_diffs),
            "reward_differs": differs,
            "reward_differs_count": {"all": len(differs),
                                     "same_unseen_passed": sum(d["stored_unseen_passed"] == d["replay_unseen_passed"] for d in differs),
                                     "stored_had_repair_turn": sum(bool(d["stored_repair_turns"]) for d in differs)}}


def render(summary: dict) -> str:
    keys = ["items", "runs", "stored_runs", "judge_calls", "stored_judge_calls", "captured_judge_calls", "captured_judge_errors", "extract_calls"]
    lines = [f"# Judge replay: {summary['replay']}", "", "| file | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for name, counts in [*summary["per_file"].items(), ("total", summary["total"])]:
        lines.append(f"| {name} | " + " | ".join(str(counts.get(k, 0)) for k in keys) + " |")
    lines += ["", f"Run statuses (replay): { {k: v for k, v in summary['total'].items() if k.startswith('run_')} }",
              f"Runs whose pass differs (by seed, role): {summary['run_pass_differs'] or 0}",
              f"Episodes whose reward differs: {summary['reward_differs_count']}", ""]
    if summary["reward_differs"]:
        cols = ["id", "stored_reward", "replay_reward", "stored_unseen_passed", "replay_unseen_passed", "stored_repair_turns", "stored_final_stage", "replay_stage"]
        lines += ["| " + " | ".join(cols) + " |", "|---" * len(cols) + "|"]
        for d in summary["reward_differs"]:
            lines.append("| " + " | ".join(str(round(d[c], 4) if isinstance(d[c], float) else d[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", required=True, help="the replay's <out>/<tag> (reads <tag>.js.json and .js.trajectories.jsonl)")
    ap.add_argument("--stored", nargs="+", required=True, help="the stored trajectory files the replay read")
    ap.add_argument("--out", required=True, help="writes <out>.json and <out>.md")
    args = ap.parse_args()
    summary = summarize(args.replay, args.stored)
    Path(args.out + ".json").write_text(json.dumps(summary, indent=1) + "\n")
    Path(args.out + ".md").write_text(render(summary))
    print(render(summary))


if __name__ == "__main__":
    main()
