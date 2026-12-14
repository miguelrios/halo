"""IDEAS-READS idea 3: generator label audit, $0, offline.

For every recorded judge call in BA4's published r4_wf ss1/ss2 records, three answers to the same question:
- BA4: the recorded answer (choice, confidence).
- Teacher: DeepSeek-V4.1-Flash-1017's 8 draws, served from the logged draws (teacher-draws.NOT-FOR-TRAINING.jsonl,
  looked up by the exact request sha256 ba4_teacher_replay.py would send); no network.
- Generator: halo_env.equivalence.oracle_adapters over bank.get(family).sample(seed), i.e. the world's own label for
  that question (question_map None: the id path). Crossed or off-label questions and oracle errors are excluded and
  counted.
Counted: clear-world questions (run effects.ambiguous False) where BA4's choice == the teacher's unanimous (8/8) choice
!= the generator's choice. Output: aggregates plus per-hit (family, question key, labels, flags) for the redacted
write-up; no ids or texts leave this script except the family id and option labels.
"""
import collections
import copy
import json
import subprocess
import sys

sys.path.insert(0, "<scratch>")
import ba4_teacher_replay as T  # noqa: E402  (loads fenceguard)

import agentrun_bridge.openai as bo  # noqa: E402
from halo_env import equivalence  # noqa: E402
from halo_env.r4bank_worlds import bank  # noqa: E402

REPO = "<work checkout>"
PATHS = {s: f"results/bakeoff/Qwen-Qwen3.8-27B/brier-anchor-4-r4cal-child/r4/ss{s}/r4__Qwen-Qwen3.8-27B__seed0.trajectories.jsonl"
         for s in (1, 2)}

draws = {}
for line in open(T.DRAWS_LOG):
    r = json.loads(line)
    if r.get("tag", "").startswith("draw:") and not r.get("error"):
        draws[r["request_sha256"]] = r["content"]


class LogBroker:
    misses = 0

    def post(self, body, tag):
        h = T.sha256(json.dumps(body, sort_keys=True))
        if h not in draws:
            LogBroker.misses += 1
            raise T.Stop("draw not in the log")
        return {"model": T.TEACHER, "choices": [{"message": {"content": draws[h]}}], "usage": {}}


teacher = T.Teacher(LogBroker(), 8)
bo._post = teacher
judge = bo.openai_run_judge(T.BROKER, T.TEACHER, api_key="", extra_body=dict(T.NO_THINK), workers=1)

c = collections.Counter()
hits = []
for s, path in PATHS.items():
    raw = subprocess.run(["git", "-C", REPO, "show", f"f0b095e2:{path}"], capture_output=True, check=True).stdout.decode()
    for line in raw.splitlines():
        row = json.loads(line)
        rec = row.get("record")
        if not rec:
            continue
        for run in rec.get("runs") or []:
            amb = bool((run.get("effects") or {}).get("ambiguous"))
            for call in run.get("judge_calls") or []:
                req = call.get("request") or {}
                fam = bank.get(call["family_id"])
                for qid, ba4 in (call.get("answers") or {}).items():
                    c["questions"] += 1
                    c["clear" if not amb else "ambiguous"] += 1
                    one = {**req, "questions": {qid: req["questions"][qid]}}
                    try:
                        t = judge(copy.deepcopy(one))["answers"][qid]
                    except Exception:
                        c["teacher_miss"] += 1
                        continue
                    asked = []
                    try:
                        _, oj = equivalence.oracle_adapters(fam.sample(int(call["seed"])), fam, asked)
                        o = oj(copy.deepcopy(one))["answers"][qid]
                    except Exception as e:
                        c[f"oracle_error_{type(e).__name__}"] += 1
                        continue
                    flags = {k for k in ("crossed", "off_labels", "unverifiable") if asked and asked[-1].get(k)}
                    if flags:
                        c["oracle_excluded_" + "_".join(sorted(flags))] += 1
                        continue
                    if amb:
                        continue
                    c["clear_scored"] += 1
                    unanimous = max(t["probabilities"].values()) == 1.0
                    c["teacher_unanimous"] += unanimous
                    b_ok, t_ok = ba4["choice"] == o["choice"], t["choice"] == o["choice"]
                    c["ba4_right"] += b_ok
                    c["teacher_right"] += t_ok
                    c["both_wrong"] += (not b_ok and not t_ok)
                    if ba4["choice"] == t["choice"] != o["choice"]:
                        c["agree_against_label"] += 1
                        if unanimous:
                            c["agree_against_label_unanimous"] += 1
                            hits.append({"session": s, "family": call["family_id"], "qkey": qid,
                                         "label": o["choice"], "both": t["choice"],
                                         "ba4_conf": round(ba4.get("confidence", 0), 3), "run_passed": run.get("passed"),
                                         "role": run.get("role")})
                            c["agree_against_label_unanimous_ba4conf_ge_0.5"] += ba4.get("confidence", 0) >= 0.5
print(json.dumps({"counts": dict(c), "log_misses": LogBroker.misses, "teacher": dict(teacher.stats)}, indent=1, sort_keys=True))
by_fam = collections.Counter((h["family"], h["qkey"], h["label"], h["both"]) for h in hits)
print(json.dumps([{"family": f, "qkey": q, "label": l, "both": b, "n": n} for (f, q, l, b), n in by_fam.most_common()], indent=1))
json.dump({"counts": dict(c), "hits": hits}, open("<scratch>/label-audit.json", "w"), indent=1, sort_keys=True)
