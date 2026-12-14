# TEACHER-PREREG: stronger teacher as BA4's judge (advisor item 9), CPU replay plus a local model proxy

Written before any teacher request. Author: a team member. Task: coordinator, 2026-12-08 (after Move 3).

## Question

With BA4's own scripts unchanged, does DeepSeek-V4.1-Flash-1017 answering every judge question beat BA4's own
recorded answers by at least +20 items over 576 (r4_wf ss1 + ss2)? If yes, judge distillation has a real ceiling on
r4. If not, the axis is closed.

## Data (published sets only, no fence path)

- BA4 ss1: `f0b095e2:results/bakeoff/Qwen-Qwen3.8-27B/brier-anchor-4-r4cal-child/r4/ss1/r4__Qwen-Qwen3.8-27B__seed0.{json,trajectories.jsonl}`
- BA4 ss2: the same path at ss2.
- Read with `git show` of exact paths only. The rows with a node call are dropped (gate_replay's rule), giving 288
  rows per session and 576 items in total.
- ss0 is not read. The 736 block is not read, and neither is any path containing a fence token.
- Recorded judge load, counted before this prereg: 1,440 judge calls per session, each a single `choice` question,
  all with BA4 answers `derived` from logprobs. That is 2,880 questions.

## Harness (unchanged)

- `gate_replay.py`: the f48dd29 copy, sha256 d08a59a1e1d5d5d6..., git blob c50223bb, not edited.
- `ba4_gate_replay.py` loads fenceguard and rebinds the record paths. sha256 da8a350bb52da452...
- `ba4_teacher_replay.py` is new, sha256 62cac2c4d1d6dd6dbc62fa293b4dcd192a1e3a8e380f079fd0d427bdebe12550. It wraps
  gate_replay's main:
  - **OFF arm:** BA4's recorded answers served by `judged_sha256`, through gate_replay's validity gate unchanged. Each
    session must reproduce 288/288, otherwise that session is INCOMPLETE.
  - **ON arm:** the same scripts (`edit` returns no edits). `replay.recorded_for` is swapped for the ON call only.
    Every judge request goes to `agentrun_bridge.openai_run_judge(BROKER, TEACHER, extra_body=NO_THINK)`, which is
    the same bridge adapter BA4's eval judge used (`node_adapters openai`, judge_adapter `logprobs`). The teacher
    therefore gets the bridge's own prompt, byte for byte: JUDGE_SYSTEM, the record JSON, the question, the lettered
    options with criteria, and "Answer with exactly one of: ...".
- Paired compare, sign p, writes subset, family veto t = 8 and run-level counts all come from gate_replay's main,
  unchanged.
- Offline plumbing checks used a fake broker, made no network calls and carry no information:
  - `teacher_offline_test.py`: 3 rows, random fake answers. ON ran 3/3, 0 unresolved.
  - `teacher_offline_test2.py`: 1 row, all draws invalid. The bridge's text fallback ran, 0 unresolved.

## Teacher answers (probability rule fixed here)

- Teacher: `deepseek-ai/DeepSeek-V4.1-Flash-1017` via the local model proxy only, which is jd_teacher.py's
  client path. Every reply's `model` must equal the teacher exactly. Any other value stops the run, which is then
  void.
- No-think: `{"chat_template_kwargs": {"thinking": false}}`, jd_teacher.NO_THINK, verified there by its canary.
- The proxy returns no logprobs for 1017 (rung-2 02:13Z, peer note 0205n). A chosen-token-only reply would read as calibrated
  confidence 1.0 (rung-2 18:39Z). So the bridge's one T=0 first-token request is answered by **N draws** instead:
  - temperature 1.0, top_p 1.0, max_tokens 8, no-think;
  - seed = sha256("teacher-replay-v1|" + sha256(messages) + "|" + k)[:8] mod 2^31.
- A draw's label is the bridge's own `_label_of(reply, letters)`; anything else is an invalid draw.
- Shares are count / valid draws, with no smoothing. They go back to the bridge as first-token logprobs (log share),
  so the bridge's own `_label_distribution`, argmax and `_choice_confidence` make the answer. That gives
  `confidence = (p - 1/n) / (1 - 1/n)`. The scripts read it exactly as they read BA4's answers.
- Zero valid draws: the bridge's own fallback runs. It reads the reply text, then makes one T=0 TEXT_SYSTEM request.
  The answer is one-hot and uncalibrated, and it is counted.
- Identical prompts share one set of draws (memo by sha256 of the messages).
- At most 16 requests in flight to the proxy. Request timeout 20 s, 2 retries on 5xx, 429 or connection errors. Any other
  4xx stops the run.

## N and spend (cap $10)

1. **Canary.** One synthetic request (jd_teacher's CANARY text, not an item). It must return the teacher's model
   string, a bare letter, and no reasoning. Otherwise stop and report, with no run.
2. **Projection.**
   - Price per token: c_tok = canary cost / canary prompt_tokens. The cost is the `x-litellm-response-cost` header.
     All of it is attributed to prompt tokens, which is conservative.
   - Projected spend: P(N) = 2,880 × N × 300 × c_tok.
   - Choice of N:
     - If P(8) <= $8.00, N = 8.
     - Else if P(4) <= $8.00, N = 4.
     - Else stop and report, with no run.
   - If the canary has no cost header, its cost is booked from usage at 2× DeepSeek's peak list price (0.60e-6 per
     prompt token, 2.40e-6 per completion token), and the same rule applies.
3. **In-run stops.**
   - Every request is booked: the header if present, else usage at the fallback rate, else $0.01. An errored attempt
     is booked at $0.0073.
   - No new request starts once booked spend reaches $8.50.
   - A hard refusal triggers at $9.50.
   - A stop makes the ON arm incomplete.

## Decision (binding)

- net = sum over ss1 and ss2 of (items better − items worse), ON (teacher) vs OFF (BA4 recorded).
- **VALID** requires all of:
  - both sessions' OFF arms reproduce 288/288;
  - ON has unresolved runs plus host failures <= 28 (1% of 2,880 runs);
  - zero-valid fallbacks <= 57 questions (2%);
  - no stop fired (spend, model or 4xx).
- **GO for distillation** iff VALID and net >= +20.
- **CLOSE** iff VALID and net < +20.
- **INCOMPLETE** otherwise. Nothing is claimed, and the coordinator decides any rerun. A rerun is a new prereg or addendum,
  never a resume.
- Report-only, never binding:
  - sign p, the per-session nets, the writes-subset net, the worst family net and veto;
  - runs gained and lost;
  - the teacher's unanimous share, invalid draws and spend.
  - The r4 reading is that BA4's residual is a resolution problem, so a GO says a stronger judge resolves what BA4
    cannot, while CLOSE says it does not (at N-draw confidence granularity).

## Data hygiene

- Teacher replies are eval-time only. The draws log is
  `<scratch>/teacher/teacher-draws.NOT-FOR-TRAINING.jsonl`. It is never a rows source, never committed
  and never copied into a training path.
- fenceguard is loaded in-process (ba4_gate_replay). the fence hit log's line count is checked before and
  after. If it grows, stop and report.
- No commits, no Modal, no GPU.
