"""Script targets for SFT (``sft_build --format js``, Q3b): sources, verification, the checker pin.

Two sources, each row's provenance naming it:

- ``composed-script``: ``family.script(gate=...)`` of the composed train families (``halo_worlds.compose``), a script
  written from the procedure's own plan. Its classify questions are the procedure's, so question equivalence holds by
  construction (``equivalence: by_construction``); the oracle runs still gate it.
- ``1017-codemode``: scripts DeepSeek-V4.1-Flash-1017 wrote in ``--mode codemode`` eval runs (the only teacher for
  script rows, lead 12-01), train-split families, re-verified here: oracle runs on K graded training instances, then
  the eq-v2 equivalence check through 1017 (a gate).

Every script must pass ``JUDGE`` as the classify model (no vendor id in a row) and be checked by the compiler's pinned
checker (static classify coverage; its dialect verdict is recorded). The target is the raw script body: the host
prepends the prelude (``input``, ``JUDGE``, ``dates``) at run time.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from halo_env import backends, equivalence, js_surface, replay, script_verify

SCRIPT_TEACHER = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
EQUIVALENCE_MODEL = SCRIPT_TEACHER
COMPOSED_SOURCE, TEACHER_SOURCE = "composed-script", "1017-codemode"
CHECKER_PIN = "842ec2db70"  # the compiler build, the same pin as --format js compiles with (lead C6, 12-01)
# The dialect gate (lead C6-NEXT, 12-01): a training target must be inside the subset both executors accept, counted
# against the compiler's newest build. A separate pin from CHECKER_PIN, so cached verification verdicts stay valid.
# 213d19daa4 (12-02): constant string chains and a const `questions` in classify, classify in an accepted try.
# 00ff5b5a19 (12-02, lead C-PIN): the halo/integration runtime pin (integ-dsl/), workflow mode with object caches.
# fd651a1507 (12-02, lead C-PIN2): the next integration pin, gaps A/B, a compiler-only diff.
DIALECT_PIN = "fd651a1507"
# The dialect CLI's bytes (the bridge vendors it at 9f148a0, bridge/agentrun_bridge/vendor/bin/agentrun-host.mjs, with
# SOURCE.json naming the commit): sft_build refuses any other file before using it (lead, 12-02).
DIALECT_CLI_SHA256 = "a7af9f3e75a5f0f88b9f2a5830477c62b9a2e3fed2902176c1d2a630a058d281"
# The verification checker's bytes (confirmed 12-02: the same sha as its first use on 12-01) and the Node it
# needs. Asserted before the checker runs.
CHECKER_CLI_SHA256 = "2176620ac6a8483593a72c8fd231e389a959d71225a9089a84798f50d4439203"
CHECKER_NODE_VERSION = "v24.22.3"
_CLASSIFY = re.compile(r"models\s*\.\s*classify\s*\(\s*([^,)\s]*)")


def classify_models(script: str) -> list[str]:
    """The first argument of every ``models.classify(`` call, as written."""
    return _CLASSIFY.findall(script or "")


def vendor_free(script: str) -> bool:
    """Every classify call passes the prelude constant ``JUDGE``, so no vendor id is in the row."""
    return all(arg == js_surface.JUDGE_CONSTANT for arg in classify_models(script))


def checker_command(node: str, cli: str) -> list[str]:
    return [node, cli]


def checker_pin(cli: str | None) -> str | None:
    """The pinned build, recorded with every verdict: the directory name of ``<checker dir>/<sha>/dist/cli.mjs``, or the
    commit (10 characters) in ``SOURCE.json`` beside a vendored ``vendor/bin/<cli>.mjs``."""
    if not cli:
        return None
    parts = Path(cli).parts
    if len(parts) >= 3 and parts[-2] == "dist":
        return parts[-3]
    source = Path(cli).parent.parent / "SOURCE.json"
    if len(parts) >= 2 and parts[-2] == "bin" and source.is_file():
        return str(json.loads(source.read_text()).get("commit") or "")[:10] or Path(cli).name
    return Path(cli).name


def cli_sha256(cli: str) -> str:
    return hashlib.sha256(Path(cli).read_bytes()).hexdigest()


def node_version(node: str) -> str:
    return subprocess.run([node, "--version"], capture_output=True, text=True, timeout=30, check=True).stdout.strip()


def composed_script_targets(composed: Iterable[Any], gate: str, target_cls: Any) -> tuple[list[Any], Counter]:
    out, stats = [], Counter()
    for family in composed:
        script = family.script(gate=gate)
        if not vendor_free(script):
            stats["refused_vendor_model"] += 1
            continue
        out.append(target_cls(family.id, "composed", {}, {"by": "halo_worlds.compose", "kind": COMPOSED_SOURCE, "gate": gate,
                                                          "equivalence": "by_construction"}, script=script))  # fmt: skip
    stats["targets"] = len(out)
    return out, stats


def _file_refusal(meta: dict) -> str | None:
    """Why a whole teacher file is refused, or None: not a script run, another model, or few-shot examples."""
    if not replay.is_script_run(meta):
        return "refused_file_not_script_run"
    if (meta.get("model") or "") != SCRIPT_TEACHER:
        return "refused_file_teacher_not_allowed"
    if int(meta.get("few_shot") or 0) > 0:
        return "refused_file_fewshot"
    return None


def teacher_script_targets(paths: Iterable[str | Path], worlds: Any, target_cls: Any, *, read_jsonl: Callable,
                           require_solved: bool = True) -> tuple[list[Any], Counter]:  # fmt: skip
    """Distinct scripts from ``--mode codemode`` (or ``--format js``) trajectory files of the script teacher, train
    families only. A file of any other model, or with few-shot examples, is refused whole."""
    seen: set[tuple[str, str]] = set()
    out: list[Any] = []
    stats: Counter = Counter()
    for path in paths:
        lines = read_jsonl(path)
        meta = lines[0].get("meta", {}) if lines and "meta" in lines[0] else {}
        refused = _file_refusal(meta)
        if refused:
            stats[refused] += 1
            continue
        for line in lines[1:] if meta else lines:
            stats["episodes"] += 1
            try:
                family = worlds.get(line.get("family_id") or "")
            except KeyError:
                stats["unknown_family"] += 1
                continue
            if family.split != "train":
                stats["not_train_split"] += 1
                continue
            record = line.get("record") or {}
            runs = [r for r in record.get("runs") or [] if r.get("role") == "unseen"]
            if require_solved and not (runs and all(r.get("passed") for r in runs)):
                stats["not_solved_in_run"] += 1
                continue
            script = replay.stored_script(record)
            if not script or not script.strip():
                stats["no_script"] += 1
                continue
            if not vendor_free(script):
                stats["refused_vendor_model"] += 1
                continue
            provenance = {"by": SCRIPT_TEACHER, "kind": TEACHER_SOURCE, "episode": line.get("id"), "file": Path(path).name}
            for key in ("prompt_seed", "unseen_seeds"):  # where the script was written, for sft_build's provenance allowlist
                if record.get(key) is not None:
                    provenance[f"episode_{key}"] = record[key]
            target = target_cls(family.id, "teacher", {}, provenance, script=script.strip() + "\n")
            if (family.id, target.key) in seen:
                stats["duplicate_script"] += 1
                continue
            seen.add((family.id, target.key))
            out.append(target)
    stats["distinct_scripts"] = len(out)
    return out, stats


def harvest_summary(paths: Iterable[str | Path], *, read_jsonl: Callable) -> list[dict[str, Any]]:
    """Where each teacher file's scripts were written, for the manifest and the card: the file's name and sha256, the
    run's model, mode, purpose and seed block, and the range of the prompt and unseen seeds of its episodes. A file
    :func:`teacher_script_targets` refuses whole is left out: no row comes from it."""
    out = []
    for path in paths:
        lines = read_jsonl(path)
        meta = lines[0].get("meta", {}) if lines and "meta" in lines[0] else {}
        if _file_refusal(meta):
            continue
        episodes = lines[1:] if meta else lines
        records = [(line.get("record") or {}) for line in episodes]
        prompt = [int(r["prompt_seed"]) if r.get("prompt_seed") is not None else int(str(line.get("id")).rsplit("/", 1)[-1])
                  for line, r in zip(episodes, records)
                  if r.get("prompt_seed") is not None or str(line.get("id", "")).rsplit("/", 1)[-1].isdigit()]  # fmt: skip
        unseen = [int(s) for r in records for s in r.get("unseen_seeds") or []]
        out.append({
            "file": Path(path).name, "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "model": meta.get("model"), "mode": meta.get("mode"), "purpose": meta.get("purpose", "eval"),
            "train_block": meta.get("train_block"), "splits": meta.get("splits"), "episodes": len(records),
            "prompt_seeds": [min(prompt), max(prompt)] if prompt else None,
            "unseen_seeds": [min(unseen), max(unseen)] if unseen else None,
        })  # fmt: skip
    return out


def verify_targets(targets: Sequence[Any], worlds: Any, *, k_unseen: int, seed_block: int, checker: Sequence[str],
                   equivalence_judge: Callable[[dict], dict] | None, max_workers: int = 8, timeout_s: float = 30.0) -> None:  # fmt: skip
    """Fill ``target.verify`` for each script target. Teacher scripts need ``equivalence_judge`` (eq-v2 is their gate);
    composed scripts run the oracle check only (``equivalence: by_construction``)."""
    counter: Counter = Counter()
    plan = []
    for target in targets:
        plan.append((target, seed_block * 1_000 + counter[target.family_id] % 1_000))
        counter[target.family_id] += 1

    def one(item):
        target, prompt_seed = item
        family = worlds.get(target.family_id)
        judge = equivalence_judge if target.source == "teacher" else None
        try:
            if target.source == "teacher" and judge is None:
                raise ValueError("a teacher script needs the equivalence judge")
            seeds = backends.derive_unseen_seeds(prompt_seed, k_unseen, family=family)
            result = script_verify.verify_script(target.script, family, seeds, equivalence_judge=judge,
                                                 equivalence_model=EQUIVALENCE_MODEL if judge else None, checker=checker,
                                                 timeout_s=timeout_s)  # fmt: skip
            result.update(prompt_seed=prompt_seed, unseen_seeds=list(seeds), stage="ran",
                          equivalence_mode="checked" if judge else "by_construction")  # fmt: skip
            target.verify = result
        except Exception as exc:  # noqa: BLE001 - one broken target is dropped and recorded, never the whole build
            target.verify = {"passed": False, "stage": "error", "errors": [repr(exc)[:300]], "prompt_seed": prompt_seed}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        list(pool.map(one, plan))


def calibrate(targets: Sequence[Any], worlds: Any, judge: Callable[[dict], dict], *, k_unseen: int, seed_block: int,
              checker: Sequence[str], max_workers: int = 8) -> dict[str, Any]:  # fmt: skip
    """eq-v2 over composed scripts that classify, as a calibration (lead 12-01), never a gate: their questions are the
    procedure's, so a failure is an eq-v2 false negative. ``{scripts, passed, failed: [examples]}``."""
    classifying = [t for t in targets if classify_models(t.script)]
    results: dict[int, dict[str, Any]] = {}

    def one(item):
        i, target = item
        family = worlds.get(target.family_id)
        seeds = backends.derive_unseen_seeds(seed_block * 1_000 + i, k_unseen, family=family)
        try:
            results[i] = script_verify.verify_script(target.script, family, seeds, equivalence_judge=judge,
                                                     equivalence_model=EQUIVALENCE_MODEL, checker=checker)  # fmt: skip
        except Exception as exc:  # noqa: BLE001
            results[i] = {"passed": False, "infra": True, "error": repr(exc)[:300]}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        list(pool.map(one, list(enumerate(classifying))))
    failed, errors = [], []
    ran = 0
    for i, target in enumerate(classifying):
        res = results[i]
        eq = res.get("equivalence") or {}
        if not eq.get("checks"):
            errors.append({"family_id": target.family_id, "infra": res.get("infra"), "pass_rate": res.get("pass_rate"),
                           "error": res.get("error") or (res.get("errors") or [None])[0]})  # fmt: skip
            continue
        ran += 1
        if not eq.get("passed"):
            failed.append({"family_id": target.family_id, "unreached": eq.get("unreached"), "unmapped": eq.get("unmapped"),
                           "checks": [{k: c.get(k) for k in ("key", "a", "b", "p_yes")} for c in eq.get("checks", []) if not c.get("passed")]})  # fmt: skip
    return {"scripts": len(classifying), "checked": ran, "passed": ran - len(failed), "failed": failed,
            "wording": equivalence.WORDING_VERSION, "model": EQUIVALENCE_MODEL,
            "not_checked": len(classifying) - ran, "not_checked_examples": errors[:10]}  # fmt: skip


def dialect_gate(targets: Sequence[Any], worlds: Any, checker: Sequence[str], *, pin: str | None,
                 max_workers: int = 8) -> dict[str, Any]:  # fmt: skip
    """Run the pinned checker's ``check-script`` on every script target and set ``target.dialect_gate`` to
    ``{pin, ok, codes}`` (a checker fault is ``ok: False`` with ``error``). Returns the manifest summary; the caller
    drops the targets that are not ok."""

    def one(target):
        try:
            report = script_verify.check_script(target.script, worlds.get(target.family_id), checker)
            codes = sorted({d.get("code") for d in report.get("diagnostics") or [] if isinstance(d, dict) and d.get("code")})
            target.dialect_gate = {"pin": pin, "ok": bool(report.get("ok")), "codes": codes}
        except Exception as exc:  # noqa: BLE001 - a checker fault refuses the target and is recorded
            target.dialect_gate = {"pin": pin, "ok": False, "codes": [], "error": repr(exc)[:300]}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        list(pool.map(one, targets))
    refused = [t for t in targets if not t.dialect_gate["ok"]]
    # Rescued: refused by the verification checker's dialect verdict (CHECKER_PIN), accepted by this pin.
    was_refused = [t for t in targets if ((t.verify or {}).get("dialect") or {}).get("ok") is False]
    return {
        "pin": pin,
        "checked": dict(Counter(t.source for t in targets)),
        "refused": dict(Counter(t.source for t in refused)),
        "codes": dict(Counter(c for t in refused for c in t.dialect_gate["codes"] or ["checker fault"])),
        "refused_by_verification_checker": dict(Counter(t.source for t in was_refused)),
        "rescued": dict(Counter(t.source for t in was_refused if t.dialect_gate["ok"])),
        "refused_targets": [{"family_id": t.family_id, "source": t.source, "key": t.key, **t.dialect_gate} for t in refused][:200],
    }
