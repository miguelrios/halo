"""The rung-4 held-out composed bank's worlds: 18 composed families that no training backend serves (eval only).

    --worlds halo_env.r4bank_worlds:bank --splits dev --k_unseen 4 --items_manifest results/r4bank/manifest.json

The draw (lead R12, after Astra r12 section 3) reserves three judged procedures per composed app: among the judged
procedures (a ``topic``) with a fourth structural variant, the three with the smallest sha256 of
``halo-r12-bank-v1|gen.<app>.<procedure>``. Each one's bank family is
``family(variants(spec, procedure, limit=4)[3])``, with its program-written task text. The catalog serves only the
first three variants of a procedure (``limit`` 3), so none of these 18 ids is a ``halo_worlds.compose`` family, and
``compose.get``, ``compose.paraphrased`` and ``halo_env.composed_worlds`` refuse them. The sibling variants of
the same procedures are training families.

This view serves the 18 in split ``dev`` and nowhere else. Each family samples only the seeds of eval blocks
:data:`BLOCKS` (prompt seeds and their unseen pools) and refuses every other seed, so no harvest, GRPO build or other
eval block can draw more than a handful of items. The one exception is ``backends.CONSTANT_SEEDS`` (seeds 0 to 19):
the eval's do-nothing report (``backends.constant_output``) defines a family's constant output over those seeds, and
every eval episode computes it. ``dataset.eval_rows`` refuses ``gen.*`` ids at
eval seeds as well, so the only way to run the bank is its checked item manifest (``--items_manifest``). The ids,
procedures and salt are fixed here. :func:`draw` recomputes them from the compose engine, and the tests require the
two to agree, so a change to the engine fails loudly instead of moving the bank."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

SALT = "halo-r12-bank-v1"
PER_APP = 3
VARIANT = 3  # the fourth structural variant: variants(spec, procedure, limit=4)[3]
BLOCKS = (430, 431, 432, 433)  # eval seed blocks: prompt seeds 1,000,000 + 1,000 * block + offset

PROCEDURES: tuple[tuple[str, str], ...] = (
    ("claims", "holder_message"), ("claims", "recovery_check"), ("claims", "emergency_help"),
    ("fleet", "incident_report"), ("fleet", "delivery_complaint"), ("fleet", "vehicle_swap"),
    ("grants", "purchase_screening"), ("grants", "report_review"), ("grants", "referee_letter"),
    ("library", "pickup_reply"), ("library", "card_renewal"), ("library", "member_message"),
    ("rentals", "move_out_inspection"), ("rentals", "maintenance_triage"), ("rentals", "charge_query"),
    ("repairs", "quote_reply"), ("repairs", "supplier_update"), ("repairs", "collection_plan"),
)  # fmt: skip
"""(app, procedure): apps alphabetical, procedures in hash order. This is the bank's order."""

FAMILY_IDS: tuple[str, ...] = (
    "gen.claims.holder_message__withdrawn-disputed",
    "gen.claims.recovery_check__no_recovery-own_fault-too_small-peril",
    "gen.claims.emergency_help__no_help-watch_listed-priority_only",
    "gen.fleet.incident_report__late_report-damage-delay_paid",
    "gen.fleet.delivery_complaint__damaged_goods-repeat_conduct-conduct",
    "gen.fleet.vehicle_swap__spare_for_breakdown-bigger_vehicle-grade",
    "gen.grants.purchase_screening__regrant-large_purchase-equipment-equipment_lines",
    "gen.grants.report_review__not_delivered-partial-requested_cents",
    "gen.grants.referee_letter__concern_low_score-concern-no_reference",
    "gen.library.pickup_reply__released-blocked_member-kept_longer-out-loans_out",
    "gen.library.card_renewal__not_due-moved_away-short_card-card",
    "gen.library.member_message__lost-disputed_return-limit_reached-value_cents",
    "gen.rentals.move_out_inspection__damage-cleaning_deducted-unit",
    "gen.rentals.maintenance_triage__emergency-tenant_job-unit",
    "gen.rentals.charge_query__payment_claimed-over_limit-removed",
    "gen.repairs.quote_reply__declined-over_limit-approved-device",
    "gen.repairs.supplier_update__dispatched-rush_delay-delayed",
    "gen.repairs.collection_plan__sent_out-proxy",
)
"""The bank's family ids, in :data:`PROCEDURES` order."""


def draw(specs: Any = None) -> list[tuple[str, str, Any]]:
    """``(app, procedure, plan)`` for the drawn procedures, recomputed from the compose engine: per app (alphabetical),
    the :data:`PER_APP` judged procedures with a fourth variant whose salted sha256 is smallest, each with that
    variant's plan."""
    from halo_worlds import compose
    from halo_worlds.compose.engine import variants

    out = []
    for spec in sorted(specs if specs is not None else compose.SPECS, key=lambda s: s.name):
        ranked = []
        for proc in spec.decl["procedures"]:
            if not proc.get("topic"):
                continue
            plans = variants(spec, proc, limit=VARIANT + 1)
            if len(plans) <= VARIANT:
                continue
            key = hashlib.sha256(f"{SALT}|gen.{spec.name}.{proc['name']}".encode()).hexdigest()
            ranked.append((key, proc["name"], plans[VARIANT]))
        out += [(spec.name, name, plan) for _, name, plan in sorted(ranked, key=lambda r: r[0])[:PER_APP]]
    return out


def allowed_seeds() -> tuple[range, ...]:
    """The seed ranges a bank family samples: each block's prompt seeds and the span of their unseen pools, and the
    null audit's ``backends.CONSTANT_SEEDS``."""
    from halo_env import backends, dataset

    return (*(r for block in BLOCKS for r in dataset._eval_block_ranges(block)), backends.CONSTANT_SEEDS)


def _eval_only_class() -> type:
    from halo_worlds.compose.engine import ComposedFamily

    ranges = allowed_seeds()

    @dataclasses.dataclass
    class EvalOnlyFamily(ComposedFamily):
        """A composed family that samples only the bank's eval blocks."""

        def sample(self, seed: int) -> Any:
            if not (isinstance(seed, int) and not isinstance(seed, bool) and any(seed in r for r in ranges)):
                raise ValueError(f"{self.id} is an eval-only bank family (r4bank): seed {seed!r} is outside eval blocks "
                                 f"{BLOCKS[0]}-{BLOCKS[-1]}, their unseen pools and the null audit's seeds")  # fmt: skip
            return super().sample(seed)

    return EvalOnlyFamily


class Bank:
    """``families``/``get`` over the 18 bank families, split ``dev``. Built once, on first use."""

    def __init__(self) -> None:
        self._by_id: dict[str, Any] | None = None

    def _families(self) -> dict[str, Any]:
        if self._by_id is None:
            from halo_worlds.compose.engine import family

            drawn = draw()
            got = tuple((app, name) for app, name, _ in drawn)
            if got != PROCEDURES:
                raise RuntimeError(f"the r4bank draw moved: the engine now draws {got}, the bank is {PROCEDURES}")
            cls = _eval_only_class()
            by_id = {}
            for (_, _, plan), want in zip(drawn, FAMILY_IDS):
                fam = family(plan)
                if fam.id != want:
                    raise RuntimeError(f"the r4bank family moved: the engine now builds {fam.id}, the bank is {want}")
                fields = {f.name: getattr(fam, f.name) for f in dataclasses.fields(fam) if f.init}
                by_id[fam.id] = cls(**{**fields, "split": "dev", "_cases": {}})
            self._by_id = by_id
        return self._by_id

    def families(self, split: str | None = None) -> list[Any]:
        return list(self._families().values()) if split in (None, "dev") else []

    def get(self, family_id: str) -> Any:
        try:
            return self._families()[family_id]
        except KeyError:
            raise KeyError(f"{family_id!r} is not an r4bank family") from None


bank = Bank()


# --- training-side refusal ------------------------------------------------------------------------------------------

CONFLICTING_SOURCES: tuple[str, ...] = ("halo_env/data/sft-v1/", "halo_env/data/sft-v1-verify-all/")
"""Training data that conflicts with the bank while it is live (lead, 12-02). The 12-01 sft-v1 builds (Qwen3-8B and
gpt-oss rows, catalog 6032ffc to c2ea29c; sft-v1-verify-all is the same build with every row verified) carry 5 of the
18 family ids, so no row from them may enter a Qwen3.8 training file. A path under one of these prefixes is refused
whatever its rows hold."""

_ID_RE = re.compile("(" + "|".join(map(re.escape, FAMILY_IDS)) + r")(?![A-Za-z0-9_\-])")
_SEED_KEYS = ("prompt_seed", "episode_prompt_seed", "seed", "prompt_seeds", "unseen_seeds")


class BankConflict(ValueError):
    """A training input that names a bank family, uses a bank block's seed, or comes from a conflicting source."""


def _bank_seed(seed: Any) -> bool:
    """A seed of a bank block or its unseen pool. The null audit's seeds (0 to 19) are ordinary training seeds and
    don't count."""
    from halo_env import dataset

    return (isinstance(seed, int) and not isinstance(seed, bool)
            and any(seed in r for block in BLOCKS for r in dataset._eval_block_ranges(block)))  # fmt: skip


def _seeds(value: Any) -> list[Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return []
    if isinstance(value, dict):
        return [s for k in _SEED_KEYS if k in value for s in (value[k] if isinstance(value[k], list) else [value[k]])]
    return []


def training_conflicts(rows: Iterable[Mapping[str, Any]], path: str | os.PathLike | None = None) -> list[str]:
    """Why ``rows`` (training rows as dicts, from ``path`` if given) may not be trained on while the bank is live:
    a conflicting source path, a bank family id anywhere in a row (token boundary, so a sibling id that extends one
    of the 18 doesn't count), or a provenance seed in a bank block or its unseen pool. Empty when clean."""
    out: list[str] = []
    if path is not None:
        norm = Path(path).resolve().as_posix() + ("/" if Path(path).is_dir() else "")
        out += [f"{Path(path).name}: under {src}, a source that conflicts with r4bank"
                for src in CONFLICTING_SOURCES if f"/{src}" in norm or norm.startswith(src)]  # fmt: skip
    for n, row in enumerate(rows):
        where = row.get("id", f"row {n}") if isinstance(row, Mapping) else f"row {n}"
        hit = _ID_RE.search(json.dumps(row, ensure_ascii=False))
        if hit:
            out.append(f"{where}: names r4bank family {hit.group(1)}")
        seeds = _seeds(row.get("provenance")) + _seeds(row) if isinstance(row, Mapping) else []
        bad = sorted({s for s in seeds if _bank_seed(s)})
        if bad:
            out.append(f"{where}: seed {bad[0]} is in an r4bank eval block ({BLOCKS[0]}-{BLOCKS[-1]}) or its unseen pool")
    return out


def refuse_training(rows: Iterable[Mapping[str, Any]], path: str | os.PathLike | None = None) -> None:
    """Raise :class:`BankConflict` when :func:`training_conflicts` finds anything."""
    found = training_conflicts(rows, path)
    if found:
        more = f" (and {len(found) - 5} more)" if len(found) > 5 else ""
        raise BankConflict("refused while r4bank is live: " + "; ".join(found[:5]) + more)


def refuse_training_file(path: str | os.PathLike) -> None:
    """:func:`refuse_training` on a JSONL training file, read row by row."""
    text = Path(path).read_text(encoding="utf-8")
    refuse_training([json.loads(line) for line in text.split("\n") if line.strip()], path)
