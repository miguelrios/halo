#!/usr/bin/env python3
"""Exact Round-2 Dual-Bar Scorer (supports BOTH Peer's R2-PANEL-1209 paired.json AND native trajectories.jsonl):
  - Bar 1 (Peer): N=3 seeds (42,43,44) x M=6 unseen sessions (ss3..ss8) pooled random-effects/cluster test
    on the published 288-prompt subset (effect estimate, 95% CI, z/p, prompt-block bootstrap LB, no-veto, E59).
  - Bar 2 (Peer): N=2 seeds (42,43) x M=6 unseen sessions (ss3..ss8) per-seed crossed-variance test
    on ALL 1,332 panel prompts (exact frozen SD=60.7269 -> crit >= +100 per seed, plus empirical crossed SD check).
  - Descriptive Old R2(a) side-by-side column (ss0..ss2 on published 288 when available; "pending" otherwise).
  - Non-r4 guard suites (dev400, v3, curated, gencheck, compile) when present on disk.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "<scratch>/h1")
import score_step_a as sc

WT = Path("<scratch>/h1-wt")
PEER_WT = Path("<home>/peer-panel-1209")
PEER_PANEL_ROOT = Path("<panel reads>/R2-PANEL-1209")

# Exact 4 E59 label-audit unseen (family_id, prompt_seed, run_seed) tuples present in every r4_wf session
E59_UNSEEN_KEYS = {
    ("gen.library.card_renewal__not_due-moved_away-short_card-card", 1430001, 1091520069),
    ("gen.library.card_renewal__not_due-moved_away-short_card-card", 1431002, 1091584129),
    ("gen.library.card_renewal__not_due-moved_away-short_card-card", 1432000, 1091648001),
    ("gen.library.card_renewal__not_due-moved_away-short_card-card", 1433000, 1091712003),
}

SIGMA_TRAIN_FLOOR_72 = 1.5
SIGMA_TRAIN_CONSERV = 3.7
SIGMA_SESS_FLOOR = 4.24

# Peer's frozen crossed-design variance calibration (PREREG.md / contract.py @ c474b0dec)
PEER_CALIBRATION = (
    0.0,
    0.000134351502527216,
    0.020644550623498712,
    0.000012075459335107458,
    0.00867231835976059,
    0.04103040699071829,
    0.049459247667132014,
)


def peer_frozen_crossed_sd(sessions: int = 6, items: int = 1332) -> float:
    n = sessions * items
    denoms = (1, sessions, items, sessions, items, n, n)
    return n * math.sqrt(sum(v / d for v, d in zip(PEER_CALIBRATION, denoms)))


def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def binom_one_sided_p(b: int, w: int) -> float:
    n = b + w
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(b, n + 1)) / (2 ** n)


def load_manifest_meta() -> tuple[set[tuple[str, int, int]], dict[tuple[str, int], bool]]:
    """Return (published_288_keys, prompt_ambiguous_map) from published + round2 manifests."""
    pub = json.loads((WT / "<test bank manifest>").read_text())
    pub_keys = set()
    amb_map: dict[tuple[str, int], bool] = {}
    for it in pub["items"]:
        fam, ps = it["family_id"], int(it["prompt_seed"])
        amb_map[(fam, ps)] = bool(it.get("ambiguous", False))
        for us in it["unseen_seeds"]:
            pub_keys.add((fam, ps, int(us)))
    assert len(pub_keys) == 288 * 4
    r2_man_p = PEER_WT / "recipe/round2/manifest.json"
    if r2_man_p.is_file():
        r2 = json.loads(r2_man_p.read_text())
        for it in r2["items"]:
            amb_map[(it["family_id"], int(it["prompt_seed"]))] = bool(it.get("ambiguous", False))
    return pub_keys, amb_map


def find_session_file(base_dir: Path, ss: int) -> Path:
    """Locate session paired.json or trajectories.jsonl under Peer R2-PANEL-1209/<label> or Peer reads/."""
    # Prefer Peer's ss{ss}/paired.json or trajectories inside ss{ss}/, calibration/ss{ss}/, or r4_ss{ss}/
    for d in (base_dir / f"ss{ss}", base_dir / f"r4_ss{ss}", base_dir / "calibration" / f"ss{ss}", base_dir / "calibration", base_dir):
        if not d.exists():
            continue
        for pat in (
            "paired.json",
            "r4__*__seed0.trajectories.jsonl",
            f"*ss{ss}*.trajectories.jsonl",
            f"ss{ss}.paired.jsonl",
        ):
            hits = sorted(d.glob(pat))
            if hits:
                return hits[0]
    raise FileNotFoundError(f"no session ss{ss} file found under {base_dir}")


def load_run_map(path: Path, amb_map: dict[tuple[str, int], bool]) -> dict[tuple[str, int, int], tuple[int, bool]]:
    """Load (family_id, prompt_seed, run_seed) -> (passed_int, is_ambiguous) from paired.json or trajectories."""
    out: dict[tuple[str, int, int], tuple[int, bool]] = {}
    if path.name == "paired.json":
        obj = json.loads(path.read_text())
        for row in obj["items"]:
            fam = row["family"]
            ps = int(str(row["id"]).rsplit("/", 1)[-1])
            is_amb = amb_map.get((fam, ps), False)
            for ws, ok in zip(row["worlds"], row["passed"], strict=True):
                out[(fam, ps, int(ws))] = (int(bool(ok)), is_amb)
        return out
    if path.name.endswith(".paired.jsonl"):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            fam = row["family_id"]
            ps = int(row["prompt_seed"])
            is_amb = bool(row.get("ambiguous", amb_map.get((fam, ps), False)))
            for sd, ok in zip(row["unseen_seeds"], row["outcomes"], strict=True):
                out[(fam, ps, int(sd))] = (int(bool(ok)), is_amb)
        return out
    for t in sc.load_trajs(path):
        fam = t["family_id"]
        ps = t["record"]["prompt_seed"]
        for u in t["record"].get("runs", []):
            if u.get("role") == "unseen":
                out[(fam, ps, u["seed"])] = (int(bool(u["passed"])), bool(u.get("effects", {}).get("ambiguous")))
    return out


def score_bar1_pooled_288(
    child_maps: dict[int, dict[int, dict[tuple[str, int, int], tuple[int, bool]]]],
    ba4_maps: dict[int, dict[tuple[str, int, int], tuple[int, bool]]],
    *,
    sessions: list[int],
    pub288_keys: set[tuple[str, int, int]],
    n_boot: int = 5000,
) -> tuple[dict, dict]:
    keys = sorted(pub288_keys)
    for ss in sessions:
        assert pub288_keys.issubset(ba4_maps[ss].keys()), f"BA4 ss{ss} missing published 288 keys"
        for sd in child_maps:
            assert pub288_keys.issubset(child_maps[sd][ss].keys()), f"seed {sd} ss{ss} missing published 288 keys"
    prompts = sorted({(k[0], k[1]) for k in keys})

    def eval_r4(exclude_e59: bool) -> dict:
        N = len(child_maps)
        M = len(sessions)
        y_mat: dict[int, dict[int, int]] = {sd: {} for sd in sorted(child_maps)}
        amb_mat: dict[int, dict[int, int]] = {sd: {} for sd in sorted(child_maps)}
        clr_mat: dict[int, dict[int, int]] = {sd: {} for sd in sorted(child_maps)}
        ba4_raw = {ss: 0 for ss in sessions}
        child_raw = {sd: {ss: 0 for ss in sessions} for sd in sorted(child_maps)}
        fam_net_seed = {sd: defaultdict(int) for sd in sorted(child_maps)}
        fam_net_pool = defaultdict(int)
        prompt_diffs = defaultdict(float)
        excluded_count = 0

        for ss in sessions:
            bm = ba4_maps[ss]
            for k in keys:
                if exclude_e59 and k in E59_UNSEEN_KEYS:
                    excluded_count += 1
                    continue
                ba4_raw[ss] += bm[k][0]
            for sd in sorted(child_maps):
                cm = child_maps[sd][ss]
                net = amb = clr = 0
                for k in keys:
                    if exclude_e59 and k in E59_UNSEEN_KEYS:
                        continue
                    co = cm[k][0]
                    po, is_amb = bm[k]
                    child_raw[sd][ss] += co
                    d = co - po
                    net += d
                    if is_amb:
                        amb += d
                    else:
                        clr += d
                    fam_net_seed[sd][k[0]] += d
                    fam_net_pool[k[0]] += d
                    prompt_diffs[(k[0], k[1])] += d / (N * M)
                y_mat[sd][ss] = net
                amb_mat[sd][ss] = amb
                clr_mat[sd][ss] = clr

        seed_means = {sd: sum(y_mat[sd].values()) / M for sd in sorted(child_maps)}
        grand_mean = sum(seed_means.values()) / N

        b_vals = [ba4_raw[ss] for ss in sessions]
        b_mean = sum(b_vals) / M
        s_ba4_emp = math.sqrt(sum((v - b_mean) ** 2 for v in b_vals) / max(1, M - 1))
        c_sq = 0.0
        for sd in sorted(child_maps):
            cv = [child_raw[sd][ss] for ss in sessions]
            cm_v = sum(cv) / M
            c_sq += sum((v - cm_v) ** 2 for v in cv)
        s_child_emp = math.sqrt(c_sq / max(1, N * (M - 1)))
        obs_tr_var = sum((v - grand_mean) ** 2 for v in seed_means.values()) / max(1, N - 1)
        s_tr_emp = math.sqrt(max(0.0, obs_tr_var - (s_child_emp ** 2) / M))

        s_ba4_use = max(s_ba4_emp, SIGMA_SESS_FLOOR)
        s_ch_use = max(s_child_emp, SIGMA_SESS_FLOOR)
        s_tr_use = max(s_tr_emp, SIGMA_TRAIN_FLOOR_72)
        se_proper = math.sqrt((s_tr_use ** 2) / N + (s_ch_use ** 2) / (N * M) + (s_ba4_use ** 2) / M)
        z_proper = grand_mean / se_proper if se_proper > 0 else 0.0
        p_proper = norm_sf(z_proper)
        ci95 = [round(grand_mean - 1.96 * se_proper, 3), round(grand_mean + 1.96 * se_proper, 3)]

        se_conserv = math.sqrt((max(s_tr_emp, SIGMA_TRAIN_CONSERV) ** 2) / N + (s_ch_use ** 2) / (N * M) + (s_ba4_use ** 2) / M)
        z_conserv = grand_mean / se_conserv if se_conserv > 0 else 0.0
        p_conserv = norm_sf(z_conserv)
        ci95_conserv = [round(grand_mean - 1.96 * se_conserv, 3), round(grand_mean + 1.96 * se_conserv, 3)]

        rng = random.Random(20261209)
        pvals = [prompt_diffs[pr] for pr in prompts]
        n_p = len(pvals)
        boots = sorted(sum(pvals[rng.randrange(n_p)] for _ in range(n_p)) for _ in range(n_boot))
        boot_lb975 = boots[int(0.025 * n_boot)]  # 2.5th percentile (two-sided 95% LB — BINDING per R2-BAR1-BINDING-1209)
        boot_lb95 = boots[int(0.05 * n_boot)]    # 5th percentile (as filed in E78)

        worst_fam_pool_3s = min(fam_net_pool.values()) * (3.0 / (N * M))
        worst_fam_seed_3s = {sd: min(fam_net_seed[sd].values()) * (3.0 / M) for sd in sorted(child_maps)}
        no_veto = (worst_fam_pool_3s > -8.0) and all(v > -8.0 for v in worst_fam_seed_3s.values())

        return {
            "exclude_e59": exclude_e59,
            "excluded_runs_per_seed": excluded_count,
            "N_seeds": N,
            "M_sessions": M,
            "sessions": sessions,
            "n_prompts": len(prompts),
            "grand_mean_per_sess": round(grand_mean, 3),
            "ci95_per_sess": ci95,
            "equiv_3sess_net": round(3.0 * grand_mean, 2),
            "ci95_equiv_3sess": [round(3.0 * ci95[0], 2), round(3.0 * ci95[1], 2)],
            "per_seed_mean_per_sess": {str(sd): round(v, 3) for sd, v in seed_means.items()},
            "per_seed_session_nets": {str(sd): y_mat[sd] for sd in sorted(child_maps)},
            "amb_mean_per_sess": round(sum(sum(v.values()) for v in amb_mat.values()) / (N * M), 3),
            "clr_mean_per_sess": round(sum(sum(v.values()) for v in clr_mat.values()) / (N * M), 3),
            "emp_sd": {"ba4_sess": round(s_ba4_emp, 3), "child_sess": round(s_child_emp, 3), "train_mom": round(s_tr_emp, 3)},
            "se_proper": round(se_proper, 3),
            "z_proper": round(z_proper, 3),
            "p_proper": round(p_proper, 5),
            "se_conserv_tr37": round(se_conserv, 3),
            "ci95_conserv_tr37": ci95_conserv,
            "z_conserv_tr37": round(z_conserv, 3),
            "p_conserv_tr37": round(p_conserv, 5),
            "prompt_boot_p025_binding": round(boot_lb975, 3),
            "prompt_boot_lb95_e78": round(boot_lb95, 3),
            "prompt_boot_lb95": round(boot_lb95, 3),
            "worst_fam_pool_3s": round(worst_fam_pool_3s, 2),
            "worst_fam_seed_3s": {str(sd): round(v, 2) for sd, v in worst_fam_seed_3s.items()},
            "no_family_veto": no_veto,
            "all_seeds_positive": all(v > 0 for v in seed_means.values()),
        }

    return eval_r4(exclude_e59=False), eval_r4(exclude_e59=True)


def score_bar2_crossed_panel(
    child_maps: dict[int, dict[int, dict[tuple[str, int, int], tuple[int, bool]]]],
    ba4_maps: dict[int, dict[tuple[str, int, int], tuple[int, bool]]],
    *,
    sessions: list[int],
    seeds_full: list[int],
) -> dict:
    per_seed = {}
    for sd in seeds_full:
        if sd not in child_maps:
            continue
        common_keys = sorted(set(ba4_maps[sessions[0]].keys()) & set(child_maps[sd][sessions[0]].keys()))
        prompts = sorted({(k[0], k[1]) for k in common_keys})
        P = len(prompts)
        M = len(sessions)
        if P == 0:
            continue
        p_idx = {pr: i for i, pr in enumerate(prompts)}
        mat = [[0] * M for _ in range(P)]
        fam_net = defaultdict(int)
        better = worse = 0
        for m_i, ss in enumerate(sessions):
            bm = ba4_maps[ss]
            cm = child_maps[sd][ss]
            for k in common_keys:
                d = cm[k][0] - bm[k][0]
                mat[p_idx[(k[0], k[1])]][m_i] += d
                fam_net[k[0]] += d
                if d > 0:
                    better += 1
                elif d < 0:
                    worse += 1
        total_net = sum(sum(row) for row in mat)
        fam_to_ps = defaultdict(list)
        for i, pr in enumerate(prompts):
            fam_to_ps[pr[0]].append(i)
        grand = total_net / (P * M)
        p_means = [sum(mat[i]) / M for i in range(P)]
        m_means = [sum(mat[i][j] for i in range(P)) / P for j in range(M)]
        ss_p_wf = 0.0
        df_p_wf = 0
        for idxs in fam_to_ps.values():
            fmean = sum(p_means[i] for i in idxs) / len(idxs)
            ss_p_wf += M * sum((p_means[i] - fmean) ** 2 for i in idxs)
            df_p_wf += max(0, len(idxs) - 1)
        ms_p = ss_p_wf / max(1, df_p_wf)
        ms_m = P * sum((mm - grand) ** 2 for mm in m_means) / max(1, M - 1)
        ss_pm = 0.0
        for i in range(P):
            for j in range(M):
                r = mat[i][j] - p_means[i] - m_means[j] + grand
                ss_pm += r * r
        ms_pm = ss_pm / max(1, (P - 1) * (M - 1))
        s2_p = max(0.0, (ms_p - ms_pm) / M)
        s2_m = max(0.0, (ms_m - ms_pm) / P)
        s2_pm = max(0.0, ms_pm)
        sd_emp = math.sqrt(P * (M ** 2) * s2_p + M * (P ** 2) * s2_m + P * M * s2_pm)
        sd_frozen = peer_frozen_crossed_sd(sessions=M, items=P)
        per_seed[str(sd)] = {
            "n_prompts": P,
            "M_sessions": M,
            "total_paired_runs": len(common_keys) * M,
            "total_net": total_net,
            "better": better,
            "worse": worse,
            "peer_frozen_sd": round(sd_frozen, 3),
            "peer_frozen_crit": round(1.645 * sd_frozen, 3),
            "pass_peer_frozen": (total_net >= 12) and (total_net > 1.645 * sd_frozen),
            "emp_crossed_sd": round(sd_emp, 2),
            "z_emp_crossed": round(total_net / sd_emp, 3) if sd_emp > 0 else 0.0,
            "ci95_frozen": [round(total_net - 1.96 * sd_frozen, 2), round(total_net + 1.96 * sd_frozen, 2)],
            "worst_fam_net": min(fam_net.values()),
        }
    return {
        "per_seed": per_seed,
        "both_seeds_pass_peer_frozen": bool(per_seed) and all(v["pass_peer_frozen"] for v in per_seed.values()),
    }


def score_old_r2a(seed_dirs: dict[int, Path], pub288_keys: set[tuple[str, int, int]], amb_map: dict[tuple[str, int], bool]) -> dict:
    """Descriptive Old R2(a) side-by-side column on ss0..ss2 (NOT a gate; marked pending if absent)."""
    out = {}
    for sd, sdir in sorted(seed_dirs.items()):
        avail = []
        for ss in (0, 1, 2):
            try:
                p = find_session_file(sdir, ss)
                avail.append((ss, p))
            except FileNotFoundError:
                pass
        if not avail:
            out[str(sd)] = {"status": "pending"}
            continue
        b_tot = w_tot = 0
        ss_nets = {}
        for ss, cp in avail:
            if ss == 0:
                bp = sc.BA4_READ / "r4/ss0" / f"r4__{sc.STEM}__seed0.trajectories.jsonl"
                bm = load_run_map(bp, amb_map)
            else:
                rel = f"results/bakeoff/Qwen-Qwen3.8-27B/brier-anchor-4-r4cal-child/r4/ss{ss}/r4__{sc.STEM}__seed0.trajectories.jsonl"
                raw = subprocess.check_output(["git", "-C", str(WT), "show", f"f0b095e2e:{rel}"], text=True)
                bm = {}
                for line in raw.splitlines():
                    if not line.strip():
                        continue
                    t = json.loads(line)
                    if "family_id" not in t or "record" not in t:
                        continue
                    fam, ps = t["family_id"], t["record"]["prompt_seed"]
                    for u in t["record"].get("runs", []):
                        if u.get("role") == "unseen":
                            bm[(fam, ps, u["seed"])] = (int(bool(u["passed"])), bool(u.get("effects", {}).get("ambiguous")))
            cm = load_run_map(cp, amb_map)
            b = w = 0
            for k in pub288_keys:
                d = cm[k][0] - bm[k][0]
                if d > 0:
                    b += 1
                elif d < 0:
                    w += 1
            b_tot += b
            w_tot += w
            ss_nets[f"ss{ss}"] = b - w
        out[str(sd)] = {
            "status": "complete" if len(avail) == 3 else f"partial_{'_'.join(f'ss{s}' for s, _ in avail)}",
            "sessions": [s for s, _ in avail],
            "per_session_net": ss_nets,
            "pooled_net": b_tot - w_tot,
            "sign_p": round(binom_one_sided_p(b_tot, w_tot), 5),
        }
    return out


def score_arm(
    seed_dirs: dict[int, Path],
    ba4_base: Path,
    *,
    sessions: list[int],
    seeds_full: list[int] | None = None,
    guard_dirs: dict[int, Path] | None = None,
    n_boot: int = 5000,
) -> dict:
    pub288_keys, amb_map = load_manifest_meta()
    ba4_maps = {ss: load_run_map(find_session_file(ba4_base, ss), amb_map) for ss in sessions}
    child_maps = {
        sd: {ss: load_run_map(find_session_file(sdir, ss), amb_map) for ss in sessions}
        for sd, sdir in sorted(seed_dirs.items())
    }

    r4_all, r4_e59 = score_bar1_pooled_288(
        child_maps, ba4_maps, sessions=sessions, pub288_keys=pub288_keys, n_boot=n_boot
    )
    bar2 = score_bar2_crossed_panel(
        child_maps, ba4_maps, sessions=sessions, seeds_full=seeds_full or [42, 43]
    )
    old_r2a = score_old_r2a(seed_dirs, pub288_keys, amb_map)

    g_src = guard_dirs or seed_dirs
    non_r4 = {"dev400": {}, "v3": {}, "curated": {}, "gc": {}, "compile": {}, "v3_mech": {}}
    dev_ba4 = sc.load_trajs(sc.BA4_READ / "dev-ss0" / f"emit-js_dev400_ss0__{sc.STEM}__seed0.trajectories.jsonl")
    v3_ba4 = sc.load_trajs(sc.BA4_READ / "v3/ss0" / f"v3__{sc.STEM}__seed0.trajectories.jsonl")
    cur_ba4 = sc.load_trajs(sc.BA4_READ / "cur-ss0" / f"emit-js_ss0__{sc.STEM}__seed0.trajectories.jsonl")
    non_r4_seeds = [sd for sd, sdir in sorted(g_src.items()) if (sdir / "dev400").exists()]
    for sd in non_r4_seeds:
        sdir = g_src[sd]
        d_res = sc.pair_bank(sc.load_trajs(next((sdir / "dev400").glob("*.trajectories.jsonl"))), dev_ba4)
        v_ch = sc.load_trajs(next((sdir / "v3").glob("*.trajectories.jsonl")))
        v_res = sc.pair_bank(v_ch, v3_ba4)
        c_res = sc.pair_bank(sc.load_trajs(next((sdir / "curated").glob("*.trajectories.jsonl"))), cur_ba4)
        gc = sc.inspect_gc(sdir / "gencheck")["child_scores"]["summary"]
        cp = sc.inspect_compile(sdir / "compile")["raw_summary"]["train"]["all"]
        non_r4["dev400"][str(sd)] = {"items_net": d_res["items_net"], "runs_net": d_res["runs_net"]}
        non_r4["v3"][str(sd)] = {"items_net": v_res["items_net"], "runs_net": v_res["runs_net"]}
        non_r4["v3_mech"][str(sd)] = sc.inspect_v3_mechanisms(v_ch)
        non_r4["curated"][str(sd)] = {"items_net": c_res["items_net"], "runs_net": c_res["runs_net"]}
        non_r4["gc"][str(sd)] = {"mean": gc["mean"]["accuracy"], "tool_use": gc["tool_use"]["accuracy"]}
        non_r4["compile"][str(sd)] = {"solved": cp["solved"], "invalid": cp["invalid"], "valid": cp["compile"]["valid"]}

    bar1_binding_gates = {
        "r4_mean_ge_4_per_sess": r4_all["grand_mean_per_sess"] >= 4.0,
        "r4_proper_p_lt_0_05": r4_all["p_proper"] < 0.05,
        "r4_conserv_tr37_p_lt_0_05": r4_all["p_conserv_tr37"] < 0.05,
        "r4_boot_p025_gt_0": r4_all["prompt_boot_p025_binding"] > 0.0,
        "r4_all_seeds_positive": r4_all["all_seeds_positive"],
        "r4_no_family_veto": r4_all["no_family_veto"],
        "r4_e59_mean_ge_4": r4_e59["grand_mean_per_sess"] >= 4.0,
        "r4_e59_proper_p_lt_0_05": r4_e59["p_proper"] < 0.05,
        "r4_e59_conserv_tr37_p_lt_0_05": r4_e59["p_conserv_tr37"] < 0.05,
    }
    bar1_e78_gates = {
        "r4_mean_ge_4_per_sess": r4_all["grand_mean_per_sess"] >= 4.0,
        "r4_proper_p_lt_0_05": r4_all["p_proper"] < 0.05,
        "r4_boot_lb95_gt_0": r4_all["prompt_boot_lb95_e78"] > 0.0,
        "r4_all_seeds_positive": r4_all["all_seeds_positive"],
        "r4_no_family_veto": r4_all["no_family_veto"],
        "r4_e59_mean_ge_4": r4_e59["grand_mean_per_sess"] >= 4.0,
        "r4_e59_proper_p_lt_0_05": r4_e59["p_proper"] < 0.05,
    }
    non_r4_gates = {}
    if non_r4_seeds:
        n_s = len(non_r4_seeds)
        non_r4_gates = {
            "dev400_mean_ge_0_and_floor": (sum(v["runs_net"] for v in non_r4["dev400"].values()) / n_s >= 0) and all(v["runs_net"] >= -3 for v in non_r4["dev400"].values()),
            "v3_mean_ge_0_and_floor": (sum(v["runs_net"] for v in non_r4["v3"].values()) / n_s >= 0) and all(v["runs_net"] >= -5 for v in non_r4["v3"].values()),
            "v3_churn_clear_ge_235": all(v["churn_clear_unseen_pass"] >= 235 for v in non_r4["v3_mech"].values()),
            "curated_mean_ge_0": sum(v["runs_net"] for v in non_r4["curated"].values()) / n_s >= 0,
            "gc_within_guard": all(v["mean"] >= 0.909 - 0.015 and v["tool_use"] >= 0.897 - 0.020 for v in non_r4["gc"].values()),
            "compile_clean": all(v["valid"] == 1.0 and v["invalid"] == 0 and v["solved"] >= 119 for v in non_r4["compile"].values()),
        }

    bar1_binding_r4_pass = all(bar1_binding_gates.values())
    bar1_e78_r4_pass = all(bar1_e78_gates.values())
    non_r4_pass = all(non_r4_gates.values()) if non_r4_gates else None
    return {
        "verdicts": {
            "bar1_binding": {
                "r4_pass": bar1_binding_r4_pass,
                "tier1_all_pass": bar1_binding_r4_pass and bool(non_r4_pass),
                "gates": bar1_binding_gates,
            },
            "bar1_as_filed_e78": {
                "r4_pass": bar1_e78_r4_pass,
                "tier1_all_pass": bar1_e78_r4_pass and bool(non_r4_pass),
                "gates": bar1_e78_gates,
            },
        },
        "bar1_peer_288_all": r4_all,
        "bar1_peer_288_e59_excl": r4_e59,
        "bar1_r4_pass_binding": bar1_binding_r4_pass,
        "bar1_r4_pass_e78": bar1_e78_r4_pass,
        "bar2_peer_crossed_panel": bar2,
        "old_r2a_descriptive_ss012": old_r2a,
        "non_r4_seeds_present": non_r4_seeds,
        "non_r4": non_r4 if non_r4_seeds else None,
        "non_r4_gates": non_r4_gates,
        "tier1_all_pass_binding": bar1_binding_r4_pass and bool(non_r4_pass),
    }


def self_test() -> None:
    """CPU-only self-test covering BOTH trajectory loading (H9 fixture) AND Peer paired.json schema."""
    import tempfile
    assert abs(peer_frozen_crossed_sd(6, 1332) - 60.72693966774634) < 1e-9
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for ss in (1, 2):
            d = td_p / f"r4_ss{ss}"
            d.mkdir()
            rel = f"results/bakeoff/Qwen-Qwen3.8-27B/brier-anchor-4-r4cal-child/r4/ss{ss}/r4__Qwen-Qwen3.8-27B__seed0.trajectories.jsonl"
            raw = subprocess.check_output(["git", "-C", str(WT), "show", f"f0b095e2e:{rel}"], text=True)
            (d / "r4__Qwen-Qwen3.8-27B__seed0.trajectories.jsonl").write_text(raw)
        res = score_arm(
            {42: Path("<scratch>/reads"), 43: Path("<scratch>/reads")},
            td_p,
            sessions=[1, 2],
            seeds_full=[42, 43],
            n_boot=2000,
        )
        b1 = res["bar1_peer_288_all"]
        b2 = res["bar2_peer_crossed_panel"]
        assert b1["grand_mean_per_sess"] == 4.25, b1
        assert res["bar1_peer_288_e59_excl"]["excluded_runs_per_seed"] == 8
        assert b2["per_seed"]["42"]["total_net"] == 7 and b2["per_seed"]["43"]["total_net"] == 10

        # Also test Peer paired.json parser round-trip on synthetic 288-row paired.json
        pub = json.loads((WT / "<test bank manifest>").read_text())
        _, amb_map = load_manifest_meta()
        p_file = td_p / "paired.json"
        p_file.write_text(json.dumps({
            "schema": 1, "model": "test", "sampling_seed": 3,
            "items": [{"id": it["id"], "family": it["family_id"], "worlds": it["unseen_seeds"], "passed": [True, True, False, True]} for it in pub["items"]]
        }))
        rm = load_run_map(p_file, amb_map)
        assert len(rm) == 1152 and sum(v[0] for v in rm.values()) == 288 * 3
        assert list(res["verdicts"].keys()) == ["bar1_binding", "bar1_as_filed_e78"]
        assert b1["prompt_boot_p025_binding"] <= b1["prompt_boot_lb95_e78"]
        print("SCORE_R2 DUAL-BAR + BINDING/E78 SELF-TEST PASS:", {
            "bar1_binding_r4_pass": res["verdicts"]["bar1_binding"]["r4_pass"],
            "bar1_e78_r4_pass": res["verdicts"]["bar1_as_filed_e78"]["r4_pass"],
            "bar1_mean": b1["grand_mean_per_sess"],
            "bar1_p_conserv_tr37": b1["p_conserv_tr37"],
            "bar1_boot_p025": b1["prompt_boot_p025_binding"],
            "bar1_boot_p050": b1["prompt_boot_lb95_e78"],
            "bar2_frozen_sd_1332x6": round(peer_frozen_crossed_sd(6, 1332), 4),
            "paired_json_runs": len(rm),
        })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--panel-arm", help="Lowercase Peer panel arm name (h9, r2a..r2g) under R2-PANEL-1209")
    ap.add_argument("--panel-root", type=Path, default=PEER_PANEL_ROOT)
    ap.add_argument("--guards-root", type=Path, default=None, help="Optional dir containing s42/s43/s44 non-r4 guard reads")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--seeds-full", default="42,43")
    ap.add_argument("--sessions", default="3,4,5,6,7,8")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.panel_arm:
        raise SystemExit("require --panel-arm <h9|r2a..r2g> (or --self-test)")
    seeds = [int(x) for x in args.seeds.split(",")]
    seeds_full = [int(x) for x in args.seeds_full.split(",")]
    sessions = [int(x) for x in args.sessions.split(",")]
    seed_dirs = {sd: args.panel_root / f"{args.panel_arm}-s{sd}" for sd in seeds}
    guard_dirs = {sd: args.guards_root / f"s{sd}/guards" for sd in seeds} if args.guards_root else None
    res = score_arm(seed_dirs, args.panel_root / "ba4", sessions=sessions, seeds_full=seeds_full, guard_dirs=guard_dirs)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
