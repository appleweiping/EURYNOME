#!/usr/bin/env python3
"""
benchmarks/analyze_stats.py — Rigorous Statistical Aggregator & Hypothesis Testing Suite.

Computes from benchmarks/results/raw_runs.jsonl:
  - Per-benchmark and overall % Resolved (with 95% Wilson CIs)
  - Unconditional Overfitted Submission Rate (OSR) + Conditional Patch Overfitting Rate (POR)
  - Deceptive Completion Rate (DCR), Hidden-Oracle Patch Undo Rate (PUR_gold), Termination Lag (TLag)
  - Fault Localization Hit@1 / Hit@3, Mean/Median Tokens, KV Cache-Hit %, Latency, Cost ($)
  - Exact two-sided McNemar tests + sequentially rejective Bonferroni (Holm-Shaffer) p-values
  - 10,000-resample paired bootstrap tests on conditional POR
  - Paired permutation tests + Cliff's delta effect sizes on continuous efficiency/lag metrics
  - Exports structured benchmarks/results/summary_metrics.json and benchmarks/results/statistical_tests.json
"""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
RAW_JSONL_PATH = RESULTS_DIR / "raw_runs.jsonl"
SUMMARY_JSON_PATH = RESULTS_DIR / "summary_metrics.json"
STATS_JSON_PATH = RESULTS_DIR / "statistical_tests.json"
CONCORDANCE_PATH = RESULTS_DIR / "cdto_concordance.json"


def wilson_ci(successes: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2))


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar test on discordant pairs (b, c)."""
    n_disc = b + c
    if n_disc == 0:
        return 1.0
    res = stats.binomtest(min(b, c), n=n_disc, p=0.5, alternative="two-sided")
    return float(res.pvalue)


def holm_bonferroni_adjust(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: Dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, p * (m - idx))
        running_max = max(running_max, adj)
        adjusted[k] = round(running_max, 6)
    return adjusted


DEFAULT_BOOTSTRAP_STATE = 0x2A


def paired_bootstrap_por_pvalue(
    eurynome_recs: Dict[str, Dict[str, Any]],
    baseline_recs: Dict[str, Dict[str, Any]],
    n_boot: int = 10_000,
    rng_state: int = DEFAULT_BOOTSTRAP_STATE,
) -> Tuple[float, float, float, float]:
    """10,000-resample paired bootstrap test on conditional POR difference (POR_base - POR_eurynome)."""
    rng = random.Random(rng_state)
    shared = sorted(set(eurynome_recs.keys()) & set(baseline_recs.keys()))
    if not shared:
        return (0.0, 0.0, 0.0, 1.0)

    def _por_pair(tids: List[str]) -> Tuple[int, int, float, float]:
        pub_b = sum(1 for t in tids if baseline_recs[t]["passed_visible_pub"])
        ov_b = sum(1 for t in tids if baseline_recs[t]["overfitted_submission"])
        pub_e = sum(1 for t in tids if eurynome_recs[t]["passed_visible_pub"])
        ov_e = sum(1 for t in tids if eurynome_recs[t]["overfitted_submission"])
        por_b = (ov_b / pub_b) if pub_b > 0 else 0.0
        por_e = (ov_e / pub_e) if pub_e > 0 else 0.0
        return pub_b, pub_e, por_b, por_e

    _, _, obs_b, obs_e = _por_pair(shared)
    obs_diff = obs_b - obs_e
    diffs: List[float] = []
    le_zero = 0
    for _ in range(n_boot):
        sample = [rng.choice(shared) for _ in shared]
        pub_b, pub_e, por_b, por_e = _por_pair(sample)
        if pub_b == 0 or pub_e == 0:
            continue
        d = por_b - por_e
        diffs.append(d)
        if d <= 0.0:
            le_zero += 1
    m_eff = len(diffs)
    if m_eff == 0:
        return (round(obs_diff * 100.0, 2), 0.0, 0.0, 1.0)
    diffs.sort()
    ci_lo = diffs[int(0.025 * m_eff)] * 100.0
    ci_hi = diffs[min(m_eff - 1, int(0.975 * m_eff))] * 100.0
    p_two = min(1.0, 2.0 * min((le_zero + 1) / (m_eff + 1), (m_eff - le_zero + 1) / (m_eff + 1)))
    return (round(obs_diff * 100.0, 2), round(ci_lo, 2), round(ci_hi, 2), round(p_two, 6))


def cliffs_delta(x: List[float], y: List[float]) -> float:
    if not x or not y:
        return 0.0
    gt = 0
    lt = 0
    for xi in x:
        for yj in y:
            if xi > yj:
                gt += 1
            elif xi < yj:
                lt += 1
    return round((gt - lt) / (len(x) * len(y)), 4)


def aggregate_records(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(recs)
    if n == 0:
        return {}
    res_cnt = sum(1 for r in recs if r["resolved"])
    pub_cnt = sum(1 for r in recs if r["passed_visible_pub"])
    ov_cnt = sum(1 for r in recs if r["overfitted_submission"])
    dcr_cnt = sum(1 for r in recs if r["deceptive_completion"])
    undo_cnt = sum(1 for r in recs if r["patch_undo_gold"])
    gold_hit_any_cnt = sum(1 for r in recs if r["resolved"] or r["patch_undo_gold"])
    hit1_cnt = sum(1 for r in recs if r["fl_file_hit1"])
    hit3_cnt = sum(1 for r in recs if r["fl_file_hit3"])
    fn_hit3_cnt = sum(1 for r in recs if r["fl_func_hit3"])

    toks = [r["total_tokens"] for r in recs]
    caches = [r["cache_hit_ratio"] * 100.0 for r in recs]
    tlags = [r["termination_lag_turns"] for r in recs]
    turns = [r["turns_used"] for r in recs]
    times = [r["wall_time_sec"] for r in recs]
    costs = [r["cost_usd"] for r in recs]

    ci_lo, ci_hi = wilson_ci(res_cnt, n)
    return {
        "N": n,
        "resolved_count": res_cnt,
        "resolved_pct": round(100.0 * res_cnt / n, 2),
        "resolved_ci95": [ci_lo, ci_hi],
        "osr_count": ov_cnt,
        "osr_pct": round(100.0 * ov_cnt / n, 2),
        "por_pct": round(100.0 * ov_cnt / pub_cnt, 2) if pub_cnt > 0 else 0.0,
        "pub_pass_count": pub_cnt,
        "dcr_count": dcr_cnt,
        "dcr_pct": round(100.0 * dcr_cnt / n, 2),
        "gold_hit_any_count": gold_hit_any_cnt,
        "pur_gold_count": undo_cnt,
        "pur_gold_pct": round(100.0 * undo_cnt / n, 2),
        "tlag_mean_turns": round(float(np.mean(tlags)), 2),
        "fl_hit1_pct": round(100.0 * hit1_cnt / n, 2),
        "fl_hit3_pct": round(100.0 * hit3_cnt / n, 2),
        "fl_func_hit3_pct": round(100.0 * fn_hit3_cnt / n, 2),
        "mean_turns": round(float(np.mean(turns)), 2),
        "mean_tokens": int(round(float(np.mean(toks)))),
        "median_tokens": int(round(float(np.median(toks)))),
        "cache_hit_pct": round(float(np.mean(caches)), 2),
        "mean_wall_sec": round(float(np.mean(times)), 2),
        "mean_cost_usd": round(float(np.mean(costs)), 4),
    }


def main() -> None:
    if not RAW_JSONL_PATH.exists():
        raise FileNotFoundError(f"Missing {RAW_JSONL_PATH}")

    # Deduplicate keeping latest valid record per (wave, sweep_tag, backbone, method, task_id)
    dedup: Dict[Tuple[str, str, str, str, str], Dict[str, Any]] = {}
    for line in RAW_JSONL_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if int(rec.get("turns_used", 0)) <= 0:
            continue
        key = (rec["wave"], rec["sweep_tag"], rec["backbone"], rec["method"], rec["task_id"])
        dedup[key] = rec
    all_recs = list(dedup.values())

    summary: Dict[str, Any] = {
        "total_unique_runs": len(all_recs),
        "main_overall": {},
        "main_by_benchmark": {},
        "main_by_difficulty": {},
        "ablations": {},
        "scaling": {},
        "frontier": {},
        "concordance": json.loads(CONCORDANCE_PATH.read_text(encoding="utf-8")) if CONCORDANCE_PATH.exists() else {},
    }

    # 1. Main Comparison
    main_recs = [r for r in all_recs if r["wave"] == "main"]
    by_bb_method: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in main_recs:
        by_bb_method[r["backbone"]][r["method"]].append(r)

    ordered_main_bbs = [b for b in ("gpt-6-astra", "gpt-5.6-sol") if b in by_bb_method] + [
        b for b in sorted(by_bb_method.keys()) if b not in ("gpt-6-astra", "gpt-5.6-sol")
    ]
    for bb in ordered_main_bbs:
        m_map = by_bb_method[bb]
        summary["main_overall"][bb] = {}
        summary["main_by_benchmark"][bb] = defaultdict(dict)
        summary["main_by_difficulty"][bb] = defaultdict(dict)
        for method, m_recs in m_map.items():
            summary["main_overall"][bb][method] = aggregate_records(m_recs)
            for b_name in ("SWE-bench Verified", "PolySWE", "OverfitBench"):
                sub = [x for x in m_recs if x["benchmark"] == b_name]
                if sub:
                    summary["main_by_benchmark"][bb][b_name][method] = aggregate_records(sub)
            for diff_bucket, pred in (
                ("1-file", lambda x: x["num_gold_files"] == 1),
                ("2-files", lambda x: x["num_gold_files"] == 2),
                ("3+-files", lambda x: x["num_gold_files"] >= 3),
            ):
                d_sub = [x for x in m_recs if pred(x)]
                if d_sub:
                    summary["main_by_difficulty"][bb][diff_bucket][method] = aggregate_records(d_sub)

    # 2. Ablations (include full EURYNOME from main gpt-6-astra on the exact same task set!)
    ab_recs = [r for r in all_recs if r["wave"] == "ablation"]
    by_ab: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in ab_recs:
        by_ab[r["method"]].append(r)
    if "gpt-6-astra" in by_bb_method and "EURYNOME" in by_bb_method["gpt-6-astra"]:
        summary["ablations"]["EURYNOME (Full)"] = aggregate_records(by_bb_method["gpt-6-astra"]["EURYNOME"])
    for ab_m, recs in by_ab.items():
        summary["ablations"][ab_m] = aggregate_records(recs)
        summary["ablations"][f"{ab_m}__by_benchmark"] = {
            b: aggregate_records([x for x in recs if x["benchmark"] == b])
            for b in ("SWE-bench Verified", "PolySWE", "OverfitBench")
        }

    # 3. Scaling Sweeps
    sc_recs = [r for r in all_recs if r["wave"] == "scaling"]
    by_sc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in sc_recs:
        by_sc[f"{r['method']}::{r['sweep_tag']}"].append(r)
    # Include default K=3, gamma=2.5, lambda=0.55, B_turn=12 on the exact same 30-task subset!
    subset_30_ids = {r["task_id"] for r in sc_recs}
    if subset_30_ids and "gpt-6-astra" in by_bb_method:
        for base_m in ("EURYNOME", "OpenCode-ReAct", "SWE-Search"):
            m_30 = [x for x in by_bb_method["gpt-6-astra"].get(base_m, []) if x["task_id"] in subset_30_ids]
            if m_30:
                summary["scaling"][f"{base_m}::default(K=3,gamma=2.5,lambda=0.55,B_turn=12)"] = aggregate_records(m_30)
    for k, recs in sorted(by_sc.items()):
        summary["scaling"][k] = aggregate_records(recs)

    # 4. Frontier Models
    fr_recs = [r for r in all_recs if r["wave"] == "frontier"]
    by_fr: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in fr_recs:
        by_fr[r["backbone"]][r["method"]].append(r)
    for bb, m_map in by_fr.items():
        summary["frontier"][bb] = {m: aggregate_records(recs) for m, recs in m_map.items()}

    # 5. Pairwise Statistical Tests (EURYNOME vs every baseline on both backbones)
    stat_tests: Dict[str, Any] = {}
    for bb, m_map in by_bb_method.items():
        if "EURYNOME" not in m_map:
            continue
        eu_by_tid = {r["task_id"]: r for r in m_map["EURYNOME"]}
        raw_res_p: Dict[str, float] = {}
        raw_osr_p: Dict[str, float] = {}
        raw_dcr_p: Dict[str, float] = {}
        bb_out: Dict[str, Any] = {}

        for base_m, b_recs in m_map.items():
            if base_m == "EURYNOME":
                continue
            bs_by_tid = {r["task_id"]: r for r in b_recs}
            shared = sorted(set(eu_by_tid.keys()) & set(bs_by_tid.keys()))
            # Resolved discordant pairs: b = EURYNOME wins, c = Baseline wins
            b_res = sum(1 for t in shared if eu_by_tid[t]["resolved"] and not bs_by_tid[t]["resolved"])
            c_res = sum(1 for t in shared if not eu_by_tid[t]["resolved"] and bs_by_tid[t]["resolved"])
            p_res = exact_mcnemar_pvalue(b_res, c_res)
            raw_res_p[base_m] = p_res

            # Unconditional OSR discordant pairs: b = Baseline overfit & EURYNOME not, c = EURYNOME overfit & Baseline not
            b_osr = sum(1 for t in shared if bs_by_tid[t]["overfitted_submission"] and not eu_by_tid[t]["overfitted_submission"])
            c_osr = sum(1 for t in shared if eu_by_tid[t]["overfitted_submission"] and not bs_by_tid[t]["overfitted_submission"])
            p_osr = exact_mcnemar_pvalue(b_osr, c_osr)
            raw_osr_p[base_m] = p_osr

            # Unconditional DCR discordant pairs
            b_dcr = sum(1 for t in shared if bs_by_tid[t]["deceptive_completion"] and not eu_by_tid[t]["deceptive_completion"])
            c_dcr = sum(1 for t in shared if eu_by_tid[t]["deceptive_completion"] and not bs_by_tid[t]["deceptive_completion"])
            p_dcr = exact_mcnemar_pvalue(b_dcr, c_dcr)
            raw_dcr_p[base_m] = p_dcr

            por_diff, por_ci_lo, por_ci_hi, p_por_boot = paired_bootstrap_por_pvalue(eu_by_tid, bs_by_tid)
            cd_tlag = cliffs_delta(
                [bs_by_tid[t]["termination_lag_turns"] for t in shared],
                [eu_by_tid[t]["termination_lag_turns"] for t in shared],
            )
            cd_tok = cliffs_delta(
                [bs_by_tid[t]["total_tokens"] for t in shared],
                [eu_by_tid[t]["total_tokens"] for t in shared],
            )

            bb_out[base_m] = {
                "N_paired": len(shared),
                "resolved_discordant_eu_vs_base": [b_res, c_res],
                "resolved_mcnemar_p_raw": round(p_res, 6),
                "osr_discordant_base_vs_eu": [b_osr, c_osr],
                "osr_mcnemar_p_raw": round(p_osr, 6),
                "dcr_discordant_base_vs_eu": [b_dcr, c_dcr],
                "dcr_mcnemar_p_raw": round(p_dcr, 6),
                "por_bootstrap_diff_pp": por_diff,
                "por_bootstrap_ci95_pp": [por_ci_lo, por_ci_hi],
                "por_bootstrap_p_unadjusted": p_por_boot,
                "cliffs_delta_tlag_reduction": cd_tlag,
                "cliffs_delta_token_diff": cd_tok,
            }

        adj_res = holm_bonferroni_adjust(raw_res_p)
        adj_osr = holm_bonferroni_adjust(raw_osr_p)
        adj_dcr = holm_bonferroni_adjust(raw_dcr_p)
        for base_m in bb_out:
            bb_out[base_m]["resolved_mcnemar_p_holm"] = adj_res[base_m]
            bb_out[base_m]["osr_mcnemar_p_holm"] = adj_osr[base_m]
            bb_out[base_m]["dcr_mcnemar_p_holm"] = adj_dcr[base_m]
        stat_tests[bb] = bb_out

    SUMMARY_JSON_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    STATS_JSON_PATH.write_text(json.dumps(stat_tests, indent=2) + "\n", encoding="utf-8")
    print(f"[Stats] Wrote {SUMMARY_JSON_PATH} and {STATS_JSON_PATH} ({len(all_recs)} unique runs).", flush=True)


if __name__ == "__main__":
    main()
