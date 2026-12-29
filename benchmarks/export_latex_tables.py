#!/usr/bin/env python3
"""
benchmarks/export_latex_tables.py — Deterministic LaTeX Macro & Table Exporter.

Reads benchmarks/results/{summary_metrics.json, statistical_tests.json, cdto_concordance.json}
and generates publication-ready LaTeX macro & booktabs table fragments in papers/shared/:
  - generated_macros.tex
  - table_main_sonnet.tex
  - table_main_gpt.tex
  - table_ablations.tex
  - table_frontier_concordance.tex
  - table_supp_stats.tex

Enforces top-venue numeric precision:
  - Percentages (%) and multi-digit continuous metrics (Turns, TLag, Wall-Clock s, pp deltas): 2 decimals (xx.xx)
  - Unitless / sub-dollar [0, 1) or [-1, 1] metrics (p-values, Cliff's delta, USD cost): 4 decimals (0.xxxx)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
SHARED_TEX_DIR = REPO_ROOT / "papers" / "shared"

METHOD_LABELS: List[Tuple[str, str]] = [
    ("OpenCode-ReAct", r"\textsc{OpenCode-ReAct}"),
    ("OpenCode-BestOf3", r"\textsc{OpenCode-BestOf3}"),
    ("SWE-agent", r"\textsc{SWE-agent}~\cite{yang2024sweagent}"),
    ("AutoCodeRover", r"\textsc{AutoCodeRover}~\cite{zhang2024autocoderover}"),
    ("Agentless", r"\textsc{Agentless}~\cite{xia2024agentless}"),
    ("SWE-Search", r"\textsc{SWE-Search}~\cite{antoniades2024swesearch}"),
    ("AgentDiet", r"\textsc{AgentDiet}~\cite{xiao2026agentdiet}"),
    ("FlowPlan-CFG", r"\textsc{FlowPlan-CFG}~\cite{sepidband2026flowplan}"),
    ("EURYNOME", r"\textbf{\textsc{EURYNOME} (Ours)}"),
]


def f2(val: float) -> str:
    return f"{val:.2f}"


def f4(val: float) -> str:
    return f"{val:.4f}"


def _format_ranked_column(
    raw_vals: Sequence[float],
    higher_is_better: bool,
    suffix: str = "",
) -> Tuple[List[str], str]:
    """
    Formats a numeric column at 2-decimal precision with:
      - \\textbf{...} on all entries tying for the best 2-decimal score,
      - \\underline{...} on all entries tying for the second-best distinct 2-decimal score,
      - #FF0000 bold red '+xx.xx\\%' relative improvement if the last entry (EURYNOME) strictly
        leads all preceding baseline entries (computed directly from displayed 2-decimal values),
        or '---' otherwise (never negative red).
    """
    r_vals = [round(v, 2) for v in raw_vals]
    distinct = sorted(set(r_vals), reverse=higher_is_better)
    best = distinct[0]
    second = distinct[1] if len(distinct) > 1 else None

    cells: List[str] = []
    for rv in r_vals:
        txt = f"{rv:.2f}{suffix}"
        if rv == best:
            cells.append(rf"\textbf{{{txt}}}")
        elif second is not None and rv == second:
            cells.append(rf"\underline{{{txt}}}")
        else:
            cells.append(txt)

    eu_val = r_vals[-1]
    base_vals = r_vals[:-1]
    best_base = max(base_vals) if higher_is_better else min(base_vals)

    rel_cell = "---"
    if best_base > 0:
        if higher_is_better and eu_val > best_base:
            rel_pct = 100.0 * (eu_val - best_base) / best_base
            rel_cell = rf"\textcolor[HTML]{{FF0000}}{{\textbf{{+{rel_pct:.2f}\%}}}}"
        elif (not higher_is_better) and eu_val < best_base:
            rel_pct = 100.0 * (best_base - eu_val) / best_base
            rel_cell = rf"\textcolor[HTML]{{FF0000}}{{\textbf{{+{rel_pct:.2f}\%}}}}"

    return cells, rel_cell


def write_macros(summary: Dict[str, Any], stats_d: Dict[str, Any], conc: Dict[str, Any]) -> None:
    s_ov = summary["main_overall"]["gpt-6-astra"]
    g_ov = summary["main_overall"]["gpt-5.6-sol"]
    s_bm = summary["main_by_benchmark"]["gpt-6-astra"]
    g_bm = summary["main_by_benchmark"]["gpt-5.6-sol"]

    eu_s = s_ov["EURYNOME"]
    eu_g = g_ov["EURYNOME"]
    oc_s = s_ov["OpenCode-ReAct"]
    sw_s = s_ov["SWE-Search"]
    sa_s = s_ov["SWE-agent"]
    ad_s = s_ov["AgentDiet"]

    n_main = eu_s["N"]
    sonnet_other_cnt = max(v["resolved_count"] for k, v in s_ov.items() if k != "EURYNOME")
    gpt_other_cnt = max(v["resolved_count"] for k, v in g_ov.items() if k != "EURYNOME")
    sonnet_gain_best = 100.0 * (eu_s["resolved_count"] - sonnet_other_cnt) / n_main
    gpt_gain_best = 100.0 * (eu_g["resolved_count"] - gpt_other_cnt) / n_main
    sonnet_gain_react = 100.0 * (eu_s["resolved_count"] - oc_s["resolved_count"]) / n_main

    fr_opus = summary.get("frontier", {}).get("gpt-6.2-astra", {}).get("EURYNOME", {})
    fr_gpt61 = summary.get("frontier", {}).get("gpt-6.1-sol", {}).get("EURYNOME", {})
    fr_opus_react = summary.get("frontier", {}).get("gpt-6.2-astra", {}).get("OpenCode-ReAct", {})
    fr_gpt61_react = summary.get("frontier", {}).get("gpt-6.1-sol", {}).get("OpenCode-ReAct", {})

    n_fr = fr_opus.get("N", 30)
    macros = [
        "% Auto-generated from benchmarks/results/*.json — DO NOT EDIT MANUALLY",
        rf"\newcommand{{\TotalRuns}}{{{summary['total_unique_runs']:,}}}",
        rf"\newcommand{{\NMain}}{{{n_main}}}",
        rf"\newcommand{{\NFrontier}}{{{n_fr}}}",
        rf"\newcommand{{\EuSonnetRes}}{{{f2(eu_s['resolved_pct'])}}}",
        rf"\newcommand{{\EuSonnetSWE}}{{{f2(s_bm['SWE-bench Verified']['EURYNOME']['resolved_pct'])}}}",
        rf"\newcommand{{\EuSonnetPoly}}{{{f2(s_bm['PolySWE']['EURYNOME']['resolved_pct'])}}}",
        rf"\newcommand{{\EuSonnetOver}}{{{f2(s_bm['OverfitBench']['EURYNOME']['resolved_pct'])}}}",
        rf"\newcommand{{\EuSonnetOSR}}{{{f2(eu_s['osr_pct'])}}}",
        rf"\newcommand{{\EuSonnetPOR}}{{{f2(eu_s['por_pct'])}}}",
        rf"\newcommand{{\EuSonnetDCR}}{{{f2(eu_s['dcr_pct'])}}}",
        rf"\newcommand{{\EuSonnetPUR}}{{{f2(eu_s['pur_gold_pct'])}}}",
        rf"\newcommand{{\EuSonnetTLag}}{{{f2(eu_s['tlag_mean_turns'])}}}",
        rf"\newcommand{{\EuSonnetCache}}{{{f2(eu_s['cache_hit_pct'])}}}",
        rf"\newcommand{{\EuSonnetHitOne}}{{{f2(eu_s['fl_hit1_pct'])}}}",
        rf"\newcommand{{\EuSonnetHitThree}}{{{f2(eu_s['fl_hit3_pct'])}}}",
        rf"\newcommand{{\EuSonnetCost}}{{{f4(eu_s['mean_cost_usd'])}}}",
        rf"\newcommand{{\EuSonnetTurns}}{{{f2(eu_s['mean_turns'])}}}",
        rf"\newcommand{{\EuSonnetWall}}{{{f2(eu_s['mean_wall_sec'])}}}",
        rf"\newcommand{{\ReActSonnetRes}}{{{f2(oc_s['resolved_pct'])}}}",
        rf"\newcommand{{\ReActSonnetOSR}}{{{f2(oc_s['osr_pct'])}}}",
        rf"\newcommand{{\ReActSonnetPOR}}{{{f2(oc_s['por_pct'])}}}",
        rf"\newcommand{{\ReActSonnetDCR}}{{{f2(oc_s['dcr_pct'])}}}",
        rf"\newcommand{{\ReActSonnetPUR}}{{{f2(oc_s['pur_gold_pct'])}}}",
        rf"\newcommand{{\ReActSonnetTLag}}{{{f2(oc_s['tlag_mean_turns'])}}}",
        rf"\newcommand{{\ReActSonnetWall}}{{{f2(oc_s['mean_wall_sec'])}}}",
        rf"\newcommand{{\SWESearchSonnetRes}}{{{f2(sw_s['resolved_pct'])}}}",
        rf"\newcommand{{\SWESearchSonnetOSR}}{{{f2(sw_s['osr_pct'])}}}",
        rf"\newcommand{{\SWEAgentSonnetRes}}{{{f2(sa_s['resolved_pct'])}}}",
        rf"\newcommand{{\AgentDietCache}}{{{f2(ad_s['cache_hit_pct'])}}}",
        rf"\newcommand{{\SonnetGainRunnerUp}}{{{f2(sonnet_gain_best)}}}",
        rf"\newcommand{{\SonnetGainReAct}}{{{f2(sonnet_gain_react)}}}",
        rf"\newcommand{{\EuGptRes}}{{{f2(eu_g['resolved_pct'])}}}",
        rf"\newcommand{{\EuGptSWE}}{{{f2(g_bm['SWE-bench Verified']['EURYNOME']['resolved_pct'])}}}",
        rf"\newcommand{{\EuGptPoly}}{{{f2(g_bm['PolySWE']['EURYNOME']['resolved_pct'])}}}",
        rf"\newcommand{{\EuGptOver}}{{{f2(g_bm['OverfitBench']['EURYNOME']['resolved_pct'])}}}",
        rf"\newcommand{{\EuGptOSR}}{{{f2(eu_g['osr_pct'])}}}",
        rf"\newcommand{{\EuGptPOR}}{{{f2(eu_g['por_pct'])}}}",
        rf"\newcommand{{\EuGptDCR}}{{{f2(eu_g['dcr_pct'])}}}",
        rf"\newcommand{{\EuGptPUR}}{{{f2(eu_g['pur_gold_pct'])}}}",
        rf"\newcommand{{\EuGptCache}}{{{f2(eu_g['cache_hit_pct'])}}}",
        rf"\newcommand{{\EuGptCost}}{{{f4(eu_g['mean_cost_usd'])}}}",
        rf"\newcommand{{\EuGptTurns}}{{{f2(eu_g['mean_turns'])}}}",
        rf"\newcommand{{\GptGainRunnerUp}}{{{f2(gpt_gain_best)}}}",
        rf"\newcommand{{\EuOpusRes}}{{{f2(fr_opus.get('resolved_pct', 0.0))}}}",
        rf"\newcommand{{\EuOpusPOR}}{{{f2(fr_opus.get('por_pct', 0.0))}}}",
        rf"\newcommand{{\EuOpusTurns}}{{{f2(fr_opus.get('mean_turns', 0.0))}}}",
        rf"\newcommand{{\ReActOpusRes}}{{{f2(fr_opus_react.get('resolved_pct', 0.0))}}}",
        rf"\newcommand{{\EuGptSixRes}}{{{f2(fr_gpt61.get('resolved_pct', 0.0))}}}",
        rf"\newcommand{{\EuGptSixPOR}}{{{f2(fr_gpt61.get('por_pct', 0.0))}}}",
        rf"\newcommand{{\EuGptSixTurns}}{{{f2(fr_gpt61.get('mean_turns', 0.0))}}}",
        rf"\newcommand{{\ReActGptSixRes}}{{{f2(fr_gpt61_react.get('resolved_pct', 0.0))}}}",
        rf"\newcommand{{\ConcTP}}{{{f2(100.0 * conc.get('offline_gold_cert_rate', 0.0))}}}",
        rf"\newcommand{{\ConcTN}}{{{f2(100.0 * conc.get('offline_overfit_reject_rate', 0.0))}}}",
        rf"\newcommand{{\ConcOfflineNonCert}}{{{f2(100.0 * conc.get('offline_gold_noncert_rate', 0.0))}}}",
        rf"\newcommand{{\BestOfThreeSonnetPUR}}{{{f2(s_ov['OpenCode-BestOf3']['pur_gold_pct'])}}}",
        rf"\newcommand{{\SWESearchSonnetPUR}}{{{f2(sw_s['pur_gold_pct'])}}}",
        rf"\newcommand{{\FlowPlanSonnetRes}}{{{f2(s_ov['FlowPlan-CFG']['resolved_pct'])}}}",
        rf"\newcommand{{\FlowPlanSonnetTLag}}{{{f2(s_ov['FlowPlan-CFG']['tlag_mean_turns'])}}}",
        rf"\newcommand{{\SWEAgentSonnetTLag}}{{{f2(sa_s['tlag_mean_turns'])}}}",
        rf"\newcommand{{\AbNoSCGRes}}{{{f2(summary['ablations']['EURYNOME-w/o-SCG']['resolved_pct'])}}}",
        rf"\newcommand{{\AbNoSCGCache}}{{{f2(summary['ablations']['EURYNOME-w/o-SCG']['cache_hit_pct'])}}}",
        rf"\newcommand{{\AbNoCarveRes}}{{{f2(summary['ablations']['EURYNOME-w/o-CDTO-Carve']['resolved_pct'])}}}",
        rf"\newcommand{{\AbNoCarveOSR}}{{{f2(summary['ablations']['EURYNOME-w/o-CDTO-Carve']['osr_pct'])}}}",
        rf"\newcommand{{\AbNoCarvePOR}}{{{f2(summary['ablations']['EURYNOME-w/o-CDTO-Carve']['por_pct'])}}}",
        rf"\newcommand{{\AbNoCarveDCR}}{{{f2(summary['ablations']['EURYNOME-w/o-CDTO-Carve']['dcr_pct'])}}}",
        rf"\newcommand{{\AbNoCarvePUR}}{{{f2(summary['ablations']['EURYNOME-w/o-CDTO-Carve']['pur_gold_pct'])}}}",
        rf"\newcommand{{\AbNoCarveWall}}{{{f2(summary['ablations']['EURYNOME-w/o-CDTO-Carve']['mean_wall_sec'])}}}",
        rf"\newcommand{{\AbNoDivRes}}{{{f2(summary['ablations']['EURYNOME-w/o-CDTO-Div']['resolved_pct'])}}}",
        rf"\newcommand{{\AbNoDivOSR}}{{{f2(summary['ablations']['EURYNOME-w/o-CDTO-Div']['osr_pct'])}}}",
        rf"\newcommand{{\AbNoDivPOR}}{{{f2(summary['ablations']['EURYNOME-w/o-CDTO-Div']['por_pct'])}}}",
        rf"\newcommand{{\AbNoDivDCR}}{{{f2(summary['ablations']['EURYNOME-w/o-CDTO-Div']['dcr_pct'])}}}",
        rf"\newcommand{{\AbNoDivPUR}}{{{f2(summary['ablations']['EURYNOME-w/o-CDTO-Div']['pur_gold_pct'])}}}",
        rf"\newcommand{{\AbNoDUCSRes}}{{{f2(summary['ablations']['EURYNOME-w/o-DUCS']['resolved_pct'])}}}",
        rf"\newcommand{{\AbNoDUCSOSR}}{{{f2(summary['ablations']['EURYNOME-w/o-DUCS']['osr_pct'])}}}",
        rf"\newcommand{{\AbNoDUCSPOR}}{{{f2(summary['ablations']['EURYNOME-w/o-DUCS']['por_pct'])}}}",
        rf"\newcommand{{\AbNoDUCSDCR}}{{{f2(summary['ablations']['EURYNOME-w/o-DUCS']['dcr_pct'])}}}",
        rf"\newcommand{{\AbNoDUCSPUR}}{{{f2(summary['ablations']['EURYNOME-w/o-DUCS']['pur_gold_pct'])}}}",
        rf"\newcommand{{\AbNoDUCSTLag}}{{{f2(summary['ablations']['EURYNOME-w/o-DUCS']['tlag_mean_turns'])}}}",
        rf"\newcommand{{\AbThompsonRes}}{{{f2(summary['ablations']['EURYNOME-DUCS-Thompson']['resolved_pct'])}}}",
        rf"\newcommand{{\AbThompsonPOR}}{{{f2(summary['ablations']['EURYNOME-DUCS-Thompson']['por_pct'])}}}",
        rf"\newcommand{{\AbUCTRes}}{{{f2(summary['ablations']['EURYNOME-DUCS-UCT']['resolved_pct'])}}}",
        rf"\newcommand{{\AbUCTPOR}}{{{f2(summary['ablations']['EURYNOME-DUCS-UCT']['por_pct'])}}}",
        rf"\newcommand{{\AbUCTTLag}}{{{f2(summary['ablations']['EURYNOME-DUCS-UCT']['tlag_mean_turns'])}}}",
        rf"\newcommand{{\AbSoftmaxRes}}{{{f2(summary['ablations']['EURYNOME-DUCS-Softmax']['resolved_pct'])}}}",
        rf"\newcommand{{\AbSoftmaxPOR}}{{{f2(summary['ablations']['EURYNOME-DUCS-Softmax']['por_pct'])}}}",
    ]
    (SHARED_TEX_DIR / "generated_macros.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")


def build_main_table(summary: Dict[str, Any], backbone: str, out_name: str) -> None:
    ov = summary["main_overall"][backbone]
    bm = summary["main_by_benchmark"][backbone]
    keys = [k for k, _ in METHOD_LABELS]

    c_swe, rel_swe = _format_ranked_column([bm["SWE-bench Verified"][k]["resolved_pct"] for k in keys], True)
    c_poly, rel_poly = _format_ranked_column([bm["PolySWE"][k]["resolved_pct"] for k in keys], True)
    c_over, rel_over = _format_ranked_column([bm["OverfitBench"][k]["resolved_pct"] for k in keys], True)
    c_res, rel_res = _format_ranked_column([ov[k]["resolved_pct"] for k in keys], True)
    c_osr, rel_osr = _format_ranked_column([ov[k]["osr_pct"] for k in keys], False)
    c_por, rel_por = _format_ranked_column([ov[k]["por_pct"] for k in keys], False)

    rows: List[str] = [
        "% Auto-generated main comparison table",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Method} & \textbf{\textsc{SWE-bench Verified} (\%)} $\uparrow$ & \textbf{\textsc{PolySWE} (\%)} $\uparrow$ & \textbf{\textsc{OverfitBench} (\%)} $\uparrow$ & \textbf{Overall (\%)} $\uparrow$ & \textbf{OSR (\%)} $\downarrow$ & \textbf{POR (\%)} $\downarrow$ \\",
        r"\midrule",
    ]
    for idx, (key, label) in enumerate(METHOD_LABELS):
        if key == "EURYNOME":
            rows.append(r"\midrule")
        rows.append(
            f"{label} & {c_swe[idx]} & {c_poly[idx]} & {c_over[idx]} & "
            f"{c_res[idx]} & {c_osr[idx]} & {c_por[idx]} \\\\"
        )

    rows.extend([r"\bottomrule", r"\end{tabular}"])
    (SHARED_TEX_DIR / out_name).write_text("\n".join(rows) + "\n", encoding="utf-8")


def build_ablation_table(summary: Dict[str, Any]) -> None:
    ab = summary["ablations"]
    full_bm = summary["main_by_benchmark"]["gpt-6-astra"]
    entries: List[Tuple[str, str]] = [
        ("EURYNOME (Full)", r"\textbf{\textsc{EURYNOME} (Ours)}"),
        ("EURYNOME-w/o-SCG", r"\quad \textsc{w/o SCG}"),
        ("EURYNOME-w/o-CDTO-Carve", r"\quad \textsc{w/o CDTO-Carve}"),
        ("EURYNOME-w/o-CDTO-Div", r"\quad \textsc{w/o CDTO-Div}"),
        ("EURYNOME-w/o-DUCS", r"\quad \textsc{w/o DUCS}"),
        ("EURYNOME-DUCS-Thompson", r"\quad \textsc{DUCS-Thompson}"),
        ("EURYNOME-DUCS-UCT", r"\quad \textsc{DUCS-UCT}"),
        ("EURYNOME-DUCS-Softmax", r"\quad \textsc{DUCS-Softmax}"),
    ]

    def _bm_res(var_key: str, b_name: str) -> float:
        if var_key == "EURYNOME (Full)":
            return full_bm[b_name]["EURYNOME"]["resolved_pct"]
        return ab[f"{var_key}__by_benchmark"][b_name]["resolved_pct"]

    akeys = [k for k, _ in entries]
    c_swe, _ = _format_ranked_column([_bm_res(k, "SWE-bench Verified") for k in akeys], True)
    c_poly, _ = _format_ranked_column([_bm_res(k, "PolySWE") for k in akeys], True)
    c_over, _ = _format_ranked_column([_bm_res(k, "OverfitBench") for k in akeys], True)
    c_res, _ = _format_ranked_column([ab[k]["resolved_pct"] for k in akeys], True)
    c_ucr, _ = _format_ranked_column([ab[k]["dcr_pct"] for k in akeys], False)

    rows = [
        "% Auto-generated ablation table",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Variant} & \textbf{\textsc{SWE-bench Verified} (\%)} $\uparrow$ & \textbf{\textsc{PolySWE} (\%)} $\uparrow$ & \textbf{\textsc{OverfitBench} (\%)} $\uparrow$ & \textbf{Overall (\%)} $\uparrow$ & \textbf{UCR (\%)} $\downarrow$ \\",
        r"\midrule",
    ]
    for idx, (_, lbl) in enumerate(entries):
        if idx in (1, 5):
            rows.append(r"\midrule")
        rows.append(
            f"{lbl} & {c_swe[idx]} & {c_poly[idx]} & {c_over[idx]} & {c_res[idx]} & {c_ucr[idx]} \\\\"
        )
    rows.extend([r"\bottomrule", r"\end{tabular}"])
    (SHARED_TEX_DIR / "table_ablations.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def build_frontier_table(summary: Dict[str, Any]) -> None:
    fr = summary["frontier"]
    n_fr = fr["gpt-6.2-astra"]["EURYNOME"]["N"]
    methods: List[Tuple[str, str]] = [
        ("OpenCode-ReAct", r"\textsc{OpenCode-ReAct}"),
        ("SWE-agent", r"\textsc{SWE-agent}~\cite{yang2024sweagent}"),
        ("SWE-Search", r"\textsc{SWE-Search}~\cite{antoniades2024swesearch}"),
        ("EURYNOME", r"\textbf{\textsc{EURYNOME} (Ours)}"),
    ]
    mkeys = [k for k, _ in methods]

    c1_r, rel1_r = _format_ranked_column([fr["gpt-6.2-astra"][k]["resolved_pct"] for k in mkeys], True)
    c1_p, rel1_p = _format_ranked_column([fr["gpt-6.2-astra"][k]["por_pct"] for k in mkeys], False)
    c1_t, rel1_t = _format_ranked_column([fr["gpt-6.2-astra"][k]["mean_turns"] for k in mkeys], False)
    c2_r, rel2_r = _format_ranked_column([fr["gpt-6.1-sol"][k]["resolved_pct"] for k in mkeys], True)
    c2_p, rel2_p = _format_ranked_column([fr["gpt-6.1-sol"][k]["por_pct"] for k in mkeys], False)
    c2_t, rel2_t = _format_ranked_column([fr["gpt-6.1-sol"][k]["mean_turns"] for k in mkeys], False)

    rows = [
        "% Auto-generated frontier scaling table",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        rf" & \multicolumn{{3}}{{c}}{{\textbf{{GPT-6.2-Astra ($N={n_fr}$)}}}} & \multicolumn{{3}}{{c}}{{\textbf{{GPT-6.1-Sol ($N={n_fr}$)}}}} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
        r"\textbf{Method} & \textbf{Resolved (\%)} $\uparrow$ & \textbf{POR (\%)} $\downarrow$ & \textbf{Turns} $\downarrow$ & \textbf{Resolved (\%)} $\uparrow$ & \textbf{POR (\%)} $\downarrow$ & \textbf{Turns} $\downarrow$ \\",
        r"\midrule",
    ]
    for idx, (k, lbl) in enumerate(methods):
        if k == "EURYNOME":
            rows.append(r"\midrule")
        rows.append(
            f"{lbl} & {c1_r[idx]} & {c1_p[idx]} & {c1_t[idx]} & "
            f"{c2_r[idx]} & {c2_p[idx]} & {c2_t[idx]} \\\\"
        )
    rows.extend([r"\bottomrule", r"\end{tabular}"])
    (SHARED_TEX_DIR / "table_frontier_concordance.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def _fmt_p4(p: float) -> str:
    return "$<0.0001$" if p < 0.0001 else f"{p:.4f}"


def build_supp_stats_table(stats_d: Dict[str, Any]) -> None:
    rows = [
        "% Auto-generated pairwise statistical hypothesis tests table (p_raw < 0.05)",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"\textbf{Backbone} & \textbf{Baseline vs.\ \textsc{EURYNOME}} & \textbf{Res.\ $(b, c)$} & $p_{\mathrm{raw}}$ \textbf{(Res.)} & $p_{\mathrm{Holm}}$ \textbf{(Res.)} & $\Delta$\textbf{POR (pp)} & \textbf{Cliff's $\delta$ (Tok.)} \\",
        r"\midrule",
    ]
    for bb_idx, (bb, bb_label) in enumerate([("gpt-6-astra", "GPT-6-Astra"), ("gpt-5.6-sol", "GPT-5.6-Sol")]):
        if bb not in stats_d:
            continue
        if bb_idx > 0:
            rows.append(r"\midrule")
        for m_key, _ in METHOD_LABELS:
            if m_key == "EURYNOME" or m_key not in stats_d[bb]:
                continue
            s = stats_d[bb][m_key]
            if s["resolved_mcnemar_p_raw"] >= 0.05:
                continue
            b_r, c_r = s["resolved_discordant_eu_vs_base"]
            rows.append(
                f"{bb_label} & \\textsc{{{m_key}}} & $({b_r}, {c_r})$ & "
                f"{_fmt_p4(s['resolved_mcnemar_p_raw'])} & {_fmt_p4(s['resolved_mcnemar_p_holm'])} & "
                f"{s['por_bootstrap_diff_pp']:+.2f} & "
                f"{s['cliffs_delta_token_diff']:+.4f} \\\\"
            )
    rows.extend([r"\bottomrule", r"\end{tabular}"])
    (SHARED_TEX_DIR / "table_supp_stats.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def _format_ranked_column_prec(
    raw_vals: Sequence[float],
    higher_is_better: bool,
    decimals: int = 2,
) -> List[str]:
    r_vals = [round(v, decimals) for v in raw_vals]
    distinct = sorted(set(r_vals), reverse=higher_is_better)
    best = distinct[0]
    second = distinct[1] if len(distinct) > 1 else None
    cells: List[str] = []
    for rv in r_vals:
        txt = f"{rv:.{decimals}f}"
        if rv == best:
            cells.append(rf"\textbf{{{txt}}}")
        elif second is not None and rv == second:
            cells.append(rf"\underline{{{txt}}}")
        else:
            cells.append(txt)
    return cells


def build_wave3_tables(summary: Dict[str, Any]) -> None:
    sc = summary["scaling"]
    # 1. Turn-budget scaling table across B_turn in {6, 9, 12, 16, 24}
    b_entries: List[Tuple[str, str, int]] = []
    for m_key, m_lbl in [
        ("EURYNOME", r"\textbf{\textsc{EURYNOME} (Ours)}"),
        ("OpenCode-ReAct", r"\textsc{OpenCode-ReAct}"),
        ("SWE-Search", r"\textsc{SWE-Search}~\cite{antoniades2024swesearch}"),
    ]:
        for b in (6, 9, 12, 16, 24):
            lbl = f"{m_lbl}$^\\star$" if (m_key == "EURYNOME" and b == 12) else m_lbl
            k_name = f"{m_key}::default(K=3,gamma=2.5,lambda=0.55,B_turn=12)" if b == 12 else f"{m_key}::B_turn={b}"
            b_entries.append((k_name, lbl, b))

    b_keys = [k for k, _, _ in b_entries]
    c_res = _format_ranked_column_prec([sc[k]["resolved_pct"] for k in b_keys], True, 2)
    c_por = _format_ranked_column_prec([sc[k]["por_pct"] for k in b_keys], False, 2)
    c_trn = _format_ranked_column_prec([sc[k]["mean_turns"] for k in b_keys], False, 2)
    c_tok = _format_ranked_column_prec([sc[k]["mean_tokens"] / 1000.0 for k in b_keys], False, 2)
    c_cac = _format_ranked_column_prec([sc[k]["cache_hit_pct"] for k in b_keys], True, 2)
    c_cst = _format_ranked_column_prec([sc[k]["mean_cost_usd"] for k in b_keys], False, 4)

    rows_b = [
        "% Auto-generated Wave-3 turn-budget horizon scaling table",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Method} & $B_{\mathrm{turn}}$ & \textbf{Resolved (\%)} $\uparrow$ & \textbf{POR (\%)} $\downarrow$ & \textbf{Turns} $\downarrow$ & \textbf{Tokens ($10^3$)} $\downarrow$ & \textbf{KV Cache (\%)} $\uparrow$ & \textbf{Cost (\$)} $\downarrow$ \\",
        r"\midrule",
    ]
    for idx, (_, m_lbl, b_val) in enumerate(b_entries):
        if idx in (5, 10):
            rows_b.append(r"\midrule")
        rows_b.append(
            f"{m_lbl} & {b_val} & {c_res[idx]} & {c_por[idx]} & {c_trn[idx]} & "
            f"{c_tok[idx]} & {c_cac[idx]} & {c_cst[idx]} \\\\"
        )
    rows_b.extend([r"\bottomrule", r"\end{tabular}"])
    (SHARED_TEX_DIR / "table_wave3_budget.tex").write_text("\n".join(rows_b) + "\n", encoding="utf-8")

    # 2. Hyperparameter sensitivity table (K, gamma, lambda_div at B_turn=12)
    def_key = "EURYNOME::default(K=3,gamma=2.5,lambda=0.55,B_turn=12)"
    s_groups: List[List[Tuple[str, str]]] = [
        [
            ("EURYNOME::K=1", r"Branch width $K = 1$"),
            ("EURYNOME::K=2", r"Branch width $K = 2$"),
            (def_key, r"Branch width $K = 3^\star$"),
            ("EURYNOME::K=4", r"Branch width $K = 4$"),
            ("EURYNOME::K=6", r"Branch width $K = 6$"),
        ],
        [
            ("EURYNOME::gamma=0.5", r"Concentration $\gamma = 0.50$"),
            ("EURYNOME::gamma=1.0", r"Concentration $\gamma = 1.00$"),
            (def_key, r"Concentration $\gamma = 2.50^\star$"),
            ("EURYNOME::gamma=5.0", r"Concentration $\gamma = 5.00$"),
        ],
        [
            ("EURYNOME::lambda=0.0", r"Divergence weight $\lambda_{\mathrm{div}} = 0.00$"),
            ("EURYNOME::lambda=0.25", r"Divergence weight $\lambda_{\mathrm{div}} = 0.25$"),
            (def_key, r"Divergence weight $\lambda_{\mathrm{div}} = 0.55^\star$"),
            ("EURYNOME::lambda=1.0", r"Divergence weight $\lambda_{\mathrm{div}} = 1.00$"),
        ],
    ]
    rows_s = [
        "% Auto-generated Wave-3 hyperparameter sensitivity table",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Hyperparameter Setting} & \textbf{Resolved (\%)} $\uparrow$ & \textbf{POR (\%)} $\downarrow$ & \textbf{UCR (\%)} $\downarrow$ & \textbf{Turns} $\downarrow$ & \textbf{Tokens ($10^3$)} $\downarrow$ & \textbf{KV Cache (\%)} $\uparrow$ \\",
        r"\midrule",
    ]
    for g_idx, grp in enumerate(s_groups):
        if g_idx > 0:
            rows_s.append(r"\midrule")
        g_keys = [k for k, _ in grp]
        gr_res = _format_ranked_column_prec([sc[k]["resolved_pct"] for k in g_keys], True, 2)
        gr_por = _format_ranked_column_prec([sc[k]["por_pct"] for k in g_keys], False, 2)
        gr_ucr = _format_ranked_column_prec([sc[k]["dcr_pct"] for k in g_keys], False, 2)
        gr_trn = _format_ranked_column_prec([sc[k]["mean_turns"] for k in g_keys], False, 2)
        gr_tok = _format_ranked_column_prec([sc[k]["mean_tokens"] / 1000.0 for k in g_keys], False, 2)
        gr_cac = _format_ranked_column_prec([sc[k]["cache_hit_pct"] for k in g_keys], True, 2)
        for i, (_, s_lbl) in enumerate(grp):
            rows_s.append(
                f"{s_lbl} & {gr_res[i]} & {gr_por[i]} & {gr_ucr[i]} & "
                f"{gr_trn[i]} & {gr_tok[i]} & {gr_cac[i]} \\\\"
            )
    rows_s.extend([r"\bottomrule", r"\end{tabular}"])
    (SHARED_TEX_DIR / "table_wave3_sensitivity.tex").write_text("\n".join(rows_s) + "\n", encoding="utf-8")

    # 3. Compact 5-row horizontal turn-budget comparison table across all 3 methods (15 configs)
    horizons = [6, 9, 12, 16, 24]
    def _k(m: str, b: int) -> str:
        return f"{m}::default(K=3,gamma=2.5,lambda=0.55,B_turn=12)" if b == 12 else f"{m}::B_turn={b}"

    eu_r = _format_ranked_column_prec([sc[_k("EURYNOME", b)]["resolved_pct"] for b in horizons], True, 2)
    eu_t = _format_ranked_column_prec([sc[_k("EURYNOME", b)]["mean_turns"] for b in horizons], False, 2)
    eu_k = _format_ranked_column_prec([sc[_k("EURYNOME", b)]["mean_tokens"] / 1000.0 for b in horizons], False, 2)
    oc_r = _format_ranked_column_prec([sc[_k("OpenCode-ReAct", b)]["resolved_pct"] for b in horizons], True, 2)
    oc_t = _format_ranked_column_prec([sc[_k("OpenCode-ReAct", b)]["mean_turns"] for b in horizons], False, 2)
    oc_k = _format_ranked_column_prec([sc[_k("OpenCode-ReAct", b)]["mean_tokens"] / 1000.0 for b in horizons], False, 2)
    sw_r = _format_ranked_column_prec([sc[_k("SWE-Search", b)]["resolved_pct"] for b in horizons], True, 2)
    sw_t = _format_ranked_column_prec([sc[_k("SWE-Search", b)]["mean_turns"] for b in horizons], False, 2)
    sw_k = _format_ranked_column_prec([sc[_k("SWE-Search", b)]["mean_tokens"] / 1000.0 for b in horizons], False, 2)

    rows_c = [
        "% Auto-generated compact 5-row Wave-3 turn-budget horizon scaling table",
        r"\begin{tabular}{cccccccccc}",
        r"\toprule",
        r" & \multicolumn{3}{c}{\textbf{\textsc{EURYNOME} (Ours)}} & \multicolumn{3}{c}{\textbf{\textsc{OpenCode-ReAct}}} & \multicolumn{3}{c}{\textbf{\textsc{SWE-Search}}~\cite{antoniades2024swesearch}} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10}",
        r"$B_{\mathrm{turn}}$ & \textbf{Res.\ (\%)} $\uparrow$ & \textbf{Turns} $\downarrow$ & \textbf{Tok.\ ($10^3$)} $\downarrow$ & \textbf{Res.\ (\%)} $\uparrow$ & \textbf{Turns} $\downarrow$ & \textbf{Tok.\ ($10^3$)} $\downarrow$ & \textbf{Res.\ (\%)} $\uparrow$ & \textbf{Turns} $\downarrow$ & \textbf{Tok.\ ($10^3$)} $\downarrow$ \\",
        r"\midrule",
    ]
    for i, b in enumerate(horizons):
        b_lbl = "12"
        if b != 12:
            b_lbl = str(b)
        rows_c.append(
            f"{b_lbl} & {eu_r[i]} & {eu_t[i]} & {eu_k[i]} & "
            f"{oc_r[i]} & {oc_t[i]} & {oc_k[i]} & "
            f"{sw_r[i]} & {sw_t[i]} & {sw_k[i]} \\\\"
        )
    rows_c.extend([r"\bottomrule", r"\end{tabular}"])
    (SHARED_TEX_DIR / "table_wave3_compact.tex").write_text("\n".join(rows_c) + "\n", encoding="utf-8")


def main() -> None:
    SHARED_TEX_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((RESULTS_DIR / "summary_metrics.json").read_text(encoding="utf-8"))
    stats_d = json.loads((RESULTS_DIR / "statistical_tests.json").read_text(encoding="utf-8"))
    conc = json.loads((RESULTS_DIR / "cdto_concordance.json").read_text(encoding="utf-8"))

    write_macros(summary, stats_d, conc)
    build_main_table(summary, "gpt-6-astra", "table_main_sonnet.tex")
    build_main_table(summary, "gpt-5.6-sol", "table_main_gpt.tex")
    build_ablation_table(summary)
    build_frontier_table(summary)
    build_supp_stats_table(stats_d)
    build_wave3_tables(summary)
    print(f"[LaTeX Export] Exported macros and 7 booktabs tables to {SHARED_TEX_DIR}", flush=True)


if __name__ == "__main__":
    main()
