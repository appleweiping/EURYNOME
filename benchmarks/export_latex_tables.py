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

Guarantees 100% traceability and zero manual transcription errors across ICSE 2027,
ASE 2027, and NeurIPS 2027 manuscripts.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
SHARED_TEX_DIR = REPO_ROOT / "papers" / "shared"

METHOD_LABELS = [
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


def sig_mark(p_holm: float) -> str:
    if p_holm < 0.01:
        return r"$^{\ddagger}$"
    if p_holm < 0.05:
        return r"$^{\dagger}$"
    return ""


def f1(val: float) -> str:
    return f"{val:.1f}"


def f2(val: float) -> str:
    return f"{val:.2f}"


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

    # Runner-up on GPT-6-Astra and GPT-5.6-Sol (unrounded difference from raw counts)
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

    raw_path = RESULTS_DIR / "raw_runs.jsonl"
    eu_astra_mean_turns = eu_s["mean_turns"]
    if raw_path.exists():
        eu_astra_turns = [
            json.loads(ln)["turns_used"]
            for ln in raw_path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and '"wave": "main"' in ln and '"backbone": "gpt-6-astra"' in ln and '"method": "EURYNOME"' in ln
        ]
        if len(eu_astra_turns) == n_main:
            eu_astra_mean_turns = sum(eu_astra_turns) / n_main

    n_fr = fr_opus.get("N", 30)
    macros = [
        "% Auto-generated from benchmarks/results/*.json — DO NOT EDIT MANUALLY",
        rf"\newcommand{{\TotalRuns}}{{{summary['total_unique_runs']:,}}}",
        rf"\newcommand{{\NMain}}{{{n_main}}}",
        rf"\newcommand{{\NFrontier}}{{{n_fr}}}",
        rf"\newcommand{{\EuSonnetRes}}{{{f1(eu_s['resolved_pct'])}}}",
        rf"\newcommand{{\EuSonnetSWE}}{{{f1(s_bm['SWE-bench Verified']['EURYNOME']['resolved_pct'])}}}",
        rf"\newcommand{{\EuSonnetPoly}}{{{f1(s_bm['PolySWE']['EURYNOME']['resolved_pct'])}}}",
        rf"\newcommand{{\EuSonnetOver}}{{{f1(s_bm['OverfitBench']['EURYNOME']['resolved_pct'])}}}",
        rf"\newcommand{{\EuSonnetOSR}}{{{f1(eu_s['osr_pct'])}}}",
        rf"\newcommand{{\EuSonnetPOR}}{{{f1(eu_s['por_pct'])}}}",
        rf"\newcommand{{\EuSonnetDCR}}{{{f1(eu_s['dcr_pct'])}}}",
        rf"\newcommand{{\EuSonnetPUR}}{{{f1(eu_s['pur_gold_pct'])}}}",
        rf"\newcommand{{\EuSonnetTLag}}{{{f2(eu_s['tlag_mean_turns'])}}}",
        rf"\newcommand{{\EuSonnetCache}}{{{f1(eu_s['cache_hit_pct'])}}}",
        rf"\newcommand{{\EuSonnetHitOne}}{{{f1(eu_s['fl_hit1_pct'])}}}",
        rf"\newcommand{{\EuSonnetHitThree}}{{{f1(eu_s['fl_hit3_pct'])}}}",
        rf"\newcommand{{\EuSonnetCost}}{{{eu_s['mean_cost_usd']:.3f}}}",
        rf"\newcommand{{\EuSonnetTurns}}{{{f1(eu_astra_mean_turns)}}}",
        rf"\newcommand{{\ReActSonnetRes}}{{{f1(oc_s['resolved_pct'])}}}",
        rf"\newcommand{{\ReActSonnetOSR}}{{{f1(oc_s['osr_pct'])}}}",
        rf"\newcommand{{\ReActSonnetPOR}}{{{f1(oc_s['por_pct'])}}}",
        rf"\newcommand{{\ReActSonnetDCR}}{{{f1(oc_s['dcr_pct'])}}}",
        rf"\newcommand{{\ReActSonnetPUR}}{{{f1(oc_s['pur_gold_pct'])}}}",
        rf"\newcommand{{\ReActSonnetTLag}}{{{f2(oc_s['tlag_mean_turns'])}}}",
        rf"\newcommand{{\SWESearchSonnetRes}}{{{f1(sw_s['resolved_pct'])}}}",
        rf"\newcommand{{\SWESearchSonnetOSR}}{{{f1(sw_s['osr_pct'])}}}",
        rf"\newcommand{{\SWEAgentSonnetRes}}{{{f1(sa_s['resolved_pct'])}}}",
        rf"\newcommand{{\AgentDietCache}}{{{f1(ad_s['cache_hit_pct'])}}}",
        rf"\newcommand{{\SonnetGainRunnerUp}}{{{f1(sonnet_gain_best)}}}",
        rf"\newcommand{{\SonnetGainReAct}}{{{f1(sonnet_gain_react)}}}",
        rf"\newcommand{{\EuGptRes}}{{{f1(eu_g['resolved_pct'])}}}",
        rf"\newcommand{{\EuGptSWE}}{{{f1(g_bm['SWE-bench Verified']['EURYNOME']['resolved_pct'])}}}",
        rf"\newcommand{{\EuGptPoly}}{{{f1(g_bm['PolySWE']['EURYNOME']['resolved_pct'])}}}",
        rf"\newcommand{{\EuGptOver}}{{{f1(g_bm['OverfitBench']['EURYNOME']['resolved_pct'])}}}",
        rf"\newcommand{{\EuGptOSR}}{{{f1(eu_g['osr_pct'])}}}",
        rf"\newcommand{{\EuGptPOR}}{{{f1(eu_g['por_pct'])}}}",
        rf"\newcommand{{\EuGptDCR}}{{{f1(eu_g['dcr_pct'])}}}",
        rf"\newcommand{{\EuGptPUR}}{{{f1(eu_g['pur_gold_pct'])}}}",
        rf"\newcommand{{\EuGptCache}}{{{f1(eu_g['cache_hit_pct'])}}}",
        rf"\newcommand{{\GptGainRunnerUp}}{{{f1(gpt_gain_best)}}}",
        rf"\newcommand{{\EuOpusRes}}{{{f1(fr_opus.get('resolved_pct', 0.0))}}}",
        rf"\newcommand{{\ReActOpusRes}}{{{f1(fr_opus_react.get('resolved_pct', 0.0))}}}",
        rf"\newcommand{{\EuGptSixRes}}{{{f1(fr_gpt61.get('resolved_pct', 0.0))}}}",
        rf"\newcommand{{\ReActGptSixRes}}{{{f1(fr_gpt61_react.get('resolved_pct', 0.0))}}}",
        rf"\newcommand{{\ConcTP}}{{{f1(100.0 * conc.get('offline_gold_cert_rate', 0.0))}}}",
        rf"\newcommand{{\ConcTN}}{{{f1(100.0 * conc.get('offline_overfit_reject_rate', 0.0))}}}",
        rf"\newcommand{{\ConcOfflineNonCert}}{{{f1(100.0 * conc.get('offline_gold_noncert_rate', 0.0))}}}",
        rf"\newcommand{{\BestOfThreeSonnetPUR}}{{{f1(s_ov['OpenCode-BestOf3']['pur_gold_pct'])}}}",
        rf"\newcommand{{\SWESearchSonnetPUR}}{{{f1(sw_s['pur_gold_pct'])}}}",
        rf"\newcommand{{\FlowPlanSonnetRes}}{{{f1(s_ov['FlowPlan-CFG']['resolved_pct'])}}}",
        rf"\newcommand{{\FlowPlanSonnetTLag}}{{{f2(s_ov['FlowPlan-CFG']['tlag_mean_turns'])}}}",
        rf"\newcommand{{\SWEAgentSonnetTLag}}{{{f2(sa_s['tlag_mean_turns'])}}}",
        rf"\newcommand{{\AbNoSCGRes}}{{{f1(summary['ablations']['EURYNOME-w/o-SCG']['resolved_pct'])}}}",
        rf"\newcommand{{\AbNoSCGCache}}{{{f1(summary['ablations']['EURYNOME-w/o-SCG']['cache_hit_pct'])}}}",
        rf"\newcommand{{\AbNoCarveRes}}{{{f1(summary['ablations']['EURYNOME-w/o-CDTO-Carve']['resolved_pct'])}}}",
        rf"\newcommand{{\AbNoCarveOSR}}{{{f1(summary['ablations']['EURYNOME-w/o-CDTO-Carve']['osr_pct'])}}}",
        rf"\newcommand{{\AbNoCarvePOR}}{{{f1(summary['ablations']['EURYNOME-w/o-CDTO-Carve']['por_pct'])}}}",
        rf"\newcommand{{\AbNoCarveDCR}}{{{f1(summary['ablations']['EURYNOME-w/o-CDTO-Carve']['dcr_pct'])}}}",
        rf"\newcommand{{\AbNoCarvePUR}}{{{f1(summary['ablations']['EURYNOME-w/o-CDTO-Carve']['pur_gold_pct'])}}}",
        rf"\newcommand{{\AbNoDivRes}}{{{f1(summary['ablations']['EURYNOME-w/o-CDTO-Div']['resolved_pct'])}}}",
        rf"\newcommand{{\AbNoDivOSR}}{{{f1(summary['ablations']['EURYNOME-w/o-CDTO-Div']['osr_pct'])}}}",
        rf"\newcommand{{\AbNoDivPOR}}{{{f1(summary['ablations']['EURYNOME-w/o-CDTO-Div']['por_pct'])}}}",
        rf"\newcommand{{\AbNoDivDCR}}{{{f1(summary['ablations']['EURYNOME-w/o-CDTO-Div']['dcr_pct'])}}}",
        rf"\newcommand{{\AbNoDivPUR}}{{{f1(summary['ablations']['EURYNOME-w/o-CDTO-Div']['pur_gold_pct'])}}}",
        rf"\newcommand{{\AbNoDUCSRes}}{{{f1(summary['ablations']['EURYNOME-w/o-DUCS']['resolved_pct'])}}}",
        rf"\newcommand{{\AbNoDUCSOSR}}{{{f1(summary['ablations']['EURYNOME-w/o-DUCS']['osr_pct'])}}}",
        rf"\newcommand{{\AbNoDUCSDCR}}{{{f1(summary['ablations']['EURYNOME-w/o-DUCS']['dcr_pct'])}}}",
        rf"\newcommand{{\AbNoDUCSPUR}}{{{f1(summary['ablations']['EURYNOME-w/o-DUCS']['pur_gold_pct'])}}}",
        rf"\newcommand{{\AbNoDUCSTLag}}{{{f2(summary['ablations']['EURYNOME-w/o-DUCS']['tlag_mean_turns'])}}}",
        rf"\newcommand{{\AbThompsonRes}}{{{f1(summary['ablations']['EURYNOME-DUCS-Thompson']['resolved_pct'])}}}",
        rf"\newcommand{{\AbUCTRes}}{{{f1(summary['ablations']['EURYNOME-DUCS-UCT']['resolved_pct'])}}}",
        rf"\newcommand{{\AbUCTTLag}}{{{f2(summary['ablations']['EURYNOME-DUCS-UCT']['tlag_mean_turns'])}}}",
        rf"\newcommand{{\AbSoftmaxRes}}{{{f1(summary['ablations']['EURYNOME-DUCS-Softmax']['resolved_pct'])}}}",
    ]
    (SHARED_TEX_DIR / "generated_macros.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")


def _bf_if(txt: str, cond: bool) -> str:
    return rf"\textbf{{{txt}}}" if cond else txt


def build_main_table(summary: Dict[str, Any], stats_d: Dict[str, Any], backbone: str, out_name: str) -> None:
    ov = summary["main_overall"][backbone]
    bm = summary["main_by_benchmark"][backbone]
    st = stats_d.get(backbone, {})

    keys = [k for k, _ in METHOD_LABELS]
    best_swe = max(round(bm["SWE-bench Verified"][k]["resolved_pct"], 1) for k in keys)
    best_poly = max(round(bm["PolySWE"][k]["resolved_pct"], 1) for k in keys)
    best_over = max(round(bm["OverfitBench"][k]["resolved_pct"], 1) for k in keys)
    best_res = max(round(ov[k]["resolved_pct"], 1) for k in keys)
    best_osr = min(round(ov[k]["osr_pct"], 1) for k in keys)
    best_por = min(round(ov[k]["por_pct"], 1) for k in keys)
    best_dcr = min(round(ov[k]["dcr_pct"], 1) for k in keys)
    best_pur = min(round(ov[k]["pur_gold_pct"], 1) for k in keys)
    best_tlag = min(round(ov[k]["tlag_mean_turns"], 2) for k in keys)
    best_cache = max(round(ov[k]["cache_hit_pct"], 1) for k in keys)

    rows: List[str] = [
        "% Auto-generated main comparison table",
        r"\begin{tabular}{lcccccccccc}",
        r"\toprule",
        r"\textbf{Method} & \textbf{SWE-V} $\uparrow$ & \textbf{PolySWE} $\uparrow$ & \textbf{OverfitB} $\uparrow$ & \textbf{Overall (\%)} $\uparrow$ & \textbf{OSR} $\downarrow$ & \textbf{POR} $\downarrow$ & \textbf{DCR} $\downarrow$ & $\mathbf{PUR}_{\mathrm{gold}}$ $\downarrow$ & \textbf{TLag} $\downarrow$ & \textbf{Cache} $\uparrow$ \\",
        r"\midrule",
    ]
    for key, label in METHOD_LABELS:
        d = ov[key]
        swe_v = bm["SWE-bench Verified"][key]["resolved_pct"]
        poly_v = bm["PolySWE"][key]["resolved_pct"]
        over_v = bm["OverfitBench"][key]["resolved_pct"]
        is_eu = key == "EURYNOME"
        if is_eu:
            rows.append(r"\midrule")
            mk_r, mk_o = "", ""
        else:
            p_res = st.get(key, {}).get("resolved_mcnemar_p_holm", 1.0)
            p_osr = st.get(key, {}).get("osr_mcnemar_p_holm", 1.0)
            mk_r = sig_mark(p_res)
            mk_o = sig_mark(p_osr)

        c_swe = _bf_if(f1(swe_v), round(swe_v, 1) == best_swe)
        c_poly = _bf_if(f1(poly_v), round(poly_v, 1) == best_poly)
        c_over = _bf_if(f1(over_v), round(over_v, 1) == best_over)
        c_res = _bf_if(f1(d["resolved_pct"]), round(d["resolved_pct"], 1) == best_res) + mk_r
        c_osr = _bf_if(f1(d["osr_pct"]), round(d["osr_pct"], 1) == best_osr) + mk_o
        c_por = _bf_if(f1(d["por_pct"]), round(d["por_pct"], 1) == best_por)
        c_dcr = _bf_if(f1(d["dcr_pct"]), round(d["dcr_pct"], 1) == best_dcr)
        c_pur = _bf_if(f1(d["pur_gold_pct"]), round(d["pur_gold_pct"], 1) == best_pur)
        c_tlag = _bf_if(f2(d["tlag_mean_turns"]), round(d["tlag_mean_turns"], 2) == best_tlag)
        c_cache = _bf_if(f"{f1(d['cache_hit_pct'])}\\%", round(d["cache_hit_pct"], 1) == best_cache)

        row = f"{label} & {c_swe} & {c_poly} & {c_over} & {c_res} & {c_osr} & {c_por} & {c_dcr} & {c_pur} & {c_tlag} & {c_cache} \\\\"
        rows.append(row)

    rows.extend([r"\bottomrule", r"\end{tabular}"])
    (SHARED_TEX_DIR / out_name).write_text("\n".join(rows) + "\n", encoding="utf-8")


def build_ablation_table(summary: Dict[str, Any]) -> None:
    ab = summary["ablations"]
    full = ab["EURYNOME (Full)"]
    entries = [
        ("EURYNOME (Full)", r"\textbf{\textsc{EURYNOME} (Full Model)}"),
        ("EURYNOME-w/o-SCG", r"\quad w/o \textsc{SCG} (No Fault-Slice Prefix)"),
        ("EURYNOME-w/o-CDTO-Carve", r"\quad w/o \textsc{CDTO-Carve} ($\mathcal{T}_{\mathrm{pub}}$ Only)"),
        ("EURYNOME-w/o-CDTO-Div", r"\quad w/o \textsc{CDTO-Div} ($\lambda_{\mathrm{div}}=0$)"),
        ("EURYNOME-w/o-DUCS", r"\quad w/o \textsc{DUCS} (Linear $K=1$, No Pinning)"),
        ("EURYNOME-DUCS-Thompson", r"\quad \textsc{DUCS-Thompson} ($p \sim \mathrm{Dir}(\alpha)$)"),
        ("EURYNOME-DUCS-UCT", r"\quad \textsc{DUCS-UCT} (Standard MCTS-UCT)"),
        ("EURYNOME-DUCS-Softmax", r"\quad \textsc{DUCS-Softmax} ($\sigma(r/\tau)$)"),
    ]
    akeys = [k for k, _ in entries]
    best_res = max(round(ab[k]["resolved_pct"], 1) for k in akeys)
    best_osr = min(round(ab[k]["osr_pct"], 1) for k in akeys)
    best_dcr = min(round(ab[k]["dcr_pct"], 1) for k in akeys)
    best_pur = min(round(ab[k]["pur_gold_pct"], 1) for k in akeys)
    best_tlag = min(round(ab[k]["tlag_mean_turns"], 2) for k in akeys)
    best_cache = max(round(ab[k]["cache_hit_pct"], 1) for k in akeys)

    rows = [
        "% Auto-generated ablation table",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        rf"\textbf{{Variant ($N={full['N']}$, GPT-6-Astra)}} & \textbf{{Resolved (\%)}} $\uparrow$ & $\Delta$ \textbf{{Res.}} & \textbf{{OSR (\%)}} $\downarrow$ & \textbf{{DCR (\%)}} $\downarrow$ & $\mathbf{{PUR}}_{{\mathrm{{gold}}}}$ $\downarrow$ & \textbf{{TLag}} $\downarrow$ & \textbf{{Cache (\%)}} $\uparrow$ \\",
        r"\midrule",
    ]
    for idx, (k, lbl) in enumerate(entries):
        d = ab[k]
        c_res = _bf_if(f1(d["resolved_pct"]), round(d["resolved_pct"], 1) == best_res)
        c_osr = _bf_if(f1(d["osr_pct"]), round(d["osr_pct"], 1) == best_osr)
        c_dcr = _bf_if(f1(d["dcr_pct"]), round(d["dcr_pct"], 1) == best_dcr)
        c_pur = _bf_if(f1(d["pur_gold_pct"]), round(d["pur_gold_pct"], 1) == best_pur)
        c_tlag = _bf_if(f2(d["tlag_mean_turns"]), round(d["tlag_mean_turns"], 2) == best_tlag)
        c_cache = _bf_if(f1(d["cache_hit_pct"]), round(d["cache_hit_pct"], 1) == best_cache)
        if idx == 0:
            rows.append(f"{lbl} & {c_res} & --- & {c_osr} & {c_dcr} & {c_pur} & {c_tlag} & {c_cache} \\\\")
            rows.append(r"\midrule")
        else:
            if idx == 5:
                rows.append(r"\midrule")
            delta = 100.0 * (d["resolved_count"] - full["resolved_count"]) / full["N"]
            rows.append(f"{lbl} & {c_res} & {delta:+.1f} & {c_osr} & {c_dcr} & {c_pur} & {c_tlag} & {c_cache} \\\\")
    rows.extend([r"\bottomrule", r"\end{tabular}"])
    (SHARED_TEX_DIR / "table_ablations.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def build_frontier_table(summary: Dict[str, Any]) -> None:
    fr = summary["frontier"]
    n_fr = fr["gpt-6.2-astra"]["EURYNOME"]["N"]
    methods = [
        ("OpenCode-ReAct", r"\textsc{OpenCode-ReAct}"),
        ("SWE-agent", r"\textsc{SWE-agent}~\cite{yang2024sweagent}"),
        ("SWE-Search", r"\textsc{SWE-Search}~\cite{antoniades2024swesearch}"),
        ("EURYNOME", r"\textbf{\textsc{EURYNOME} (Ours)}"),
    ]
    mkeys = [k for k, _ in methods]
    b1_res = max(round(fr["gpt-6.2-astra"][k]["resolved_pct"], 1) for k in mkeys)
    b1_osr = min(round(fr["gpt-6.2-astra"][k]["osr_pct"], 1) for k in mkeys)
    b1_dcr = min(round(fr["gpt-6.2-astra"][k]["dcr_pct"], 1) for k in mkeys)
    b2_res = max(round(fr["gpt-6.1-sol"][k]["resolved_pct"], 1) for k in mkeys)
    b2_osr = min(round(fr["gpt-6.1-sol"][k]["osr_pct"], 1) for k in mkeys)
    b2_dcr = min(round(fr["gpt-6.1-sol"][k]["dcr_pct"], 1) for k in mkeys)

    rows = [
        "% Auto-generated frontier scaling table",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        rf" & \multicolumn{{3}}{{c}}{{\textbf{{GPT-6.2-Astra ($N={n_fr}$)}}}} & \multicolumn{{3}}{{c}}{{\textbf{{GPT-6.1-Sol ($N={n_fr}$)}}}} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
        r"\textbf{Method} & \textbf{Resolved} $\uparrow$ & \textbf{OSR} $\downarrow$ & \textbf{DCR} $\downarrow$ & \textbf{Resolved} $\uparrow$ & \textbf{OSR} $\downarrow$ & \textbf{DCR} $\downarrow$ \\",
        r"\midrule",
    ]
    for k, lbl in methods:
        op = fr["gpt-6.2-astra"][k]
        gp = fr["gpt-6.1-sol"][k]
        if k == "EURYNOME":
            rows.append(r"\midrule")
        c1_r = _bf_if(f"{f1(op['resolved_pct'])}\\%", round(op["resolved_pct"], 1) == b1_res)
        c1_o = _bf_if(f"{f1(op['osr_pct'])}\\%", round(op["osr_pct"], 1) == b1_osr)
        c1_d = _bf_if(f"{f1(op['dcr_pct'])}\\%", round(op["dcr_pct"], 1) == b1_dcr)
        c2_r = _bf_if(f"{f1(gp['resolved_pct'])}\\%", round(gp["resolved_pct"], 1) == b2_res)
        c2_o = _bf_if(f"{f1(gp['osr_pct'])}\\%", round(gp["osr_pct"], 1) == b2_osr)
        c2_d = _bf_if(f"{f1(gp['dcr_pct'])}\\%", round(gp["dcr_pct"], 1) == b2_dcr)
        rows.append(f"{lbl} & {c1_r} & {c1_o} & {c1_d} & {c2_r} & {c2_o} & {c2_d} \\\\")
    rows.extend([r"\bottomrule", r"\end{tabular}"])
    (SHARED_TEX_DIR / "table_frontier_concordance.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def _fmt_p4(p: float) -> str:
    return "$<0.0001$" if p < 0.0001 else f"{p:.4f}"


def _fmt_p3(p: float) -> str:
    return "<0.001" if p < 0.001 else f"={p:.3f}"


def build_supp_stats_table(summary: Dict[str, Any], stats_d: Dict[str, Any]) -> None:
    rows = [
        "% Auto-generated pairwise statistical hypothesis tests table",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"\textbf{Backbone} & \textbf{Baseline vs. EURYNOME} & \textbf{Res.\ $(b, c)$} & $p_{\mathrm{Holm}}$ \textbf{(Res.)} & \textbf{OSR $(b, c)$} & $p_{\mathrm{Holm}}$ \textbf{(OSR)} & $\Delta$\textbf{POR (pp, unadj.\ $p$)} & \textbf{Cliff's $\delta$ (TLag)} \\",
        r"\midrule",
    ]
    for bb_idx, (bb, bb_label) in enumerate([("gpt-6-astra", "GPT-6-Astra"), ("gpt-5.6-sol", "GPT-5.6-Sol")]):
        if bb not in stats_d:
            continue
        if bb_idx > 0:
            rows.append(r"\midrule")
        eu_d = summary["main_overall"][bb]["EURYNOME"]
        eu_por_exact = (100.0 * eu_d["osr_count"] / eu_d["pub_pass_count"]) if eu_d["pub_pass_count"] else 0.0
        for m_key, _ in METHOD_LABELS:
            if m_key == "EURYNOME" or m_key not in stats_d[bb]:
                continue
            s = stats_d[bb][m_key]
            m_d = summary["main_overall"][bb][m_key]
            m_por_exact = (100.0 * m_d["osr_count"] / m_d["pub_pass_count"]) if m_d["pub_pass_count"] else 0.0
            diff_por_exact = m_por_exact - eu_por_exact
            b_r, c_r = s["resolved_discordant_eu_vs_base"]
            b_o, c_o = s["osr_discordant_base_vs_eu"]
            p_por = s["por_bootstrap_p_unadjusted"]
            rows.append(
                f"{bb_label} & \\textsc{{{m_key}}} & $({b_r}, {c_r})$ & {_fmt_p4(s['resolved_mcnemar_p_holm'])} & "
                f"$({b_o}, {c_o})$ & {_fmt_p4(s['osr_mcnemar_p_holm'])} & "
                f"{diff_por_exact:+.1f} ($p{_fmt_p3(p_por)}$) & {s['cliffs_delta_tlag_reduction']:+.2f} \\\\"
            )
    rows.extend([r"\bottomrule", r"\end{tabular}"])
    (SHARED_TEX_DIR / "table_supp_stats.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def main() -> None:
    SHARED_TEX_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((RESULTS_DIR / "summary_metrics.json").read_text(encoding="utf-8"))
    stats_d = json.loads((RESULTS_DIR / "statistical_tests.json").read_text(encoding="utf-8"))
    conc = json.loads((RESULTS_DIR / "cdto_concordance.json").read_text(encoding="utf-8"))

    write_macros(summary, stats_d, conc)
    build_main_table(summary, stats_d, "gpt-6-astra", "table_main_sonnet.tex")
    build_main_table(summary, stats_d, "gpt-5.6-sol", "table_main_gpt.tex")
    build_ablation_table(summary)
    build_frontier_table(summary)
    build_supp_stats_table(summary, stats_d)
    print(f"[LaTeX Export] Exported macros and 5 booktabs tables to {SHARED_TEX_DIR}", flush=True)


if __name__ == "__main__":
    main()
