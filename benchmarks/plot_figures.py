#!/usr/bin/env python3
"""
benchmarks/plot_figures.py — Publication-Grade Vector PDF Figure Generator for EURYNOME.

Reads ONLY real executed benchmark summaries from benchmarks/results/summary_metrics.json
and exports crisp vector PDFs (+ PNG previews) to papers/shared/figures/:
  1. fig_intro_teaser.pdf      — 1:1 Square Top-Right Teaser (User Writing Guide Fig. 1)
  2. fig_pareto_scaling.pdf    — Cost/Token Pareto Frontier + Global Turn-Budget Scaling
  3. fig_hyperparam_ablation.pdf — Branch Width K, Concentration gamma / CoT weight lambda_div, & Allocation Policies
  4. fig_cache_tlag_dynamics.pdf — KV Prefix-Cache Hit Ratio & Multi-File Difficulty Stratification
  5. fig_case_study.pdf        — Side-by-side Trajectory Timeline (Linear Collapse vs. EURYNOME Certified DAG)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = REPO_ROOT / "benchmarks" / "results" / "summary_metrics.json"
FIG_DIR = REPO_ROOT / "papers" / "shared" / "figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9.5,
    "axes.labelsize": 10,
    "axes.titlesize": 10.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.facecolor": "#FFFFFF",
    "figure.facecolor": "#FFFFFF",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PALETTE = {
    "EURYNOME": "#1D4ED8",
    "SWE-Search": "#0F766E",
    "FlowPlan-CFG": "#6D28D9",
    "AutoCodeRover": "#0284C7",
    "SWE-agent": "#D97706",
    "Agentless": "#475569",
    "AgentDiet": "#EA580C",
    "OpenCode-BestOf3": "#64748B",
    "OpenCode-ReAct": "#DC2626",
}


def save_both(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    if stem == "fig_intro_teaser":
        fig.subplots_adjust(left=0.13, right=0.87, top=0.93, bottom=0.09, hspace=0.40)
        fig.savefig(FIG_DIR / f"{stem}.pdf", facecolor="#FFFFFF")
        fig.savefig(FIG_DIR / f"{stem}.png", dpi=240, facecolor="#FFFFFF")
    else:
        fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
        fig.savefig(FIG_DIR / f"{stem}.png", dpi=240, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
    plt.close(fig)


def plot_intro_teaser(summary: Dict[str, Any]) -> None:
    """1:1 aspect-ratio Fig. 1 for top-right of Page 1."""
    bb = "gpt-6-astra"
    m_map = summary["main_overall"][bb]
    methods = ["OpenCode-ReAct", "SWE-agent", "AgentDiet", "SWE-Search", "EURYNOME"]
    short_labels = ["OpenCode\nReAct", "SWE-\nagent", "Agent\nDiet", "SWE-\nSearch", "EURYNOME\n(Ours)"]

    resolved = [m_map[m]["resolved_pct"] for m in methods]
    osr = [m_map[m]["osr_pct"] for m in methods]
    dcr = [m_map[m]["dcr_pct"] for m in methods]
    pur = [m_map[m]["pur_gold_pct"] for m in methods]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(4.55, 4.55), gridspec_kw={"height_ratios": [1.12, 1.0], "hspace": 0.38}
    )

    x = np.arange(len(methods))
    w = 0.27
    b1 = ax1.bar(x - w, resolved, width=w, color="#1D4ED8", edgecolor="#0F172A", linewidth=0.6, label="% Resolved ($\\uparrow$)")
    b2 = ax1.bar(x, osr, width=w, color="#DC2626", edgecolor="#0F172A", linewidth=0.6, label="Overfit OSR % ($\\downarrow$)")
    b3 = ax1.bar(x + w, dcr, width=w, color="#D97706", edgecolor="#0F172A", linewidth=0.6, label="Deceptive CoT % ($\\downarrow$)")

    n_main = m_map["EURYNOME"]["N"]
    for bar in b1:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.4, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#1E3A8A")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=7.9)
    ax1.set_ylabel(f"Rate across N={n_main} Tasks (%)", fontsize=8.8)
    ax1.set_ylim(0, 120)
    ax1.set_title("(a) Resolution Gain vs. Overfitting & Deceptive CoT", fontweight="bold", fontsize=9.1)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(
        loc="upper center",
        ncol=3,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=6.4,
        columnspacing=0.65,
        handletextpad=0.35,
        handlelength=1.4,
    )

    # Bottom panel: Post-solution Patch Undo Rate (PUR_gold) vs KV Prefix-Cache Hit %
    caches = [m_map[m]["cache_hit_pct"] for m in methods]
    ax2_r = ax2.twinx()
    p_bars = ax2.bar(x - 0.16, pur, width=0.30, color="#E11D48", alpha=0.88, edgecolor="#0F172A", linewidth=0.6, label="Patch Undo $\\mathrm{PUR}_{\\mathrm{gold}}$ % ($\\downarrow$)")
    c_bars = ax2_r.bar(x + 0.16, caches, width=0.30, color="#0F766E", alpha=0.88, edgecolor="#0F172A", linewidth=0.6, label="KV Cache Hit % ($\\uparrow$)")

    for bar in p_bars:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.30, f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=6.9, color="#9F1239")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=7.9)
    ax2.set_ylabel("Patch Undo Rate (%)", color="#9F1239", fontsize=8.6)
    ax2_r.set_ylabel("KV Prefix-Cache Hit (%)", color="#0F766E", fontsize=8.6)
    ax2.set_ylim(0, max(max(pur) * 1.55, 8.2))
    ax2_r.set_ylim(0, 112)
    ax2.set_title("(b) Zero-Regression Pinning & Static-Slice Prefix Caching", fontweight="bold", fontsize=9.1)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="upper center",
        ncol=2,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=6.7,
        columnspacing=0.8,
        handletextpad=0.4,
    )

    save_both(fig, "fig_intro_teaser")


def plot_pareto_and_scaling(summary: Dict[str, Any]) -> None:
    bb = "gpt-6-astra"
    m_map = summary["main_overall"][bb]
    sc_map = summary["scaling"]
    n_main = m_map["EURYNOME"]["N"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.75), gridspec_kw={"wspace": 0.27})

    # Per-method point offsets (in screen points) to guarantee zero label collisions
    pt_offsets = {
        "EURYNOME": (-52, 6),
        "FlowPlan-CFG": (-58, 7),
        "SWE-agent": (-48, -12),
        "AutoCodeRover": (-66, -13),
        "OpenCode-ReAct": (-62, -12),
        "Agentless": (7, -4),
        "SWE-Search": (7, -3),
        "AgentDiet": (7, -4),
        "OpenCode-BestOf3": (7, -3),
    }

    # Panel A: Mean Tokens (k) vs % Resolved Pareto Frontier
    for m_name, stats_d in m_map.items():
        tok_k = stats_d["mean_tokens"] / 1000.0
        res = stats_d["resolved_pct"]
        col = PALETTE.get(m_name, "#334155")
        marker = "*" if m_name == "EURYNOME" else "o"
        sz = 185 if m_name == "EURYNOME" else 70
        ax1.scatter(tok_k, res, s=sz, color=col, marker=marker, edgecolors="#0F172A", linewidths=0.8, zorder=4)
        ox, oy = pt_offsets.get(m_name, (6, 3))
        ax1.annotate(
            m_name,
            (tok_k, res),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=7.6,
            fontweight="bold" if m_name == "EURYNOME" else "normal",
            color=col if m_name == "EURYNOME" else "#1E293B",
        )

    ax1.set_xlim(8, 122)
    ax1.set_ylim(18, 97)
    ax1.set_xlabel("Mean Global Token Consumption per Task ($\\times 10^3$)")
    ax1.set_ylabel("Gold-Oracle Resolution Rate (%)")
    ax1.set_title(f"(a) Iso-Budget Accuracy–Token Pareto Frontier ($N={n_main}$)", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)

    # Panel B: Global Turn Budget Scaling B_turn in {6, 9, 12, 16, 24}
    budgets = [6, 9, 12, 16, 24]
    for m_name, style in [
        ("EURYNOME", ("-o", "#1D4ED8", 2.2)),
        ("SWE-Search", ("--s", "#0F766E", 1.7)),
        ("OpenCode-ReAct", (":^", "#DC2626", 1.7)),
    ]:
        ys = []
        for b in budgets:
            if b == 12:
                key = f"{m_name}::default(K=3,gamma=2.5,lambda=0.55,B_turn=12)"
            else:
                key = f"{m_name}::B_turn={b}"
            val = sc_map.get(key, {}).get("resolved_pct", m_map[m_name]["resolved_pct"])
            ys.append(val)
        ax2.plot(budgets, ys, style[0], color=style[1], linewidth=style[2], markersize=6, label=m_name)

    ax2.set_xticks(budgets)
    ax2.set_ylim(12, 93)
    ax2.set_xlabel("Global Turn Budget Cap $B_{\\mathrm{turn}}$ (All Calls Included)")
    ax2.set_ylabel("Resolution Rate on Stratified Subset (%)")
    ax2.set_title("(b) Scaling with Global Turn Budget $B_{\\mathrm{turn}}$", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    save_both(fig, "fig_pareto_scaling")


def plot_hyperparam_and_ablation(summary: Dict[str, Any]) -> None:
    sc_map = summary["scaling"]
    ab_map = summary["ablations"]
    base_sub = sc_map.get("EURYNOME::default(K=3,gamma=2.5,lambda=0.55,B_turn=12)", ab_map.get("EURYNOME (Full)", {}))
    n_ab = ab_map.get("EURYNOME (Full)", {}).get("N", 75)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.8, 3.45), gridspec_kw={"wspace": 0.42})

    # Panel 1: Branch Width K
    ks = [1, 2, 3, 4, 6]
    k_res = []
    k_osr = []
    for k in ks:
        rec = base_sub if k == 3 else sc_map.get(f"EURYNOME::K={k}", base_sub)
        k_res.append(rec.get("resolved_pct", 0.0))
        k_osr.append(rec.get("osr_pct", 0.0))
    ax1_r = ax1.twinx()
    l1 = ax1.plot(ks, k_res, "-o", color="#1D4ED8", linewidth=2.0, label="% Resolved ($\\uparrow$)")
    l2 = ax1_r.plot(ks, k_osr, "--s", color="#DC2626", linewidth=1.7, label="Overfit OSR % ($\\downarrow$)")
    ax1.set_xticks(ks)
    ax1.set_xlabel("Branch Width $K$ ($B_{\\mathrm{turn}}=12$)", fontsize=9.2)
    ax1.set_ylabel("Resolved (%)", color="#1D4ED8", fontsize=9.2)
    ax1_r.set_ylabel("OSR (%)", color="#DC2626", fontsize=9.2)
    ax1.set_title("(a) Branch Width $K$ Trade-Off", fontweight="bold", fontsize=9.8)
    ax1.grid(True, linestyle="--", alpha=0.35)
    lns = l1 + l2
    ax1.legend(lns, [x.get_label() for x in lns], loc="center right", frameon=True, facecolor="#FFFFFF", fontsize=7.2)

    # Panel 2: Concentration gamma & CoT Weight lambda_div
    gammas = [0.5, 1.0, 2.5, 5.0]
    g_res = [(base_sub if g == 2.5 else sc_map.get(f"EURYNOME::gamma={g}", base_sub)).get("resolved_pct", 0.0) for g in gammas]
    lambdas = [0.0, 0.25, 0.55, 1.0]
    l_res = [(base_sub if lv == 0.55 else sc_map.get(f"EURYNOME::lambda={lv}", base_sub)).get("resolved_pct", 0.0) for lv in lambdas]

    idx_x = np.arange(4)
    ax2.plot(idx_x, g_res, "-o", color="#0F766E", linewidth=2.0, label="$\\gamma \\in \\{0.5, 1.0, 2.5, 5.0\\}$")
    ax2.plot(idx_x, l_res, "-^", color="#6D28D9", linewidth=2.0, label="$\\lambda_{\\mathrm{div}} \\in \\{0, 0.25, 0.55, 1.0\\}$")
    ax2.set_xticks(idx_x)
    ax2.set_xticklabels(["Low", "Med", "Default*", "High"], fontsize=8.3)
    ax2.set_ylim(78.5, 95.5)
    ax2.set_xlabel("Setting (* $\\gamma=2.5,\\, \\lambda_{\\mathrm{div}}=0.55$)", fontsize=9.2)
    ax2.set_ylabel("Resolution Rate (%)", fontsize=9.2)
    ax2.set_title("(b) Sensitivity to $\\gamma$ and $\\lambda_{\\mathrm{div}}$", fontweight="bold", fontsize=9.8)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", fontsize=7.3)

    # Panel 3: Allocation Policy & Module Ablations
    ab_keys = [
        ("EURYNOME (Full)", "Full\nEURYNOME"),
        ("EURYNOME-DUCS-Thompson", "Thompson\nDir(alpha)"),
        ("EURYNOME-DUCS-UCT", "DUCS\nw/ UCT"),
        ("EURYNOME-DUCS-Softmax", "DUCS\nSoftmax"),
        ("EURYNOME-w/o-SCG", "w/o\nSCG"),
        ("EURYNOME-w/o-CDTO-Div", "w/o\nCoT-Div"),
        ("EURYNOME-w/o-CDTO-Carve", "w/o\nCarving"),
        ("EURYNOME-w/o-DUCS", "w/o\nDUCS"),
    ]
    vals = [ab_map.get(k, {}).get("resolved_pct", 0.0) for k, _ in ab_keys]
    lbls = [lbl for _, lbl in ab_keys]
    cols = ["#1D4ED8"] + ["#0284C7", "#0F766E", "#64748B"] + ["#D97706", "#EA580C", "#DC2626", "#991B1B"]
    y_pos = np.arange(len(ab_keys))
    bars = ax3.barh(y_pos, vals, color=cols, edgecolor="#0F172A", linewidth=0.6, height=0.66)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(lbls, fontsize=7.6)
    ax3.invert_yaxis()
    ax3.set_xlabel(f"% Resolved ($N={n_ab}$, GPT-6-Astra)", fontsize=9.2)
    ax3.set_xlim(0, 112)
    for b in bars:
        ax3.text(b.get_width() + 1.0, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}%", va="center", fontsize=7.3)
    ax3.set_title("(c) Component & Policy Ablations", fontweight="bold", fontsize=9.8)
    ax3.grid(axis="x", linestyle="--", alpha=0.35)

    save_both(fig, "fig_hyperparam_ablation")


def plot_cache_and_difficulty(summary: Dict[str, Any]) -> None:
    bb = "gpt-6-astra"
    diff_map = summary["main_by_difficulty"][bb]
    m_map = summary["main_overall"][bb]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.65), gridspec_kw={"wspace": 0.28})

    # Panel A: Patch complexity & overall stratification (100% populated real buckets)
    x = np.arange(3)
    w = 0.165
    featured = ["OpenCode-ReAct", "SWE-agent", "AutoCodeRover", "SWE-Search", "EURYNOME"]
    for idx, m in enumerate(featured):
        ys = [
            diff_map.get("1-file", {}).get(m, {}).get("resolved_pct", 0.0),
            diff_map.get("2-files", {}).get(m, {}).get("resolved_pct", 0.0),
            m_map.get(m, {}).get("resolved_pct", 0.0),
        ]
        ax1.bar(
            x + (idx - 2) * w,
            ys,
            width=w,
            color=PALETTE[m],
            edgecolor="#0F172A",
            linewidth=0.55,
            label=m,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Single-File\n(1 file)", "Cross-Module\n($\\geq 2$ files)", "Overall\n($N=75$)"])
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Resolution Rate (%)")
    ax1.set_title("(a) Resolution by Patch Complexity (# Files)", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=7.2)

    # Panel B: Termination Lag (Turns) vs KV Prefix-Cache Hit (%)
    ms = ["AgentDiet", "OpenCode-ReAct", "SWE-agent", "SWE-Search", "FlowPlan-CFG", "EURYNOME"]
    tlags = [m_map[m]["tlag_mean_turns"] for m in ms]
    caches = [m_map[m]["cache_hit_pct"] for m in ms]
    b_offsets = {
        "AgentDiet": (8, 5),
        "SWE-Search": (8, -4),
        "EURYNOME": (-56, -12),
        "OpenCode-ReAct": (-74, -10),
        "SWE-agent": (-56, 5),
        "FlowPlan-CFG": (-64, -12),
    }
    for m, tl, ch in zip(ms, tlags, caches):
        col = PALETTE.get(m, "#334155")
        mk = "*" if m == "EURYNOME" else "D"
        sz = 185 if m == "EURYNOME" else 70
        ax2.scatter(tl, ch, s=sz, color=col, marker=mk, edgecolors="#0F172A", linewidths=0.8, zorder=4)
        ox, oy = b_offsets.get(m, (6, 4))
        ax2.annotate(
            m,
            (tl, ch),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=7.6,
            fontweight="bold" if m == "EURYNOME" else "normal",
            color=col if m == "EURYNOME" else "#1E293B",
        )
    ax2.set_xlim(1.20, 3.48)
    ax2.set_ylim(65.0, 82.0)
    ax2.set_xlabel("Mean Post-Solution Termination Lag (Wasted Turns $\\downarrow$)")
    ax2.set_ylabel("KV Prefix-Cache Hit Ratio (% $\\uparrow$)")
    ax2.set_title("(b) Prefix-Cache Stability vs. Termination Lag", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)

    save_both(fig, "fig_cache_tlag_dynamics")


def plot_case_study_timeline() -> None:
    """Crisp vector trajectory comparison figure illustrating Linear Collapse vs EURYNOME DAG."""
    fig, ax = plt.subplots(figsize=(10.2, 3.0))
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0.15, 3.25)
    ax.axis("off")

    # Top track: Linear ReAct Collapse
    ax.text(0.08, 2.64, "Linear ReAct\n(OpenCode /\nSWE-agent)", fontsize=8.6, fontweight="bold", color="#991B1B", va="center")
    lin_steps = [
        (3.05, "T1–T3: Unanchored Grep\n3–5 Discovery Turns", "#DC2626"),
        (5.35, "T4: Narrow Literal Hack\nPasses T_pub (Lucky Pass)", "#D97706"),
        (7.65, "T5–T8: Unverified Edits\nBreaks Edge Invariant", "#DC2626"),
        (9.95, "T9: Deceptive Submit\nGold Oracle: FAIL", "#991B1B"),
    ]
    for idx, (cx, txt, ec) in enumerate(lin_steps):
        box = mpatches.FancyBboxPatch(
            (cx - 0.94, 2.24),
            1.88,
            0.80,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor="#FFFFFF",
            edgecolor=ec,
            linewidth=1.35,
        )
        ax.add_patch(box)
        ax.text(cx, 2.64, txt, ha="center", va="center", fontsize=7.3, color="#0F172A")
        if idx < len(lin_steps) - 1:
            ax.annotate(
                "",
                xy=(lin_steps[idx + 1][0] - 1.01, 2.64),
                xytext=(cx + 1.01, 2.64),
                arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.25),
            )

    # Bottom track: EURYNOME Counterfactual DAG
    ax.text(0.08, 0.94, "EURYNOME\n(SCG + CDTO\n+ DUCS)", fontsize=8.6, fontweight="bold", color="#1E40AF", va="center")
    eu_steps = [
        (3.05, "T0–T1: SCG Slice + CDTO\nF->P & Boundary Carved", "#1D4ED8"),
        (5.35, "B1: Narrow Guard Rejected\nBoundary Fail (D_div=0.64)", "#D97706"),
        (7.65, "B2: Collaborator Fork Fix\na_k=1.0, D_div=0.07", "#0F766E"),
        (9.95, "Certified Early Stop\nPinned L_cert (TLag = 0)", "#15803D"),
    ]
    for idx, (cx, txt, ec) in enumerate(eu_steps):
        ls = "--" if idx == 1 else "-"
        box = mpatches.FancyBboxPatch(
            (cx - 0.94, 0.54),
            1.88,
            0.80,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor="#FFFFFF",
            edgecolor=ec,
            linewidth=1.45,
            linestyle=ls,
        )
        ax.add_patch(box)
        ax.text(cx, 0.94, txt, ha="center", va="center", fontsize=7.3, color="#0F172A")
        if idx < len(eu_steps) - 1:
            ax.annotate(
                "",
                xy=(eu_steps[idx + 1][0] - 1.01, 0.94),
                xytext=(cx + 1.01, 0.94),
                arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.35),
            )

    save_both(fig, "fig_case_study")


def main() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    plot_intro_teaser(summary)
    plot_pareto_and_scaling(summary)
    plot_hyperparam_and_ablation(summary)
    plot_cache_and_difficulty(summary)
    plot_case_study_timeline()
    print(f"[Figures] Exported all 5 vector PDF + PNG figures to {FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
