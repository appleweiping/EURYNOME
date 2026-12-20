#!/usr/bin/env python3
"""
benchmarks/plot_figures.py — Publication-Grade Vector PDF Figure Generator for EURYNOME.

Reads ONLY real executed benchmark summaries from benchmarks/results/summary_metrics.json
and exports crisp vector PDFs (+ PNG previews) to papers/shared/figures/:
  1. fig_intro_teaser.pdf        — 1:1 Square Top-Right Teaser (Resolution, Overfitting, Unverified Claims, Undo & KV Cache)
  2. fig_pareto_scaling.pdf      — Full-Benchmark Iso-Budget Accuracy–Token Pareto Frontiers (GPT-6-Astra & GPT-5.6-Sol)
  3. fig_hyperparam_ablation.pdf — Full-Benchmark Component & Policy Ablations + Accuracy–Token Ablation Trade-Off
  4. fig_cache_tlag_dynamics.pdf — Patch-Complexity Stratification & KV Prefix-Cache vs. Termination Lag
  5. fig_case_study.pdf          — Side-by-side Trajectory Timeline (Linear Collapse vs. EURYNOME Certified DAG)

NOTE: Custom architecture artwork papers/shared/figures/eurynome_framework.{pdf,png} is NEVER modified by this script.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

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


def display_name(m_name: str) -> str:
    return "EURYNOME (Ours)" if m_name == "EURYNOME" else m_name


def save_both(fig: plt.Figure, stem: str) -> None:
    assert stem != "eurynome_framework", "Protected custom framework diagram must never be overwritten!"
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
    short_labels = ["OpenCode-\nReAct", "SWE-\nagent", "Agent-\nDiet", "SWE-\nSearch", "EURYNOME\n(Ours)"]

    resolved = [m_map[m]["resolved_pct"] for m in methods]
    osr = [m_map[m]["osr_pct"] for m in methods]
    ucr = [m_map[m]["dcr_pct"] for m in methods]
    pur = [m_map[m]["pur_gold_pct"] for m in methods]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(4.55, 4.55), gridspec_kw={"height_ratios": [1.12, 1.0], "hspace": 0.38}
    )

    x = np.arange(len(methods))
    w = 0.27
    b1 = ax1.bar(x - w, resolved, width=w, color="#1D4ED8", edgecolor="#0F172A", linewidth=0.6, label="Resolved % ($\\uparrow$)")
    ax1.bar(x, osr, width=w, color="#DC2626", edgecolor="#0F172A", linewidth=0.6, label="Overfit OSR % ($\\downarrow$)")
    ax1.bar(x + w, ucr, width=w, color="#D97706", edgecolor="#0F172A", linewidth=0.6, label="Unverified UCR % ($\\downarrow$)")

    n_main = m_map["EURYNOME"]["N"]
    for bar in b1:
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.4,
            f"{bar.get_height():.2f}",
            ha="center",
            va="bottom",
            fontsize=6.6,
            fontweight="bold",
            color="#1E3A8A",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=7.8)
    ax1.set_ylabel(f"Rate across N={n_main} Tasks (%)", fontsize=8.8)
    ax1.set_ylim(0, 122)
    ax1.set_title("(a) Resolution vs. Overfitting & Unverified Claims", fontweight="bold", fontsize=9.0)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(
        loc="upper center",
        ncol=3,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=6.2,
        columnspacing=0.55,
        handletextpad=0.30,
        handlelength=1.3,
    )

    caches = [m_map[m]["cache_hit_pct"] for m in methods]
    ax2_r = ax2.twinx()
    p_bars = ax2.bar(
        x - 0.16,
        pur,
        width=0.30,
        color="#E11D48",
        alpha=0.88,
        edgecolor="#0F172A",
        linewidth=0.6,
        label="Patch Undo $\\mathrm{PUR}_{\\mathrm{gold}}$ % ($\\downarrow$)",
    )
    ax2_r.bar(
        x + 0.16,
        caches,
        width=0.30,
        color="#0F766E",
        alpha=0.88,
        edgecolor="#0F172A",
        linewidth=0.6,
        label="KV Cache Hit % ($\\uparrow$)",
    )

    for bar in p_bars:
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.30,
            f"{bar.get_height():.2f}%",
            ha="center",
            va="bottom",
            fontsize=6.6,
            color="#9F1239",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=7.8)
    ax2.set_ylabel("Patch Undo Rate (%)", color="#9F1239", fontsize=8.6)
    ax2_r.set_ylabel("KV Prefix-Cache Hit (%)", color="#0F766E", fontsize=8.6)
    ax2.set_ylim(0, max(max(pur) * 1.55, 8.2))
    ax2_r.set_ylim(0, 112)
    ax2.set_title("(b) Zero-Regression Pinning & Static-Slice Prefix Caching", fontweight="bold", fontsize=9.0)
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
        fontsize=6.6,
        columnspacing=0.8,
        handletextpad=0.4,
    )

    save_both(fig, "fig_intro_teaser")


def plot_pareto_and_scaling(summary: Dict[str, Any]) -> None:
    """Two-panel full-benchmark (N=75) Accuracy-Token Pareto Frontiers across GPT-6-Astra and GPT-5.6-Sol."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.65), gridspec_kw={"wspace": 0.25})

    astra_offsets = {
        "EURYNOME": (-52, 8),
        "FlowPlan-CFG": (-44, 8),
        "SWE-agent": (-28, -13),
        "AutoCodeRover": (-24, -14),
        "OpenCode-ReAct": (-74, -5),
        "Agentless": (7, -4),
        "SWE-Search": (7, -3),
        "AgentDiet": (7, -4),
        "OpenCode-BestOf3": (7, -3),
    }
    sol_offsets = {
        "EURYNOME": (-46, 8),
        "AutoCodeRover": (-72, 6),
        "OpenCode-ReAct": (-24, 9),
        "SWE-agent": (-58, -2),
        "FlowPlan-CFG": (-66, -10),
        "Agentless": (7, -4),
        "AgentDiet": (-48, 6),
        "OpenCode-BestOf3": (7, 2),
        "SWE-Search": (-54, -8),
    }

    panels = [
        (ax1, "gpt-6-astra", "(a) GPT-6-Astra Pareto Frontier", astra_offsets, (8, 126), (18, 98)),
        (ax2, "gpt-5.6-sol", "(b) GPT-5.6-Sol Pareto Frontier", sol_offsets, (12, 132), (36, 95)),
    ]

    for ax, bb, title_prefix, offsets, xlim, ylim in panels:
        m_map = summary["main_overall"][bb]
        n_main = m_map["EURYNOME"]["N"]
        for m_name, stats_d in m_map.items():
            tok_k = stats_d["mean_tokens"] / 1000.0
            res = stats_d["resolved_pct"]
            col = PALETTE.get(m_name, "#334155")
            marker = "*" if m_name == "EURYNOME" else "o"
            sz = 195 if m_name == "EURYNOME" else 70
            ax.scatter(tok_k, res, s=sz, color=col, marker=marker, edgecolors="#0F172A", linewidths=0.8, zorder=4)
            ox, oy = offsets.get(m_name, (6, 3))
            ax.annotate(
                display_name(m_name),
                (tok_k, res),
                xytext=(ox, oy),
                textcoords="offset points",
                fontsize=7.6,
                fontweight="bold" if m_name == "EURYNOME" else "normal",
                color=col if m_name == "EURYNOME" else "#1E293B",
            )
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Mean Global Token Consumption per Task ($\\times 10^3$)")
        ax.set_ylabel("Gold-Oracle Resolution Rate (%)")
        ax.set_title(f"{title_prefix} ($N={n_main}$)", fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)

    save_both(fig, "fig_pareto_scaling")


def plot_hyperparam_and_ablation(summary: Dict[str, Any]) -> None:
    """Two-panel full-benchmark (N=75) Component & Simplex-Policy Ablation Resolution and Efficiency Trade-Off."""
    ab_map = summary["ablations"]
    n_ab = ab_map.get("EURYNOME (Full)", {}).get("N", 75)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.55), gridspec_kw={"wspace": 0.30})

    ab_keys: List[Tuple[str, str, str]] = [
        ("EURYNOME (Full)", "EURYNOME (Ours)", "#1D4ED8"),
        ("EURYNOME-w/o-SCG", "w/o SCG", "#D97706"),
        ("EURYNOME-w/o-DUCS", "w/o DUCS", "#991B1B"),
        ("EURYNOME-w/o-CDTO-Carve", "w/o CDTO-Carve", "#DC2626"),
        ("EURYNOME-w/o-CDTO-Div", "w/o CDTO-Div", "#EA580C"),
        ("EURYNOME-DUCS-Softmax", "DUCS-Softmax", "#64748B"),
        ("EURYNOME-DUCS-Thompson", "DUCS-Thompson", "#0284C7"),
        ("EURYNOME-DUCS-UCT", "DUCS-UCT", "#0F766E"),
    ]

    vals = [ab_map[k]["resolved_pct"] for k, _, _ in ab_keys]
    lbls = [lbl for _, lbl, _ in ab_keys]
    cols = [c for _, _, c in ab_keys]
    y_pos = np.arange(len(ab_keys))

    bars = ax1.barh(y_pos, vals, color=cols, edgecolor="#0F172A", linewidth=0.6, height=0.66)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(lbls, fontsize=8.3)
    ax1.invert_yaxis()
    ax1.set_xlabel(f"Overall Gold-Oracle Resolution Rate (%, $N={n_ab}$)")
    ax1.set_xlim(74.0, 96.2)
    for idx, b in enumerate(bars):
        ax1.text(
            b.get_width() + 0.30,
            b.get_y() + b.get_height() / 2,
            f"{b.get_width():.2f}%",
            va="center",
            fontsize=7.8,
            fontweight="bold" if idx == 0 else "normal",
            color="#1E3A8A" if idx == 0 else "#0F172A",
        )
    ax1.set_title("(a) Module & Simplex-Policy Ablations", fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel B: Accuracy vs. Mean Global Token Consumption across the N=75 Ablation Variants
    ab_offsets = {
        "EURYNOME (Ours)": (8, 5),
        "w/o SCG": (-46, 7),
        "w/o DUCS": (-30, -14),
        "w/o CDTO-Carve": (-26, -14),
        "w/o CDTO-Div": (8, -2),
        "DUCS-Softmax": (-34, 8),
        "DUCS-Thompson": (8, -4),
        "DUCS-UCT": (-56, 6),
    }
    for k, lbl, col in ab_keys:
        d = ab_map[k]
        tok_k = d["mean_tokens"] / 1000.0
        res = d["resolved_pct"]
        is_full = k == "EURYNOME (Full)"
        ax2.scatter(
            tok_k,
            res,
            s=195 if is_full else 72,
            color=col,
            marker="*" if is_full else "D",
            edgecolors="#0F172A",
            linewidths=0.8,
            zorder=5 if is_full else 4,
        )
        ox, oy = ab_offsets.get(lbl, (6, 4))
        ax2.annotate(
            lbl,
            (tok_k, res),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=7.6,
            fontweight="bold" if is_full else "normal",
            color=col if is_full else "#1E293B",
        )

    ax2.set_xlim(54, 134)
    ax2.set_ylim(79.5, 92.6)
    ax2.set_xlabel("Mean Global Token Consumption per Task ($\\times 10^3$)")
    ax2.set_ylabel("Gold-Oracle Resolution Rate (%)")
    ax2.set_title(f"(b) Ablation Accuracy–Token Frontier ($N={n_ab}$)", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)

    save_both(fig, "fig_hyperparam_ablation")


def plot_cache_and_difficulty(summary: Dict[str, Any]) -> None:
    bb = "gpt-6-astra"
    diff_map = summary["main_by_difficulty"][bb]
    m_map = summary["main_overall"][bb]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.65), gridspec_kw={"wspace": 0.28})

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
            label=display_name(m),
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Single-File\n(1 file)", "Cross-Module\n($\\geq 2$ files)", "Overall\n($N=75$)"])
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Gold-Oracle Resolution Rate (%)")
    ax1.set_title("(a) Resolution by Patch Complexity (# Files)", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=7.2)

    ms = ["AgentDiet", "OpenCode-ReAct", "SWE-agent", "SWE-Search", "FlowPlan-CFG", "EURYNOME"]
    tlags = [m_map[m]["tlag_mean_turns"] for m in ms]
    caches = [m_map[m]["cache_hit_pct"] for m in ms]
    b_offsets = {
        "AgentDiet": (8, 5),
        "SWE-Search": (8, -4),
        "EURYNOME": (-74, -13),
        "OpenCode-ReAct": (-74, -10),
        "SWE-agent": (-56, 5),
        "FlowPlan-CFG": (-64, -12),
    }
    for m, tl, ch in zip(ms, tlags, caches):
        col = PALETTE.get(m, "#334155")
        mk = "*" if m == "EURYNOME" else "D"
        sz = 195 if m == "EURYNOME" else 70
        ax2.scatter(tl, ch, s=sz, color=col, marker=mk, edgecolors="#0F172A", linewidths=0.8, zorder=4)
        ox, oy = b_offsets.get(m, (6, 4))
        ax2.annotate(
            display_name(m),
            (tl, ch),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=7.6,
            fontweight="bold" if m == "EURYNOME" else "normal",
            color=col if m == "EURYNOME" else "#1E293B",
        )
    ax2.set_xlim(1.20, 3.48)
    ax2.set_ylim(65.0, 82.0)
    ax2.set_xlabel("Mean Post-Solution Termination Lag (Turns $\\downarrow$)")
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

    ax.text(0.08, 2.64, "Linear ReAct\n(OpenCode-ReAct /\nSWE-agent)", fontsize=8.4, fontweight="bold", color="#991B1B", va="center")
    lin_steps = [
        (3.05, "T1–T3: Unanchored Grep\n3–5 Discovery Turns", "#DC2626"),
        (5.35, "T4: Narrow Literal Guard\nPasses T_pub (Lucky Pass)", "#D97706"),
        (7.65, "T5–T8: Unverified Edits\nBreaks Edge Invariant", "#DC2626"),
        (9.95, "T9: Unverified Submit\nGold Oracle: FAIL", "#991B1B"),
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
        ax.text(cx, 2.64, txt, ha="center", va="center", fontsize=7.2, color="#0F172A")
        if idx < len(lin_steps) - 1:
            ax.annotate(
                "",
                xy=(lin_steps[idx + 1][0] - 1.01, 2.64),
                xytext=(cx + 1.01, 2.64),
                arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.25),
            )

    ax.text(0.08, 0.94, "EURYNOME (Ours)\n(SCG + CDTO\n+ DUCS)", fontsize=8.4, fontweight="bold", color="#1E40AF", va="center")
    eu_steps = [
        (3.05, "T0–T1: SCG Slice + CDTO\nF->P & Boundary Carved", "#1D4ED8"),
        (5.35, "B1: Narrow Guard Flagged\nBoundary Fail (D_div=0.6400)", "#D97706"),
        (7.65, "B2: Collaborator Fork Fix\na_2=1.0000, D_div=0.0700", "#0F766E"),
        (9.95, "Certified Immediate Stop\nPinned L_cert (TLag = 0.00)", "#15803D"),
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
        ax.text(cx, 0.94, txt, ha="center", va="center", fontsize=7.2, color="#0F172A")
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
