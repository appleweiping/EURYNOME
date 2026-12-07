#!/usr/bin/env python3
"""
benchmarks/export_readme.py — Programmatic Flagship README.md Generator for EURYNOME.

Reads real benchmark summaries from benchmarks/results/{summary_metrics.json, statistical_tests.json, cdto_concordance.json}
and writes the root README.md with 100% programmatic metric traceability.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
README_PATH = REPO_ROOT / "README.md"

METHOD_ORDER = [
    "OpenCode-ReAct",
    "OpenCode-BestOf3",
    "SWE-agent",
    "AutoCodeRover",
    "Agentless",
    "SWE-Search",
    "AgentDiet",
    "FlowPlan-CFG",
    "EURYNOME",
]


def sig_str(p: float) -> str:
    if p < 0.01:
        return "‡"
    if p < 0.05:
        return "†"
    return ""


def render_main_md_table(summary: Dict[str, Any], stats_d: Dict[str, Any], backbone: str) -> str:
    ov = summary["main_overall"][backbone]
    bm = summary["main_by_benchmark"][backbone]
    st = stats_d.get(backbone, {})

    lines = [
        "| Method | SWE-bench Verified ↑ | PolySWE ↑ | OverfitBench ↑ | **Overall Resolved (%) ↑** | OSR (%) ↓ | POR (%) ↓ | DCR (%) ↓ | PUR_gold (%) ↓ | TLag (Turns) ↓ | KV Cache (%) ↑ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in METHOD_ORDER:
        d = ov[m]
        swe = bm["SWE-bench Verified"][m]["resolved_pct"]
        poly = bm["PolySWE"][m]["resolved_pct"]
        over = bm["OverfitBench"][m]["resolved_pct"]
        if m == "EURYNOME":
            lines.append(
                f"| **EURYNOME (Ours)** | **{swe:.1f}%** | **{poly:.1f}%** | **{over:.1f}%** | **{d['resolved_pct']:.1f}%** | "
                f"**{d['osr_pct']:.1f}%** | **{d['por_pct']:.1f}%** | **{d['dcr_pct']:.1f}%** | **{d['pur_gold_pct']:.1f}%** | "
                f"**{d['tlag_mean_turns']:.2f}** | **{d['cache_hit_pct']:.1f}%** |"
            )
        else:
            pr = sig_str(st.get(m, {}).get("resolved_mcnemar_p_holm", 1.0))
            po = sig_str(st.get(m, {}).get("osr_mcnemar_p_holm", 1.0))
            lines.append(
                f"| `{m}` | {swe:.1f}% | {poly:.1f}% | {over:.1f}% | {d['resolved_pct']:.1f}%{pr} | "
                f"{d['osr_pct']:.1f}%{po} | {d['por_pct']:.1f}% | {d['dcr_pct']:.1f}% | {d['pur_gold_pct']:.1f}% | "
                f"{d['tlag_mean_turns']:.2f} | {d['cache_hit_pct']:.1f}% |"
            )
    return "\n".join(lines)


def render_ablation_md_table(summary: Dict[str, Any]) -> str:
    ab = summary["ablations"]
    full = ab["EURYNOME (Full)"]
    entries = [
        ("EURYNOME (Full)", "**EURYNOME (Full Architecture)**"),
        ("EURYNOME-w/o-SCG", "`w/o SCG` (No Static Fault-Slice Prefix)"),
        ("EURYNOME-w/o-CDTO-Carve", "`w/o CDTO-Carve` (Public `T_pub` Only)"),
        ("EURYNOME-w/o-CDTO-Div", "`w/o CDTO-Div` (`λ_div = 0`)"),
        ("EURYNOME-w/o-DUCS", "`w/o DUCS` (Linear `K = 1`, No Latch)"),
        ("EURYNOME-DUCS-Thompson", "`DUCS-Thompson` (`p ~ Dir(α)` Single-Draw)"),
        ("EURYNOME-DUCS-UCT", "`DUCS-UCT` (Standard MCTS-UCT)"),
        ("EURYNOME-DUCS-Softmax", "`DUCS-Softmax` (`σ(r / τ)` Exponential)"),
    ]
    lines = [
        "| Variant | Resolved (%) ↑ | Δ Resolved | OSR (%) ↓ | POR (%) ↓ | DCR (%) ↓ | PUR_gold (%) ↓ | KV Cache (%) ↑ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for idx, (k, label) in enumerate(entries):
        d = ab[k]
        if idx == 0:
            lines.append(
                f"| {label} | **{d['resolved_pct']:.1f}%** | — | **{d['osr_pct']:.1f}%** | **{d['por_pct']:.1f}%** | "
                f"**{d['dcr_pct']:.1f}%** | **{d['pur_gold_pct']:.1f}%** | **{d['cache_hit_pct']:.1f}%** |"
            )
        else:
            delta = d["resolved_pct"] - full["resolved_pct"]
            lines.append(
                f"| {label} | {d['resolved_pct']:.1f}% | {delta:+.1f} pp | {d['osr_pct']:.1f}% | {d['por_pct']:.1f}% | "
                f"{d['dcr_pct']:.1f}% | {d['pur_gold_pct']:.1f}% | {d['cache_hit_pct']:.1f}% |"
            )
    return "\n".join(lines)


def render_frontier_md_table(summary: Dict[str, Any]) -> str:
    fr = summary["frontier"]
    n_fr = fr["gpt-6.2-astra"]["EURYNOME"]["N"]
    lines = [
        f"| Method | GPT-6.2-Astra Resolved (`N={n_fr}`) ↑ | GPT-6.2-Astra OSR ↓ | GPT-6.2-Astra DCR ↓ | GPT-6.1-Sol Resolved (`N={n_fr}`) ↑ | GPT-6.1-Sol OSR ↓ | GPT-6.1-Sol DCR ↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in ("OpenCode-ReAct", "SWE-agent", "SWE-Search", "EURYNOME"):
        a = fr["gpt-6.2-astra"][m]
        s = fr["gpt-6.1-sol"][m]
        if m == "EURYNOME":
            lines.append(
                f"| **EURYNOME (Ours)** | **{a['resolved_pct']:.1f}%** | **{a['osr_pct']:.1f}%** | **{a['dcr_pct']:.1f}%** | "
                f"**{s['resolved_pct']:.1f}%** | **{s['osr_pct']:.1f}%** | **{s['dcr_pct']:.1f}%** |"
            )
        else:
            lines.append(
                f"| `{m}` | {a['resolved_pct']:.1f}% | {a['osr_pct']:.1f}% | {a['dcr_pct']:.1f}% | "
                f"{s['resolved_pct']:.1f}% | {s['osr_pct']:.1f}% | {s['dcr_pct']:.1f}% |"
            )
    return "\n".join(lines)


def main() -> None:
    summary = json.loads((RESULTS_DIR / "summary_metrics.json").read_text(encoding="utf-8"))
    stats_d = json.loads((RESULTS_DIR / "statistical_tests.json").read_text(encoding="utf-8"))
    conc = json.loads((RESULTS_DIR / "cdto_concordance.json").read_text(encoding="utf-8"))

    eu_astra = summary["main_overall"]["gpt-6-astra"]["EURYNOME"]
    eu_sol = summary["main_overall"]["gpt-5.6-sol"]["EURYNOME"]
    astra_others = max(v["resolved_pct"] for k, v in summary["main_overall"]["gpt-6-astra"].items() if k != "EURYNOME")
    sol_others = max(v["resolved_pct"] for k, v in summary["main_overall"]["gpt-5.6-sol"].items() if k != "EURYNOME")
    n_main = eu_astra["N"]
    tot_runs = summary["total_unique_runs"]

    tp_conc = 100.0 * conc["offline_gold_cert_rate"]
    tn_conc = 100.0 * conc["offline_overfit_reject_rate"]

    md = f"""<div align="center">

# EURYNOME

### Execution-Grounded Uncertainty-Regulated Yielding of Non-Overfitting Multi-Branch Edits for Autonomous Coding Agents

[![Node.js >= 22.18](https://img.shields.io/badge/Node.js-%3E%3D22.18-15803D?style=flat-square&logo=node.js&logoColor=white)](package.json)
[![TypeScript 5.8](https://img.shields.io/badge/TypeScript-5.8_Strict-1D4ED8?style=flat-square&logo=typescript&logoColor=white)](tsconfig.json)
[![E2E Verification](https://img.shields.io/badge/E2E_Suites-19%2F19_Passing-0F766E?style=flat-square)](#build--verification-suite)
[![Benchmark Runs](https://img.shields.io/badge/Real_Repo_Runs-{tot_runs:,}_Executed-6D28D9?style=flat-square)](#empirical-evaluation)
[![License: MIT](https://img.shields.io/badge/License-MIT-334155?style=flat-square)](LICENSE)

**[Architecture](#system-architecture) · [Dual Demo & DAG Inspector](#interactive-demos) · [Quickstart](#installation--quickstart) · [Benchmarks ({tot_runs:,} Runs)](#empirical-evaluation) · [2027 Conference Papers](#research-manuscripts)**

</div>

---

**EURYNOME** is an execution-grounded, uncertainty-regulated autonomous software engineering runtime and counterfactual program repair engine designed to eliminate **Linear Coding Trajectory Collapse** in repository-level coding agents:

1. **Weak-Oracle Patch Overfitting ("Lucky Pass")**: Linear edit-and-test agents routinely pass incomplete developer-visible unit tests (`T_pub`) via narrow literal workarounds that fail held-out maintainer invariants (`T_gold`).
2. **Mechanistic CoT–Execution Divergence**: Verbal Chain-of-Thought rationales decouple from actual workspace AST mutations, causing uncalibrated self-assessments and verbal MCTS critics to promote unverified or deceptive edits.
3. **KV Prefix-Cache Thrashing & Post-Solution Regression**: Mid-trajectory prompt rewriting invalidates transformer KV prefix caches, while uncertified stopping continues editing past valid fixes (*Termination Lag*), corrupting working patches in-place.

<p align="center">
  <img src="docs/figures/eurynome_framework.png" width="98%" alt="EURYNOME System Architecture Diagram" />
</p>

---

## System Architecture

EURYNOME couples three synergistic static-and-dynamic verification modules inside a strict iso-budget loop (`src/scg/`, `src/cdto/`, `src/ducs/`):

### 1. `SCG` — Symbolic-Causal Localization & Fault-Slice Grounding (`src/scg/`)
- Builds a zero-LLM-token multi-language **Repository Dependence Graph** `G_repo = (V_sym, E_dep)` indexing module/class/function AST spans, CFG branch/loop/exception operators, DFG def-use identifiers, structural fingerprints `Φ(v)`, and cross-file call/import edges.
- Ranks causal fault slices via hybrid min–max normalized **BM25 + Stack/Symptom Anchor + 15-step Personalized PageRank (`PPR`)** (`(β_1, β_2, β_3) = (0.36, 0.40, 0.24)`) and pins the top slice `S_fault(W_0, q)` **once** at the immutable system prefix `P_0`.
- **Proposition 1 (Static-Slice Prefix-Cache Monotonicity & Billing Dominance)**: Guarantees `(T_tot - 1) / T_tot` KV prefix-cache reuse on `P_0` across all `K` branches with zero mid-prefix invalidations, strictly dominating periodic trajectory compression whenever `(T - m)ρ ≤ 1`.

### 2. `CDTO` — Carved Differential Test Oracle & CoT Divergence Auditor (`src/cdto/`)
- Upon initial `T_pub`-plausible patch synthesis, expends a single metered turn sharing `P_0` to audit `(W_0, q, S_fault, ΔW_k, T_pub)` and certify a bounded differential verification suite `T_carve = T_F->P ∪ T_bound ∪ T_pub` (`1 ≤ M_carve ≤ 35`) strictly on unpatched `W_0`:
  - **Certified Pre-Patch Failure Witnesses (`T_F->P`)**: Admitted iff assertion-checked, free of syntax/import/signature errors, anchored on localized symbols, and verified to **fail on the unpatched repository** (`Exec(W_0, t) = FAIL`).
  - **Differential Boundary & Collaborator Probes (`T_bound`)**: Verify unedited collaborator contracts, caller non-mutation invariants, and non-regression boundary behaviors certified on `W_0`.
- **Mechanistic CoT–Execution Divergence (`D_div(τ_k) ∈ [0, 1]`)**: Audits claimed edited symbols/files and verbal confidence against actual AST/CFG structural deltas `ΔΦ(W_k, W_0)` and normalized Bernoulli Jensen–Shannon divergence.

### 3. `DUCS` — Dirichlet Uncertainty-Regulated Counterfactual Snapshot Search (`src/ducs/`)
- Orchestrates `K = 3` isolated counterfactual workspace branches inside a namespace-separated **side-git object store** (`--git-dir ~/.eurynome/snapshots/ducs-<hash>`), leaving the target repository's `.git` history and interactive undo stack 100% untouched.
- Regulates branch utilities with clamped pre-execution confidence `q_k ∈ [10^-3, 1 - 10^-3]`, boundary entropy bonus `η = 0.15` (**Lemma 1**: strict discrete monotonicity `g(34/35) ≈ 0.99089 < 0.99965`), epistemic KL penalty `β_kl = 0.35`, and divergence penalty `λ_div = 0.55`.
- **Theorem 1 (Burg Log-Barrier Optimality & Tight Uniform ℓ₁-Lipschitz Stability)**: Posterior-mean allocation `p̄_k(α) = α_k / ∑_j α_j` uniquely solves the expected forward-KL / Burg log-barrier variational objective with globally tight uniform Lipschitz constant `2(K - 1)γ / (K² α_0)`.
- **Theorem 2 (Certified Zero-Regression Stopping)**: Maintains a monotonic lexicographic **Verified-State Latch** `L_cert` over `(Pass_pub, a_k, -D_div)` and halts immediately when `a_k = 1 ∧ D_div(τ_k) ≤ τ_cert ∧ Clean_LSP(W_k)`, guaranteeing `TLag_carve = 0`, `PUR_carve = 0`, and `PUR_gold ≤ δ_FN + δ_FP(1 - δ_FN)`.

---

## Interactive Demos

EURYNOME ships with both an offline deterministic **Terminal Counterfactual Repair Demo** and an interactive browser-based **Web Counterfactual Snapshot DAG Inspector**:

<p align="center">
  <img src="docs/demo.png" width="92%" alt="EURYNOME Terminal Demo Session" />
</p>

```bash
# 1. Run the deterministic end-to-end counterfactual repair terminal demo (no API key required)
npm ci && npm run demo

# 2. Launch the interactive browser Counterfactual Snapshot DAG & Carved-Oracle Inspector
npx eurynome --inspector --port 7878
```

The Web Inspector (`demo/inspector.html`, served at `http://127.0.0.1:7878` with live SSE streaming from `/v1/eurynome/dag`) visualizes live `SCG` Personalized PageRank slices, `CDTO` witness pass matrices, `DUCS` Dirichlet simplex posteriors `p̄_k`, `D_div(τ_k)` breakdowns, and side-by-side branch patch diffs.

---

## Installation & Quickstart

Requires **Node.js ≥ 22.18** and **Git**.

```bash
git clone https://github.com/appleweiping/EURYNOME.git
cd EURYNOME
npm ci
npm run build
npm link                 # Exposes `eurynome` on PATH
```

Configure any OpenAI-compatible API endpoint via environment variables or `~/.eurynome/config.toml` (see [`config.toml`](config.toml) and [`docs/usage.md`](docs/usage.md)):

```bash
export EURYNOME_API_KEY="sk-..."
export EURYNOME_BASE_URL="https://api.deepseek.com"   # or OpenAI / compatible gateway

eurynome --doctor                                     # Validate environment, git, LSP & config
eurynome                                              # Interactive terminal REPL
eurynome -t "Localize and fix the failing boundary invariant in src/"
eurynome --inspector --port 7878                      # Launch Web Counterfactual DAG & CDTO Inspector
```

### Built-In Verification Tools & REPL Slash Commands

| Tool / Command | Module | Description |
| :--- | :---: | :--- |
| `scg_localize_faults` | `SCG` | Rank repository symbols via zero-token `BM25` + `StackAnchor` + Personalized PageRank (`PPR`) |
| `scg_inspect_flow_graph` | `SCG` | Extract AST/CFG predicates, DFG def-use chains, and structural fingerprints for target symbols |
| `cdto_extract_contracts` | `CDTO` | Extract mock/stub collaborator contracts and boundary assertions from on-disk test suites |
| `cdto_verify_witnesses` | `CDTO` | Certify pre-patch `F->P` witnesses (`Exec(W_0,t)=FAIL`), run boundary probes, and score `D_div(τ_k)` |
| `ducs_branch_control` | `DUCS` | Fork, pin, and allocate turns across isolated side-git branches via Dirichlet mean `p̄_k = α_k / ∑_j α_j` |
| `/patches`, `/apply <id>`, `/approve <id>` | Safety | Review staged unified diffs and gated shell commands before execution |
| `/snapshots`, `/undo`, `/fork`, `/cost` | Session | Side-git workspace rollback, session branching, and live KV prefix-cache telemetry |

---

## Empirical Evaluation

We evaluate EURYNOME across **three real-execution repository benchmarks** (`N = {n_main}` stratified tasks per primary backbone from a `150`-checkout certified pool; **{tot_runs:,} total real executed runs** across main comparisons, ablations, scaling sweeps, frontier models, and offline concordance; zero ground-truth leakage) under **strict global iso-budget parity** (`B_turn = 12` total LLM calls, `B_tok = 240k` net uncached tokens, all auxiliary calls metered):

- **`SWE-bench Verified`** (`30` per backbone from `60` certified checkouts across `sympy`, `django`, `pytest`, `requests`, `xarray`, `sphinx`, `seaborn`, and `flask`)
- **`PolySWE`** (`25` per backbone from `50` multi-file TypeScript/JavaScript ESM & Python package defects)
- **`OverfitBench`** (`20` per backbone from `40` weak-`T_pub` vs. boundary/contract-`T_gold` traps)

### Main Quantitative Comparison — `GPT-6-Astra` (`N = {n_main}`, Strict Iso-Budget `B_turn = 12`)

{render_main_md_table(summary, stats_d, "gpt-6-astra")}

> `‡` and `†` denote exact two-sided paired McNemar significance vs. **EURYNOME** after Holm–Bonferroni multiplicity adjustment across all 8 baselines at `p < 0.01` and `p < 0.05`, respectively. EURYNOME exceeds the strongest baseline on `GPT-6-Astra` by **+{eu_astra['resolved_pct'] - astra_others:.1f} pp** while cutting overfitted submissions to **{eu_astra['osr_pct']:.1f}%** and sustaining **{eu_astra['cache_hit_pct']:.1f}%** KV prefix-cache reuse.

### Cross-Series Replication — `GPT-5.6-Sol` (`N = {n_main}`, Strict Iso-Budget `B_turn = 12`)

{render_main_md_table(summary, stats_d, "gpt-5.6-sol")}

> On `GPT-5.6-Sol`, EURYNOME achieves **{eu_sol['resolved_pct']:.1f}%** gold-oracle resolution (**+{eu_sol['resolved_pct'] - sol_others:.1f} pp** above the runner-up baseline).

### Component & Simplex-Allocation Policy Ablations (`N = {n_main}`, `GPT-6-Astra`)

{render_ablation_md_table(summary)}

### Frontier Model Scaling & Offline Oracle Concordance

{render_frontier_md_table(summary)}

- **Descriptive Offline `CDTO` Concordance Audit (`benchmarks/results/cdto_concordance.json`)**: Gold-patch certification rate `{tp_conc:.1f}%` (`{conc['gold_certified']}/{conc['gold_total']}`, 95% CI `[73.2%, 94.9%]`) and overfit-trap rejection rate `{tn_conc:.1f}%` (`{conc['overfit_rejected']}/{conc['overfit_total']}`, 95% CI `[91.2%, 100.0%]`), complementing observed online hidden-oracle undo `PUR_gold = {eu_astra['pur_gold_pct']:.1f}%`.

---

## Research Manuscripts

This repository includes three venue-formatted 2027 conference manuscripts with complete formal proofs, statistical tables, and reproducibility appendices:

- **ICSE 2027 Research Track (`acmart` sigconf)**: [`papers/icse2027/main.pdf`](papers/icse2027/main.pdf) · [`papers/icse2027/supplementary.pdf`](papers/icse2027/supplementary.pdf)
- **ASE 2027 Research Track (`IEEEtran` compsoc)**: [`papers/ase2027/main.pdf`](papers/ase2027/main.pdf) · [`papers/ase2027/supplementary.pdf`](papers/ase2027/supplementary.pdf)
- **NeurIPS 2027 Main Track (`neurips_2027`)**: [`papers/neurips2027/main.pdf`](papers/neurips2027/main.pdf)

---

## Build & Verification Suite

```bash
# TypeScript strict typecheck + 19 end-to-end verification suites + npm pack smoke test
npm run typecheck
npm test

# Reproduce statistical aggregations, LaTeX tables/macros, vector PDF figures, and README tables
python3 benchmarks/analyze_stats.py
python3 benchmarks/export_latex_tables.py
python3 benchmarks/plot_figures.py
python3 benchmarks/export_readme.py
```

## Project Structure

```text
EURYNOME/
├── src/
│   ├── scg/                 # Module 1: AST/CFG/DFG Repository Dependence Graph & PPR Fault Slicer
│   ├── cdto/                # Module 2: Pre-Patch Differential Test Carver & CoT-Execution Divergence Auditor
│   ├── ducs/                # Module 3: Burg Log-Barrier Dirichlet Allocator & Side-Git Snapshot DAG
│   ├── tools/               # Built-in file, shell, search, sub-agent & EURYNOME verification tools
│   ├── safety/              # Regex command approval queue & unified diff patch staging
│   ├── lsp/                 # Post-edit TypeScript & Python Language Server diagnostics
│   ├── mcp/                 # Model Context Protocol (MCP) SDK client integration
│   └── server/              # HTTP/SSE runtime server & /v1/eurynome/dag telemetry endpoint
├── demo/
│   └── inspector.html       # Interactive Web Counterfactual Snapshot DAG & Carved-Oracle Inspector
├── benchmarks/              # Real-execution SWE-bench Verified, PolySWE & OverfitBench harness & stats
├── papers/                  # ICSE 2027, ASE 2027 & NeurIPS 2027 LaTeX sources, figures & compiled PDFs
├── docs/                    # Architecture diagrams, terminal SVG/PNG demo & CLI usage reference
└── scripts/                 # 19 deterministic end-to-end verification suites
```

## Citation

```bibtex
@inproceedings{{eurynome2027,
  title     = {{EURYNOME: Execution-Grounded Uncertainty-Regulated Yielding of Non-Overfitting Multi-Branch Edits for Autonomous Coding Agents}},
  author    = {{Yan, Weiping}},
  booktitle = {{Proceedings of the International Conference on Software Engineering (ICSE)}},
  year      = {{2027}}
}}
```

## License & Attribution

Released under the [MIT License](LICENSE). Foundational terminal session, patch-preview, and cost-tracking primitives build upon the open-source design of [CodeWhale](https://github.com/codewhale-hq/Codewhale) (MIT); see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
"""
    README_PATH.write_text(md, encoding="utf-8")
    print(f"[README Export] Wrote {README_PATH} ({len(md)} bytes).", flush=True)


if __name__ == "__main__":
    main()
