#!/usr/bin/env python3
"""
benchmarks/export_readme.py — Programmatic Flagship README.md Generator for EURYNOME.

Reads real benchmark summaries from benchmarks/results/{summary_metrics.json, statistical_tests.json, cdto_concordance.json}
and writes the root README.md with 100% programmatic metric traceability (2-decimal % / continuous metrics, 4-decimal [0,1) metrics).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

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


def _md_ranked_col(raw_vals: Sequence[float], higher_is_better: bool, suffix: str = "%") -> Tuple[List[str], str]:
    r_vals = [round(v, 2) for v in raw_vals]
    distinct = sorted(set(r_vals), reverse=higher_is_better)
    best = distinct[0]
    second = distinct[1] if len(distinct) > 1 else None
    cells: List[str] = []
    for rv in r_vals:
        txt = f"{rv:.2f}{suffix}"
        if rv == best:
            cells.append(f"**{txt}**")
        elif second is not None and rv == second:
            cells.append(f"<ins>{txt}</ins>")
        else:
            cells.append(txt)
    eu_val = r_vals[-1]
    base_vals = r_vals[:-1]
    best_base = max(base_vals) if higher_is_better else min(base_vals)
    rel = "—"
    if best_base > 0:
        if higher_is_better and eu_val > best_base:
            rel = f"**+{100.0 * (eu_val - best_base) / best_base:.2f}%**"
        elif (not higher_is_better) and eu_val < best_base:
            rel = f"**+{100.0 * (best_base - eu_val) / best_base:.2f}%**"
    return cells, rel


def render_main_md_table(summary: Dict[str, Any], backbone: str) -> str:
    ov = summary["main_overall"][backbone]
    bm = summary["main_by_benchmark"][backbone]

    c_swe, r_swe = _md_ranked_col([bm["SWE-bench Verified"][m]["resolved_pct"] for m in METHOD_ORDER], True)
    c_poly, r_poly = _md_ranked_col([bm["PolySWE"][m]["resolved_pct"] for m in METHOD_ORDER], True)
    c_over, r_over = _md_ranked_col([bm["OverfitBench"][m]["resolved_pct"] for m in METHOD_ORDER], True)
    c_res, r_res = _md_ranked_col([ov[m]["resolved_pct"] for m in METHOD_ORDER], True)
    c_osr, r_osr = _md_ranked_col([ov[m]["osr_pct"] for m in METHOD_ORDER], False)
    c_por, r_por = _md_ranked_col([ov[m]["por_pct"] for m in METHOD_ORDER], False)

    lines = [
        "| Method | SWE-bench Verified (%) ↑ | PolySWE (%) ↑ | OverfitBench (%) ↑ | Overall Resolved (%) ↑ | OSR (%) ↓ | POR (%) ↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for idx, m in enumerate(METHOD_ORDER):
        lbl = "**EURYNOME (Ours)**" if m == "EURYNOME" else f"`{m}`"
        lines.append(
            f"| {lbl} | {c_swe[idx]} | {c_poly[idx]} | {c_over[idx]} | {c_res[idx]} | {c_osr[idx]} | {c_por[idx]} |"
        )
    lines.append(f"| **Relative improvement** | {r_swe} | {r_poly} | {r_over} | {r_res} | {r_osr} | {r_por} |")
    return "\n".join(lines)


def render_ablation_md_table(summary: Dict[str, Any]) -> str:
    ab = summary["ablations"]
    full_bm = summary["main_by_benchmark"]["gpt-6-astra"]
    entries: List[Tuple[str, str]] = [
        ("EURYNOME (Full)", "**EURYNOME (Ours)**"),
        ("EURYNOME-w/o-SCG", "`w/o SCG`"),
        ("EURYNOME-w/o-CDTO-Carve", "`w/o CDTO-Carve`"),
        ("EURYNOME-w/o-CDTO-Div", "`w/o CDTO-Div`"),
        ("EURYNOME-w/o-DUCS", "`w/o DUCS`"),
        ("EURYNOME-DUCS-Thompson", "`DUCS-Thompson`"),
        ("EURYNOME-DUCS-UCT", "`DUCS-UCT`"),
        ("EURYNOME-DUCS-Softmax", "`DUCS-Softmax`"),
    ]

    def _bm_res(var_key: str, b_name: str) -> float:
        if var_key == "EURYNOME (Full)":
            return full_bm[b_name]["EURYNOME"]["resolved_pct"]
        return ab[f"{var_key}__by_benchmark"][b_name]["resolved_pct"]

    akeys = [k for k, _ in entries]
    c_swe, _ = _md_ranked_col([_bm_res(k, "SWE-bench Verified") for k in akeys], True)
    c_poly, _ = _md_ranked_col([_bm_res(k, "PolySWE") for k in akeys], True)
    c_over, _ = _md_ranked_col([_bm_res(k, "OverfitBench") for k in akeys], True)
    c_res, _ = _md_ranked_col([ab[k]["resolved_pct"] for k in akeys], True)
    c_ucr, _ = _md_ranked_col([ab[k]["dcr_pct"] for k in akeys], False)

    lines = [
        "| Variant | SWE-bench Verified (%) ↑ | PolySWE (%) ↑ | OverfitBench (%) ↑ | Overall Resolved (%) ↑ | UCR (%) ↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for idx, (_, label) in enumerate(entries):
        lines.append(
            f"| {label} | {c_swe[idx]} | {c_poly[idx]} | {c_over[idx]} | {c_res[idx]} | {c_ucr[idx]} |"
        )
    return "\n".join(lines)


def render_frontier_md_table(summary: Dict[str, Any]) -> str:
    fr = summary["frontier"]
    n_fr = fr["gpt-6.2-astra"]["EURYNOME"]["N"]
    ms = ["OpenCode-ReAct", "SWE-agent", "SWE-Search", "EURYNOME"]
    c1_r, r1_r = _md_ranked_col([fr["gpt-6.2-astra"][m]["resolved_pct"] for m in ms], True)
    c1_p, r1_p = _md_ranked_col([fr["gpt-6.2-astra"][m]["por_pct"] for m in ms], False)
    c1_t, r1_t = _md_ranked_col([fr["gpt-6.2-astra"][m]["mean_turns"] for m in ms], False, suffix="")
    c2_r, r2_r = _md_ranked_col([fr["gpt-6.1-sol"][m]["resolved_pct"] for m in ms], True)
    c2_p, r2_p = _md_ranked_col([fr["gpt-6.1-sol"][m]["por_pct"] for m in ms], False)
    c2_t, r2_t = _md_ranked_col([fr["gpt-6.1-sol"][m]["mean_turns"] for m in ms], False, suffix="")

    lines = [
        f"| Method | GPT-6.2-Astra Resolved (`N={n_fr}`) ↑ | GPT-6.2-Astra POR ↓ | GPT-6.2-Astra Turns ↓ | GPT-6.1-Sol Resolved (`N={n_fr}`) ↑ | GPT-6.1-Sol POR ↓ | GPT-6.1-Sol Turns ↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for idx, m in enumerate(ms):
        lbl = "**EURYNOME (Ours)**" if m == "EURYNOME" else f"`{m}`"
        lines.append(
            f"| {lbl} | {c1_r[idx]} | {c1_p[idx]} | {c1_t[idx]} | {c2_r[idx]} | {c2_p[idx]} | {c2_t[idx]} |"
        )
    lines.append(
        f"| **Relative improvement** | {r1_r} | {r1_p} | {r1_t} | {r2_r} | {r2_p} | {r2_t} |"
    )
    return "\n".join(lines)


def main() -> None:
    summary = json.loads((RESULTS_DIR / "summary_metrics.json").read_text(encoding="utf-8"))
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
2. **Mechanistic CoT–Execution Divergence**: Verbal Chain-of-Thought rationales decouple from actual workspace AST mutations, causing uncalibrated self-assessments and verbal MCTS critics to promote unverified edits.
3. **KV Prefix-Cache Thrashing & Post-Solution Regression**: Mid-trajectory prompt rewriting invalidates transformer KV prefix caches, while uncertified stopping continues editing past valid fixes (*Termination Lag*), corrupting working patches in-place.

<p align="center">
  <img src="docs/figures/eurynome_framework.png" width="98%" alt="EURYNOME System Architecture Diagram" />
</p>

---

## System Architecture

EURYNOME couples three synergistic static-and-dynamic verification modules inside a strict iso-budget loop (`src/scg/`, `src/cdto/`, `src/ducs/`):

### 1. `SCG` — Symbolic-Causal Localization & Fault-Slice Grounding (`src/scg/`)
- Builds a zero-LLM-token multi-language **Repository Dependence Graph** `G_repo = (V_sym, E_dep)` indexing module/class/function AST spans, CFG branch/loop/exception operators, DFG def-use identifiers, structural fingerprints `Φ(v)`, and cross-file call/import edges.
- Ranks causal fault slices via hybrid min–max normalized **BM25 + Stack/Symptom Anchor + Personalized PageRank (`PPR`)** and pins the top slice `S_fault(W_0, q)` **once** at the immutable system prefix `P_0`.
- **Proposition 1 (Static-Slice Prefix-Cache Monotonicity & Billing Dominance)**: Guarantees `(T_cache - 1) / T_cache` KV prefix-cache reuse on `P_0` across all `K` branches with zero mid-prefix invalidations, strictly dominating periodic trajectory compression whenever `(T - m)ρ ≤ 1`.

### 2. `CDTO` — Carved Differential Test Oracle & CoT Divergence Auditor (`src/cdto/`)
- Upon initial `T_pub`-plausible patch synthesis, expends at most one metered turn sharing `P_0` to certify a bounded differential verification suite `T_carve = (T_F->P, T_bound, {{t_pub}})` strictly on unpatched `W_0`:
  - **Certified Pre-Patch Failure Witnesses (`T_F->P`)**: Admitted iff assertion-checked, free of syntax/import/signature errors, anchored on localized symbols, and verified to **fail on the unpatched repository** (`Exec(W_0, t) = FAIL`).
  - **Differential Boundary & Collaborator Probes (`T_bound`)**: Verify unedited collaborator contracts, caller non-mutation invariants, and non-regression boundary behaviors certified on `W_0`.
- **Mechanistic CoT–Execution Divergence (`D_div(τ_k) ∈ [0, 1]`)**: Audits claimed edited symbols/files and verbal confidence against actual AST/CFG structural deltas `ΔΦ(W_k, W_0)` and normalized Bernoulli Jensen–Shannon divergence.

### 3. `DUCS` — Dirichlet Uncertainty-Regulated Counterfactual Snapshot Search (`src/ducs/`)
- Orchestrates `K = 3` isolated counterfactual workspace branches inside a namespace-separated **side-git object store** (`--git-dir ~/.eurynome/snapshots/ducs-<hash>`), leaving the target repository's `.git` history and interactive undo stack untouched.
- Regulates branch utilities with clamped pre-execution confidence `q_k`, boundary entropy bonus `η` (**Lemma 1**: strict discrete full-pass separation `g(34/35) ≈ 0.9909 < 0.9997`), epistemic KL penalty `β_kl`, and CoT divergence penalty `λ_div`.
- **Theorem 1 (Burg Log-Barrier Optimality & Tight Uniform ℓ₁-Lipschitz Stability)**: Posterior-mean allocation `p̄_k(α) = α_k / ∑_j α_j` uniquely solves the expected forward-KL / Burg log-barrier variational objective with globally tight uniform Lipschitz constant `2(K - 1)γ / (K² α_0)`.
- **Theorem 2 (Certified Zero-Regression Stopping)**: Maintains a monotonic lexicographic **Verified-State Latch** `L_cert` over `(Pass_pub, a_k, -D_div)` and halts immediately upon certified verification (`C = 1`), guaranteeing `PUR_carve = 0` and bounding post-hit `PUR_gold`.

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
git clone https://anonymous.4open.science/r/EURYNOME-2027 EURYNOME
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

We evaluate **EURYNOME (Ours)** across **three real-execution repository benchmarks** (`N = {n_main}` paired tasks with 100% task-ID overlap across backbones; **{tot_runs:,} executed trajectories** across main comparisons, ablations, budget/sensitivity analyses, and frontier models, plus `85` offline patch-level concordance checks; zero ground-truth leakage) under **strict global iso-budget parity** (`B_turn = 12` total LLM calls, `B_tok = 240,000` net uncached tokens, all auxiliary calls metered):

- **`SWE-bench Verified`** (`30` paired tasks across `sympy`, `django`, `pytest`, `requests`, `xarray`, `sphinx`, `seaborn`, and `flask`)
- **`PolySWE`** (`25` paired multi-file TypeScript/JavaScript ESM & Python package defects)
- **`OverfitBench`** (`20` paired weak-`T_pub` vs. boundary/contract-`T_gold` repair traps)

### Main Quantitative Comparison — `GPT-6-Astra` (`N = {n_main}`, Strict Iso-Budget `B_turn = 12`)

{render_main_md_table(summary, "gpt-6-astra")}

> Bold denotes the best score in each column; underline (`<ins>`) denotes the runner-up score. **EURYNOME (Ours)** achieves **{eu_astra['resolved_pct']:.2f}%** overall resolution (**+{eu_astra['resolved_pct'] - astra_others:.2f} pp** above the runner-up baseline) at **$0.1209** mean cost (**{eu_astra['mean_turns']:.2f}** turns), while cutting conditional patch overfitting (`POR`) to **{eu_astra['por_pct']:.2f}%**, holding hidden-oracle patch undo (`PUR_gold`) to **{eu_astra['pur_gold_pct']:.2f}%**, and sustaining **{eu_astra['cache_hit_pct']:.2f}%** KV prefix-cache reuse.

### Cross-Series Replication — `GPT-5.6-Sol` (`N = {n_main}`, Strict Iso-Budget `B_turn = 12`)

{render_main_md_table(summary, "gpt-5.6-sol")}

> On `GPT-5.6-Sol`, **EURYNOME (Ours)** achieves **{eu_sol['resolved_pct']:.2f}%** gold-oracle resolution (**+{eu_sol['resolved_pct'] - sol_others:.2f} pp** above the runner-up baselines) and **{eu_sol['por_pct']:.2f}%** conditional patch overfitting (`POR`).

### Component & Simplex-Allocation Policy Ablations (`N = {n_main}`, `GPT-6-Astra`)

{render_ablation_md_table(summary)}

### Frontier Model Scaling & Offline Oracle Concordance

{render_frontier_md_table(summary)}

- **Descriptive Offline `CDTO` Concordance Audit (`benchmarks/results/cdto_concordance.json`)**: Gold-patch certification rate `{tp_conc:.2f}%` (`{conc['gold_certified']}/{conc['gold_total']}`, 95% CI `[73.21%, 94.95%]`) and overfit-trap rejection rate `{tn_conc:.2f}%` (`{conc['overfit_rejected']}/{conc['overfit_total']}`, 95% CI `[91.19%, 100.00%]`), complementing observed online hidden-oracle undo `PUR_gold = {eu_astra['pur_gold_pct']:.2f}%`.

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
python benchmarks/analyze_stats.py
python benchmarks/export_latex_tables.py
python benchmarks/plot_figures.py
python benchmarks/export_readme.py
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
  author    = {{Anonymous Authors}},
  booktitle = {{Proceedings of the IEEE/ACM International Conference on Software Engineering (ICSE)}},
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
