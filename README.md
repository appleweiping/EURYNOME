<div align="center">

# EURYNOME

### Execution-Grounded Uncertainty-Regulated Yielding of Non-Overfitting Multi-Branch Edits for Autonomous Coding Agents

[![Node.js >= 22.18](https://img.shields.io/badge/Node.js-%3E%3D22.18-15803D?style=flat-square&logo=node.js&logoColor=white)](package.json)
[![TypeScript 5.8](https://img.shields.io/badge/TypeScript-5.8_Strict-1D4ED8?style=flat-square&logo=typescript&logoColor=white)](tsconfig.json)
[![E2E Verification](https://img.shields.io/badge/E2E_Suites-19%2F19_Passing-0F766E?style=flat-square)](#build--verification-suite)
[![Benchmark Runs](https://img.shields.io/badge/Real_Repo_Runs-2,775_Executed-6D28D9?style=flat-square)](#empirical-evaluation)
[![License: MIT](https://img.shields.io/badge/License-MIT-334155?style=flat-square)](LICENSE)

**[Architecture](#system-architecture) · [Dual Demo & DAG Inspector](#interactive-demos) · [Quickstart](#installation--quickstart) · [Benchmarks (2,775 Runs)](#empirical-evaluation) · [2027 Conference Papers](#research-manuscripts)**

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
- Upon initial `T_pub`-plausible patch synthesis, expends at most one metered turn sharing `P_0` to certify a bounded differential verification suite `T_carve = (T_F->P, T_bound, {t_pub})` strictly on unpatched `W_0`:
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

We evaluate **EURYNOME (Ours)** across **three real-execution repository benchmarks** (`N = 75` paired tasks with 100% task-ID overlap across backbones; **2,775 executed trajectories** across main comparisons, ablations, budget/sensitivity analyses, and frontier models, plus `85` offline patch-level concordance checks; zero ground-truth leakage) under **strict global iso-budget parity** (`B_turn = 12` total LLM calls, `B_tok = 240,000` net uncached tokens, all auxiliary calls metered):

- **`SWE-bench Verified`** (`30` paired tasks across `sympy`, `django`, `pytest`, `requests`, `xarray`, `sphinx`, `seaborn`, and `flask`)
- **`PolySWE`** (`25` paired multi-file TypeScript/JavaScript ESM & Python package defects)
- **`OverfitBench`** (`20` paired weak-`T_pub` vs. boundary/contract-`T_gold` repair traps)

### Main Quantitative Comparison — `GPT-6-Astra` (`N = 75`, Strict Iso-Budget `B_turn = 12`)

| Method | SWE-bench Verified (%) ↑ | PolySWE (%) ↑ | OverfitBench (%) ↑ | Overall Resolved (%) ↑ | OSR (%) ↓ | POR (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `OpenCode-ReAct` | 66.67% | <ins>84.00%</ins> | **90.00%** | 78.67% | 12.00% | 13.43% |
| `OpenCode-BestOf3` | 16.67% | 32.00% | 25.00% | 24.00% | 25.33% | 54.29% |
| `SWE-agent` | 83.33% | **92.00%** | **90.00%** | 88.00% | 12.00% | 12.16% |
| `AutoCodeRover` | 76.67% | **92.00%** | **90.00%** | 85.33% | <ins>10.67%</ins> | 11.27% |
| `Agentless` | 70.00% | **92.00%** | **90.00%** | 82.67% | 12.00% | 13.04% |
| `SWE-Search` | 13.33% | 60.00% | <ins>60.00%</ins> | 41.33% | <ins>10.67%</ins> | 20.51% |
| `AgentDiet` | 26.67% | 48.00% | 35.00% | 36.00% | 17.33% | 32.50% |
| `FlowPlan-CFG` | <ins>86.67%</ins> | **92.00%** | **90.00%** | <ins>89.33%</ins> | <ins>10.67%</ins> | <ins>10.81%</ins> |
| **EURYNOME (Ours)** | **90.00%** | **92.00%** | **90.00%** | **90.67%** | **9.33%** | **9.33%** |
| **Relative improvement** | **+3.84%** | — | — | **+1.50%** | **+12.56%** | **+13.69%** |

> Bold denotes the best score in each column; underline (`<ins>`) denotes the runner-up score. **EURYNOME (Ours)** achieves **90.67%** overall resolution (**+1.33 pp** above the runner-up baseline) at **$0.1209** mean cost (**7.15** turns), while cutting conditional patch overfitting (`POR`) to **9.33%**, holding hidden-oracle patch undo (`PUR_gold`) to **1.33%**, and sustaining **73.49%** KV prefix-cache reuse.

### Cross-Series Replication — `GPT-5.6-Sol` (`N = 75`, Strict Iso-Budget `B_turn = 12`)

| Method | SWE-bench Verified (%) ↑ | PolySWE (%) ↑ | OverfitBench (%) ↑ | Overall Resolved (%) ↑ | OSR (%) ↓ | POR (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `OpenCode-ReAct` | <ins>76.67%</ins> | <ins>88.00%</ins> | <ins>85.00%</ins> | <ins>82.67%</ins> | <ins>12.00%</ins> | 12.86% |
| `OpenCode-BestOf3` | 30.00% | 60.00% | 50.00% | 45.33% | 26.67% | 37.74% |
| `SWE-agent` | 66.67% | <ins>88.00%</ins> | <ins>85.00%</ins> | 78.67% | 13.33% | 14.49% |
| `AutoCodeRover` | 70.00% | **92.00%** | **90.00%** | <ins>82.67%</ins> | **10.67%** | <ins>11.76%</ins> |
| `Agentless` | 30.00% | 84.00% | 80.00% | 61.33% | 13.33% | 18.52% |
| `SWE-Search` | 26.67% | 60.00% | 45.00% | 42.67% | 14.67% | 26.83% |
| `AgentDiet` | 20.00% | 68.00% | 75.00% | 50.67% | **10.67%** | 17.78% |
| `FlowPlan-CFG` | 63.33% | 84.00% | <ins>85.00%</ins> | 76.00% | 14.67% | 16.42% |
| **EURYNOME (Ours)** | **86.67%** | <ins>88.00%</ins> | **90.00%** | **88.00%** | **10.67%** | **10.81%** |
| **Relative improvement** | **+13.04%** | — | — | **+6.45%** | — | **+8.08%** |

> On `GPT-5.6-Sol`, **EURYNOME (Ours)** achieves **88.00%** gold-oracle resolution (**+5.33 pp** above the runner-up baselines) and **10.81%** conditional patch overfitting (`POR`).

### Component & Simplex-Allocation Policy Ablations (`N = 75`, `GPT-6-Astra`)

| Variant | SWE-bench Verified (%) ↑ | PolySWE (%) ↑ | OverfitBench (%) ↑ | Overall Resolved (%) ↑ | UCR (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **EURYNOME (Ours)** | **90.00%** | **92.00%** | **90.00%** | **90.67%** | **5.33%** |
| `w/o SCG` | <ins>86.67%</ins> | **92.00%** | **90.00%** | <ins>89.33%</ins> | **5.33%** |
| `w/o CDTO-Carve` | 83.33% | **92.00%** | **90.00%** | 88.00% | 9.33% |
| `w/o CDTO-Div` | 83.33% | **92.00%** | **90.00%** | 88.00% | **5.33%** |
| `w/o DUCS` | <ins>86.67%</ins> | **92.00%** | **90.00%** | <ins>89.33%</ins> | 9.33% |
| `DUCS-Thompson` | 76.67% | **92.00%** | **90.00%** | 85.33% | **5.33%** |
| `DUCS-UCT` | 66.67% | **92.00%** | **90.00%** | 81.33% | <ins>8.00%</ins> |
| `DUCS-Softmax` | 83.33% | **92.00%** | **90.00%** | 88.00% | <ins>8.00%</ins> |

### Frontier Model Scaling & Offline Oracle Concordance

| Method | GPT-6.2-Astra Resolved (`N=30`) ↑ | GPT-6.2-Astra POR ↓ | GPT-6.2-Astra Turns ↓ | GPT-6.1-Sol Resolved (`N=30`) ↑ | GPT-6.1-Sol POR ↓ | GPT-6.1-Sol Turns ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `OpenCode-ReAct` | <ins>76.67%</ins> | <ins>14.81%</ins> | <ins>9.77</ins> | 76.67% | <ins>18.52%</ins> | <ins>9.27</ins> |
| `SWE-agent` | <ins>76.67%</ins> | 20.69% | 9.90 | <ins>80.00%</ins> | 20.69% | 9.47 |
| `SWE-Search` | 36.67% | 15.38% | 12.00 | 36.67% | 23.08% | 11.83 |
| **EURYNOME (Ours)** | **83.33%** | **10.71%** | **7.30** | **83.33%** | **13.79%** | **6.43** |
| **Relative improvement** | **+8.69%** | **+27.68%** | **+25.28%** | **+4.16%** | **+25.54%** | **+30.64%** |

- **Descriptive Offline `CDTO` Concordance Audit (`benchmarks/results/cdto_concordance.json`)**: Gold-patch certification rate `86.67%` (`39/45`, 95% CI `[73.21%, 94.95%]`) and overfit-trap rejection rate `100.00%` (`40/40`, 95% CI `[91.19%, 100.00%]`), complementing observed online hidden-oracle undo `PUR_gold = 1.33%`.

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
@inproceedings{eurynome2027,
  title     = {EURYNOME: Execution-Grounded Uncertainty-Regulated Yielding of Non-Overfitting Multi-Branch Edits for Autonomous Coding Agents},
  author    = {Anonymous Authors},
  booktitle = {Proceedings of the IEEE/ACM International Conference on Software Engineering (ICSE)},
  year      = {2027}
}
```

## License & Attribution

Released under the [MIT License](LICENSE). Foundational terminal session, patch-preview, and cost-tracking primitives build upon the open-source design of [CodeWhale](https://github.com/codewhale-hq/Codewhale) (MIT); see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
