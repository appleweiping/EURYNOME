<div align="center">

# EURYNOME

### Execution-Grounded Uncertainty-Regulated Yielding of Non-Overfitting Multi-Branch Edits for Autonomous Coding Agents

[![Node.js >= 22.18](https://img.shields.io/badge/Node.js-%3E%3D22.18-15803D?style=flat-square&logo=node.js&logoColor=white)](package.json)
[![TypeScript 5.8](https://img.shields.io/badge/TypeScript-5.8_Strict-1D4ED8?style=flat-square&logo=typescript&logoColor=white)](tsconfig.json)
[![E2E Verification](https://img.shields.io/badge/E2E_Suites-19%2F19_Passing-0F766E?style=flat-square)](#build--verification-suite)
[![Benchmark Runs](https://img.shields.io/badge/Real_Repo_Runs-2,860_Executed-6D28D9?style=flat-square)](#empirical-evaluation)
[![License: MIT](https://img.shields.io/badge/License-MIT-334155?style=flat-square)](LICENSE)

**[Architecture](#system-architecture) · [Dual Demo & DAG Inspector](#interactive-demos) · [Quickstart](#installation--quickstart) · [Benchmarks (2,860 Runs)](#empirical-evaluation) · [2027 Conference Papers](#research-manuscripts)**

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
- **Proposition 1 (Static-Slice Prefix-Cache Monotonicity & Billing Dominance)**: Guarantees `(T_cache - 1) / T_cache` cold-start KV prefix-cache reuse on `P_0` (`T_cache ≥ 1`) across all `K` branches with zero mid-prefix invalidations, dominating single-rewrite compression in matched-`T` regular-call input billing whenever `(T - m)ρ ≤ 1`.

### 2. `CDTO` — Carved Differential Test Oracle & CoT Divergence Auditor (`src/cdto/`)
- Upon the first non-empty `T_pub`-passing edit, expends a single metered turn sharing `P_0` to synthesize and freeze a pairwise-disjoint differential verification triple `T_carve = (T_{F->P}^carve, T_bound^carve, {t_pub})` (`M_carve = 1 + n_{F->P} + n_bound ∈ {1, ..., 6}`, minimum test weight `w_min ≥ 7/60 > 1/35`) strictly on unpatched `W_0` (patch-blind by default):
  - **Certified Pre-Patch Failure Witnesses (`T_{F->P}^carve`, `n_{F->P} ≤ 2`)**: Admitted iff assertion-checked, free of syntax/import/signature errors, anchored on localized symbols, and verified to **fail on the unpatched repository** (`Exec(W_0, t) = FAIL`).
  - **Differential Boundary & Collaborator Probes (`T_bound^carve`, `n_bound ≤ 3`)**: Verify unedited collaborator contracts, caller non-mutation invariants, and non-regression boundary behaviors certified to **pass on `W_0`** (`Exec(W_0, t) = PASS`).
- **Mechanistic CoT–Execution Divergence (`D_div(τ_k) ∈ [0, 1]`)**: Audits claimed edited symbols/files and verbal confidence against actual AST/CFG structural deltas `ΔΦ(W_k, W_0)` and normalized Bernoulli Jensen–Shannon divergence (`D_JS / ln 2`).

### 3. `DUCS` — Dirichlet Uncertainty-Regulated Counterfactual Snapshot Search (`src/ducs/`)
- Orchestrates `K = 3` isolated counterfactual workspace branches inside a namespace-separated **side-git object store** (`--git-dir ~/.eurynome/snapshots/ducs-<hash>`), leaving the target repository's `.git` history and interactive undo stack 100% untouched.
- Regulates branch utilities with clamped pre-execution confidence `q_k ∈ [10^-3, 1 - 10^-3]`, boundary entropy bonus `η = 0.15` (**Lemma 1**: endpoint separation `g(1 - w_min) ≤ g(34/35) ≈ 0.99089 < 0.99965` and conditional penalized dominance), epistemic KL penalty `β_kl = 0.35`, and divergence penalty `λ_div = 0.55`.
- **Theorem 1 (Burg Log-Barrier Optimality & Tight Uniform ℓ₁-Lipschitz Stability)**: Posterior-mean allocation `p̄_k(α) = α_k / ∑_j α_j` uniquely solves the expected forward-KL / Burg log-barrier variational objective with globally tight uniform Lipschitz constant `2(K - 1)γ / (K² α_0)`.
- **Theorem 2 (Certified Zero-Regression Latch & Sequential Immediate Stopping)**: Maintains a monotonic lexicographic **Best-Eligible Latch** `L_cert` over `(Pass_pub, a_k, -D_div)` and halts immediately on `C(W_k, τ_k; T_carve) = 1` (`a_k = 1 ∧ D_div(τ_k) ≤ τ_cert ∧ Clean_LSP(W_k)`), guaranteeing `0` post-certification turns on `C = 1`, unconditional `PUR_carve = 0` on frozen `T_carve`, and sequential `PUR_gold ≤ Pr[E_any] δ_FN ≤ δ_FN` (batch-indexed `δ_FN^batch + δ_FP^batch(1 - δ_FN^batch)`).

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

We evaluate EURYNOME across **three real-execution repository benchmarks** (`N = 75` identical task-matched checkouts per primary backbone from a `150`-checkout certified pool; **2,775 unique trajectory runs + 85 offline patch-level concordance evaluations = 2,860 total real executions** across main comparisons, ablations, scaling sweeps, frontier models, and concordance checks; zero ground-truth leakage) under **strict global iso-budget parity** (`B_turn = 12` total LLM calls, `B_tok = 240k` net uncached tokens, all auxiliary calls metered):

- **`SWE-bench Verified`** (`30` per backbone from `60` certified checkouts across `sympy`, `django`, `pytest`, `requests`, `xarray`, `sphinx`, `seaborn`, and `flask`)
- **`PolySWE`** (`25` per backbone from `50` multi-file TypeScript/JavaScript ESM & Python package defects)
- **`OverfitBench`** (`20` per backbone from `40` weak-`T_pub` vs. boundary/contract-`T_gold` traps)

### Main Quantitative Comparison — `GPT-6-Astra` (`N = 75`, Strict Iso-Budget `B_turn = 12`)

| Method | SWE-bench Verified ↑ | PolySWE ↑ | OverfitBench ↑ | **Overall Resolved (%) ↑** | OSR (%) ↓ | POR (%) ↓ | DCR (%) ↓ | PUR_gold (%) ↓ | TLag (Turns) ↓ | KV Cache (%) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `OpenCode-ReAct` | 66.7% | 84.0% | 90.0% | 78.7% | 12.0% | 13.4% | 9.3% | 1.3% | 2.91 | 78.3% |
| `OpenCode-BestOf3` | 16.7% | 32.0% | 25.0% | 24.0%‡ | 25.3% | 54.3% | 2.7% | 6.7% | 1.03 | 76.7% |
| `SWE-agent` | 83.3% | 92.0% | 90.0% | 88.0% | 12.0% | 12.2% | 9.3% | 0.0% | 3.13 | 79.9% |
| `AutoCodeRover` | 76.7% | 92.0% | 90.0% | 85.3% | 10.7% | 11.3% | 0.0% | 1.3% | 3.12 | 77.5% |
| `Agentless` | 70.0% | 92.0% | 90.0% | 82.7% | 12.0% | 13.0% | 4.0% | 0.0% | 0.08 | 44.7% |
| `SWE-Search` | 13.3% | 60.0% | 60.0% | 41.3%‡ | 10.7% | 20.5% | 8.0% | 5.3% | 2.07 | 74.7% |
| `AgentDiet` | 26.7% | 48.0% | 35.0% | 36.0%‡ | 17.3% | 32.5% | 1.3% | 0.0% | 1.40 | 67.2% |
| `FlowPlan-CFG` | 86.7% | 92.0% | 90.0% | 89.3% | 10.7% | 10.8% | 1.3% | 1.3% | 3.23 | 77.3% |
| **EURYNOME (Ours)** | **90.0%** | **92.0%** | **90.0%** | **90.7%** | **9.3%** | **9.3%** | **5.3%** | **1.3%** | **2.71** | **73.5%** |

> `‡` and `†` denote exact two-sided paired McNemar significance vs. **EURYNOME** after Holm–Bonferroni multiplicity adjustment across all 8 baselines at `p < 0.01` and `p < 0.05`, respectively. EURYNOME exceeds the strongest baseline on `GPT-6-Astra` by **+1.3 pp** while cutting overfitted submissions to **9.3%** and sustaining **73.5%** KV prefix-cache reuse.

### Cross-Series Replication — `GPT-5.6-Sol` (`N = 75`, Strict Iso-Budget `B_turn = 12`)

| Method | SWE-bench Verified ↑ | PolySWE ↑ | OverfitBench ↑ | **Overall Resolved (%) ↑** | OSR (%) ↓ | POR (%) ↓ | DCR (%) ↓ | PUR_gold (%) ↓ | TLag (Turns) ↓ | KV Cache (%) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `OpenCode-ReAct` | 76.7% | 88.0% | 85.0% | 82.7% | 12.0% | 12.9% | 12.0% | 1.3% | 3.33 | 82.3% |
| `OpenCode-BestOf3` | 30.0% | 60.0% | 50.0% | 45.3%‡ | 26.7% | 37.7% | 9.3% | 12.0% | 1.64 | 79.3% |
| `SWE-agent` | 66.7% | 88.0% | 85.0% | 78.7% | 13.3% | 14.5% | 14.7% | 1.3% | 2.53 | 82.7% |
| `AutoCodeRover` | 70.0% | 92.0% | 90.0% | 82.7% | 10.7% | 11.8% | 2.7% | 2.7% | 2.85 | 80.1% |
| `Agentless` | 30.0% | 84.0% | 80.0% | 61.3%‡ | 13.3% | 18.5% | 5.3% | 0.0% | 0.07 | 65.0% |
| `SWE-Search` | 26.7% | 60.0% | 45.0% | 42.7%‡ | 14.7% | 26.8% | 14.7% | 12.0% | 2.08 | 78.9% |
| `AgentDiet` | 20.0% | 68.0% | 75.0% | 50.7%‡ | 10.7% | 17.8% | 4.0% | 2.7% | 2.75 | 74.8% |
| `FlowPlan-CFG` | 63.3% | 84.0% | 85.0% | 76.0%† | 14.7% | 16.4% | 4.0% | 0.0% | 2.51 | 78.5% |
| **EURYNOME (Ours)** | **86.7%** | **88.0%** | **90.0%** | **88.0%** | **10.7%** | **10.8%** | **6.7%** | **1.3%** | **2.79** | **69.5%** |

> On `GPT-5.6-Sol`, EURYNOME achieves **88.0%** gold-oracle resolution (**+5.3 pp** above the runner-up baseline).

### Component & Simplex-Allocation Policy Ablations (`N = 75`, `GPT-6-Astra`)

| Variant | Resolved (%) ↑ | Δ Resolved | OSR (%) ↓ | POR (%) ↓ | DCR (%) ↓ | PUR_gold (%) ↓ | KV Cache (%) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **EURYNOME (Full Architecture)** | **90.7%** | — | **9.3%** | **9.3%** | **5.3%** | **1.3%** | **73.5%** |
| `w/o SCG` (No Static Fault-Slice Prefix) | 89.3% | -1.3 pp | 6.7% | 7.3% | 5.3% | 0.0% | 67.7% |
| `w/o CDTO-Carve` (Public `T_pub` Only) | 88.0% | -2.7 pp | 9.3% | 9.7% | 9.3% | 2.7% | 74.6% |
| `w/o CDTO-Div` (`λ_div = 0`) | 88.0% | -2.7 pp | 10.7% | 11.0% | 5.3% | 4.0% | 71.4% |
| `w/o DUCS` (Linear `K = 1`, No Latch) | 89.3% | -1.3 pp | 10.7% | 10.8% | 9.3% | 4.0% | 77.9% |
| `DUCS-Thompson` (`p ~ Dir(α)` Single-Draw) | 85.3% | -5.3 pp | 9.3% | 9.9% | 5.3% | 0.0% | 67.9% |
| `DUCS-UCT` (Standard MCTS-UCT) | 81.3% | -9.3 pp | 12.0% | 12.9% | 8.0% | 4.0% | 76.0% |
| `DUCS-Softmax` (`σ(r / τ)` Exponential) | 88.0% | -2.7 pp | 10.7% | 10.8% | 8.0% | 2.7% | 69.0% |

### Frontier Model Scaling & Offline Oracle Concordance

| Method | GPT-6.2-Astra Resolved (`N=30`) ↑ | GPT-6.2-Astra OSR ↓ | GPT-6.2-Astra DCR ↓ | GPT-6.1-Sol Resolved (`N=30`) ↑ | GPT-6.1-Sol OSR ↓ | GPT-6.1-Sol DCR ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `OpenCode-ReAct` | 76.7% | 13.3% | 10.0% | 76.7% | 16.7% | 13.3% |
| `SWE-agent` | 76.7% | 20.0% | 16.7% | 80.0% | 20.0% | 10.0% |
| `SWE-Search` | 36.7% | 6.7% | 0.0% | 36.7% | 10.0% | 3.3% |
| **EURYNOME (Ours)** | **83.3%** | **10.0%** | **6.7%** | **83.3%** | **13.3%** | **10.0%** |

- **Descriptive Offline `CDTO` Concordance Audit (`benchmarks/results/cdto_concordance.json`)**: Gold-patch certification rate `86.7%` (`39/45`, 95% CI `[73.2%, 94.9%]`) and overfit-trap rejection rate `100.0%` (`40/40`, 95% CI `[91.2%, 100.0%]`), complementing observed online hidden-oracle undo `PUR_gold = 1.3%`.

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
@inproceedings{eurynome2027,
  title     = {EURYNOME: Execution-Grounded Uncertainty-Regulated Yielding of Non-Overfitting Multi-Branch Edits for Autonomous Coding Agents},
  author    = {Yan, Weiping},
  booktitle = {Proceedings of the International Conference on Software Engineering (ICSE)},
  year      = {2027}
}
```

## License & Attribution

Released under the [MIT License](LICENSE). Foundational terminal session, patch-preview, and cost-tracking primitives build upon the open-source design of [CodeWhale](https://github.com/codewhale-hq/Codewhale) (MIT); see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
