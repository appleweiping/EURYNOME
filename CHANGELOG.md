# Changelog

## 1.0.0 — EURYNOME Fundamental Architectural Overhaul

- **Rebranded & Re-architected as `EURYNOME`** (*Execution-Grounded Uncertainty-Regulated Yielding of Non-Overfitting Multi-Branch Edits for Autonomous Coding Agents*), replacing the legacy linear single-branch terminal wrapper with a three-module execution-grounded counterfactual repair architecture:
  - **`SCG` (`src/scg/`)**: Multi-language AST/CFG/DFG program dependence indexing (`program-graph.ts`) and hybrid `BM25` + `StackAnchor` + Personalized PageRank (`PPR`) fault-slice localization (`fault-slice.ts`) pinned monotonically at the static system prefix for KV prefix-cache preservation.
  - **`CDTO` (`src/cdto/`)**: Pre-patch failure witness carving (`F->P`), mock/collaborator contract extraction, differential boundary probes (`test-carver.ts`), and mechanistic Chain-of-Thought vs. Execution divergence auditing $\mathcal{D}_{\mathrm{div}}(\tau_k)$ (`cot-divergence.ts`).
  - **`DUCS` (`src/ducs/`)**: Namespace-isolated side-git Counterfactual Workspace Snapshot DAG (`snapshot-dag.ts`), Burg log-barrier / Bayes uniform-prior shrinkage Dirichlet-Mean simplex budget allocator with uniform Lipschitz stability (`dirichlet-allocator.ts`), Immutable Verified-State Pinning ($\mathcal{L}_{\mathrm{cert}}$), and Certified Zero-Regression Early Termination (`orchestrator.ts`).
- **New Agent Tools & Runtime API**: Added `scg_localize_faults`, `scg_inspect_flow_graph`, `cdto_extract_contracts`, `cdto_verify_witnesses`, and `ducs_branch_control` (`src/tools/eurynome-tools.ts`), plus `/inspector` and `/v1/eurynome/dag` endpoints (`src/server/runtime-api.ts`).
- **Dual Demo Suite**: Added interactive Web Counterfactual Snapshot DAG & Carved-Oracle Inspector (`demo/inspector.html`) alongside reproducible terminal SVG/PNG demo (`npm run demo`).
- **Full Benchmark & Paper Artifact Suite**: Added `benchmarks/` (`SWE-bench Verified`, `PolySWE`, `OverfitBench` across 8 baselines and 7 ablations) and `papers/` (`ICSE 2027`, `ASE 2027`, `NeurIPS 2027`).
- **CLI & State Migration**: Binary standardized to `eurynome` (`~/.eurynome` state root) with 19 end-to-end verification suites (`npm test`).

## 0.5.0 (Legacy Pre-Overhaul Baseline)

- Initial scripted mock endpoint, turn-level side-git undo checkpoints, MCP SDK 2.3.1 update, and workspace trust checks.
