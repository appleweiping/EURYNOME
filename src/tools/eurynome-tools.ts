/**
 * tools/eurynome-tools.ts — Native Agent-Computer Interface (ACI) tools exposing
 * EURYNOME's SCG, CDTO, and DUCS primitives inside interactive and autonomous runs.
 */
import { registerTool } from "./registry.js";
import { buildProgramGraph } from "../scg/program-graph.js";
import { computeFaultSlice } from "../scg/fault-slice.js";
import {
  certifyPrePatchWitnesses,
  evaluateCarvedSuite,
  extractMockAndBoundaryContracts,
  type CarvedWitness,
} from "../cdto/test-carver.js";
import { CounterfactualSnapshotDAG } from "../ducs/snapshot-dag.js";
import { allocateCounterfactualBudget, type BranchEvidenceState } from "../ducs/dirichlet-allocator.js";

let activeDag: CounterfactualSnapshotDAG | null = null;
const activeBranchEvidence = new Map<string, BranchEvidenceState>();

export function setActiveCounterfactualDag(dag: CounterfactualSnapshotDAG | null) {
  activeDag = dag;
  activeBranchEvidence.clear();
}

export function getActiveCounterfactualDag(): CounterfactualSnapshotDAG | null {
  return activeDag;
}

registerTool(
  "scg_localize_faults",
  "Run Symbolic-Causal Grounding (SCG) over the repository AST/CFG/DFG and call/import graph to rank candidate fault files and symbols for an issue description or traceback.",
  {
    type: "object",
    properties: {
      query: {
        type: "string",
        description: "Issue description, symptom, or stack trace to localize.",
      },
      top_k: {
        type: "number",
        description: "Maximum number of candidate symbols to return (default: 8).",
      },
    },
    required: ["query"],
  },
  async (args) => {
    const query = String(args.query ?? "");
    const topK = Math.max(1, Math.min(20, Number(args.top_k ?? 8)));
    const slice = computeFaultSlice(process.cwd(), query, { topKSymbols: topK });
    return { output: slice.promptView };
  },
);

registerTool(
  "scg_inspect_flow_graph",
  "Inspect the Control-Flow Graph (CFG predicates/blocks), Data-Flow Graph (def-use chains), and structural fingerprint of a specific file or function symbol.",
  {
    type: "object",
    properties: {
      symbol_or_file: {
        type: "string",
        description: "Symbol name (e.g. 'slugify' or 'Parser.parse') or relative file path.",
      },
    },
    required: ["symbol_or_file"],
  },
  async (args) => {
    const target = String(args.symbol_or_file ?? "").trim();
    const graph = buildProgramGraph(process.cwd());
    const matches = [...graph.symbols.values()].filter(
      (s) =>
        s.name === target ||
        s.qualifiedName === target ||
        s.file === target ||
        s.id.includes(target),
    );
    if (matches.length === 0) {
      return { output: `No indexed symbol matching '${target}'. Try scg_localize_faults first.` };
    }
    const output = matches
      .slice(0, 5)
      .map((s) => {
        const blocks = s.cfgBlocks
          .map((b) => `  ${b.id}[${b.kind}@L${b.startLine}]${b.predicate ? `: ${b.predicate}` : ""}`)
          .join("\n");
        const dus = s.defUses
          .map((d) => `  ${d.variable}: def@${d.defLines.join(",")} -> use@${d.useLines.join(",")}`)
          .join("\n");
        return [
          `Symbol: ${s.id} (L${s.startLine}-L${s.endLine}) [fp=${s.fingerprint.hash}]`,
          `Signature: ${s.signature}`,
          `CFG Blocks:\n${blocks || "  (linear)"}`,
          `Def-Use Chains:\n${dus || "  (none)"}`,
          `Calls: ${s.calls.join(", ") || "none"}`,
        ].join("\n");
      })
      .join("\n\n");
    return { output };
  },
);

registerTool(
  "cdto_extract_contracts",
  "Extract developer-defined mock/stub expectations and boundary assertions from existing repository test suites for target symbols (CDTO).",
  {
    type: "object",
    properties: {
      symbols: {
        type: "array",
        items: { type: "string" },
        description: "Optional list of target symbol names to filter contracts.",
      },
    },
  },
  async (args) => {
    const syms = Array.isArray(args.symbols) ? args.symbols.map(String) : [];
    const contracts = extractMockAndBoundaryContracts(process.cwd(), syms);
    if (contracts.length === 0) {
      return { output: "No explicit mock/stub contracts detected in existing test files." };
    }
    return {
      output: contracts
        .slice(0, 15)
        .map((c) => `- [${c.kind}] ${c.testFile} -> ${c.targetSymbol}: ${c.stubbedCall} (${c.expectedBehavior})`)
        .join("\n"),
    };
  },
);

registerTool(
  "cdto_verify_witnesses",
  "Execute Carved Differential Test Oracle (CDTO) witnesses (fail_to_pass reproduction, boundary_probe anti-overfitting, and pass_to_pass regression commands) and compute empirical accuracy a_k and calibrated confidence q_k.",
  {
    type: "object",
    properties: {
      witnesses: {
        type: "array",
        description: "List of test commands to run as carved differential witnesses.",
        items: {
          type: "object",
          properties: {
            id: { type: "string" },
            kind: { type: "string", enum: ["fail_to_pass", "boundary_probe", "pass_to_pass"] },
            command: { type: "string" },
            description: { type: "string" },
          },
          required: ["id", "kind", "command"],
        },
      },
      predicted_confidence: {
        type: "number",
        description: "Optional pre-execution predicted pass probability q_k in (0, 1) for epistemic calibration.",
      },
      certify_base_failure: {
        type: "boolean",
        description: "If true, verify that fail_to_pass witnesses fail on the current tree (use BEFORE applying patch).",
      },
    },
    required: ["witnesses"],
  },
  async (args) => {
    const rawList = Array.isArray(args.witnesses) ? args.witnesses : [];
    const parsed: CarvedWitness[] = rawList.map((w: any, i: number) => ({
      id: String(w.id ?? `W${i + 1}`),
      kind: (["fail_to_pass", "boundary_probe", "pass_to_pass"].includes(w.kind)
        ? w.kind
        : "boundary_probe") as CarvedWitness["kind"],
      language: String(w.command ?? "").includes("pytest") || String(w.command ?? "").includes("python")
        ? "python"
        : "javascript",
      command: String(w.command),
      description: String(w.description ?? w.command),
    }));

    if (args.certify_base_failure) {
      const cert = certifyPrePatchWitnesses(process.cwd(), parsed);
      return {
        output: JSON.stringify(
          {
            certified_count: cert.certified.length,
            certified_ids: cert.certified.map((c) => c.id),
            rejected_tautologies: cert.rejectedTautologies,
            rejected_syntax_errors: cert.rejectedSyntaxErrors,
          },
          null,
          2,
        ),
      };
    }

    const predictedConfidence =
      typeof args.predicted_confidence === "number" && Number.isFinite(args.predicted_confidence)
        ? args.predicted_confidence
        : undefined;
    const summary = evaluateCarvedSuite(
      process.cwd(),
      { mockContracts: [], witnesses: parsed },
      { predictedConfidence },
    );
    return {
      output: JSON.stringify(
        {
          empirical_accuracy_a_k: Number(summary.empiricalAccuracy.toFixed(4)),
          calibrated_confidence_q_k: Number(summary.calibratedConfidence.toFixed(4)),
          f2p_pass_rate: Number(summary.f2pPassRate.toFixed(4)),
          boundary_pass_rate: Number(summary.boundaryPassRate.toFixed(4)),
          p2p_pass_rate: Number(summary.p2pPassRate.toFixed(4)),
          all_certified_pass: summary.allCertifiedPass,
          outcomes: summary.outcomes.map((o) => ({
            id: o.witnessId,
            kind: o.kind,
            passed: o.passed,
            exitCode: o.exitCode,
            stderr: o.stderrSnippet.slice(-300),
          })),
        },
        null,
        2,
      ),
    };
  },
);

registerTool(
  "ducs_branch_control",
  "Manage Counterfactual Workspace Snapshot DAG (DUCS) branches: inspect Dirichlet posterior simplex probabilities, fork a new counterfactual repair hypothesis from base W_0, checkout a branch, or restore the best verified pin.",
  {
    type: "object",
    properties: {
      action: {
        type: "string",
        enum: ["status", "fork", "checkout", "restore_best_pin"],
      },
      name: { type: "string", description: "Branch name (for 'fork')." },
      hypothesis: { type: "string", description: "Causal repair hypothesis (for 'fork')." },
      branch_id: { type: "string", description: "Target branch ID (for 'checkout')." },
    },
    required: ["action"],
  },
  async (args) => {
    if (!activeDag || !activeDag.isAvailable()) {
      return { output: "Counterfactual Snapshot DAG is not active in this workspace." };
    }
    const action = String(args.action);
    if (action === "fork") {
      const res = activeDag.forkHypothesisBranch(
        String(args.name ?? "hypothesis"),
        String(args.hypothesis ?? "counterfactual repair"),
      );
      if (!res.ok || !res.branch) return { output: `Fork failed: ${res.error}`, error: true };
      activeBranchEvidence.set(res.branch.branchId, {
        branchId: res.branch.branchId,
        empiricalAccuracy: 0,
        calibratedConfidence: 0.5,
        cotDivergence: 0,
        visits: 0,
        allCertifiedPass: false,
      });
      return {
        output: `Forked counterfactual branch ${res.branch.branchId} (${res.branch.name}) cleanly at base tree W_0.`,
      };
    }
    if (action === "checkout") {
      const res = activeDag.checkoutBranch(String(args.branch_id ?? ""));
      return res.ok
        ? { output: `Switched workspace to branch ${res.branch!.branchId} (${res.branch!.name}).` }
        : { output: `Checkout failed: ${res.error}`, error: true };
    }
    if (action === "restore_best_pin") {
      const res = activeDag.restoreBestVerifiedState();
      return res.ok
        ? {
            output: `Restored best verified snapshot ${res.pin!.nodeId} (branch=${res.pin!.branchId}, a_k=${res.pin!.empiricalAccuracy.toFixed(2)}).`,
          }
        : { output: `Restore failed: ${res.error}`, error: true };
    }

    const branches = activeDag.listBranches();
    const states: BranchEvidenceState[] = branches.map((b) => {
      const head = activeDag!.getNode(b.headNodeId);
      return (
        activeBranchEvidence.get(b.branchId) ?? {
          branchId: b.branchId,
          empiricalAccuracy: head?.empiricalAccuracy ?? 0,
          calibratedConfidence: head?.calibratedConfidence ?? 0.5,
          cotDivergence: head?.cotDivergence ?? 0,
          visits: b.visits,
          allCertifiedPass: head?.certified ?? false,
          pruned: b.pruned,
        }
      );
    });
    const alloc = allocateCounterfactualBudget(states);
    return {
      output: JSON.stringify(
        {
          active_branch: activeDag.getActiveBranch()?.branchId ?? null,
          best_verified_pin: activeDag.getBestVerifiedPin(),
          recommended_next_branch: alloc.selectedBranchId,
          should_terminate_certified: alloc.shouldTerminateCertified,
          simplex_posterior: alloc.branchMetrics,
        },
        null,
        2,
      ),
    };
  },
);
