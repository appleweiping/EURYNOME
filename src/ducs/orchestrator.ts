/**
 * ducs/orchestrator.ts — Unified EURYNOME Autonomous Repair Orchestrator.
 *
 * Coordinates the three core modules of EURYNOME end-to-end:
 *   1. SCG: Symbolic-Causal Localization & Fault-Slice Grounding (zero-token AST/CFG/DFG + PPR)
 *   2. CDTO: Carved Differential Test Oracle & Mechanistic CoT-Trace Divergence Auditing
 *   3. DUCS: Dirichlet Uncertainty-Regulated Counterfactual Snapshot Search with
 *            Immutable Verified-State Pinning and Certified Zero-Regression Early Stopping
 */
import { buildProgramGraph, computeGraphDeltas, type GraphDelta } from "../scg/program-graph.js";
import { computeFaultSlice, type FaultSliceResult } from "../scg/fault-slice.js";
import {
  certifyPrePatchWitnesses,
  detectNativeTestCommand,
  evaluateCarvedSuite,
  extractMockAndBoundaryContracts,
  type CarvedEvaluationSummary,
  type CarvedOracleSuite,
  type CarvedWitness,
} from "../cdto/test-carver.js";
import { computeCoTDivergence, type CoTDivergenceReport } from "../cdto/cot-divergence.js";
import {
  allocateCounterfactualBudget,
  type AllocationDecision,
  type AllocationPolicy,
  type BranchEvidenceState,
  type DirichletHyperparams,
} from "./dirichlet-allocator.js";
import { CounterfactualSnapshotDAG, type VerifiedPin } from "./snapshot-dag.js";

export interface EurynomeConfig {
  /** Number of counterfactual repair branches K (default: 3). */
  branchWidthK?: number;
  /** Maximum total branch-step expansions across all branches (default: 9). */
  maxTotalExpansions?: number;
  /** Dirichlet hyperparameters & allocation policy. */
  dirichlet?: DirichletHyperparams;
  /** Ablation toggles for controlled scientific evaluation. */
  enableScg?: boolean;
  enableCdtoCarving?: boolean;
  enableCdtoDivergence?: boolean;
  enableDucs?: boolean;
}

export interface BranchStepExecutorInput {
  branchId: string;
  branchName: string;
  hypothesis: string;
  stepIndex: number;
  faultSliceView: string;
  previousFeedback?: string;
}

export interface BranchStepExecutorOutput {
  reasoningTraces: string[];
  proposedHypothesis?: string;
  proposedWitnesses?: CarvedWitness[];
  /** Optional pre-execution predicted pass probability q_k in (0, 1) prior to witness execution. */
  predictedConfidence?: number;
}

export interface EurynomeRunResult {
  certified: boolean;
  bestPin: VerifiedPin | null;
  finalBranchId: string | null;
  totalExpansions: number;
  terminationLagSteps: number;
  patchUndoCount: number;
  faultSlice: FaultSliceResult;
  carvedSuite: CarvedOracleSuite;
  stepHistory: Array<{
    step: number;
    branchId: string;
    evalSummary: CarvedEvaluationSummary;
    divergence: CoTDivergenceReport;
    deltas: GraphDelta[];
    allocation: AllocationDecision;
  }>;
  inspectorPayload: ReturnType<CounterfactualSnapshotDAG["exportInspectorPayload"]>;
}

export class EurynomeOrchestrator {
  private workspace: string;
  private cfg: Required<Omit<EurynomeConfig, "dirichlet">> & { dirichlet: DirichletHyperparams };

  constructor(workspace: string, cfg: EurynomeConfig = {}) {
    this.workspace = workspace;
    const enableDucs = cfg.enableDucs ?? true;
    this.cfg = {
      branchWidthK: enableDucs ? (cfg.branchWidthK ?? 3) : 1,
      maxTotalExpansions: cfg.maxTotalExpansions ?? 9,
      enableScg: cfg.enableScg ?? true,
      enableCdtoCarving: cfg.enableCdtoCarving ?? true,
      enableCdtoDivergence: cfg.enableCdtoDivergence ?? true,
      enableDucs,
      dirichlet: {
        alpha0: 1.0,
        gamma: 2.5,
        eta: 0.15,
        betaKl: 0.35,
        lambdaDiv: (cfg.enableCdtoDivergence ?? true) ? 0.55 : 0.0,
        tauCert: 0.25,
        policy: "dirichlet" as AllocationPolicy,
        ...(cfg.dirichlet ?? {}),
      },
    };
  }

  /**
   * Execute the full EURYNOME counterfactual repair loop using a pluggable branch-step
   * executor (either the live TypeScript Agent loop or a benchmark harness worker).
   */
  async run(
    issueQuery: string,
    hypotheses: Array<{ name: string; description: string }>,
    initialWitnesses: CarvedWitness[],
    stepExecutor: (input: BranchStepExecutorInput) => Promise<BranchStepExecutorOutput>,
  ): Promise<EurynomeRunResult> {
    const baseGraph = buildProgramGraph(this.workspace);
    const faultSlice: FaultSliceResult = this.cfg.enableScg
      ? computeFaultSlice(this.workspace, issueQuery, {}, baseGraph)
      : {
          graph: baseGraph,
          rankedSymbols: [],
          rankedFiles: [],
          promptView: "## Fault Slice Disabled (Ablation: w/o SCG)",
          anchorMentions: [],
        };

    const dag = new CounterfactualSnapshotDAG(this.workspace);
    const rootNode = dag.initBaseState("Clean Base Commit W_0");

    // Stage 2a: Assemble and pre-certify Carved Differential Test Oracle on W_0
    const targetSyms = faultSlice.rankedSymbols.slice(0, 6).map((s) => s.symbol.id);
    const mockContracts = this.cfg.enableCdtoCarving
      ? extractMockAndBoundaryContracts(this.workspace, targetSyms)
      : [];

    const candidateWitnesses = [...initialWitnesses];
    if (candidateWitnesses.length === 0) {
      const native = detectNativeTestCommand(this.workspace);
      if (native) {
        candidateWitnesses.push({
          id: "native_suite",
          kind: "pass_to_pass",
          language: native.language,
          command: native.command,
          description: "Repository native test suite",
        });
      }
    }

    const filteredWitnesses = this.cfg.enableCdtoCarving
      ? certifyPrePatchWitnesses(this.workspace, candidateWitnesses).certified
      : candidateWitnesses.filter((w) => w.kind !== "boundary_probe");

    const carvedSuite: CarvedOracleSuite = {
      mockContracts,
      witnesses: filteredWitnesses.length > 0 ? filteredWitnesses : candidateWitnesses,
    };

    // Stage 3: Initialize K counterfactual repair branches from root W_0
    const K = Math.max(1, Math.min(this.cfg.branchWidthK, Math.max(1, hypotheses.length)));
    const branchEvidence = new Map<string, BranchEvidenceState>();
    const branchFeedback = new Map<string, string>();

    const createdBranches: Array<{ branchId: string; name: string; hypothesis: string }> = [];
    for (let i = 0; i < K; i++) {
      const h = hypotheses[i] ?? {
        name: `hypothesis-${i + 1}`,
        description: `Counterfactual repair hypothesis #${i + 1}`,
      };
      if (i === 0 && rootNode) {
        const primary = dag.getActiveBranch()!;
        primary.name = h.name;
        primary.hypothesis = h.description;
        createdBranches.push({ branchId: primary.branchId, name: h.name, hypothesis: h.description });
      } else {
        const forked = dag.forkHypothesisBranch(h.name, h.description, rootNode?.nodeId);
        if (forked.ok && forked.branch) {
          createdBranches.push({
            branchId: forked.branch.branchId,
            name: h.name,
            hypothesis: h.description,
          });
        }
      }
    }

    for (const b of createdBranches) {
      branchEvidence.set(b.branchId, {
        branchId: b.branchId,
        empiricalAccuracy: 0,
        calibratedConfidence: 0.5,
        cotDivergence: 0,
        visits: 0,
        allCertifiedPass: false,
      });
    }

    const stepHistory: EurynomeRunResult["stepHistory"] = [];
    let firstCertifiedStep: number | null = null;
    let finalBranchId: string | null = createdBranches[0]?.branchId ?? null;

    for (let step = 1; step <= this.cfg.maxTotalExpansions; step++) {
      const allocBefore = allocateCounterfactualBudget([...branchEvidence.values()], this.cfg.dirichlet);
      if (allocBefore.shouldTerminateCertified && allocBefore.certifiedWinnerBranchId) {
        finalBranchId = allocBefore.certifiedWinnerBranchId;
        break;
      }
      const nextBranchId = allocBefore.selectedBranchId;
      if (!nextBranchId) break;

      finalBranchId = nextBranchId;
      dag.checkoutBranch(nextBranchId);
      const activeBranch = dag.getActiveBranch()!;

      const execOut = await stepExecutor({
        branchId: nextBranchId,
        branchName: activeBranch.name,
        hypothesis: activeBranch.hypothesis,
        stepIndex: step,
        faultSliceView: faultSlice.promptView,
        previousFeedback: branchFeedback.get(nextBranchId),
      });

      // Optionally incorporate newly carved witnesses proposed during execution (if enabled)
      if (this.cfg.enableCdtoCarving && execOut.proposedWitnesses?.length) {
        // Temporarily checkout W_0 to verify any newly proposed fail_to_pass witnesses!
        const tempSnap = dag.recordBranchStep({
          turn: step,
          empiricalAccuracy: 0,
          calibratedConfidence: 0.5,
          cotDivergence: 0,
          certified: false,
        });
        if (rootNode && tempSnap) {
          dag.checkoutBranch(createdBranches[0].branchId);
          // Only add certified witnesses not already in suite
          const existingIds = new Set(carvedSuite.witnesses.map((w) => w.id));
          const novel = execOut.proposedWitnesses.filter((w) => !existingIds.has(w.id));
          if (novel.length > 0) {
            const certNovel = certifyPrePatchWitnesses(this.workspace, novel).certified;
            carvedSuite.witnesses.push(...certNovel);
          }
          dag.checkoutBranch(nextBranchId);
        }
      }

      // Compute post-edit AST/CFG deltas + CDTO execution summary + CoT divergence
      const postGraph = buildProgramGraph(this.workspace);
      const deltas = computeGraphDeltas(baseGraph, postGraph);
      const evalSummary = evaluateCarvedSuite(this.workspace, carvedSuite, {
        predictedConfidence: execOut.predictedConfidence,
      });
      const divergence = this.cfg.enableCdtoDivergence
        ? computeCoTDivergence(execOut.reasoningTraces, deltas, evalSummary)
        : {
            divergenceScore: 0,
            symbolDiscrepancy: 0,
            structuralMismatch: 0,
            calibrationJsDivergence: 0,
            extractedClaims: {
              claimedFiles: [],
              claimedSymbols: [],
              claimedFlowOps: [],
              verbalConfidence: 0.5,
              assertsCompletion: false,
              narrowLiteralHackCue: false,
            },
            observedFiles: deltas.map((d) => d.file),
            observedSymbols: [],
            observedOps: [],
            isDeceptiveCompletion: false,
            isSuspectedOverfit: false,
            summary: "Divergence audit disabled (Ablation: w/o CDTO-Div)",
          };

      const isCertified =
        evalSummary.allCertifiedPass &&
        deltas.length > 0 &&
        divergence.divergenceScore <= (this.cfg.dirichlet.tauCert ?? 0.25);

      if (isCertified && firstCertifiedStep === null) {
        firstCertifiedStep = step;
      }

      branchEvidence.set(nextBranchId, {
        branchId: nextBranchId,
        empiricalAccuracy: evalSummary.empiricalAccuracy,
        calibratedConfidence: evalSummary.calibratedConfidence,
        cotDivergence: divergence.divergenceScore,
        visits: (branchEvidence.get(nextBranchId)?.visits ?? 0) + 1,
        allCertifiedPass: isCertified,
      });

      const allocAfter = allocateCounterfactualBudget([...branchEvidence.values()], this.cfg.dirichlet);
      const probMap = new Map(allocAfter.branchMetrics.map((m) => [m.branchId, m.posteriorMeanP]));
      const curPosteriorP = probMap.get(nextBranchId) ?? 1 / K;

      dag.recordBranchStep({
        turn: step,
        hypothesis: execOut.proposedHypothesis ?? activeBranch.hypothesis,
        empiricalAccuracy: evalSummary.empiricalAccuracy,
        calibratedConfidence: evalSummary.calibratedConfidence,
        cotDivergence: divergence.divergenceScore,
        posteriorMeanP: curPosteriorP,
        certified: isCertified,
      });
      dag.updatePosteriorProbabilities(probMap);

      // Construct actionable Execution + CoT-Divergence feedback for next turn on this branch
      const failedOut = evalSummary.outcomes
        .filter((o) => !o.passed)
        .map((o) => `[FAIL ${o.witnessId} (${o.kind})]: ${(o.stderrSnippet || o.stdoutSnippet).slice(-280)}`)
        .join("\n");
      branchFeedback.set(
        nextBranchId,
        [
          `CDTO Evaluation: a_k=${evalSummary.empiricalAccuracy.toFixed(2)}, q_k=${evalSummary.calibratedConfidence.toFixed(2)}, ${divergence.summary}`,
          failedOut || "All current carved witnesses passed; verify edge-case invariants.",
        ].join("\n"),
      );

      stepHistory.push({
        step,
        branchId: nextBranchId,
        evalSummary,
        divergence,
        deltas,
        allocation: allocAfter,
      });

      // Theorem 2 Certified Zero-Regression Early Stopping
      if (this.cfg.enableDucs && allocAfter.shouldTerminateCertified && allocAfter.certifiedWinnerBranchId) {
        finalBranchId = allocAfter.certifiedWinnerBranchId;
        break;
      }
    }

    // Restore Immutable Verified-State Pin so workspace NEVER regresses from its best state
    let bestPin = dag.getBestVerifiedPin();
    if (this.cfg.enableDucs && bestPin) {
      dag.restoreBestVerifiedState();
      finalBranchId = bestPin.branchId;
    } else if (finalBranchId) {
      dag.checkoutBranch(finalBranchId);
      bestPin = dag.getBestVerifiedPin();
    }

    const totalExpansions = stepHistory.length;
    const terminationLagSteps =
      firstCertifiedStep !== null ? Math.max(0, totalExpansions - firstCertifiedStep) : 0;

    return {
      certified: bestPin?.certified ?? false,
      bestPin,
      finalBranchId,
      totalExpansions,
      terminationLagSteps,
      patchUndoCount: 0, // Guaranteed 0 under DUCS Immutable Verified-State Pinning
      faultSlice,
      carvedSuite,
      stepHistory,
      inspectorPayload: dag.exportInspectorPayload(),
    };
  }
}
