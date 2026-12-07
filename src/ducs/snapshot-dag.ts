/**
 * ducs/snapshot-dag.ts — Counterfactual Workspace Snapshot DAG (DUCS).
 *
 * Upgrades isolated side-git checkpointing (`--git-dir` + `--work-tree`, zero
 * interference with the user's `.git`) into a multi-branch Counterfactual DAG
 * G_snap = (N, E_snap) with Immutable Verified-State Pinning (L_cert), completely
 * preventing Termination-Lag post-solution patch self-sabotage.
 */
import { spawnSync } from "child_process";
import { SnapshotRepo } from "../snapshot/repo.js";

export interface CounterfactualNode {
  nodeId: string;
  branchId: string;
  parentNodeId: string | null;
  snapshotSha: string;
  hypothesis: string;
  turn: number;
  createdAt: number;
  empiricalAccuracy: number;
  calibratedConfidence: number;
  cotDivergence: number;
  posteriorMeanP: number;
  certified: boolean;
  patchDiff: string;
  touchedFiles: string[];
}

export interface CounterfactualBranch {
  branchId: string;
  name: string;
  hypothesis: string;
  headNodeId: string;
  visits: number;
  pruned: boolean;
}

export interface VerifiedPin {
  nodeId: string;
  branchId: string;
  snapshotSha: string;
  empiricalAccuracy: number;
  cotDivergence: number;
  certified: boolean;
  pinnedAt: number;
}

export class CounterfactualSnapshotDAG {
  private repo: SnapshotRepo;
  private workspace: string;
  private rootNodeId: string | null = null;
  private rootSha: string | null = null;
  private activeBranchId = "B0";
  private nodeSeq = 0;
  private branchSeq = 0;
  private nodes = new Map<string, CounterfactualNode>();
  private branches = new Map<string, CounterfactualBranch>();
  private bestVerifiedPin: VerifiedPin | null = null;

  constructor(workspace: string, opts: { retentionDays?: number } = {}) {
    this.workspace = workspace;
    this.repo = new SnapshotRepo(workspace, { retentionDays: opts.retentionDays, namespace: "ducs" });
    this.repo.init();
  }

  isAvailable(): boolean {
    return this.repo.isAvailable();
  }

  /** Capture the initial clean base commit state W_0 as root node N0. */
  initBaseState(hypothesis = "Base repository state W_0"): CounterfactualNode | null {
    if (!this.repo.isAvailable()) return null;
    const sha = this.repo.snapshot("ducs:root:W0");
    if (!sha) return null;
    const nodeId = `N${this.nodeSeq++}`;
    const branchId = `B${this.branchSeq++}`;
    const rootNode: CounterfactualNode = {
      nodeId,
      branchId,
      parentNodeId: null,
      snapshotSha: sha,
      hypothesis,
      turn: 0,
      createdAt: Date.now(),
      empiricalAccuracy: 0,
      calibratedConfidence: 0.5,
      cotDivergence: 0,
      posteriorMeanP: 1,
      certified: false,
      patchDiff: "",
      touchedFiles: [],
    };
    this.rootNodeId = nodeId;
    this.rootSha = sha;
    this.activeBranchId = branchId;
    this.nodes.set(nodeId, rootNode);
    this.branches.set(branchId, {
      branchId,
      name: "primary",
      hypothesis,
      headNodeId: nodeId,
      visits: 0,
      pruned: false,
    });
    return rootNode;
  }

  getRootSha(): string | null {
    return this.rootSha;
  }

  getActiveBranch(): CounterfactualBranch | undefined {
    return this.branches.get(this.activeBranchId);
  }

  listBranches(): CounterfactualBranch[] {
    return [...this.branches.values()];
  }

  listNodes(): CounterfactualNode[] {
    return [...this.nodes.values()];
  }

  getNode(nodeId: string): CounterfactualNode | undefined {
    return this.nodes.get(nodeId);
  }

  getBestVerifiedPin(): VerifiedPin | null {
    return this.bestVerifiedPin;
  }

  /**
   * Fork a new counterfactual repair hypothesis branch from an existing node
   * (defaults to the root node W_0 for clean independent counterfactual edits).
   */
  forkHypothesisBranch(
    name: string,
    hypothesis: string,
    fromNodeId?: string,
  ): { ok: boolean; branch?: CounterfactualBranch; error?: string } {
    const parentId = fromNodeId ?? this.rootNodeId;
    if (!parentId || !this.nodes.has(parentId)) {
      return { ok: false, error: `Unknown parent node '${parentId ?? "null"}'` };
    }
    const parent = this.nodes.get(parentId)!;
    const res = this.repo.restore(parent.snapshotSha);
    if (!res.ok) return { ok: false, error: res.error ?? "restore failed" };

    const branchId = `B${this.branchSeq++}`;
    const branch: CounterfactualBranch = {
      branchId,
      name,
      hypothesis,
      headNodeId: parent.nodeId,
      visits: 0,
      pruned: false,
    };
    this.branches.set(branchId, branch);
    this.activeBranchId = branchId;
    return { ok: true, branch };
  }

  /** Checkout an existing branch's latest workspace tree in O(1). */
  checkoutBranch(branchId: string): { ok: boolean; branch?: CounterfactualBranch; error?: string } {
    const branch = this.branches.get(branchId);
    if (!branch) return { ok: false, error: `Unknown branch '${branchId}'` };
    const headNode = this.nodes.get(branch.headNodeId);
    if (!headNode) return { ok: false, error: `Missing head node '${branch.headNodeId}'` };
    const res = this.repo.restore(headNode.snapshotSha);
    if (!res.ok) return { ok: false, error: res.error ?? "restore failed" };
    this.activeBranchId = branchId;
    return { ok: true, branch };
  }

  /**
   * Commit the current workspace state onto the active branch, record evaluation
   * metrics, and update Immutable Verified-State Pinning (L_cert) if improved.
   */
  recordBranchStep(opts: {
    turn: number;
    hypothesis?: string;
    empiricalAccuracy: number;
    calibratedConfidence: number;
    cotDivergence: number;
    posteriorMeanP?: number;
    certified: boolean;
  }): CounterfactualNode | null {
    const branch = this.branches.get(this.activeBranchId);
    if (!branch || !this.repo.isAvailable()) return null;

    const sha = this.repo.snapshot(`ducs:${branch.branchId}:t${opts.turn}`);
    if (!sha) return null;

    const { patchDiff, touchedFiles } = this.diffFromRoot(sha);
    const nodeId = `N${this.nodeSeq++}`;
    const node: CounterfactualNode = {
      nodeId,
      branchId: branch.branchId,
      parentNodeId: branch.headNodeId,
      snapshotSha: sha,
      hypothesis: opts.hypothesis ?? branch.hypothesis,
      turn: opts.turn,
      createdAt: Date.now(),
      empiricalAccuracy: opts.empiricalAccuracy,
      calibratedConfidence: opts.calibratedConfidence,
      cotDivergence: opts.cotDivergence,
      posteriorMeanP: opts.posteriorMeanP ?? 1,
      certified: opts.certified,
      patchDiff,
      touchedFiles,
    };

    this.nodes.set(nodeId, node);
    branch.headNodeId = nodeId;
    branch.visits += 1;

    // Immutable Verified-State Pinning (L_cert): strictly non-decreasing quality!
    if (touchedFiles.length > 0 && this.isBetterPin(node, this.bestVerifiedPin)) {
      this.bestVerifiedPin = {
        nodeId,
        branchId: branch.branchId,
        snapshotSha: sha,
        empiricalAccuracy: node.empiricalAccuracy,
        cotDivergence: node.cotDivergence,
        certified: node.certified,
        pinnedAt: Date.now(),
      };
    }

    return node;
  }

  /**
   * Restore the highest-scoring pinned verified state before final submission,
   * guaranteeing zero post-solution regression (Theorem 2).
   */
  restoreBestVerifiedState(): { ok: boolean; pin?: VerifiedPin; error?: string } {
    if (!this.bestVerifiedPin) {
      return { ok: false, error: "No verified non-empty state pinned yet" };
    }
    const res = this.repo.restore(this.bestVerifiedPin.snapshotSha);
    if (!res.ok) return { ok: false, error: res.error };
    return { ok: true, pin: this.bestVerifiedPin };
  }

  /** Sync posterior probabilities computed by DirichletAllocator onto head nodes. */
  updatePosteriorProbabilities(probs: Map<string, number>): void {
    for (const [branchId, p] of probs.entries()) {
      const br = this.branches.get(branchId);
      if (!br) continue;
      const head = this.nodes.get(br.headNodeId);
      if (head) head.posteriorMeanP = p;
    }
  }

  private isBetterPin(candidate: CounterfactualNode, current: VerifiedPin | null): boolean {
    if (!current) return candidate.empiricalAccuracy > 0;
    if (candidate.certified && !current.certified) return true;
    if (!candidate.certified && current.certified) return false;
    if (Math.abs(candidate.empiricalAccuracy - current.empiricalAccuracy) > 1e-4) {
      return candidate.empiricalAccuracy > current.empiricalAccuracy;
    }
    return candidate.cotDivergence < current.cotDivergence;
  }

  private diffFromRoot(targetSha: string): { patchDiff: string; touchedFiles: string[] } {
    if (!this.rootSha) return { patchDiff: "", touchedFiles: [] };
    const diffRes = spawnSync(
      "git",
      ["--git-dir", this.repo.gitDir, "diff", this.rootSha, targetSha],
      { encoding: "utf-8", timeout: 10_000, maxBuffer: 8 * 1024 * 1024 },
    );
    const namesRes = spawnSync(
      "git",
      ["--git-dir", this.repo.gitDir, "diff", "--name-only", this.rootSha, targetSha],
      { encoding: "utf-8", timeout: 10_000 },
    );
    const patchDiff = (diffRes.stdout ?? "").slice(0, 64_000);
    const touchedFiles = (namesRes.stdout ?? "")
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean);
    return { patchDiff, touchedFiles };
  }

  /** Export full serializable graph payload for the interactive Web DAG Inspector. */
  exportInspectorPayload() {
    return {
      workspace: this.workspace,
      rootNodeId: this.rootNodeId,
      activeBranchId: this.activeBranchId,
      bestVerifiedPin: this.bestVerifiedPin,
      branches: this.listBranches(),
      nodes: this.listNodes().map((n) => ({
        ...n,
        edgesFromParent: n.parentNodeId ? { from: n.parentNodeId, to: n.nodeId } : null,
      })),
    };
  }
}
