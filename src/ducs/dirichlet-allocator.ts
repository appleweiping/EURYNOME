/**
 * ducs/dirichlet-allocator.ts — Dirichlet Uncertainty-Regulated Counterfactual Search (DUCS).
 *
 * Implements information-theoretic epistemic calibration & Burg log-barrier /
 * Bayes uniform-prior shrinkage Dirichlet simplex allocation:
 *
 *   0 ln 0 := 0,  q_k in [eps_q, 1 - eps_q] (pre-execution predicted pass probability)
 *   H(Bern(a_k)) = -a_k ln(a_k) - (1 - a_k) ln(1 - a_k)
 *   D_KL(Bern(a_k) || Bern(q_k)) = a_k ln(a_k / q_k) + (1 - a_k) ln((1 - a_k) / (1 - q_k))
 *   s_k = H(Bern(a_k)) + D_KL(Bern(a_k) || Bern(q_k)) = -a_k ln(q_k) - (1 - a_k) ln(1 - q_k)
 *   r_k = a_k + (eta + beta_kl) * H(Bern(a_k)) - beta_kl * s_k - lambda_div * D_div(tau_k)
 *       = a_k + eta * H(Bern(a_k)) - beta_kl * D_KL(Bern(a_k) || Bern(q_k)) - lambda_div * D_div(tau_k)
 *   alpha_k = alpha_0 + gamma * max(0, r_k)
 *   p_bar_k = E_{p ~ Dir(alpha)}[p_k] = alpha_k / sum_j alpha_j
 *   k* = argmax_k (p_bar_k - N_k / (1 + sum_j N_j))
 *
 * Choosing eta = 0.15 satisfies 0 < eta < [M_carve * H(Bern(1 - 1/M_carve))]^-1 for M_carve <= 35,
 * guaranteeing strict discrete monotonicity at a_k = 1.
 * By Theorem 1, ||p_bar(alpha) - p_bar(alpha')||_1 <= [2(K - 1) / (K^2 * alpha_0)] * ||alpha - alpha'||_1.
 */

export type AllocationPolicy = "dirichlet" | "thompson" | "uct" | "softmax" | "uniform";

export interface BranchEvidenceState {
  branchId: string;
  /** Empirical carved-oracle pass rate a_k in [0, 1]. */
  empiricalAccuracy: number;
  /** Pre-execution predicted / calibrated pass probability q_k in [eps_q, 1 - eps_q]. */
  calibratedConfidence: number;
  /** Mechanistic CoT-Execution divergence D_div in [0, 1]. */
  cotDivergence: number;
  /** Number of expansion turns already allocated to this branch. */
  visits: number;
  /** True if all certified carved witnesses pass and LSP diagnostics are clean. */
  allCertifiedPass: boolean;
  /** True if terminal/pruned. */
  pruned?: boolean;
}

export interface DirichletHyperparams {
  /** Prior concentration offset alpha_0 > 0 (default: 1.0). */
  alpha0?: number;
  /** Concentration scaling gamma > 0 (default: 2.5). */
  gamma?: number;
  /** Informative boundary entropy weight eta in (0, 0.20] (default: 0.15 for discrete monotonicity). */
  eta?: number;
  /** Epistemic miscalibration KL penalty weight beta_kl >= 0 (default: 0.35). */
  betaKl?: number;
  /** Mechanistic CoT divergence penalty weight lambda_div >= 0 (default: 0.55). */
  lambdaDiv?: number;
  /** Certified stopping CoT-divergence ceiling tau_cert in (0, 1) (default: 0.25). */
  tauCert?: number;
  /** Allocation policy mode (default: "dirichlet"; thompson/uct/softmax/uniform for ablation). */
  policy?: AllocationPolicy;
  /** Optional deterministic RNG seed for Thompson sampling ablation. */
  rng?: () => number;
}

export interface BranchPosteriorMetrics {
  branchId: string;
  bernoulliEntropy: number;
  klMiscalibration: number;
  epistemicCrossEntropy: number;
  utilityR: number;
  alpha: number;
  posteriorMeanP: number;
  selectionScore: number;
  certifiedStop: boolean;
}

export interface AllocationDecision {
  selectedBranchId: string | null;
  certifiedWinnerBranchId: string | null;
  shouldTerminateCertified: boolean;
  uniformLipschitzBound: number;
  branchMetrics: BranchPosteriorMetrics[];
}

const EPS_Q = 1e-3;

/** Exact Shannon binary entropy in nats with 0 ln 0 := 0. */
export function bernoulliEntropy(aRaw: number): number {
  const a = clamp01(aRaw);
  if (a <= 0 || a >= 1) return 0;
  return -(a * Math.log(a) + (1 - a) * Math.log(1 - a));
}

/** Exact KL(Bern(a) || Bern(q)) in nats with 0 ln 0 := 0 and q clamped to [eps_q, 1 - eps_q]. */
export function bernoulliKlDivergence(aRaw: number, qRaw: number): number {
  const a = clamp01(aRaw);
  const q = clampEpsQ(qRaw);
  const term1 = a <= 0 ? 0 : a * Math.log(a / q);
  const term2 = a >= 1 ? 0 : (1 - a) * Math.log((1 - a) / (1 - q));
  return Math.max(0, term1 + term2);
}

/** Epistemic cross-entropy s_k = H(Bern(a_k)) + D_KL(Bern(a_k) || Bern(q_k)). */
export function bernoulliCrossEntropy(aRaw: number, qRaw: number): number {
  const a = clamp01(aRaw);
  const q = clampEpsQ(qRaw);
  return -(a * Math.log(q) + (1 - a) * Math.log(1 - q));
}

/** Exact global uniform l1 -> l1 Lipschitz constant of Dirichlet-Mean map (Theorem 1). */
export function computeUniformLipschitzConstant(K: number, alpha0 = 1.0, gamma = 1.0): number {
  if (K <= 1) return 0;
  return (2 * (K - 1) * Math.max(0, gamma)) / (K * K * Math.max(1e-6, alpha0));
}

export function allocateCounterfactualBudget(
  branches: BranchEvidenceState[],
  params: DirichletHyperparams = {},
): AllocationDecision {
  const alpha0 = Math.max(0.05, params.alpha0 ?? 1.0);
  const gamma = Math.max(0, params.gamma ?? 2.5);
  const eta = params.eta ?? 0.15;
  const betaKl = params.betaKl ?? 0.35;
  const lambdaDiv = params.lambdaDiv ?? 0.55;
  const tauCert = params.tauCert ?? 0.25;
  const policy = params.policy ?? "dirichlet";
  const rng = params.rng ?? Math.random;

  const active = branches.filter((b) => !b.pruned);
  if (active.length === 0) {
    return {
      selectedBranchId: null,
      certifiedWinnerBranchId: null,
      shouldTerminateCertified: false,
      uniformLipschitzBound: 0,
      branchMetrics: [],
    };
  }

  const rawMetrics = active.map((b) => {
    const h = bernoulliEntropy(b.empiricalAccuracy);
    const kl = bernoulliKlDivergence(b.empiricalAccuracy, b.calibratedConfidence);
    const s = bernoulliCrossEntropy(b.empiricalAccuracy, b.calibratedConfidence);
    // Explicitly linked via s_k = h + kl:
    const utilityR =
      b.empiricalAccuracy +
      (eta + betaKl) * h -
      betaKl * s -
      lambdaDiv * clamp01(b.cotDivergence);
    const alpha = alpha0 + gamma * Math.max(0, utilityR);
    const certifiedStop =
      b.allCertifiedPass &&
      b.empiricalAccuracy >= 0.999 &&
      b.cotDivergence <= tauCert;

    return {
      branch: b,
      bernoulliEntropy: h,
      klMiscalibration: kl,
      epistemicCrossEntropy: s,
      utilityR,
      alpha,
      certifiedStop,
    };
  });

  const certifiedCandidates = rawMetrics
    .filter((m) => m.certifiedStop)
    .sort((a, b) => a.branch.cotDivergence - b.branch.cotDivergence || b.utilityR - a.utilityR);

  const totalVisits = active.reduce((s, b) => s + Math.max(0, b.visits), 0);
  const probs = computeSimplexProbabilities(rawMetrics, policy, gamma, rng);

  const branchMetrics: BranchPosteriorMetrics[] = rawMetrics.map((m, idx) => {
    const pBar = probs[idx];
    let selectionScore: number;
    if (policy === "uct") {
      const cUct = 1.414;
      const visits = Math.max(1, m.branch.visits);
      selectionScore =
        m.branch.empiricalAccuracy +
        cUct * Math.sqrt(Math.log(Math.max(2, totalVisits + 1)) / visits);
    } else if (policy === "thompson") {
      // Sampled simplex draw directly governs Thompson choice
      selectionScore = pBar;
    } else {
      const empiricalVisitShare = m.branch.visits / (1 + totalVisits);
      selectionScore = pBar - empiricalVisitShare;
    }

    return {
      branchId: m.branch.branchId,
      bernoulliEntropy: m.bernoulliEntropy,
      klMiscalibration: m.klMiscalibration,
      epistemicCrossEntropy: m.epistemicCrossEntropy,
      utilityR: m.utilityR,
      alpha: m.alpha,
      posteriorMeanP: pBar,
      selectionScore,
      certifiedStop: m.certifiedStop,
    };
  });

  const lipschitz = computeUniformLipschitzConstant(active.length, alpha0, gamma);

  if (certifiedCandidates.length > 0) {
    const winner = certifiedCandidates[0].branch.branchId;
    return {
      selectedBranchId: winner,
      certifiedWinnerBranchId: winner,
      shouldTerminateCertified: true,
      uniformLipschitzBound: lipschitz,
      branchMetrics,
    };
  }

  const sorted = [...branchMetrics].sort(
    (a, b) => b.selectionScore - a.selectionScore || b.posteriorMeanP - a.posteriorMeanP,
  );

  return {
    selectedBranchId: sorted[0]?.branchId ?? null,
    certifiedWinnerBranchId: null,
    shouldTerminateCertified: false,
    uniformLipschitzBound: lipschitz,
    branchMetrics,
  };
}

function computeSimplexProbabilities(
  items: Array<{ alpha: number; utilityR: number }>,
  policy: AllocationPolicy,
  gamma: number,
  rng: () => number,
): number[] {
  const k = items.length;
  if (k === 0) return [];
  if (policy === "uniform" || policy === "uct") {
    return items.map(() => 1 / k);
  }
  if (policy === "softmax") {
    const temp = Math.max(0.1, 1 / Math.max(0.5, gamma));
    const logits = items.map((x) => x.utilityR / temp);
    const maxL = Math.max(...logits);
    const exps = logits.map((l) => Math.exp(l - maxL));
    const sumExp = exps.reduce((a, b) => a + b, 0) || 1;
    return exps.map((e) => e / sumExp);
  }
  if (policy === "thompson") {
    const draws = items.map((x) => sampleGamma(x.alpha, rng));
    const sumDraws = draws.reduce((a, b) => a + b, 0) || k;
    return draws.map((d) => d / sumDraws);
  }
  const sumAlpha = items.reduce((s, x) => s + x.alpha, 0) || k;
  return items.map((x) => x.alpha / sumAlpha);
}

/** Marsaglia & Tsang Gamma(alpha, 1) sampler for exact Dirichlet Thompson sampling. */
function sampleGamma(alpha: number, rng: () => number): number {
  if (alpha < 1) {
    const u = Math.max(1e-12, rng());
    return sampleGamma(alpha + 1, rng) * Math.pow(u, 1 / alpha);
  }
  const d = alpha - 1 / 3;
  const c = 1 / Math.sqrt(9 * d);
  for (let guard = 0; guard < 64; guard++) {
    const z = sampleStandardNormal(rng);
    const v = Math.pow(1 + c * z, 3);
    if (v <= 0) continue;
    const u = Math.max(1e-12, rng());
    if (Math.log(u) < 0.5 * z * z + d - d * v + d * Math.log(v)) {
      return d * v;
    }
  }
  return alpha;
}

function sampleStandardNormal(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = Math.max(1e-12, rng());
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return Math.max(0, Math.min(1, v));
}

function clampEpsQ(v: number): number {
  if (!Number.isFinite(v)) return 0.5;
  return Math.max(EPS_Q, Math.min(1 - EPS_Q, v));
}
