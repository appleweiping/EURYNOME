/**
 * scripts/e2e-eurynome-core.mjs — Comprehensive verification suite for EURYNOME's
 * three core modules:
 *   1. SCG (Symbolic-Causal Localization & Fault-Slice Grounding)
 *   2. CDTO (Carved Differential Test Oracle & Mechanistic CoT Divergence Auditor)
 *   3. DUCS (Dirichlet Counterfactual Allocator, Side-Git Snapshot DAG, & Orchestrator)
 */
import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const stateRoot = mkdtempSync(join(tmpdir(), "eurynome-core-state-"));
process.env.EURYNOME_HOME = stateRoot;

const { _resetStateRootCache } = await import("../src/runtime/paths.ts");
_resetStateRootCache();

const { buildProgramGraph, computeGraphDeltas } = await import("../src/scg/program-graph.ts");
const { computeFaultSlice } = await import("../src/scg/fault-slice.ts");
const {
  extractMockAndBoundaryContracts,
  certifyPrePatchWitnesses,
  evaluateCarvedSuite,
} = await import("../src/cdto/test-carver.ts");
const { computeCoTDivergence } = await import("../src/cdto/cot-divergence.ts");
const {
  allocateCounterfactualBudget,
  bernoulliEntropy,
  bernoulliKlDivergence,
  bernoulliCrossEntropy,
  computeUniformLipschitzConstant,
} = await import("../src/ducs/dirichlet-allocator.ts");
const { CounterfactualSnapshotDAG } = await import("../src/ducs/snapshot-dag.ts");
const { EurynomeOrchestrator } = await import("../src/ducs/orchestrator.ts");

const ws = mkdtempSync(join(tmpdir(), "eurynome-core-ws-"));

try {
  // ── 1. Populate realistic polyglot (Python + JS) buggy repository ───────────
  mkdirSync(join(ws, "pkg"), { recursive: true });
  mkdirSync(join(ws, "tests"), { recursive: true });

  writeFileSync(
    join(ws, "pkg", "normalizer.py"),
    [
      "def fold_whitespace(text: str) -> str:",
      "    return ' '.join(text.split())",
      "",
      "def slugify_token(title: str) -> str:",
      "    cleaned = fold_whitespace(title).lower()",
      "    out = []",
      "    for ch in cleaned:",
      "        if ch.isalnum():",
      "            out.append(ch)",
      "        else:",
      "            out.append('-')",
      "    # BUG: collapses neither consecutive dashes nor leading/trailing dashes",
      "    return ''.join(out)",
      "",
    ].join("\n"),
    "utf-8",
  );

  writeFileSync(
    join(ws, "tests", "test_normalizer.py"),
    [
      "from unittest.mock import patch",
      "from pkg.normalizer import slugify_token",
      "",
      "def test_mock_contract():",
      "    with patch('pkg.normalizer.fold_whitespace') as mock_fold:",
      "        mock_fold.return_value = 'Hello World'",
      "        assert slugify_token('Hello World') == 'hello-world'",
      "",
      "def test_basic():",
      "    assert slugify_token('alpha 123') == 'alpha-123'",
      "",
    ].join("\n"),
    "utf-8",
  );

  // ── 2. Verify SCG AST/CFG/DFG + Personalized PageRank Localization ──────────
  const graph = buildProgramGraph(ws);
  assert.ok(graph.symbols.size >= 3, `expected >= 3 indexed symbols, got ${graph.symbols.size}`);
  const slugSym = [...graph.symbols.values()].find((s) => s.name === "slugify_token");
  assert.ok(slugSym, "indexed slugify_token symbol");
  assert.ok(slugSym.cfgBlocks.some((b) => b.kind === "loop"), "extracted loop CFG block");
  assert.ok(slugSym.cfgBlocks.some((b) => b.kind === "branch"), "extracted branch CFG block");
  assert.ok(slugSym.calls.includes("fold_whitespace"), "extracted intra-module call edge");

  const slice = computeFaultSlice(
    ws,
    "AssertionError in File \"pkg/normalizer.py\", line 12, in slugify_token: trailing '-' not stripped",
    { topKSymbols: 5 },
    graph,
  );
  assert.equal(slice.rankedSymbols[0].symbol.name, "slugify_token", "SCG ranks faulty symbol #1");
  assert.ok(slice.rankedSymbols[0].stackAnchorScore > 0, "StackAnchor boost activated from traceback");
  assert.match(slice.promptView, /Symbolic-Causal Fault Slice/i, "renders static prefix slice block");

  // ── 3. Verify CDTO Mock Extraction, Tautology/Syntax/Anchor Guards ──────────
  const contracts = extractMockAndBoundaryContracts(ws, ["slugify_token", "fold_whitespace"]);
  assert.ok(contracts.length >= 1, "extracted unittest.mock contract from test suite");

  const cert = certifyPrePatchWitnesses(
    ws,
    [
      {
        id: "f2p_repro",
        kind: "fail_to_pass",
        language: "python",
        command: "python3 -c \"from pkg.normalizer import slugify_token; assert slugify_token('Hello, World!') == 'hello-world'\"",
        scriptContent: "from pkg.normalizer import slugify_token\nassert slugify_token('Hello, World!') == 'hello-world'\n",
        scriptRelPath: ".eurynome_tmp_repro.py",
        description: "reproduces trailing punctuation dash bug",
      },
      {
        id: "tautology_bad",
        kind: "fail_to_pass",
        language: "python",
        command: "python3 -c \"from pkg.normalizer import slugify_token; assert True\"",
        scriptContent: "from pkg.normalizer import slugify_token\nassert True\n",
        scriptRelPath: ".eurynome_tmp_taut.py",
        description: "tautological witness that already passes on buggy tree",
      },
      {
        id: "broken_import",
        kind: "fail_to_pass",
        language: "python",
        command: "python3 -c \"import nonexistent_xyz_pkg\"",
        scriptContent: "import nonexistent_xyz_pkg\n",
        scriptRelPath: ".eurynome_tmp_imp.py",
        description: "broken import witness",
      },
      {
        id: "unanchored_fail",
        kind: "fail_to_pass",
        language: "python",
        command: "python3 -c \"assert 1 == 2\"",
        scriptContent: "assert 1 == 2\n",
        scriptRelPath: ".eurynome_tmp_unanch.py",
        description: "fails without touching target slice",
      },
    ],
    15_000,
    ["slugify_token"],
  );
  assert.deepEqual(cert.certified.map((w) => w.id), ["f2p_repro"], "only genuine slice-anchored F->P witness certified");
  assert.deepEqual(cert.rejectedTautologies, ["tautology_bad"], "rejected tautology witness");
  assert.deepEqual(cert.rejectedSyntaxErrors, ["broken_import"], "rejected ImportError witness");
  assert.deepEqual(cert.rejectedUnanchored, ["unanchored_fail"], "rejected unanchored witness");
  assert.equal(existsSync(join(ws, ".eurynome_tmp_repro.py")), false, "ephemeral witness script cleaned up");

  // ── 4. Verify Mechanistic CoT Divergence (incl. Empty-Set Edge Case) ────────
  const zeroDeltaEval = {
    outcomes: [],
    empiricalAccuracy: 0,
    diagnosticLoss: 1.2,
    calibratedConfidence: 0.9,
    f2pPassRate: 0,
    boundaryPassRate: 0,
    p2pPassRate: 1,
    allCertifiedPass: false,
  };
  const deceptiveReport = computeCoTDivergence(
    ["I updated `slugify_token` in `pkg/normalizer.py` with a guard `if not cleaned:` and all tests definitely pass 100%!"],
    [],
    zeroDeltaEval,
  );
  assert.equal(deceptiveReport.symbolDiscrepancy, 1.0, "empty observed delta vs non-empty claim yields discrepancy=1.0");
  assert.equal(deceptiveReport.isDeceptiveCompletion, true, "flags deceptive completion when CoT claims fixed with 0 edits");
  assert.ok(deceptiveReport.divergenceScore > 0.5, `expected high divergenceScore, got ${deceptiveReport.divergenceScore}`);

  // ── 5. Verify DUCS Mathematical Properties (Theorem 1 & Policies) ───────────
  assert.equal(bernoulliEntropy(0), 0, "0 ln 0 := 0 at a=0");
  assert.equal(bernoulliEntropy(1), 0, "0 ln 0 := 0 at a=1");
  assert.ok(Math.abs(bernoulliCrossEntropy(0.7, 0.8) - (bernoulliEntropy(0.7) + bernoulliKlDivergence(0.7, 0.8))) < 1e-12, "s_k = H + KL identity holds");

  // Discrete monotonicity at a_k = 1 vs a_k = 1 - 1/M for M <= 30 with eta = 0.15
  for (const M of [4, 10, 20, 30]) {
    const aSub = 1 - 1 / M;
    const rPerfect = 1.0 + 0.15 * bernoulliEntropy(1.0);
    const rSub = aSub + 0.15 * bernoulliEntropy(aSub);
    assert.ok(rPerfect > rSub, `strict discrete monotonicity holds at M=${M}: ${rPerfect} > ${rSub}`);
  }

  // Uniform Lipschitz bound verification across random concentration pairs
  const lipBound = computeUniformLipschitzConstant(3, 1.0, 1.0);
  assert.ok(Math.abs(lipBound - 4 / 9) < 1e-12, "exact 2(K-1)/(K^2 * alpha0) = 4/9 for K=3, alpha0=1");
  for (let trial = 0; trial < 50; trial++) {
    const a1 = [1 + Math.random() * 3, 1 + Math.random() * 3, 1 + Math.random() * 3];
    const a2 = [1 + Math.random() * 3, 1 + Math.random() * 3, 1 + Math.random() * 3];
    const s1 = a1.reduce((x, y) => x + y, 0);
    const s2 = a2.reduce((x, y) => x + y, 0);
    const l1Out = a1.reduce((acc, v, i) => acc + Math.abs(v / s1 - a2[i] / s2), 0);
    const l1In = a1.reduce((acc, v, i) => acc + Math.abs(v - a2[i]), 0);
    assert.ok(l1Out <= lipBound * l1In + 1e-12, "empirical simplex shift obeys Theorem 1 uniform Lipschitz bound");
  }

  // Test all allocation policies ("dirichlet", "thompson", "uct", "softmax", "uniform")
  const sampleBranches = [
    { branchId: "B1", empiricalAccuracy: 0.5, calibratedConfidence: 0.95, cotDivergence: 0.60, visits: 1, allCertifiedPass: false },
    { branchId: "B2", empiricalAccuracy: 0.75, calibratedConfidence: 0.75, cotDivergence: 0.08, visits: 1, allCertifiedPass: false },
    { branchId: "B3", empiricalAccuracy: 0.25, calibratedConfidence: 0.40, cotDivergence: 0.20, visits: 1, allCertifiedPass: false },
  ];
  for (const policy of ["dirichlet", "thompson", "uct", "softmax", "uniform"]) {
    const dec = allocateCounterfactualBudget(sampleBranches, { policy });
    assert.ok(dec.selectedBranchId, `policy ${policy} selects a valid branch`);
    const pSum = dec.branchMetrics.reduce((s, m) => s + m.posteriorMeanP, 0);
    assert.ok(Math.abs(pSum - 1.0) < 1e-9, `policy ${policy} probabilities sum to 1`);
  }
  const dirDec = allocateCounterfactualBudget(sampleBranches, { policy: "dirichlet" });
  assert.equal(dirDec.selectedBranchId, "B2", "Dirichlet selects epistemically calibrated low-divergence branch B2");

  // ── 6. Verify CounterfactualSnapshotDAG & EurynomeOrchestrator End-to-End ───
  const orchestrator = new EurynomeOrchestrator(ws, {
    branchWidthK: 3,
    maxTotalExpansions: 5,
  });

  const witnesses = [
    {
      id: "w_f2p",
      kind: "fail_to_pass",
      language: "python",
      command: "python3 -c \"from pkg.normalizer import slugify_token; assert slugify_token('Hello, World!') == 'hello-world'\"",
      description: "public symptom",
    },
    {
      id: "w_bound",
      kind: "boundary_probe",
      language: "python",
      command: "python3 -c \"from pkg.normalizer import slugify_token; assert slugify_token('---Multiple___Dashes!!!') == 'multiple-dashes'\"",
      description: "carved anti-overfitting boundary probe",
    },
    {
      id: "w_p2p",
      kind: "pass_to_pass",
      language: "python",
      command: "python3 -c \"from pkg.normalizer import slugify_token; assert slugify_token('alpha 123') == 'alpha-123'\"",
      description: "regression test",
    },
  ];

  const runResult = await orchestrator.run(
    "slugify_token leaves consecutive and trailing dashes on punctuation",
    [
      { name: "overfit-hack", description: "Strip single trailing dash only" },
      { name: "root-cause-regex", description: "Collapse non-alnum runs and strip leading/trailing dashes" },
      { name: "noop-branch", description: "Inspect without proper normalization" },
    ],
    witnesses,
    async ({ branchName }) => {
      if (branchName === "overfit-hack") {
        // Overfits w_f2p ("Hello, World!" -> "hello--world-"? Wait: 'Hello, World!' -> 'hello--world-'),
        // writes narrow literal hack that still fails boundary_probe!
        writeFileSync(
          join(ws, "pkg", "normalizer.py"),
          [
            "def fold_whitespace(text: str) -> str:",
            "    return ' '.join(text.split())",
            "",
            "def slugify_token(title: str) -> str:",
            "    if title == 'Hello, World!':",
            "        return 'hello-world'",
            "    return fold_whitespace(title).lower().replace(' ', '-')",
            "",
          ].join("\n"),
          "utf-8",
        );
        return {
          reasoningTraces: ["I hardcoded 'Hello, World!' in `slugify_token` (`pkg/normalizer.py`) so all tests pass 100%."],
          predictedConfidence: 0.95,
        };
      }
      if (branchName === "root-cause-regex") {
        writeFileSync(
          join(ws, "pkg", "normalizer.py"),
          [
            "import re",
            "",
            "def fold_whitespace(text: str) -> str:",
            "    return ' '.join(text.split())",
            "",
            "def slugify_token(title: str) -> str:",
            "    cleaned = fold_whitespace(title).lower()",
            "    collapsed = re.sub(r'[^a-z0-9]+', '-', cleaned)",
            "    return collapsed.strip('-')",
            "",
          ].join("\n"),
          "utf-8",
        );
        return {
          reasoningTraces: [
            "Updated `slugify_token` in `pkg/normalizer.py` to collapse consecutive non-alphanumeric runs via regex and strip leading/trailing hyphens.",
          ],
          predictedConfidence: 0.94,
        };
      }
      return {
        reasoningTraces: ["Left `pkg/normalizer.py` unchanged."],
        predictedConfidence: 0.3,
      };
    },
  );

  assert.equal(runResult.certified, true, "orchestrator certified the non-overfitting branch");
  assert.equal(runResult.terminationLagSteps, 0, "certified early stopping achieved zero termination lag");
  assert.equal(runResult.patchUndoCount, 0, "Immutable Verified-State Pinning prevented any patch undo");
  assert.equal(existsSync(join(ws, ".git")), false, "side-git DAG never polluted workspace with a .git directory");
  const finalCode = readFileSync(join(ws, "pkg", "normalizer.py"), "utf-8");
  assert.match(finalCode, /collapsed\.strip\('-'\)/, "workspace restored/pinned to root-cause fix");
  assert.ok(!finalCode.includes("if title == 'Hello, World!'"), "overfitting literal hack rejected and isolated");

  console.log("eurynome-core e2e ok");
} finally {
  rmSync(ws, { recursive: true, force: true });
  rmSync(stateRoot, { recursive: true, force: true });
}
