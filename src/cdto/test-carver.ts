/**
 * cdto/test-carver.ts — Carved Differential Test Oracle (CDTO).
 *
 * Extracts behavioral usage contracts, stubbings/mocks (inspired by Fazzini et al.
 * MockMill / ARUS / HAPR), and existing test entry points from a repository;
 * validates the Pre-Patch Failure Witness Invariant (reproduction tests MUST fail
 * on the base tree W_0 before a candidate patch is evaluated); and computes
 * calibrated execution accuracy a_k and confidence q_k = exp(-l_k).
 */
import { spawnSync } from "child_process";
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "fs";
import { extname, join, resolve } from "path";
import fg from "fast-glob";

export interface MockContract {
  testFile: string;
  targetSymbol: string;
  stubbedCall: string;
  expectedBehavior: string;
  kind: "stub" | "spy_verify" | "monkeypatch" | "boundary_assertion";
}

export interface CarvedWitness {
  id: string;
  kind: "fail_to_pass" | "boundary_probe" | "pass_to_pass";
  language: "python" | "javascript";
  command: string;
  scriptContent?: string;
  scriptRelPath?: string;
  verifiedFailsOnBase?: boolean;
  description: string;
}

export interface WitnessRunOutcome {
  witnessId: string;
  kind: CarvedWitness["kind"];
  passed: boolean;
  exitCode: number;
  durationMs: number;
  stdoutSnippet: string;
  stderrSnippet: string;
}

export interface CarvedOracleSuite {
  mockContracts: MockContract[];
  witnesses: CarvedWitness[];
  existingTestCommand?: string;
}

export interface CarvedEvaluationSummary {
  outcomes: WitnessRunOutcome[];
  /** Weighted empirical correctness a_k in [0, 1]. */
  empiricalAccuracy: number;
  /** Execution diagnostic negative log-likelihood l_k >= 0. */
  diagnosticLoss: number;
  /** Calibrated execution probability mass q_k = exp(-l_k) in (0, 1). */
  calibratedConfidence: number;
  f2pPassRate: number;
  boundaryPassRate: number;
  p2pPassRate: number;
  allCertifiedPass: boolean;
}

const TEST_GLOB = [
  "**/*test*.py",
  "**/test_*.py",
  "**/*.test.{ts,js,mjs,cjs}",
  "**/*.spec.{ts,js,mjs,cjs}",
  "**/test.{ts,js,mjs,cjs}",
];

const IGNORE_GLOB = [
  "**/node_modules/**",
  "**/.git/**",
  "**/.eurynome/**",
  "**/dist/**",
  "**/build/**",
  "**/.venv/**",
  "**/venv/**",
];

/**
 * Extract developer-defined mock/stub contracts and boundary assertions from
 * existing test files to guide differential witness carving (MockMill-inspired).
 */
export function extractMockAndBoundaryContracts(workspace: string, targetSymbols: string[] = []): MockContract[] {
  const root = resolve(workspace);
  const testFiles = fg.sync(TEST_GLOB, {
    cwd: root,
    onlyFiles: true,
    followSymbolicLinks: false,
    suppressErrors: true,
    ignore: IGNORE_GLOB,
  }).slice(0, 120);

  const targetSet = new Set(targetSymbols.map((s) => s.split("::").pop()!.split(".").pop()!));
  const contracts: MockContract[] = [];

  for (const tf of testFiles) {
    let content: string;
    try {
      content = readFileSync(join(root, tf), "utf-8");
    } catch {
      continue;
    }
    const ext = extname(tf).toLowerCase();
    const lines = content.split(/\r?\n/);

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trim();
      if (!line || line.startsWith("#") || line.startsWith("//")) continue;

      if (ext === ".py") {
        // unittest.mock / pytest monkeypatch patterns
        const patchM = line.match(/(?:@patch|patch\.object|monkeypatch\.setattr)\(\s*["']?([\w.]+)["']?(?:,\s*["']?([\w]+)["']?)?/);
        if (patchM) {
          const sym = patchM[2] ?? patchM[1].split(".").pop()!;
          if (targetSet.size === 0 || targetSet.has(sym)) {
            contracts.push({
              testFile: tf,
              targetSymbol: sym,
              stubbedCall: line.slice(0, 140),
              expectedBehavior: (lines[i + 1] ?? "").trim().slice(0, 140),
              kind: line.includes("monkeypatch") ? "monkeypatch" : "stub",
            });
          }
        }
        const returnVal = line.match(/([\w.]+)\.return_value\s*=\s*(.+)$/);
        if (returnVal) {
          contracts.push({
            testFile: tf,
            targetSymbol: returnVal[1],
            stubbedCall: line.slice(0, 140),
            expectedBehavior: `returns ${returnVal[2].slice(0, 100)}`,
            kind: "stub",
          });
        }
        const verifyM = line.match(/([\w.]+)\.assert_called(?:_once)?(?:_with)?\((.*)\)/);
        if (verifyM) {
          contracts.push({
            testFile: tf,
            targetSymbol: verifyM[1],
            stubbedCall: line.slice(0, 140),
            expectedBehavior: `interaction args: ${verifyM[2].slice(0, 100)}`,
            kind: "spy_verify",
          });
        }
      } else {
        // JS/TS mock / spy / assert patterns
        const mockM = line.match(/(?:vi|jest|sinon)\.(?:spyOn|fn)\(\s*([\w.]+)?(?:,\s*["']([\w$]+)["'])?/);
        if (mockM) {
          const sym = mockM[2] ?? mockM[1] ?? "mockFn";
          contracts.push({
            testFile: tf,
            targetSymbol: sym,
            stubbedCall: line.slice(0, 140),
            expectedBehavior: (lines[i + 1] ?? "").trim().slice(0, 140),
            kind: "stub",
          });
        }
        const assertM = line.match(/^(?:assert(?:\.\w+)?|expect)\((.+)\)/);
        if (assertM && contracts.length < 40) {
          const matchesTarget = [...targetSet].some((t) => line.includes(t));
          if (matchesTarget) {
            contracts.push({
              testFile: tf,
              targetSymbol: [...targetSet].find((t) => line.includes(t))!,
              stubbedCall: line.slice(0, 140),
              expectedBehavior: "existing boundary assertion",
              kind: "boundary_assertion",
            });
          }
        }
      }
      if (contracts.length >= 48) break;
    }
    if (contracts.length >= 48) break;
  }

  return contracts;
}

/**
 * Auto-detect the repository's native test command when not explicitly configured.
 */
export function detectNativeTestCommand(workspace: string): { language: "python" | "javascript"; command: string } | null {
  const root = resolve(workspace);
  const pkgPath = join(root, "package.json");
  if (existsSync(pkgPath)) {
    try {
      const pkg = JSON.parse(readFileSync(pkgPath, "utf-8"));
      if (pkg.scripts?.test && !String(pkg.scripts.test).includes("no test specified")) {
        return { language: "javascript", command: "npm test" };
      }
    } catch {
      // ignore malformed package.json
    }
    for (const f of ["test.mjs", "test.js", "tests/run.mjs"]) {
      if (existsSync(join(root, f))) {
        return { language: "javascript", command: `node ${f}` };
      }
    }
  }
  if (
    existsSync(join(root, "pytest.ini")) ||
    existsSync(join(root, "pyproject.toml")) ||
    existsSync(join(root, "setup.py")) ||
    fg.sync(["**/test_*.py", "**/*_test.py"], { cwd: root, ignore: IGNORE_GLOB }).length > 0
  ) {
    return { language: "python", command: "python3 -m pytest -q" };
  }
  return null;
}

/**
 * Execute a single witness command inside the workspace (writing any ephemeral
 * witness script and cleaning it up immediately afterward so workspace stays clean).
 */
export function executeWitness(
  workspace: string,
  witness: CarvedWitness,
  timeoutMs = 25_000,
): WitnessRunOutcome {
  const root = resolve(workspace);
  let tempPath: string | null = null;

  if (witness.scriptContent && witness.scriptRelPath) {
    tempPath = join(root, witness.scriptRelPath);
    mkdirSync(join(tempPath, ".."), { recursive: true });
    writeFileSync(tempPath, witness.scriptContent, "utf-8");
  }

  const t0 = Date.now();
  try {
    const proc = spawnSync("bash", ["-lc", witness.command], {
      cwd: root,
      encoding: "utf-8",
      timeout: timeoutMs,
      maxBuffer: 4 * 1024 * 1024,
      env: { ...process.env, CI: "1", PYTHONDONTWRITEBYTECODE: "1" },
    });
    const durationMs = Date.now() - t0;
    const exitCode = proc.status ?? (proc.error ? 124 : 1);
    return {
      witnessId: witness.id,
      kind: witness.kind,
      passed: exitCode === 0,
      exitCode,
      durationMs,
      stdoutSnippet: (proc.stdout ?? "").slice(-1200),
      stderrSnippet: (proc.stderr ?? (proc.error?.message ?? "")).slice(-1200),
    };
  } finally {
    if (tempPath && existsSync(tempPath)) {
      try {
        rmSync(tempPath, { force: true });
      } catch {
        // ignore cleanup race
      }
    }
  }
}

/**
 * Certify pre-patch failure witnesses on the base workspace state W_0:
 * A candidate fail_to_pass witness is valid iff it FAILS on W_0 (exitCode != 0)
 * without syntax/import crash in the test harness itself, and (when targetSliceSymbols
 * are supplied) references or executes at least one localized slice symbol/module.
 */
export function certifyPrePatchWitnesses(
  workspace: string,
  candidates: CarvedWitness[],
  timeoutMs = 20_000,
  targetSliceSymbols: string[] = [],
): {
  certified: CarvedWitness[];
  rejectedTautologies: string[];
  rejectedSyntaxErrors: string[];
  rejectedUnanchored: string[];
} {
  const certified: CarvedWitness[] = [];
  const rejectedTautologies: string[] = [];
  const rejectedSyntaxErrors: string[] = [];
  const rejectedUnanchored: string[] = [];

  const normalizedTargets = targetSliceSymbols
    .map((s) => s.split("::").pop()!.split(".").pop()!.toLowerCase())
    .filter((s) => s.length >= 2);

  for (const w of candidates) {
    if (w.kind === "pass_to_pass") {
      const res = executeWitness(workspace, w, timeoutMs);
      if (res.passed) certified.push({ ...w, verifiedFailsOnBase: false });
      continue;
    }
    const res = executeWitness(workspace, w, timeoutMs);
    const combinedErr = `${res.stdoutSnippet}\n${res.stderrSnippet}`;
    const hasHarnessSyntaxErr =
      /SyntaxError:|IndentationError:|ImportError:|ModuleNotFoundError:|Cannot find package|Cannot find module/i.test(
        combinedErr,
      );
    if (hasHarnessSyntaxErr) {
      rejectedSyntaxErrors.push(w.id);
      continue;
    }
    if (w.kind === "fail_to_pass") {
      if (normalizedTargets.length > 0 && w.scriptContent) {
        const lowerText = `${w.scriptContent}\n${combinedErr}`.toLowerCase();
        const hitsSlice = normalizedTargets.some((sym) => lowerText.includes(sym));
        if (!hitsSlice) {
          rejectedUnanchored.push(w.id);
          continue;
        }
      }
      if (!res.passed) {
        certified.push({ ...w, verifiedFailsOnBase: true });
      } else {
        // Passed on buggy base commit -> tautological/non-reproducing witness!
        rejectedTautologies.push(w.id);
      }
    } else {
      // boundary_probe: keep whether it currently fails or passes on base, as differential invariant
      certified.push({ ...w, verifiedFailsOnBase: !res.passed });
    }
  }

  return { certified, rejectedTautologies, rejectedSyntaxErrors, rejectedUnanchored };
}

/**
 * Evaluate a candidate workspace state W_k against the CarvedOracleSuite and compute
 * empirical accuracy a_k and calibrated confidence q_k in [1e-3, 1 - 1e-3].
 * When pre-execution predictedConfidence is provided by the agent/verifier prior to running
 * the carved witnesses, q_k reflects that pre-execution belief so KL(Bern(a_k) || Bern(q_k))
 * measures true epistemic miscalibration; otherwise q_k falls back to exp(-l_k).
 */
export function evaluateCarvedSuite(
  workspace: string,
  suite: CarvedOracleSuite,
  opts: { lspErrorCount?: number; timeoutMs?: number; predictedConfidence?: number } = {},
): CarvedEvaluationSummary {
  const timeoutMs = opts.timeoutMs ?? 25_000;
  const outcomes: WitnessRunOutcome[] = [];

  for (const w of suite.witnesses) {
    outcomes.push(executeWitness(workspace, w, timeoutMs));
  }

  const byKind = (k: CarvedWitness["kind"]) => outcomes.filter((o) => o.kind === k);
  const passRate = (arr: WitnessRunOutcome[], fallback = 1): number =>
    arr.length === 0 ? fallback : arr.filter((o) => o.passed).length / arr.length;

  const f2p = byKind("fail_to_pass");
  const bound = byKind("boundary_probe");
  const p2p = byKind("pass_to_pass");

  const f2pPassRate = passRate(f2p, 0);
  const boundaryPassRate = passRate(bound, f2pPassRate);
  const p2pPassRate = passRate(p2p, 1);

  // Weighted correctness a_k: F->P reproduction carries highest weight, followed by
  // carved boundary probes (anti-overfitting) and P->P regression preservation.
  const hasF2P = f2p.length > 0;
  const hasBound = bound.length > 0;
  const hasP2P = p2p.length > 0;

  let weightSum = 0;
  let weightedPass = 0;
  if (hasF2P) {
    weightSum += 0.45;
    weightedPass += 0.45 * f2pPassRate;
  }
  if (hasBound) {
    weightSum += 0.35;
    weightedPass += 0.35 * boundaryPassRate;
  }
  if (hasP2P) {
    weightSum += 0.20;
    weightedPass += 0.20 * p2pPassRate;
  }
  const empiricalAccuracy = weightSum > 0 ? clamp01(weightedPass / weightSum) : 0;

  // Compute diagnostic log-loss l_k from failure severity, timeout penalties, and LSP errors
  const lspErrors = opts.lspErrorCount ?? 0;
  let lossSum = 0;
  for (const o of outcomes) {
    if (o.passed) {
      lossSum += 0.04; // small finite floor so q_k stays strictly inside (0, 1)
    } else if (o.exitCode === 124) {
      lossSum += 2.2; // timeout / infinite loop
    } else if (o.kind === "fail_to_pass") {
      lossSum += 1.45;
    } else if (o.kind === "boundary_probe") {
      lossSum += 1.15;
    } else {
      lossSum += 1.65; // regression failure
    }
  }
  const meanWitnessLoss = outcomes.length > 0 ? lossSum / outcomes.length : 1.2;
  const diagnosticLoss = Math.max(0.03, meanWitnessLoss + 0.35 * lspErrors);
  const calibratedConfidence =
    opts.predictedConfidence !== undefined && Number.isFinite(opts.predictedConfidence)
      ? clampOpen01(opts.predictedConfidence, 1e-3)
      : clampOpen01(Math.exp(-diagnosticLoss), 1e-3);

  const allCertifiedPass =
    outcomes.length > 0 &&
    outcomes.every((o) => o.passed) &&
    lspErrors === 0;

  return {
    outcomes,
    empiricalAccuracy,
    diagnosticLoss,
    calibratedConfidence,
    f2pPassRate,
    boundaryPassRate,
    p2pPassRate,
    allCertifiedPass,
  };
}

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return Math.max(0, Math.min(1, v));
}

function clampOpen01(v: number, eps = 1e-3): number {
  if (!Number.isFinite(v)) return 0.5;
  return Math.max(eps, Math.min(1 - eps, v));
}
