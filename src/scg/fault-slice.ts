/**
 * scg/fault-slice.ts — Hybrid Causal Fault Localization & Prefix-Cache-Invariant Slice Synthesis.
 *
 * Computes per-symbol suspiciousness:
 *   s_loc(v | q, W_0) = beta_1 * BM25(v, q) + beta_2 * StackAnchor(v, q) + beta_3 * PPR_G(v | A_q)
 * and renders a deterministic, static-prefix-compatible Fault-Slice View S_fault(W_0, q).
 */
import {
  buildProgramGraph,
  type RepositoryProgramGraph,
  type SymbolNode,
} from "./program-graph.js";

export interface LocalizedSymbol {
  symbol: SymbolNode;
  score: number;
  bm25Score: number;
  stackAnchorScore: number;
  pprScore: number;
  reasons: string[];
}

export interface FaultSliceResult {
  graph: RepositoryProgramGraph;
  rankedSymbols: LocalizedSymbol[];
  rankedFiles: Array<{ file: string; score: number; topSymbols: string[] }>;
  promptView: string;
  anchorMentions: string[];
}

export interface FaultSliceOptions {
  topKSymbols?: number;
  topKFiles?: number;
  maxPromptChars?: number;
  betaBm25?: number;
  betaStack?: number;
  betaPpr?: number;
}

export function computeFaultSlice(
  workspace: string,
  issueQuery: string,
  opts: FaultSliceOptions = {},
  existingGraph?: RepositoryProgramGraph,
): FaultSliceResult {
  const topKSymbols = opts.topKSymbols ?? 12;
  const topKFiles = opts.topKFiles ?? 8;
  const maxPromptChars = opts.maxPromptChars ?? 6500;
  const betaBm25 = opts.betaBm25 ?? 0.36;
  const betaStack = opts.betaStack ?? 0.40;
  const betaPpr = opts.betaPpr ?? 0.24;

  const graph = existingGraph ?? buildProgramGraph(workspace);
  const nodes = [...graph.symbols.values()];
  if (nodes.length === 0) {
    return {
      graph,
      rankedSymbols: [],
      rankedFiles: [],
      promptView: "## Symbolic-Causal Fault Slice (SCG)\n(no indexed source symbols)",
      anchorMentions: [],
    };
  }

  const queryTokens = tokenizeIdentifierAware(issueQuery);
  const stackAnchors = extractStackAndCodeAnchors(issueQuery);

  // 1. Okapi BM25 over symbol documents
  const docs = nodes.map((sym) =>
    tokenizeIdentifierAware(
      `${sym.file} ${sym.qualifiedName} ${sym.signature} ${sym.calls.join(" ")} ${sym.fingerprint.predicates.join(" ")}`,
    ),
  );
  const bm25Raw = computeBm25(docs, queryTokens);
  const bm25Norm = minMaxNormalize(bm25Raw);

  // 2. Stack-trace & explicit identifier anchor scoring
  const anchorRaw = nodes.map((sym) => scoreStackAnchor(sym, stackAnchors, issueQuery));
  const anchorNorm = minMaxNormalize(anchorRaw.map((a) => a.score));

  // 3. Personalized PageRank seeded from positive anchors + top lexical hits
  const seedWeights = new Map<string, number>();
  for (let i = 0; i < nodes.length; i++) {
    const seed = 0.65 * anchorNorm[i] + 0.35 * bm25Norm[i];
    if (seed > 0.05) {
      seedWeights.set(nodes[i].id, seed);
    }
  }
  const pprMap = personalizedPageRank(graph, seedWeights, 0.85, 15);
  const pprRaw = nodes.map((n) => pprMap.get(n.id) ?? 0);
  const pprNorm = minMaxNormalize(pprRaw);

  const rankedSymbols: LocalizedSymbol[] = nodes.map((sym, idx) => {
    // Down-rank test files slightly in root-cause fault ranking unless explicitly mentioned
    const isTestFile = /(^|\/)(tests?|__tests__|spec)\/|(_test|\.test|\.spec)\./i.test(sym.file);
    const testPenalty = isTestFile && anchorNorm[idx] < 0.5 ? 0.60 : 1.0;
    const combined =
      testPenalty *
      (betaBm25 * bm25Norm[idx] + betaStack * anchorNorm[idx] + betaPpr * pprNorm[idx]);
    const reasons: string[] = [...anchorRaw[idx].reasons];
    if (bm25Norm[idx] > 0.45) reasons.push(`BM25=${bm25Norm[idx].toFixed(2)}`);
    if (pprNorm[idx] > 0.45) reasons.push(`DepGraph-PPR=${pprNorm[idx].toFixed(2)}`);
    return {
      symbol: sym,
      score: combined,
      bm25Score: bm25Norm[idx],
      stackAnchorScore: anchorNorm[idx],
      pprScore: pprNorm[idx],
      reasons,
    };
  });

  rankedSymbols.sort((a, b) => b.score - a.score || a.symbol.id.localeCompare(b.symbol.id));
  const topSymbols = rankedSymbols.slice(0, topKSymbols);

  // Aggregate file-level scores from top-2 symbols in each file
  const fileBuckets = new Map<string, LocalizedSymbol[]>();
  for (const item of rankedSymbols) {
    const arr = fileBuckets.get(item.symbol.file) ?? [];
    arr.push(item);
    fileBuckets.set(item.symbol.file, arr);
  }
  const rankedFiles = [...fileBuckets.entries()]
    .map(([file, items]) => {
      const s1 = items[0]?.score ?? 0;
      const s2 = items[1]?.score ?? 0;
      return {
        file,
        score: s1 + 0.35 * s2,
        topSymbols: items.slice(0, 3).map((x) => `${x.symbol.qualifiedName} (L${x.symbol.startLine}-${x.symbol.endLine})`),
      };
    })
    .sort((a, b) => b.score - a.score || a.file.localeCompare(b.file))
    .slice(0, topKFiles);

  const promptView = renderFaultSlicePrompt(topSymbols, rankedFiles, maxPromptChars);

  return {
    graph,
    rankedSymbols: topSymbols,
    rankedFiles,
    promptView,
    anchorMentions: [...stackAnchors.files, ...stackAnchors.symbols],
  };
}

interface ExtractedAnchors {
  files: Set<string>;
  symbols: Set<string>;
  fileLines: Array<{ fileSuffix: string; line: number }>;
}

function extractStackAndCodeAnchors(text: string): ExtractedAnchors {
  const files = new Set<string>();
  const symbols = new Set<string>();
  const fileLines: Array<{ fileSuffix: string; line: number }> = [];

  // Python traceback: File ".../foo/bar.py", line 123, in baz
  for (const m of text.matchAll(/File\s+"([^"]+\.py)",\s*line\s+(\d+)(?:,\s*in\s+([A-Za-z_]\w*))?/g)) {
    const f = m[1].replace(/\\/g, "/");
    files.add(f);
    fileLines.push({ fileSuffix: f.split("/").slice(-3).join("/"), line: Number(m[2]) });
    if (m[3] && m[3] !== "<module>") symbols.add(m[3]);
  }

  // TS/JS stack trace: at fnName (.../src/foo.ts:42:10)
  for (const m of text.matchAll(/at\s+(?:([A-Za-z_$][\w$.]*)\s+\()?([^\s():]+\.(?:ts|tsx|js|mjs|cjs)):(\d+)/g)) {
    if (m[1]) symbols.add(m[1].split(".").pop()!);
    const f = m[2].replace(/\\/g, "/");
    files.add(f);
    fileLines.push({ fileSuffix: f.split("/").slice(-3).join("/"), line: Number(m[3]) });
  }

  // Explicit path references in issue body: e.g. `src/foo/bar.py` or `django/db/models/query.py`
  for (const m of text.matchAll(/\b([A-Za-z0-9_.-]+(?:\/[A-Za-z0-9_.-]+)+\.(?:py|ts|tsx|js|mjs|cjs))\b/g)) {
    files.add(m[1]);
  }

  // Backticked or camelCase / snake_case code identifiers
  for (const m of text.matchAll(/`([A-Za-z_][\w.]{2,60})(?:\([^`]*\))?`/g)) {
    const parts = m[1].split(".");
    for (const p of parts) {
      if (p.length >= 3) symbols.add(p);
    }
  }
  for (const m of text.matchAll(/\b([a-z]+_[a-z0-9_]+|[A-Z][a-z0-9]+[A-Z][\w]*|[a-z]+[A-Z][\w]*)\b/g)) {
    if (m[1].length >= 4) symbols.add(m[1]);
  }

  return { files, symbols, fileLines };
}

function scoreStackAnchor(sym: SymbolNode, anchors: ExtractedAnchors, rawText: string): { score: number; reasons: string[] } {
  let score = 0;
  const reasons: string[] = [];

  for (const fl of anchors.fileLines) {
    if (sym.file.endsWith(fl.fileSuffix) || fl.fileSuffix.endsWith(sym.file)) {
      score += 2.0;
      if (fl.line >= sym.startLine && fl.line <= sym.endLine) {
        score += 3.5;
        reasons.push(`stack-frame@${sym.file}:${fl.line}`);
      }
    }
  }

  for (const f of anchors.files) {
    const tail = f.split("/").slice(-2).join("/");
    if (sym.file === f || sym.file.endsWith(tail)) {
      score += 2.2;
      reasons.push(`file-mention:${tail}`);
    }
  }

  if (anchors.symbols.has(sym.name)) {
    score += 2.5;
    reasons.push(`symbol-mention:${sym.name}`);
  }
  if (sym.qualifiedName !== sym.name && rawText.includes(sym.qualifiedName)) {
    score += 1.8;
    reasons.push(`qualified:${sym.qualifiedName}`);
  }

  return { score, reasons };
}

export function tokenizeIdentifierAware(text: string): string[] {
  const raw = text.match(/[A-Za-z0-9_]+/g) ?? [];
  const tokens: string[] = [];
  for (const word of raw) {
    const lower = word.toLowerCase();
    if (lower.length >= 2) tokens.push(lower);
    // Split camelCase and snake_case into sub-tokens
    const subParts = word
      .replace(/([a-z0-9])([A-Z])/g, "$1 $2")
      .replace(/_/g, " ")
      .toLowerCase()
      .split(/\s+/)
      .filter((t) => t.length >= 2);
    for (const sp of subParts) {
      if (sp !== lower) tokens.push(sp);
    }
  }
  return tokens;
}

function computeBm25(docs: string[][], query: string[], k1 = 1.5, b = 0.75): number[] {
  const N = docs.length;
  if (N === 0 || query.length === 0) return docs.map(() => 0);

  const avgdl = docs.reduce((s, d) => s + d.length, 0) / N || 1;
  const qUnique = [...new Set(query)];
  const df = new Map<string, number>();
  const docTermFreqs = docs.map((d) => {
    const tf = new Map<string, number>();
    for (const tok of d) tf.set(tok, (tf.get(tok) ?? 0) + 1);
    for (const tok of tf.keys()) df.set(tok, (df.get(tok) ?? 0) + 1);
    return tf;
  });

  return docs.map((d, idx) => {
    const tfMap = docTermFreqs[idx];
    let score = 0;
    for (const term of qUnique) {
      const f = tfMap.get(term) ?? 0;
      if (f === 0) continue;
      const n = df.get(term) ?? 0;
      const idf = Math.log(1 + (N - n + 0.5) / (n + 0.5));
      const denom = f + k1 * (1 - b + b * (d.length / avgdl));
      score += idf * ((f * (k1 + 1)) / denom);
    }
    return score;
  });
}

function personalizedPageRank(
  graph: RepositoryProgramGraph,
  seeds: Map<string, number>,
  damping = 0.85,
  iterations = 15,
): Map<string, number> {
  const ids = [...graph.symbols.keys()];
  const n = ids.length;
  const p = new Map<string, number>();
  if (n === 0) return p;

  let seedSum = 0;
  for (const w of seeds.values()) seedSum += w;
  const teleport = new Map<string, number>();
  if (seedSum > 0) {
    for (const id of ids) teleport.set(id, (seeds.get(id) ?? 0) / seedSum);
  } else {
    for (const id of ids) teleport.set(id, 1 / n);
  }

  for (const id of ids) p.set(id, teleport.get(id)!);

  for (let it = 0; it < iterations; it++) {
    const next = new Map<string, number>();
    for (const id of ids) next.set(id, (1 - damping) * teleport.get(id)!);

    for (const id of ids) {
      const curMass = p.get(id)!;
      if (curMass <= 1e-9) continue;
      // Propagate both forward (callees) and backward (callers) since bugs propagate along call chains
      const outEdges = graph.adjacency.get(id) ?? [];
      const inEdges = graph.reverseAdjacency.get(id) ?? [];
      const totalWeight =
        outEdges.reduce((s, e) => s + e.weight, 0) +
        inEdges.reduce((s, e) => s + 0.7 * e.weight, 0);
      if (totalWeight <= 0) {
        next.set(id, (next.get(id) ?? 0) + damping * curMass);
        continue;
      }
      for (const e of outEdges) {
        next.set(e.target, (next.get(e.target) ?? 0) + damping * curMass * (e.weight / totalWeight));
      }
      for (const e of inEdges) {
        next.set(e.source, (next.get(e.source) ?? 0) + damping * curMass * ((0.7 * e.weight) / totalWeight));
      }
    }
    for (const [k, v] of next) p.set(k, v);
  }

  return p;
}

function minMaxNormalize(vals: number[]): number[] {
  if (vals.length === 0) return [];
  const max = Math.max(...vals);
  const min = Math.min(...vals);
  if (max <= min || max <= 0) return vals.map(() => 0);
  return vals.map((v) => (v - min) / (max - min));
}

function renderFaultSlicePrompt(
  topSymbols: LocalizedSymbol[],
  rankedFiles: Array<{ file: string; score: number; topSymbols: string[] }>,
  maxChars: number,
): string {
  const lines: string[] = [
    "## Symbolic-Causal Fault Slice (SCG — Static Prefix Anchor)",
    "Ranked candidate fault files & CFG/DFG anchors derived from AST/call/def-use analysis:",
    "",
    "### Top Candidate Files",
  ];
  for (const rf of rankedFiles.slice(0, 6)) {
    lines.push(`- \`${rf.file}\` (score=${rf.score.toFixed(2)}): ${rf.topSymbols.join(", ")}`);
  }
  lines.push("", "### Top Candidate Symbols & Control/Data-Flow Signatures");

  let used = lines.join("\n").length;
  for (const item of topSymbols) {
    const s = item.symbol;
    const preds = s.fingerprint.predicates.slice(0, 3).join(" | ") || "none";
    const dus = s.fingerprint.defUsePairs.slice(0, 4).join(", ") || "none";
    const calls = s.calls.slice(0, 6).join(", ") || "none";
    const block = [
      `- \`${s.file}::${s.qualifiedName}\` [L${s.startLine}-L${s.endLine}] (s_loc=${item.score.toFixed(2)}; ${item.reasons.join(", ") || "graph-rank"})`,
      `  sig: ${s.signature}`,
      `  cfg_predicates: ${preds}`,
      `  def_use: ${dus} | calls: ${calls}`,
    ].join("\n");
    if (used + block.length + 1 > maxChars) break;
    lines.push(block);
    used += block.length + 1;
  }

  return lines.join("\n");
}
