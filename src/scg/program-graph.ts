/**
 * scg/program-graph.ts — Symbolic-Causal Grounding (SCG): Multi-language AST/CFG/DFG
 * and cross-file dependency graph construction with deterministic structural fingerprints.
 *
 * Supports Python (.py) and TypeScript/JavaScript (.ts, .tsx, .js, .jsx, .mjs, .cjs)
 * without external LLM calls, enabling zero-token pre-exploration fault localization
 * and post-edit structural graph-delta verification.
 */
import { readFileSync, statSync, lstatSync, realpathSync } from "fs";
import { extname, dirname, join, normalize, relative, resolve, isAbsolute } from "path";
import { spawnSync } from "child_process";
import { createHash } from "crypto";
import fg from "fast-glob";

export type FlowOpKind =
  | "add_guard"
  | "modify_condition"
  | "add_exception_handler"
  | "modify_return"
  | "update_def_use"
  | "modify_call_args"
  | "add_symbol"
  | "body_refinement";

export interface CfgBlock {
  id: string;
  kind: "entry" | "branch" | "loop" | "try" | "except" | "return" | "raise" | "statement";
  startLine: number;
  endLine: number;
  predicate?: string;
}

export interface CfgEdge {
  from: string;
  to: string;
  role: "seq" | "true" | "false" | "loop" | "exception" | "return";
}

export interface DefUseChain {
  variable: string;
  defLines: number[];
  useLines: number[];
}

export interface SymbolNode {
  id: string; // e.g. "src/slugify.ts::slugify"
  file: string;
  name: string;
  qualifiedName: string;
  kind: "function" | "method" | "class";
  startLine: number;
  endLine: number;
  signature: string;
  calls: string[]; // raw called identifiers
  imports: string[]; // imported module/symbol tokens
  cfgBlocks: CfgBlock[];
  cfgEdges: CfgEdge[];
  defUses: DefUseChain[];
  fingerprint: StructuralFingerprint;
}

export interface StructuralFingerprint {
  hash: string;
  predicates: string[];
  returnExprs: string[];
  raiseExprs: string[];
  defUsePairs: string[];
  callTargets: string[];
  blockKinds: string[];
}

export interface GraphDelta {
  symbolId: string;
  file: string;
  changed: boolean;
  operations: FlowOpKind[];
  addedPredicates: string[];
  removedPredicates: string[];
  modifiedReturns: boolean;
  modifiedExceptions: boolean;
  addedDefUses: string[];
  addedCalls: string[];
}

export interface DependencyEdge {
  from: string; // symbolId
  to: string; // symbolId
  kind: "calls" | "imports" | "same_class" | "same_file";
  weight: number;
}

export interface RepositoryProgramGraph {
  workspace: string;
  symbols: Map<string, SymbolNode>;
  byFile: Map<string, SymbolNode[]>;
  byName: Map<string, SymbolNode[]>;
  edges: DependencyEdge[];
  adjacency: Map<string, Array<{ target: string; weight: number; kind: DependencyEdge["kind"] }>>;
  reverseAdjacency: Map<string, Array<{ source: string; weight: number; kind: DependencyEdge["kind"] }>>;
}

const SUPPORTED_EXTS = new Set([".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"]);
const SKIP_DIRS = new Set([
  ".git", ".eurynome", "node_modules", "dist", "build",
  "target", "vendor", ".venv", "venv", "__pycache__", ".pytest_cache", "coverage",
]);
const MAX_SOURCE_BYTES = 512 * 1024;

export function discoverSourceFiles(workspace: string, maxFiles = 800): string[] {
  const root = resolve(workspace);
  const git = spawnSync(
    "git",
    ["-C", root, "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
    { encoding: "utf-8", timeout: 5_000, maxBuffer: 8 * 1024 * 1024 },
  );
  let rawFiles: string[];
  if (git.status === 0 && typeof git.stdout === "string") {
    rawFiles = git.stdout.split("\0").filter(Boolean);
  } else {
    rawFiles = fg.sync("**/*", {
      cwd: root,
      onlyFiles: true,
      followSymbolicLinks: false,
      suppressErrors: true,
      ignore: [...SKIP_DIRS].map((d) => `**/${d}/**`),
    });
  }

  const rootReal = safeReal(root);
  const filtered: string[] = [];
  for (const rel of rawFiles) {
    const clean = rel.replace(/\\/g, "/").replace(/^\.\//, "");
    if (!clean || clean.includes("\0") || isAbsolute(clean)) continue;
    const parts = clean.split("/");
    if (parts.some((p) => !p || p === ".." || SKIP_DIRS.has(p))) continue;
    const ext = extname(clean).toLowerCase();
    if (!SUPPORTED_EXTS.has(ext)) continue;
    const abs = resolve(root, clean);
    try {
      const st = lstatSync(abs);
      if (!st.isFile() || st.isSymbolicLink() || st.size > MAX_SOURCE_BYTES) continue;
      const real = realpathSync(abs);
      const r = relative(rootReal, real);
      if (r.startsWith("..") || isAbsolute(r)) continue;
      filtered.push(clean);
    } catch {
      continue;
    }
    if (filtered.length >= maxFiles) break;
  }
  return filtered;
}

function safeReal(p: string): string {
  try {
    return realpathSync(p);
  } catch {
    return resolve(p);
  }
}

export function buildProgramGraph(workspace: string, maxFiles = 600): RepositoryProgramGraph {
  const root = resolve(workspace);
  const files = discoverSourceFiles(root, maxFiles);
  const symbols = new Map<string, SymbolNode>();
  const byFile = new Map<string, SymbolNode[]>();
  const byName = new Map<string, SymbolNode[]>();

  for (const file of files) {
    let content: string;
    try {
      content = readFileSync(resolve(root, file), "utf-8");
    } catch {
      continue;
    }
    if (content.includes("\0")) continue;
    const parsed = parseFileSymbols(file, content);
    byFile.set(file, parsed);
    for (const sym of parsed) {
      symbols.set(sym.id, sym);
      const list = byName.get(sym.name) ?? [];
      list.push(sym);
      byName.set(sym.name, list);
    }
  }

  const edges: DependencyEdge[] = [];
  const adjacency = new Map<string, Array<{ target: string; weight: number; kind: DependencyEdge["kind"] }>>();
  const reverseAdjacency = new Map<string, Array<{ source: string; weight: number; kind: DependencyEdge["kind"] }>>();

  const addEdge = (from: string, to: string, kind: DependencyEdge["kind"], weight: number) => {
    if (from === to) return;
    edges.push({ from, to, kind, weight });
    const fwd = adjacency.get(from) ?? [];
    fwd.push({ target: to, weight, kind });
    adjacency.set(from, fwd);
    const rev = reverseAdjacency.get(to) ?? [];
    rev.push({ source: from, weight, kind });
    reverseAdjacency.set(to, rev);
  };

  for (const sym of symbols.values()) {
    // Intra-file siblings share context weakly
    const siblings = byFile.get(sym.file) ?? [];
    for (const sib of siblings) {
      if (sib.id !== sym.id) {
        const sameClass =
          sym.qualifiedName.includes(".") &&
          sib.qualifiedName.includes(".") &&
          sym.qualifiedName.split(".")[0] === sib.qualifiedName.split(".")[0];
        addEdge(sym.id, sib.id, sameClass ? "same_class" : "same_file", sameClass ? 0.55 : 0.25);
      }
    }

    // Call edges
    const seenTargets = new Set<string>();
    for (const callee of sym.calls) {
      const candidates = byName.get(callee);
      if (!candidates) continue;
      for (const target of candidates) {
        if (target.id === sym.id || seenTargets.has(target.id)) continue;
        seenTargets.add(target.id);
        // Prefer targets whose file path matches one of sym.imports
        const importMatch = sym.imports.some((imp) => target.file.includes(imp) || target.name === imp);
        addEdge(sym.id, target.id, "calls", importMatch ? 1.0 : 0.75);
      }
    }

    // Import edges to module symbols
    for (const imp of sym.imports) {
      const candidates = byName.get(imp);
      if (candidates) {
        for (const target of candidates) {
          if (target.id !== sym.id && !seenTargets.has(target.id)) {
            seenTargets.add(target.id);
            addEdge(sym.id, target.id, "imports", 0.6);
          }
        }
      } else {
        // Check relative path import for TS/JS/Py
        const resolvedBase = resolveImportFile(sym.file, imp, byFile);
        if (resolvedBase) {
          for (const target of byFile.get(resolvedBase) ?? []) {
            if (target.id !== sym.id && !seenTargets.has(target.id)) {
              seenTargets.add(target.id);
              addEdge(sym.id, target.id, "imports", 0.5);
            }
          }
        }
      }
    }
  }

  return { workspace: root, symbols, byFile, byName, edges, adjacency, reverseAdjacency };
}

function resolveImportFile(fromFile: string, imp: string, byFile: Map<string, SymbolNode[]>): string | null {
  if (!imp.startsWith(".")) {
    const asPath = imp.replace(/\./g, "/");
    for (const candidate of [`${asPath}.py`, `${asPath}/__init__.py`, `src/${asPath}.py`]) {
      if (byFile.has(candidate)) return candidate;
    }
    return null;
  }
  const dir = dirname(fromFile);
  const stem = normalize(join(dir, imp)).replace(/\\/g, "/").replace(/\.(js|mjs|cjs)$/, "");
  for (const ext of ["", ".ts", ".tsx", ".js", ".mjs", ".py", "/index.ts", "/index.js", "/__init__.py"]) {
    const cand = `${stem}${ext}`;
    if (byFile.has(cand)) return cand;
  }
  return null;
}

export function parseFileSymbols(file: string, content: string): SymbolNode[] {
  const ext = extname(file).toLowerCase();
  const lines = content.split(/\r?\n/);
  const imports = extractImports(ext, lines);
  const rawDefs = ext === ".py" ? extractPythonBoundaries(lines) : extractTsJsBoundaries(lines);

  if (rawDefs.length === 0 && lines.length > 0) {
    // Module-level fallback symbol so module scripts are still represented
    const modName = file.split("/").pop()?.replace(/\.[^.]+$/, "") || "module";
    const body = lines;
    const { cfgBlocks, cfgEdges, predicates, returnExprs, raiseExprs } = analyzeControlFlow(ext, body, 1);
    const defUses = analyzeDataFlow(ext, body, 1);
    const calls = extractCalls(body, modName);
    const fp = computeFingerprint(predicates, returnExprs, raiseExprs, defUses, calls, cfgBlocks);
    return [{
      id: `${file}::<module>`,
      file,
      name: modName,
      qualifiedName: "<module>",
      kind: "function",
      startLine: 1,
      endLine: lines.length,
      signature: `module ${file}`,
      calls,
      imports,
      cfgBlocks,
      cfgEdges,
      defUses,
      fingerprint: fp,
    }];
  }

  return rawDefs.map((d) => {
    const slice = lines.slice(d.startLine - 1, d.endLine);
    const { cfgBlocks, cfgEdges, predicates, returnExprs, raiseExprs } = analyzeControlFlow(ext, slice, d.startLine);
    const defUses = analyzeDataFlow(ext, slice, d.startLine);
    const calls = extractCalls(slice, d.name);
    const fingerprint = computeFingerprint(predicates, returnExprs, raiseExprs, defUses, calls, cfgBlocks);
    return {
      id: `${file}::${d.qualifiedName}`,
      file,
      name: d.name,
      qualifiedName: d.qualifiedName,
      kind: d.kind,
      startLine: d.startLine,
      endLine: d.endLine,
      signature: d.signature,
      calls,
      imports,
      cfgBlocks,
      cfgEdges,
      defUses,
      fingerprint,
    };
  });
}

interface RawBoundary {
  name: string;
  qualifiedName: string;
  kind: "function" | "method" | "class";
  startLine: number;
  endLine: number;
  signature: string;
}

function extractPythonBoundaries(lines: string[]): RawBoundary[] {
  const raw: Array<RawBoundary & { indent: number }> = [];
  let activeClass: { name: string; indent: number } | null = null;

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;
    const indent = line.match(/^\s*/)?.[0].length ?? 0;
    if (activeClass && indent <= activeClass.indent && !trimmed.startsWith("@")) {
      activeClass = null;
    }
    const clsMatch = trimmed.match(/^class\s+([A-Za-z_]\w*)\b.*/);
    if (clsMatch) {
      activeClass = { name: clsMatch[1], indent };
      raw.push({
        name: clsMatch[1],
        qualifiedName: clsMatch[1],
        kind: "class",
        startLine: i + 1,
        endLine: lines.length,
        signature: trimmed.slice(0, 160),
        indent,
      });
      continue;
    }
    const fnMatch = trimmed.match(/^(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(.*/);
    if (fnMatch) {
      const isMethod = activeClass !== null && indent > activeClass.indent;
      const qname = isMethod && activeClass ? `${activeClass.name}.${fnMatch[1]}` : fnMatch[1];
      raw.push({
        name: fnMatch[1],
        qualifiedName: qname,
        kind: isMethod ? "method" : "function",
        startLine: i + 1,
        endLine: lines.length,
        signature: trimmed.slice(0, 160),
        indent,
      });
    }
  }

  for (let idx = 0; idx < raw.length; idx++) {
    const cur = raw[idx];
    let end = lines.length;
    for (let j = cur.startLine; j < lines.length; j++) {
      const t = lines[j].trim();
      if (!t || t.startsWith("#") || t.startsWith("@")) continue;
      const ind = lines[j].match(/^\s*/)?.[0].length ?? 0;
      if (ind <= cur.indent && j > cur.startLine - 1) {
        end = j;
        break;
      }
    }
    // Trim trailing blank lines
    while (end > cur.startLine && !lines[end - 1].trim()) end--;
    cur.endLine = end;
  }
  return raw;
}

function extractTsJsBoundaries(lines: string[]): RawBoundary[] {
  const out: RawBoundary[] = [];
  let activeClass: { name: string; endLine: number } | null = null;

  for (let i = 0; i < lines.length; i++) {
    const lineNo = i + 1;
    if (activeClass && lineNo > activeClass.endLine) activeClass = null;
    const trimmed = lines[i].trim();
    if (!trimmed || trimmed.startsWith("//") || trimmed.startsWith("*")) continue;

    const clsMatch = trimmed.match(/^(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)/);
    if (clsMatch) {
      const endLine = findBraceEnd(lines, i);
      activeClass = { name: clsMatch[1], endLine };
      out.push({
        name: clsMatch[1],
        qualifiedName: clsMatch[1],
        kind: "class",
        startLine: lineNo,
        endLine,
        signature: trimmed.slice(0, 160),
      });
      continue;
    }

    const fnMatch =
      trimmed.match(/^(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)\s*[<(]/) ??
      trimmed.match(/^(?:export\s+)?(?:const|let)\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>/);
    if (fnMatch) {
      const endLine = findBraceEnd(lines, i);
      out.push({
        name: fnMatch[1],
        qualifiedName: fnMatch[1],
        kind: "function",
        startLine: lineNo,
        endLine,
        signature: trimmed.slice(0, 160),
      });
      continue;
    }

    if (activeClass) {
      const methodMatch = trimmed.match(
        /^(?:public\s+|private\s+|protected\s+|static\s+|readonly\s+|async\s+)*([A-Za-z_$][\w$]*)\s*\([^;]*\{\s*$/,
      );
      if (methodMatch && !["if", "for", "while", "switch", "catch"].includes(methodMatch[1])) {
        const endLine = Math.min(activeClass.endLine, findBraceEnd(lines, i));
        out.push({
          name: methodMatch[1],
          qualifiedName: `${activeClass.name}.${methodMatch[1]}`,
          kind: "method",
          startLine: lineNo,
          endLine,
          signature: trimmed.slice(0, 160),
        });
      }
    }
  }
  return out;
}

function findBraceEnd(lines: string[], startIdx: number): number {
  let depth = 0;
  let opened = false;
  for (let i = startIdx; i < lines.length; i++) {
    const stripped = lines[i].replace(/(['"`])(?:\\.|(?!\1).)*\1/g, "").replace(/\/\/.*$/, "");
    for (const ch of stripped) {
      if (ch === "{") {
        depth++;
        opened = true;
      } else if (ch === "}") {
        depth--;
        if (opened && depth <= 0) return i + 1;
      }
    }
    if (!opened && i > startIdx + 3) return Math.min(lines.length, startIdx + 2);
  }
  return lines.length;
}

function extractImports(ext: string, lines: string[]): string[] {
  const out = new Set<string>();
  for (const raw of lines) {
    const line = raw.trim();
    if (ext === ".py") {
      const fromM = line.match(/^from\s+([\w.]+)\s+import\s+(.+)$/);
      if (fromM) {
        out.add(fromM[1]);
        for (const part of fromM[2].split(",")) {
          const clean = part.trim().split(/\s+as\s+/)[0].trim();
          if (clean && clean !== "*") out.add(clean);
        }
      }
      const impM = line.match(/^import\s+([\w.,\s]+)$/);
      if (impM) {
        for (const part of impM[1].split(",")) {
          const clean = part.trim().split(/\s+as\s+/)[0].trim();
          if (clean) out.add(clean);
        }
      }
    } else {
      const esm = line.match(/from\s+["']([^"']+)["']/);
      if (esm) out.add(esm[1]);
      const named = line.match(/^import\s+\{([^}]+)\}/);
      if (named) {
        for (const p of named[1].split(",")) {
          const clean = p.trim().split(/\s+as\s+/)[0].replace(/^type\s+/, "").trim();
          if (clean) out.add(clean);
        }
      }
      const cjs = line.match(/require\(\s*["']([^"']+)["']\s*\)/);
      if (cjs) out.add(cjs[1]);
    }
  }
  return [...out];
}

function analyzeControlFlow(ext: string, slice: string[], baseLine: number) {
  const cfgBlocks: CfgBlock[] = [
    { id: "B0", kind: "entry", startLine: baseLine, endLine: baseLine },
  ];
  const cfgEdges: CfgEdge[] = [];
  const predicates: string[] = [];
  const returnExprs: string[] = [];
  const raiseExprs: string[] = [];
  let prevId = "B0";
  let blockIdx = 1;

  for (let i = 0; i < slice.length; i++) {
    const lineNo = baseLine + i;
    const t = slice[i].trim();
    if (!t || t.startsWith("#") || t.startsWith("//")) continue;

    if (ext === ".py") {
      const br = t.match(/^(?:if|elif)\s+(.+):\s*$/);
      if (br) {
        const pred = normalizeExpr(br[1]);
        predicates.push(pred);
        const id = `B${blockIdx++}`;
        cfgBlocks.push({ id, kind: "branch", startLine: lineNo, endLine: lineNo, predicate: pred });
        cfgEdges.push({ from: prevId, to: id, role: "seq" });
        prevId = id;
        continue;
      }
      const lp = t.match(/^(?:for|while)\s+(.+):\s*$/);
      if (lp) {
        const pred = normalizeExpr(lp[1]);
        predicates.push(`loop:${pred}`);
        const id = `B${blockIdx++}`;
        cfgBlocks.push({ id, kind: "loop", startLine: lineNo, endLine: lineNo, predicate: pred });
        cfgEdges.push({ from: prevId, to: id, role: "loop" });
        prevId = id;
        continue;
      }
      if (/^except\b/.test(t)) {
        const id = `B${blockIdx++}`;
        cfgBlocks.push({ id, kind: "except", startLine: lineNo, endLine: lineNo, predicate: normalizeExpr(t) });
        cfgEdges.push({ from: prevId, to: id, role: "exception" });
        prevId = id;
        continue;
      }
      const ret = t.match(/^return(?:\s+(.+))?$/);
      if (ret) {
        returnExprs.push(normalizeExpr(ret[1] ?? "None"));
        const id = `B${blockIdx++}`;
        cfgBlocks.push({ id, kind: "return", startLine: lineNo, endLine: lineNo, predicate: ret[1] });
        cfgEdges.push({ from: prevId, to: id, role: "return" });
        continue;
      }
      const rs = t.match(/^raise(?:\s+(.+))?$/);
      if (rs) {
        raiseExprs.push(normalizeExpr(rs[1] ?? "reraise"));
        const id = `B${blockIdx++}`;
        cfgBlocks.push({ id, kind: "raise", startLine: lineNo, endLine: lineNo, predicate: rs[1] });
        cfgEdges.push({ from: prevId, to: id, role: "exception" });
      }
    } else {
      const br = t.match(/^(?:else\s+)?if\s*\((.+)\)/);
      if (br) {
        const pred = normalizeExpr(br[1]);
        predicates.push(pred);
        const id = `B${blockIdx++}`;
        cfgBlocks.push({ id, kind: "branch", startLine: lineNo, endLine: lineNo, predicate: pred });
        cfgEdges.push({ from: prevId, to: id, role: "seq" });
        prevId = id;
        continue;
      }
      const lp = t.match(/^(?:for|while)\s*\((.+)\)/);
      if (lp) {
        const pred = normalizeExpr(lp[1]);
        predicates.push(`loop:${pred}`);
        const id = `B${blockIdx++}`;
        cfgBlocks.push({ id, kind: "loop", startLine: lineNo, endLine: lineNo, predicate: pred });
        cfgEdges.push({ from: prevId, to: id, role: "loop" });
        prevId = id;
        continue;
      }
      if (/^catch\b/.test(t)) {
        const id = `B${blockIdx++}`;
        cfgBlocks.push({ id, kind: "except", startLine: lineNo, endLine: lineNo, predicate: normalizeExpr(t) });
        cfgEdges.push({ from: prevId, to: id, role: "exception" });
        prevId = id;
        continue;
      }
      const ret = t.match(/^return(?:\s+([^;]+))?;?$/);
      if (ret) {
        returnExprs.push(normalizeExpr(ret[1] ?? "undefined"));
        const id = `B${blockIdx++}`;
        cfgBlocks.push({ id, kind: "return", startLine: lineNo, endLine: lineNo, predicate: ret[1] });
        cfgEdges.push({ from: prevId, to: id, role: "return" });
        continue;
      }
      const thr = t.match(/^throw\s+([^;]+);?$/);
      if (thr) {
        raiseExprs.push(normalizeExpr(thr[1]));
        const id = `B${blockIdx++}`;
        cfgBlocks.push({ id, kind: "raise", startLine: lineNo, endLine: lineNo, predicate: thr[1] });
        cfgEdges.push({ from: prevId, to: id, role: "exception" });
      }
    }
  }

  return { cfgBlocks, cfgEdges, predicates, returnExprs, raiseExprs };
}

function analyzeDataFlow(ext: string, slice: string[], baseLine: number): DefUseChain[] {
  const defs = new Map<string, number[]>();
  const uses = new Map<string, number[]>();
  const stopWords = new Set([
    "if", "else", "elif", "for", "while", "return", "raise", "throw", "try", "except",
    "catch", "finally", "const", "let", "var", "def", "class", "function", "async",
    "await", "true", "false", "null", "undefined", "None", "True", "False", "self", "this",
  ]);

  for (let i = 0; i < slice.length; i++) {
    const lineNo = baseLine + i;
    const t = slice[i].trim();
    if (!t || t.startsWith("#") || t.startsWith("//")) continue;

    let lhsVars: string[] = [];
    let rhsText = t;

    if (ext === ".py") {
      const assign = t.match(/^([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*(?::[^=]+)?=\s*(?!=)(.+)$/);
      if (assign) {
        lhsVars = assign[1].split(",").map((s) => s.trim()).filter(Boolean);
        rhsText = assign[2];
      }
    } else {
      const decl = t.match(/^(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(.+)$/);
      const reas = !decl ? t.match(/^([A-Za-z_$][\w$]*)\s*=\s*(?!=)(.+)$/) : null;
      const m = decl ?? reas;
      if (m) {
        lhsVars = [m[1]];
        rhsText = m[2];
      }
    }

    for (const v of lhsVars) {
      if (stopWords.has(v)) continue;
      const arr = defs.get(v) ?? [];
      arr.push(lineNo);
      defs.set(v, arr);
    }

    const tokens = rhsText.match(/[A-Za-z_$][\w$]*/g) ?? [];
    for (const tok of tokens) {
      if (stopWords.has(tok)) continue;
      if (defs.has(tok) && !lhsVars.includes(tok)) {
        const u = uses.get(tok) ?? [];
        if (u[u.length - 1] !== lineNo) u.push(lineNo);
        uses.set(tok, u);
      }
    }
  }

  const chains: DefUseChain[] = [];
  for (const [variable, defLines] of defs.entries()) {
    const useLines = uses.get(variable) ?? [];
    if (useLines.length > 0) {
      chains.push({ variable, defLines, useLines });
    }
  }
  return chains.slice(0, 24);
}

function extractCalls(slice: string[], selfName: string): string[] {
  const ignore = new Set([
    selfName, "if", "for", "while", "switch", "catch", "return", "typeof",
    "print", "len", "range", "isinstance", "str", "int", "float", "list", "dict", "set",
    "Array", "Object", "String", "Number", "Boolean", "Promise", "Math", "JSON", "Error",
  ]);
  const found = new Set<string>();
  for (const raw of slice) {
    const t = raw.trim();
    if (!t || t.startsWith("#") || t.startsWith("//")) continue;
    const matches = t.matchAll(/(?:\.\s*)?([A-Za-z_$][\w$]*)\s*\(/g);
    for (const m of matches) {
      const name = m[1];
      if (!ignore.has(name) && name.length > 1) found.add(name);
    }
  }
  return [...found].slice(0, 32);
}

function normalizeExpr(expr: string): string {
  return expr.replace(/\s+/g, " ").trim().slice(0, 120);
}

function computeFingerprint(
  predicates: string[],
  returnExprs: string[],
  raiseExprs: string[],
  defUses: DefUseChain[],
  calls: string[],
  cfgBlocks: CfgBlock[],
): StructuralFingerprint {
  const defUsePairs = defUses.map((d) => `${d.variable}:${d.defLines.length}->${d.useLines.length}`).sort();
  const blockKinds = cfgBlocks.map((b) => b.kind);
  const payload = JSON.stringify({
    predicates,
    returnExprs,
    raiseExprs,
    defUsePairs,
    callTargets: [...calls].sort(),
    blockKinds,
  });
  const hash = createHash("sha256").update(payload).digest("hex").slice(0, 16);
  return {
    hash,
    predicates,
    returnExprs,
    raiseExprs,
    defUsePairs,
    callTargets: [...calls].sort(),
    blockKinds,
  };
}

/**
 * Compare pre-edit and post-edit program graphs to compute exact observed GraphDeltas.
 */
export function computeGraphDeltas(before: RepositoryProgramGraph, after: RepositoryProgramGraph): GraphDelta[] {
  const deltas: GraphDelta[] = [];
  const allIds = new Set([...before.symbols.keys(), ...after.symbols.keys()]);

  for (const id of allIds) {
    const pre = before.symbols.get(id);
    const post = after.symbols.get(id);
    if (!pre && post) {
      deltas.push({
        symbolId: id,
        file: post.file,
        changed: true,
        operations: ["add_symbol"],
        addedPredicates: post.fingerprint.predicates,
        removedPredicates: [],
        modifiedReturns: post.fingerprint.returnExprs.length > 0,
        modifiedExceptions: post.fingerprint.raiseExprs.length > 0,
        addedDefUses: post.fingerprint.defUsePairs,
        addedCalls: post.fingerprint.callTargets,
      });
      continue;
    }
    if (!pre || !post) continue;
    if (pre.fingerprint.hash === post.fingerprint.hash) continue;

    const prePredSet = new Set(pre.fingerprint.predicates);
    const postPredSet = new Set(post.fingerprint.predicates);
    const addedPredicates = post.fingerprint.predicates.filter((p) => !prePredSet.has(p));
    const removedPredicates = pre.fingerprint.predicates.filter((p) => !postPredSet.has(p));
    const modifiedReturns =
      JSON.stringify(pre.fingerprint.returnExprs) !== JSON.stringify(post.fingerprint.returnExprs);
    const modifiedExceptions =
      JSON.stringify(pre.fingerprint.raiseExprs) !== JSON.stringify(post.fingerprint.raiseExprs);

    const preDuSet = new Set(pre.fingerprint.defUsePairs);
    const addedDefUses = post.fingerprint.defUsePairs.filter((d) => !preDuSet.has(d));

    const preCallSet = new Set(pre.fingerprint.callTargets);
    const addedCalls = post.fingerprint.callTargets.filter((c) => !preCallSet.has(c));

    const operations: FlowOpKind[] = [];
    if (addedPredicates.length > 0 && removedPredicates.length === 0) operations.push("add_guard");
    if (addedPredicates.length > 0 && removedPredicates.length > 0) operations.push("modify_condition");
    if (modifiedExceptions) operations.push("add_exception_handler");
    if (modifiedReturns) operations.push("modify_return");
    if (addedDefUses.length > 0) operations.push("update_def_use");
    if (addedCalls.length > 0) operations.push("modify_call_args");
    if (operations.length === 0) operations.push("body_refinement");

    deltas.push({
      symbolId: id,
      file: post.file,
      changed: true,
      operations,
      addedPredicates,
      removedPredicates,
      modifiedReturns,
      modifiedExceptions,
      addedDefUses,
      addedCalls,
    });
  }

  return deltas;
}
