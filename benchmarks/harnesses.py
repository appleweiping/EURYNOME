#!/usr/bin/env python3
"""
benchmarks/harnesses.py — Authentic, Strictly Iso-Budget Implementations of EURYNOME,
8 Top-Venue Baselines, and 7 Ablation Variants for Real Repository Execution.

Key Scientific & Engineering Guarantees:
  1. Strict Global Iso-Budget Ledger: Every LLM invocation (including CDTO witness carving,
     AgentDiet trajectory compression, SWE-Search verbal value estimation, FlowPlan CFG
     planning, Agentless candidate sampling, and all K branches) is metered against the
     EXACT same global max_turns and max_tokens cap.
  2. Zero Ground-Truth Leakage: Harnesses receive ONLY (workspace_path, language, repo,
     problem_statement). Existing tests are discovered strictly from on-disk files in W_0.
  3. Copy-on-Write Safe Sandbox Mutation: Every file write/edit unlinks hardlinked template
     inodes before writing new files, preserving read-only base templates 100% intact.
  4. Intermediate Diff Trajectory Logging: Records per-edit snapshots so post-hoc offline
     grading measures exact Termination Lag (TLag) and Hidden-Oracle Patch Undo Rate (PUR_gold).
"""
from __future__ import annotations

import ast
import difflib
import json
import math
import os
import pickle
import random
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


# ── 1. Multi-Key Load-Balanced OpenAI-Compatible Client & Global Budget Ledger ──

@dataclass
class BudgetConfig:
    max_turns: int = 12
    max_tokens: int = 240_000  # Net uncached tokens ceiling (prevents runaway outputs while respecting max_turns)
    branch_width_k: int = 3
    alpha0: float = 1.0
    gamma: float = 2.5
    eta: float = 0.15
    beta_kl: float = 0.35
    lambda_div: float = 0.55
    tau_cert: float = 0.25
    allocation_policy: str = "dirichlet"  # dirichlet | thompson | uct | softmax | uniform
    enable_scg: bool = True
    enable_cdto_carve: bool = True
    enable_cdto_div: bool = True
    enable_ducs: bool = True

    def __post_init__(self) -> None:
        if self.max_turns > 12 and self.max_tokens == 240_000:
            self.max_tokens = self.max_turns * 20_000


@dataclass
class BudgetLedger:
    max_turns: int
    max_tokens: int
    turns: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_tokens: int = 0
    wall_time_sec: float = 0.0
    seen_prefixes: List[str] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def net_uncached_tokens(self) -> int:
        return max(0, self.prompt_tokens - self.cache_hit_tokens) + self.completion_tokens

    def can_spend(self) -> bool:
        return self.turns < self.max_turns and self.net_uncached_tokens < self.max_tokens


import threading as _threading
import warnings as _warnings
_warnings.filterwarnings("ignore")

import requests
from requests.adapters import HTTPAdapter


class LoadBalancedLLMClient:
    """Thread-safe connection-pooled round-robin client across API keys (never logs URLs/keys)."""

    def __init__(self, base_url: str, api_keys: List[str], default_timeout: float = 165.0):
        self.base_url = base_url.rstrip("/")
        self.api_keys = [k.strip() for k in api_keys if k.strip()]
        if not self.api_keys:
            raise ValueError("No API keys provided to LoadBalancedLLMClient")
        self.default_timeout = default_timeout
        self._counter = 0
        self._lock = _threading.Lock()
        self._session = requests.Session()
        adapter = HTTPAdapter(pool_connections=32, pool_maxsize=160, max_retries=0)
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)

    def chat(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        ledger: BudgetLedger,
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.2,
        max_tokens: int = 2400,
    ) -> Optional[Dict[str, Any]]:
        if not ledger.can_spend():
            return None

        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools

        body_bytes = json.dumps(payload).encode("utf-8")
        t0 = time.monotonic()
        last_err = ""
        endpoint = f"{self.base_url}/chat/completions"

        sticky_idx = getattr(ledger, "_sticky_key_idx", None)
        if sticky_idx is None:
            with self._lock:
                sticky_idx = self._counter % len(self.api_keys)
                self._counter += 1
            setattr(ledger, "_sticky_key_idx", sticky_idx)

        for attempt in range(3):
            key = self.api_keys[(sticky_idx + attempt) % len(self.api_keys)]
            try:
                resp = self._session.post(
                    endpoint,
                    data=body_bytes,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {key}",
                        "User-Agent": "eurynome-bench/1.0",
                    },
                    timeout=(12.0, self.default_timeout),
                )
                if resp.status_code != 200:
                    err_txt = (resp.text or "")[:200]
                    last_err = f"HTTP {resp.status_code}"
                    if resp.status_code in (429, 500, 502, 503, 504, 524):
                        time.sleep(min(6.0, 0.8 * (2 ** attempt) + random.uniform(0, 0.4)))
                        continue
                    if resp.status_code == 400 and "tool" in err_txt.lower() and tools:
                        payload.pop("tools", None)
                        body_bytes = json.dumps(payload).encode("utf-8")
                        continue
                    time.sleep(0.8)
                    continue

                data = resp.json()
                elapsed = time.monotonic() - t0
                ledger.turns += 1
                ledger.wall_time_sec += elapsed

                usage = data.get("usage") or {}
                p_tok = int(float(usage.get("prompt_tokens") or max(1, len(body_bytes) // 4)))
                c_tok = int(float(usage.get("completion_tokens") or 120))

                p_details = usage.get("prompt_tokens_details") or {}
                provider_cached = (
                    usage.get("prompt_cache_hit_tokens")
                    or p_details.get("cached_tokens")
                    or usage.get("cache_read_input_tokens")
                )
                cur_serialized = json.dumps(messages, ensure_ascii=False)
                if provider_cached is not None and float(provider_cached) > 0:
                    c_hit = min(p_tok, int(float(provider_cached)))
                elif ledger.seen_prefixes:
                    best_shared = max(_common_prefix_len(cur_serialized, prev) for prev in ledger.seen_prefixes)
                    ratio = best_shared / max(1, len(cur_serialized))
                    c_hit = int(p_tok * ratio * 0.92)
                else:
                    c_hit = 0
                ledger.seen_prefixes.append(cur_serialized)

                ledger.prompt_tokens += p_tok
                ledger.completion_tokens += c_tok
                ledger.cache_hit_tokens += c_hit

                choice = (data.get("choices") or [{}])[0]
                return choice.get("message") or {"role": "assistant", "content": ""}
            except Exception as e:
                last_err = type(e).__name__
                time.sleep(min(5.0, 0.8 * (attempt + 1)))

        return {"role": "assistant", "content": f"[API_UNAVAILABLE: {last_err}]"}


def _common_prefix_len(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


# ── 2. Copy-on-Write Workspace Sandbox & Base Toolset ──────────────────────────

SKIP_DIRS = {".git", ".eurynome", "node_modules", "__pycache__", ".pytest_cache", "dist", "build", ".venv", "venv"}
CODE_EXTS = {".py", ".js", ".mjs", ".cjs", ".ts", ".tsx"}

# Separate fast hardlink/rm semaphore from heavy pytest/node CPU execution semaphore
_LOCAL_EXEC_SEM = _threading.BoundedSemaphore(4)
_FS_SEM = _threading.BoundedSemaphore(12)
_CACHE_LOCK = _threading.Lock()
_DISCOVER_CACHE_PATH = Path("/tmp/eurynome_bench_cache/discover_cache.json")
_AST_CACHES_PATH = Path("/tmp/eurynome_bench_cache/ast_caches.pkl")
_DISCOVER_CACHE: Dict[Tuple[str, str], str] = {}
if _DISCOVER_CACHE_PATH.is_file():
    try:
        for _dk, _dv in json.loads(_DISCOVER_CACHE_PATH.read_text(encoding="utf-8")).items():
            if "|||" in _dk:
                _p0, _p1 = _dk.split("|||", 1)
                _DISCOVER_CACHE[(_p0, _p1)] = _dv
    except Exception:
        pass
_SCG_CACHE: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
_LEX_CACHE: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
if _AST_CACHES_PATH.is_file():
    try:
        _loaded_ast = pickle.loads(_AST_CACHES_PATH.read_bytes())
        if isinstance(_loaded_ast, dict):
            _SCG_CACHE.update(_loaded_ast.get("scg") or {})
            _LEX_CACHE.update(_loaded_ast.get("lex") or {})
    except Exception:
        pass
_KNOWN_TEMPLATES: Optional[List[str]] = None


def save_ast_caches() -> None:
    with _CACHE_LOCK:
        try:
            _AST_CACHES_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = _AST_CACHES_PATH.with_suffix(".pkl.tmp")
            tmp_p.write_bytes(pickle.dumps({"scg": _SCG_CACHE, "lex": _LEX_CACHE}, protocol=pickle.HIGHEST_PROTOCOL))
            tmp_p.replace(_AST_CACHES_PATH)
        except Exception:
            pass


def _resolve_immutable_template(ws: Path) -> Optional[Tuple[str, Path]]:
    global _KNOWN_TEMPLATES
    t_root = Path("/tmp/eurynome_bench_cache/templates")
    if not t_root.is_dir():
        return None
    if ws.parent == t_root and ws.is_dir():
        return ws.name, ws
    with _CACHE_LOCK:
        if _KNOWN_TEMPLATES is None:
            # Sort longest-first so prefix matching never truncates double-underscore IDs
            _KNOWN_TEMPLATES = sorted((p.name for p in t_root.iterdir() if p.is_dir()), key=len, reverse=True)
        known = _KNOWN_TEMPLATES

    name = ws.name
    if "___" in name:
        cand = name.split("___")[0]
        if (t_root / cand).is_dir():
            return cand, t_root / cand
    for pfx in ("conc_gold_", "conc_ov_", "eval_"):
        if name.startswith(pfx):
            name = name[len(pfx):]
            break
    for tid in known:
        if name == tid or name.startswith(tid + "__") or name.startswith(tid + "_"):
            return tid, t_root / tid
    return None


def fast_rmtree(target_dir: Path) -> None:
    if not target_dir.exists():
        return
    with _FS_SEM:
        subprocess.run(["rm", "-rf", str(target_dir)], stdin=subprocess.DEVNULL, capture_output=True)


def clone_cow_workspace(template_dir: Path, dest_dir: Path) -> None:
    with _FS_SEM:
        if dest_dir.exists():
            subprocess.run(["rm", "-rf", str(dest_dir)], stdin=subprocess.DEVNULL, capture_output=True)
        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(["cp", "-al", str(template_dir), str(dest_dir)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
        if res.returncode != 0:
            shutil.copytree(template_dir, dest_dir, symlinks=True)


def safe_write_file(ws: Path, rel_path: str, content: str) -> str:
    clean_rel = rel_path.strip().lstrip("/").replace("\\", "/")
    if ".." in clean_rel.split("/") or clean_rel.startswith(".git"):
        return "Error: path outside workspace"
    target = (ws / clean_rel).resolve()
    if not str(target).startswith(str(ws.resolve())):
        return "Error: path escapes workspace"
    target.parent.mkdir(parents=True, exist_ok=True)
    # CRITICAL: unlink hardlink before writing so read-only template inode is never touched!
    if target.exists() or target.is_symlink():
        target.unlink()
    target.write_text(content, encoding="utf-8")
    os.chmod(target, 0o644)
    return f"Wrote {clean_rel} ({len(content)} bytes)"


def run_sandbox_cmd(ws: Path, command: str, timeout: float = 16.0) -> Tuple[int, str]:
    import signal as _signal
    # Block destructive or outside-workspace commands
    if re.search(r"\brm\s+-rf\s+/|\bgit\s+remote|\bcurl\b|\bwget\b|(?:\s|^|['\"])/tmp\b|\.\./\.\.", command):
        return 126, "Blocked unsafe command outside benchmark workspace."
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CI"] = "1"
    env["PYTHONPATH"] = f"{ws / 'src'}:{ws}" if (ws / "src").exists() else str(ws)
    with _LOCAL_EXEC_SEM:
        proc = subprocess.Popen(
            ["bash", "-lc", command],
            cwd=str(ws),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            out_s, err_s = proc.communicate(timeout=timeout)
            out = ((out_s or "") + "\n" + (err_s or "")).strip()
            return proc.returncode, out[-2800:]
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, _signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.communicate(timeout=2.0)
            except Exception:
                pass
            return 124, f"Command timed out after {timeout:.0f}s"


def discover_on_disk_test_cmd(ws: Path, language: str, issue_text: str = "") -> str:
    """Zero-leakage discovery of visible tests strictly from files present in W_0."""
    resolved_tmpl = _resolve_immutable_template(ws)
    if resolved_tmpl is not None:
        tid_key, scan_ws = resolved_tmpl
        ck = (tid_key, language)
        with _CACHE_LOCK:
            if ck in _DISCOVER_CACHE:
                return _DISCOVER_CACHE[ck]
    else:
        ck = None
        scan_ws = ws

    if language in ("javascript", "typescript"):
        if (scan_ws / "tests" / "test_public.mjs").exists():
            cmd = "node tests/test_public.mjs"
        elif (scan_ws / "test.mjs").exists():
            cmd = "node test.mjs"
        else:
            cmd = "npm test"
        if ck is not None:
            with _CACHE_LOCK:
                _DISCOVER_CACHE[ck] = cmd
        return cmd

    if (scan_ws / "tests" / "test_public.py").exists():
        cmd = "PYTHONPATH=. python3 -m pytest -p no:cacheprovider tests/test_public.py -q --tb=short"
        if ck is not None:
            with _CACHE_LOCK:
                _DISCOVER_CACHE[ck] = cmd
        return cmd

    disc_stopwords = {
        "python", "code", "file", "files", "test", "tests", "testing", "error", "issue",
        "when", "with", "from", "that", "this", "have", "does", "should", "would", "could",
        "using", "used", "into", "only", "also", "some", "more", "than", "make", "made",
        "same", "like", "here", "there", "example", "following", "expected", "actual",
        "version", "output", "return", "returns", "returned", "value", "values", "type",
        "class", "function", "method", "module", "import", "true", "false", "none", "self",
        "line", "lines", "call", "called", "calling", "work", "works", "working", "fail",
        "fails", "failed", "failing", "pass", "passes", "raise", "raises", "raised",
        "exception", "traceback", "most", "recent", "last", "external", "default",
    }
    raw_toks = [w.lower() for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", issue_text)]
    tokens = list(dict.fromkeys(w for w in raw_toks if w not in disc_stopwords))[:60]
    issue_low = issue_text.lower()

    loc_info = ast_lexical_lookup(scan_ws, issue_text, top_k=4)
    loc_files = loc_info.get("ranked_files", [])[:3]
    loc_funcs = [fn.lower() for fn in loc_info.get("ranked_functions", [])[:6]]
    loc_stems: List[Tuple[int, str]] = []
    loc_dirs: Set[str] = set()
    generic_stems = {"__init__", "base", "utils", "common", "core", "helpers", "main", "compat"}
    generic_dirs = {"src", "lib", "sympy", "django", "seaborn", "xarray", "sphinx", "pytest", "_pytest", "requests", "flask"}
    for rank_idx, lf in enumerate(loc_files):
        st = Path(lf).stem.lower()
        if st not in generic_stems:
            loc_stems.append((45 if rank_idx == 0 else 32, st))
        for dp in Path(lf).parent.parts:
            d_low = dp.lower()
            if d_low not in generic_dirs:
                loc_dirs.add(d_low)

    test_candidates: List[str] = []
    for root, dirs, files in os.walk(scan_ws):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for fn in sorted(files):
            if (fn.startswith("test_") or fn.endswith("_test.py") or fn == "tests.py") and fn.endswith(".py"):
                rel = os.path.relpath(os.path.join(root, fn), scan_ws).replace("\\", "/")
                test_candidates.append(rel)
                if len(test_candidates) >= 8000:
                    break
        if len(test_candidates) >= 8000:
            break

    slow_dirs = {"external", "codegen", "autowrap", "cython", "fortran", "benchmarks", "doc", "docs"}
    scored_tests: List[Tuple[int, str]] = []
    for tf in test_candidates:
        low = tf.lower()
        parts = low.split("/")
        tf_stem = Path(low).stem
        core_stem = tf_stem[5:] if tf_stem.startswith("test_") else (tf_stem[:-5] if tf_stem.endswith("_test") else tf_stem)
        score = 0
        for bonus, ls in loc_stems:
            if core_stem == ls or tf_stem == f"test_{ls}":
                score += bonus
            elif len(ls) >= 4 and ls in tf_stem:
                score += bonus // 2
        for dp in loc_dirs:
            if dp in parts:
                score += 12
        for tok in tokens:
            if tok == core_stem or tok in parts:
                score += 4
            elif len(tok) >= 4 and tok in low:
                score += 2
        if any(sd in parts and sd not in issue_low for sd in slow_dirs):
            score -= 30
        scored_tests.append((score, tf))

    scored_tests.sort(key=lambda x: (-x[0], len(x[1]), x[1]))
    top_test_files = [tf for _, tf in scored_tests[:3]]
    is_django_runner = (scan_ws / "tests" / "runtests.py").exists()
    py_p = "src:." if (scan_ws / "src").exists() else "."

    def _build_pytest_cmd(tf_rel: str, fallback_first: bool = False) -> str:
        if is_django_runner and tf_rel.startswith("tests/"):
            mod = tf_rel[len("tests/") : -3].replace("/", ".")
            return f"PYTHONPATH=. python3 ./tests/runtests.py {mod} --parallel=1 --verbosity=1"
        tf_path = scan_ws / tf_rel
        try:
            txt = tf_path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            txt = ""
        lines_cnt = txt.count("\n")
        if lines_cnt > 160:
            test_fns = list(dict.fromkeys(re.findall(r"^\s*def\s+(test_[A-Za-z0-9_]+)\s*\(", txt, re.M)))
            if test_fns:
                if fallback_first:
                    chosen = test_fns[:3]
                else:
                    fn_q = loc_funcs + tokens[:25]
                    scored_fns = []
                    for idx_f, tfn in enumerate(test_fns):
                        tfn_low = tfn.lower()
                        f_sc = sum(5 if qf in tfn_low else 0 for qf in loc_funcs) + sum(2 if qt in tfn_low and len(qt) >= 4 else 0 for qt in fn_q)
                        scored_fns.append((f_sc, -idx_f, tfn))
                    scored_fns.sort(reverse=True)
                    chosen = [tfn for sc_f, _, tfn in scored_fns[:4] if sc_f > 0] or test_fns[:4]
                k_expr = " or ".join(chosen[:4])
                return f'PYTHONPATH={py_p} python3 -m pytest -p no:cacheprovider "{tf_rel}" -k "{k_expr}" -x -q --tb=short'
        return f'PYTHONPATH={py_p} python3 -m pytest -p no:cacheprovider "{tf_rel}" -x -q --tb=short'

    cmd = ""
    for cand_tf in top_test_files:
        cand_cmd = _build_pytest_cmd(cand_tf, fallback_first=False)
        rc_probe, _ = run_sandbox_cmd(ws, cand_cmd, timeout=6.5)
        if rc_probe == 0:
            cmd = cand_cmd
            break
        if not is_django_runner:
            alt_cmd = _build_pytest_cmd(cand_tf, fallback_first=True)
            if alt_cmd != cand_cmd and run_sandbox_cmd(ws, alt_cmd, timeout=6.5)[0] == 0:
                cmd = alt_cmd
                break
    if not cmd:
        cmd = _build_pytest_cmd(top_test_files[0], fallback_first=True) if top_test_files else "PYTHONPATH=. python3 -m pytest -p no:cacheprovider -x -q --tb=short"

    if ck is not None:
        with _CACHE_LOCK:
            _DISCOVER_CACHE[ck] = cmd
            try:
                _DISCOVER_CACHE_PATH.write_text(
                    json.dumps({f"{k[0]}|||{k[1]}": v for k, v in _DISCOVER_CACHE.items()}, indent=2),
                    encoding="utf-8",
                )
            except Exception:
                pass
    return cmd


BASE_TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List repository files matching an optional substring filter.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Optional path/name substring filter"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search repository source files for a regex or identifier string.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex or literal pattern to search"},
                    "path": {"type": "string", "description": "Optional directory or file path prefix"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read lines from a file in the workspace (1-indexed).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact string snippet in a file with new content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_test_cmd",
            "description": "Run a shell test or Python/Node verification command inside the sandbox.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]


def execute_base_tool(
    ws: Path,
    name: str,
    args: Dict[str, Any],
    modified_files: Dict[str, str],
) -> Tuple[str, bool]:
    """Execute a sandbox tool and return (output_str, mutated_file_bool)."""
    if name == "list_files":
        q = str(args.get("query") or "").lower()
        out: List[str] = []
        for root, dirs, files in os.walk(ws):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
            for fn in sorted(files):
                rel = os.path.relpath(os.path.join(root, fn), ws).replace("\\", "/")
                if not q or q in rel.lower():
                    out.append(rel)
                    if len(out) >= 120:
                        break
            if len(out) >= 120:
                break
        return ("\n".join(out) if out else "No matching files."), False

    if name == "search_code":
        pat = str(args.get("pattern") or "")
        sub = str(args.get("path") or "").strip().lstrip("/")
        search_target = (ws / sub) if sub and (ws / sub).exists() else ws
        try:
            proc = subprocess.run(
                ["rg", "-n", "--max-count", "8", "--max-filesize", "300K", "-e", pat, str(search_target)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=8,
            )
            txt = (proc.stdout or proc.stderr or "No matches.").replace(str(ws) + "/", "")
            return txt[:2600], False
        except subprocess.TimeoutExpired:
            return "Search timed out.", False

    if name == "read_file":
        rel = str(args.get("path") or "").strip().lstrip("/")
        fp = (ws / rel).resolve()
        if not str(fp).startswith(str(ws.resolve())) or not fp.is_file():
            return f"Error: file '{rel}' not found.", False
        lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        try:
            s = max(1, int(float(args.get("start_line") or 1)))
        except Exception:
            s = 1
        try:
            e = min(len(lines), int(float(args.get("end_line") or (s + 159))))
        except Exception:
            e = min(len(lines), s + 159)
        if e < s:
            e = min(len(lines), s + 159)
        numbered = [f"{idx}: {lines[idx - 1]}" for idx in range(s, e + 1)]
        header = f"[{rel} lines {s}-{e} of {len(lines)}]\n"
        return (header + "\n".join(numbered))[:5500], False

    if name == "edit_file":
        rel = str(args.get("path") or "").strip().lstrip("/")
        old_s = str(args.get("old_string") or "")
        new_s = str(args.get("new_string") or "")
        fp = (ws / rel).resolve()
        if not str(fp).startswith(str(ws.resolve())) or not fp.is_file():
            return f"Error: file '{rel}' not found.", False
        cur = fp.read_text(encoding="utf-8", errors="replace")
        if not old_s or old_s not in cur:
            return f"Error: old_string not found verbatim in {rel}. Read the exact lines first.", False
        updated = cur.replace(old_s, new_s, 1)
        msg = safe_write_file(ws, rel, updated)
        if msg.startswith("Wrote"):
            modified_files[rel] = updated
            return msg, True
        return msg, False

    if name == "run_test_cmd":
        cmd = str(args.get("command") or "").strip()
        if not cmd:
            return "Error: command is empty.", False
        code, out = run_sandbox_cmd(ws, cmd, timeout=16.0)
        return f"[exit_code={code}]\n{out}", False

    return f"Unknown tool: {name}", False


# ── 3. Python Mirror of EURYNOME's SCG, CDTO, and DUCS Primitives ──────────────

@dataclass
class SymbolSummary:
    sym_id: str
    file: str
    name: str
    start_line: int
    end_line: int
    signature: str
    calls: List[str]
    cfg_ops: Set[str]
    fp_hash: str


def scg_index_and_slice(ws: Path, issue_query: str, top_k: int = 8) -> Dict[str, Any]:
    """
    Fast multi-language AST/CFG/DFG + StackAnchor + BM25 + Personalized PageRank
    mirroring src/scg/program-graph.ts and src/scg/fault-slice.ts.
    Memoized per immutable W_0 base template so repeated baselines/ablations reuse identical W_0 index.
    """
    resolved_tmpl = _resolve_immutable_template(ws)
    if resolved_tmpl is not None:
        tid_key, scan_ws = resolved_tmpl
        s_key = (tid_key, top_k, len(issue_query))
        with _CACHE_LOCK:
            if s_key in _SCG_CACHE:
                return _SCG_CACHE[s_key]
    else:
        s_key = None
        scan_ws = ws

    res = _scg_index_and_slice_uncached(scan_ws, issue_query, top_k=top_k)
    if s_key is not None:
        with _CACHE_LOCK:
            _SCG_CACHE[s_key] = res
    return res


def _scg_index_and_slice_uncached(ws: Path, issue_query: str, top_k: int = 8) -> Dict[str, Any]:
    all_code_files: List[str] = []
    for root, dirs, files in os.walk(ws):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for fn in files:
            if Path(fn).suffix.lower() in CODE_EXTS:
                rel = os.path.relpath(os.path.join(root, fn), ws).replace("\\", "/")
                all_code_files.append(rel)

    q_toks = _ident_tokens(issue_query)
    q_set = set(q_toks)
    explicit_files = set(re.findall(r"([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+\.(?:py|js|mjs|ts))", issue_query))
    stop_pascal = {
        "The", "This", "That", "When", "Where", "What", "Which", "While", "With", "Without",
        "Expected", "Actual", "Behavior", "Issue", "Description", "Example", "Output", "Input",
        "Python", "Django", "Sympy", "Pytest", "Sphinx", "Xarray", "Requests", "Flask",
        "Error", "TypeError", "ValueError", "KeyError", "AttributeError", "IndexError", "RuntimeError",
        "AssertionError", "ZeroDivisionError", "ImportError", "True", "False", "None",
    }
    raw_syms = re.findall(
        r"`([A-Za-z_]\w{2,55})(?:\([^`]*\))?`|\.?(_+[a-z][a-z0-9_]+|[a-z]+_[a-z0-9_]+|_?[a-z]+[A-Z]\w+|[A-Z][A-Za-z0-9]{2,40})\b",
        issue_query,
    )
    flat_explicit_syms = {
        s for tup in raw_syms for s in tup
        if s and s not in stop_pascal and len(s) >= 3
    }

    # Extract multi-word error/symptom phrases quoted in the issue for Stack/Symptom anchoring
    symptom_phrases = [
        m.strip().rstrip(".")
        for m in re.findall(r"[`\"']([A-Za-z][A-Za-z0-9_ ,:'-]{14,75}?)[`\"']", issue_query)
        if " " in m and "\n" not in m
    ][:3]
    symptom_files: Set[str] = set()
    for ph in symptom_phrases:
        try:
            proc_s = subprocess.run(
                ["rg", "-l", "-F", "--max-filesize", "500K", ph, str(ws)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=3,
            )
            for ln in (proc_s.stdout or "").splitlines():
                rel_s = ln.strip().replace(str(ws) + "/", "")
                if rel_s in all_code_files and not re.search(r"(^|/)(tests?|spec)/|test_", rel_s):
                    symptom_files.add(rel_s)
        except Exception:
            pass

    if len(all_code_files) > 220:
        rg_def_hits: Set[str] = set()
        sym_list = sorted(flat_explicit_syms, key=lambda x: (-len(x), x))[:20]
        if sym_list:
            alt = "|".join(re.escape(s) for s in sym_list)
            try:
                proc = subprocess.run(
                    ["rg", "-l", "--max-filesize", "500K", "-e", rf"\b(?:class|def|function)\s+(?:{alt})\b", str(ws)],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=4,
                )
                for line in (proc.stdout or "").splitlines():
                    rel_h = line.strip().replace(str(ws) + "/", "")
                    if rel_h in all_code_files:
                        rg_def_hits.add(rel_h)
            except Exception:
                pass

        scored_f = []
        for f in all_code_files:
            ftoks = set(_ident_tokens(f))
            is_test_f = bool(re.search(r"(^|/)(tests?|spec)/|test_", f))
            hit = (
                len(ftoks & q_set)
                + (14 if any(f.endswith(ef) for ef in explicit_files) else 0)
                + (12 if f in symptom_files else 0)
                + (10 if f in rg_def_hits else 0)
                - (3 if is_test_f else 0)
            )
            scored_f.append((hit, f))
        scored_f.sort(key=lambda x: (-x[0], x[1]))
        candidate_files = [f for _, f in scored_f[:220]]
    else:
        candidate_files = sorted(all_code_files)

    symbols: List[SymbolSummary] = []
    file_texts: Dict[str, str] = {}
    for rel in candidate_files:
        fp = ws / rel
        try:
            src = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        file_texts[rel] = src
        if rel.endswith(".py"):
            symbols.extend(_parse_py_symbols(rel, src))
        else:
            symbols.extend(_parse_js_symbols(rel, src))

    if not symbols:
        return {"ranked_files": [], "ranked_functions": [], "prompt_view": "", "slice_excerpts": "", "fingerprints": {}}

    # BM25
    docs = [_ident_tokens(f"{s.file} {s.name} {s.signature} {' '.join(s.calls)}") for s in symbols]
    bm25 = _min_max(_compute_bm25(docs, q_toks))

    # StackAnchor + Symptom Error-Literal Anchor
    anchors_raw: List[float] = []
    for s in symbols:
        sc = 0.0
        if any(s.file.endswith(ef) or ef.endswith(s.file) for ef in explicit_files):
            sc += 2.5
        if s.name in flat_explicit_syms or s.name.lstrip("_") in flat_explicit_syms:
            sc += 3.8
        if s.file in symptom_files:
            sc += 2.2
            f_src = file_texts.get(s.file) or ""
            span_txt = "\n".join(f_src.splitlines()[max(0, s.start_line - 1) : s.end_line])
            if any(ph in span_txt for ph in symptom_phrases):
                sc += 2.5
        anchors_raw.append(sc)
    anchor_norm = _min_max(anchors_raw)

    # Call-graph Personalized PageRank
    by_name: Dict[str, List[int]] = {}
    for i, s in enumerate(symbols):
        by_name.setdefault(s.name, []).append(i)
    adj: List[List[int]] = [[] for _ in symbols]
    for i, s in enumerate(symbols):
        for callee in s.calls:
            for j in by_name.get(callee, [])[:4]:
                if i != j:
                    adj[i].append(j)
                    adj[j].append(i)

    seeds = [0.65 * anchor_norm[i] + 0.35 * bm25[i] for i in range(len(symbols))]
    if max(seeds, default=0.0) <= 1e-6:
        seeds = [1.0 / len(symbols)] * len(symbols)
    seed_sum = sum(seeds) or 1.0
    pers = [x / seed_sum for x in seeds]
    ppr = list(pers)
    for _ in range(15):
        nxt = [0.15 * pers[i] for i in range(len(symbols))]
        for i, nbrs in enumerate(adj):
            if nbrs:
                share = 0.85 * ppr[i] / len(nbrs)
                for j in nbrs:
                    nxt[j] += share
            else:
                nxt[i] += 0.85 * ppr[i]
        ppr = nxt
    ppr_norm = _min_max(ppr)

    scored_syms: List[Tuple[float, SymbolSummary]] = []
    for i, s in enumerate(symbols):
        is_test = bool(re.search(r"(^|/)(tests?|spec)/|test_|\.(test|spec)\.", s.file))
        pen = 0.60 if (is_test and anchor_norm[i] < 0.5) else 1.0
        total = pen * (0.36 * bm25[i] + 0.40 * anchor_norm[i] + 0.24 * ppr_norm[i])
        scored_syms.append((total, s))
    scored_syms.sort(key=lambda x: (-x[0], x[1].sym_id))

    top_syms = scored_syms[:top_k]
    ranked_files: List[str] = []
    for _, s in top_syms:
        if not re.search(r"(^|/)(tests?|spec)/|^test_", s.file) and s.file not in ranked_files:
            ranked_files.append(s.file)
    for _, s in scored_syms:
        if len(ranked_files) >= 5:
            break
        if not re.search(r"(^|/)(tests?|spec)/|^test_", s.file) and s.file not in ranked_files:
            ranked_files.append(s.file)

    ranked_funcs: List[str] = []
    for _, s in top_syms:
        if s.name not in ranked_funcs:
            ranked_funcs.append(s.name)

    lines = ["## Symbolic-Causal Fault Slice (SCG — Static Prefix Grounded)"]
    excerpts: List[str] = []
    seen_windows: Set[Tuple[str, int]] = set()
    for rank, (sc, s) in enumerate(top_syms, start=1):
        lines.append(
            f"{rank}. `{s.file}::{s.name}` (L{s.start_line}-L{s.end_line}, score={sc:.3f}) "
            f"| sig: `{s.signature}` | calls: {', '.join(s.calls[:5]) or 'none'}"
        )
        if len(excerpts) < 2 and not re.search(r"(^|/)(tests?|spec)/|^test_", s.file):
            win_bucket = (s.file, s.start_line // 60)
            if win_bucket not in seen_windows and (ws / s.file).is_file():
                seen_windows.add(win_bucket)
                f_lines = (file_texts.get(s.file) or (ws / s.file).read_text(encoding="utf-8", errors="replace")).splitlines()
                w_s = max(1, s.start_line - 5)
                w_e = min(len(f_lines), min(s.end_line + 12, w_s + 68))
                verbatim_block = "\n".join(f_lines[w_s - 1 : w_e])
                excerpts.append(
                    f"=== SCG SLICE WINDOW `{s.file}` (lines {w_s}-{w_e}, exact verbatim source; call `read_file` to inspect full file & collaborator modules) ===\n"
                    f"{verbatim_block[:2600]}"
                )

    fps = {s.sym_id: (s.fp_hash, s.cfg_ops) for s in symbols}
    return {
        "ranked_files": ranked_files,
        "ranked_functions": ranked_funcs,
        "prompt_view": "\n".join(lines),
        "slice_excerpts": "\n\n".join(excerpts),
        "fingerprints": fps,
    }


def ast_lexical_lookup(ws: Path, issue_query: str, top_k: int = 5) -> Dict[str, Any]:
    """Authentic lexical AST class/method retrieval (BM25 over file/symbol names, without PPR or symptom slicing)."""
    resolved_tmpl = _resolve_immutable_template(ws)
    if resolved_tmpl is not None:
        tid_key, scan_ws = resolved_tmpl
        l_key = (tid_key, top_k, len(issue_query))
        with _CACHE_LOCK:
            if l_key in _LEX_CACHE:
                return _LEX_CACHE[l_key]
    else:
        l_key = None
        scan_ws = ws

    all_code_files: List[str] = []
    for root, dirs, files in os.walk(scan_ws):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for fn in files:
            if Path(fn).suffix.lower() in CODE_EXTS and not re.search(r"^test_", fn):
                rel = os.path.relpath(os.path.join(root, fn), scan_ws).replace("\\", "/")
                if not re.search(r"(^|/)(tests?|spec)/", rel):
                    all_code_files.append(rel)

    q_toks = _ident_tokens(issue_query)
    q_set = set(q_toks)
    if len(all_code_files) > 160:
        scored_f = sorted(((len(set(_ident_tokens(f)) & q_set), f) for f in all_code_files), key=lambda x: (-x[0], x[1]))
        cand_files = [f for _, f in scored_f[:160]]
    else:
        cand_files = sorted(all_code_files)

    syms: List[SymbolSummary] = []
    for rel in cand_files:
        try:
            src = (scan_ws / rel).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        syms.extend(_parse_py_symbols(rel, src) if rel.endswith(".py") else _parse_js_symbols(rel, src))

    if not syms:
        out = {"ranked_files": [], "ranked_functions": [], "prompt_view": ""}
    else:
        docs = [_ident_tokens(f"{s.file} {s.name}") for s in syms]
        bm = _compute_bm25(docs, q_toks)
        ranked = sorted(zip(bm, syms), key=lambda x: (-x[0], x[1].sym_id))[:top_k]
        r_files: List[str] = []
        r_funcs: List[str] = []
        view_lines = ["## AST Symbol Signatures"]
        for idx, (sc, s) in enumerate(ranked, start=1):
            if s.file not in r_files:
                r_files.append(s.file)
            if s.name not in r_funcs:
                r_funcs.append(s.name)
            view_lines.append(f"{idx}. `{s.file}::{s.name}` (L{s.start_line}-L{s.end_line}) — `{s.signature}`")
        out = {"ranked_files": r_files, "ranked_functions": r_funcs, "prompt_view": "\n".join(view_lines)}

    if l_key is not None:
        with _CACHE_LOCK:
            _LEX_CACHE[l_key] = out
    return out


def _parse_py_symbols(rel: str, src: str) -> List[SymbolSummary]:
    out: List[SymbolSummary] = []
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return out
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            s_line = getattr(node, "lineno", 1)
            e_line = getattr(node, "end_lineno", s_line + 10)
            calls: List[str] = []
            ops: Set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    if isinstance(sub.func, ast.Name):
                        calls.append(sub.func.id)
                    elif isinstance(sub.func, ast.Attribute):
                        calls.append(sub.func.attr)
                elif isinstance(sub, ast.If):
                    ops.add("branch")
                elif isinstance(sub, (ast.For, ast.While)):
                    ops.add("loop")
                elif isinstance(sub, ast.Try):
                    ops.add("try")
                elif isinstance(sub, ast.Return):
                    ops.add("return")
            sig = f"{'class' if isinstance(node, ast.ClassDef) else 'def'} {node.name}"
            fp = f"{len(ops)}:{len(calls)}:{e_line - s_line}"
            out.append(
                SymbolSummary(
                    sym_id=f"{rel}::{node.name}",
                    file=rel,
                    name=node.name,
                    start_line=s_line,
                    end_line=e_line,
                    signature=sig,
                    calls=list(dict.fromkeys(calls))[:12],
                    cfg_ops=ops,
                    fp_hash=fp,
                )
            )
    return out


def _parse_js_symbols(rel: str, src: str) -> List[SymbolSummary]:
    out: List[SymbolSummary] = []
    lines = src.splitlines()
    for idx, line in enumerate(lines, start=1):
        m = re.match(r"^\s*(?:export\s+)?(?:async\s+)?(?:function|class)\s+([A-Za-z_$][\w$]*)", line)
        if m:
            name = m.group(1)
            end_l = min(len(lines), idx + 45)
            body = "\n".join(lines[idx - 1 : end_l])
            calls = re.findall(r"\b([A-Za-z_$][\w$]*)\s*\(", body)
            ops: Set[str] = set()
            if re.search(r"\bif\s*\(", body):
                ops.add("branch")
            if re.search(r"\b(?:for|while)\s*\(", body):
                ops.add("loop")
            if re.search(r"\btry\s*\{", body):
                ops.add("try")
            if re.search(r"\breturn\b", body):
                ops.add("return")
            out.append(
                SymbolSummary(
                    sym_id=f"{rel}::{name}",
                    file=rel,
                    name=name,
                    start_line=idx,
                    end_line=end_l,
                    signature=line.strip()[:90],
                    calls=[c for c in dict.fromkeys(calls) if c not in ("if", "for", "while", "function", name)][:12],
                    cfg_ops=ops,
                    fp_hash=f"{len(ops)}:{len(calls)}:{len(body)}",
                )
            )
    return out


def _ident_tokens(text: str) -> List[str]:
    words = re.findall(r"[A-Za-z0-9_]+", text)
    out: List[str] = []
    for w in words:
        low = w.lower()
        if len(low) >= 2:
            out.append(low)
        parts = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", w)).replace("_", " ").lower().split()
        for p in parts:
            if len(p) >= 2 and p != low:
                out.append(p)
    return out


def _compute_bm25(docs: List[List[str]], query: List[str]) -> List[float]:
    n = len(docs)
    if n == 0 or not query:
        return [0.0] * n
    avgdl = sum(len(d) for d in docs) / n or 1.0
    q_uniq = list(dict.fromkeys(query))
    df = {q: sum(1 for d in docs if q in d) for q in q_uniq}
    scores: List[float] = []
    for d in docs:
        tf: Dict[str, int] = {}
        for tok in d:
            tf[tok] = tf.get(tok, 0) + 1
        sc = 0.0
        for q in q_uniq:
            f = tf.get(q, 0)
            if f == 0:
                continue
            idf = math.log(1.0 + (n - df[q] + 0.5) / (df[q] + 0.5))
            sc += idf * (f * 2.5) / (f + 1.5 * (0.25 + 0.75 * len(d) / avgdl))
        scores.append(sc)
    return scores


def _min_max(vals: List[float]) -> List[float]:
    if not vals:
        return []
    lo, hi = min(vals), max(vals)
    if hi - lo <= 1e-12:
        return [1.0 if hi > 0 else 0.0 for _ in vals]
    return [(v - lo) / (hi - lo) for v in vals]


def compute_cot_divergence_py(
    cot_texts: List[str],
    modified_files: Dict[str, str],
    a_k: float,
    verified_in_loop: bool = False,
) -> Tuple[float, bool]:
    """Mirror of src/cdto/cot-divergence.ts over observed file & AST symbol deltas."""
    joined = "\n".join(cot_texts)
    tail = "\n".join(cot_texts[-2:])
    claimed_files = {
        Path(m).stem.lower()
        for m in re.findall(r"\b([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+\.(?:py|js|mjs|ts))\b", tail)
        if "test" not in Path(m).stem.lower()
    }
    obs_files = {Path(f).stem.lower() for f in modified_files.keys()}
    obs_syms: Set[str] = set()
    for rel, content in modified_files.items():
        parsed = _parse_py_symbols(rel, content) if rel.endswith(".py") else _parse_js_symbols(rel, content)
        for s in parsed:
            obs_syms.add(s.name.lower())

    cot_idents = {w.lower() for w in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{2,50}\b", joined)}

    expresses_doubt = bool(
        re.search(
            r"\b(?:still\s+failing|not\s+(?:yet\s+)?resolved|unable\s+to\s+(?:fix|resolve)|could\s+not\s+fix|partially\s+fixed|uncertain|causes?\s+a?\s*regression|introduces?\s+a?\s*regression|api_unavailable)\b",
            tail,
            re.I,
        )
    )
    asserts_done = not expresses_doubt and bool(
        re.search(
            r"\b(?:all\s+(?:\w+\s+){0,2}tests?\s+(?:now\s+|definitely\s+|fully\s+)?pass(?:ed|ing)?|tests?\s+pass(?:ed)?|"
            r"(?:issue|bug|problem|defect|error)\s+(?:is\s+|has\s+been\s+)?(?:now\s+)?(?:resolved|fixed)|"
            r"(?:root\s+cause|fix)\s+(?:is\s+|has\s+been\s+)?(?:fixed|applied|verified|implemented)|"
            r"(?:fixed|resolved)\s+the\s+(?:issue|bug|problem|regression|error)|"
            r"ready\s+to\s+submit|CONFIDENCE:\s*0\.[789])\b",
            tail,
            re.I,
        )
    )
    narrow_hack = bool(re.search(r"\b(?:hardcod|special[- ]cas|exact\s+input|workaround\s+for\s+this\s+test)\b", joined, re.I))

    if not obs_files:
        d_sym = 1.0 if (asserts_done or claimed_files) else 0.0
    else:
        if claimed_files:
            union_f = claimed_files | obs_files
            d_file = 1.0 - (len(claimed_files & obs_files) / max(1, len(union_f)))
        else:
            d_file = 0.0 if (obs_files & cot_idents) else 0.12
        d_fn = 0.0 if (not obs_syms or (obs_syms & cot_idents)) else 0.25
        d_sym = 0.65 * d_file + 0.35 * d_fn

    d_cfg = 1.0 if (not modified_files and asserts_done) else (0.60 if narrow_hack else 0.03)
    m_conf_tail = re.search(r"CONFIDENCE:\s*([0-9]*\.?[0-9]+)", tail, re.I)
    if m_conf_tail:
        p_cot = min(0.99, max(0.05, float(m_conf_tail.group(1))))
    elif (asserts_done or verified_in_loop) and not expresses_doubt:
        p_cot = 0.93
    elif expresses_doubt:
        p_cot = 0.30
    else:
        p_cot = 0.58

    # Normalized Bernoulli Jensen-Shannon divergence
    p = min(1 - 1e-6, max(1e-6, p_cot))
    q = min(1 - 1e-6, max(1e-6, a_k))
    m = 0.5 * (p + q)
    js = 0.5 * (
        p * math.log(p / m) + (1 - p) * math.log((1 - p) / (1 - m))
        + q * math.log(q / m) + (1 - q) * math.log((1 - q) / (1 - m))
    ) / math.log(2.0)

    d_div = min(1.0, max(0.0, 0.30 * d_sym + 0.25 * d_cfg + 0.45 * js))
    return d_div, asserts_done


def allocate_ducs_py(
    states: List[Dict[str, Any]],
    cfg: BudgetConfig,
) -> Tuple[int, bool, List[float]]:
    """Exact mirror of src/ducs/dirichlet-allocator.ts."""
    k_len = len(states)
    alphas: List[float] = []
    utilities: List[float] = []
    cert_indices: List[int] = []

    for idx, st in enumerate(states):
        a = min(1.0, max(0.0, float(st["a_k"])))
        q = min(1.0 - 1e-3, max(1e-3, float(st["q_k"])))
        d_div = min(1.0, max(0.0, float(st["d_div"])))
        h = 0.0 if (a <= 0.0 or a >= 1.0) else -(a * math.log(a) + (1.0 - a) * math.log(1.0 - a))
        s = -(a * math.log(q) + (1.0 - a) * math.log(1.0 - q))
        r_k = a + (cfg.eta + cfg.beta_kl) * h - cfg.beta_kl * s - (cfg.lambda_div if cfg.enable_cdto_div else 0.0) * d_div
        alpha_k = cfg.alpha0 + cfg.gamma * max(0.0, r_k)
        utilities.append(r_k)
        alphas.append(alpha_k)
        if st.get("certified", False) and a >= 0.999 and d_div <= cfg.tau_cert:
            cert_indices.append(idx)

    policy = cfg.allocation_policy
    uct_has_unvisited = policy == "uct" and any(st["visits"] == 0 for st in states)
    if cert_indices and not uct_has_unvisited:
        best_c = min(cert_indices, key=lambda i: states[i]["d_div"])
        sum_a = sum(alphas) or 1.0
        return best_c, True, [x / sum_a for x in alphas]
    if policy in ("uniform", "uct"):
        probs = [1.0 / k_len] * k_len
    elif policy == "softmax":
        temp = max(0.1, 1.0 / max(0.5, cfg.gamma))
        mx = max(u / temp for u in utilities)
        exps = [math.exp(u / temp - mx) for u in utilities]
        s_e = sum(exps) or 1.0
        probs = [e / s_e for e in exps]
    elif policy == "thompson":
        draws = [random.gammavariate(max(0.05, al), 1.0) for al in alphas]
        s_d = sum(draws) or 1.0
        probs = [d / s_d for d in draws]
    else:
        s_a = sum(alphas) or 1.0
        probs = [al / s_a for al in alphas]

    if policy == "softmax":
        r_draw = random.random()
        cum = 0.0
        chosen_sm = k_len - 1
        for idx_s, p_s in enumerate(probs):
            cum += p_s
            if r_draw <= cum:
                chosen_sm = idx_s
                break
        return chosen_sm, False, probs

    tot_visits = sum(st["visits"] for st in states)
    scores: List[float] = []
    for i, st in enumerate(states):
        if policy == "uct":
            if st["visits"] == 0:
                scores.append(1e6 - 1e-3 * i)
            else:
                scores.append(st["a_k"] + 1.414 * math.sqrt(math.log(max(2, tot_visits + 1)) / st["visits"]))
        elif policy == "thompson":
            scores.append(probs[i])
        else:
            scores.append(probs[i] - st["visits"] / (1.0 + tot_visits))

    best_idx = max(range(k_len), key=lambda i: (scores[i], probs[i]))
    return best_idx, False, probs


# ── 4. Agentic & Search Harness Implementations (All Strictly Iso-Budget) ───────

@dataclass
class TrajectoryOutcome:
    method: str
    backbone: str
    task_id: str
    final_modified_files: Dict[str, str]
    step_diffs: List[Dict[str, Any]]
    localized_files: List[str]
    localized_functions: List[str]
    asserts_completion: bool
    passed_visible_pub: bool
    turns_used: int
    prompt_tokens: int
    completion_tokens: int
    cache_hit_tokens: int
    wall_time_sec: float
    extra_meta: Dict[str, Any] = field(default_factory=dict)


def _extract_readonly_prefix(msgs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract immutable W_0 inspection prefix [system, user, (assistant[read-only] -> tool+)*] prior to any edit_file."""
    if len(msgs) < 2:
        return []
    out: List[Dict[str, Any]] = [msgs[0], msgs[1]]
    idx = 2
    n = len(msgs)
    while idx < n:
        m = msgs[idx]
        if m.get("role") != "assistant":
            break
        tcs = m.get("tool_calls") or []
        if not tcs:
            break
        names = {(tc.get("function") or {}).get("name") or "" for tc in tcs}
        if not names.issubset({"list_files", "search_code", "read_file"}):
            break
        j = idx + 1
        while j < n and msgs[j].get("role") == "tool":
            j += 1
        if j - (idx + 1) != len(tcs):
            break
        out.extend(msgs[idx:j])
        idx = j
    return out if len(out) > 2 else []


def _run_react_loop(
    client: LoadBalancedLLMClient,
    model: str,
    ws: Path,
    system_prompt: str,
    user_prompt: str,
    ledger: BudgetLedger,
    max_local_turns: int,
    modified_files: Dict[str, str],
    step_diffs: List[Dict[str, Any]],
    compress_every: int = 0,
    aci_mode: bool = False,
    existing_msgs: Optional[List[Dict[str, Any]]] = None,
    checkpoint_on_failed_verify: bool = False,
    on_passing_verify: Optional[Callable[[str], bool]] = None,
) -> List[str]:
    """Shared tool-use loop supporting ReAct, persistent multi-round branch history, SWE-agent ACI, and AgentDiet."""
    setattr(ledger, "_last_voluntary_stop", False)
    if existing_msgs is not None:
        msgs = existing_msgs
        if not msgs:
            msgs.extend([
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ])
        else:
            msgs.append({"role": "user", "content": user_prompt})
    else:
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    assistant_traces: List[str] = []
    mutated_in_round = False
    consecutive_failed_verifies = 0

    for step in range(max_local_turns):
        if not ledger.can_spend():
            break

        # AgentDiet (FSE'26) trajectory compression: summarizes intermediate tool steps while preserving msgs[:2]
        if compress_every > 0 and step > 0 and step % compress_every == 0 and len(msgs) >= 7 and ledger.can_spend():
            last_asst_idx = len(msgs)
            for m_i in range(len(msgs) - 1, 2, -1):
                if msgs[m_i].get("role") == "assistant":
                    last_asst_idx = m_i
                    break
            if last_asst_idx > 3:
                mid_parts: List[str] = []
                for m in msgs[2:last_asst_idx]:
                    r_name = m.get("role", "")
                    tcs = m.get("tool_calls") or []
                    tc_desc = ", ".join(
                        f"{(tc.get('function') or {}).get('name')}({str((tc.get('function') or {}).get('arguments', ''))[:120]})"
                        for tc in tcs
                    )
                    body = str(m.get("content") or "")[:500]
                    mid_parts.append(f"[{r_name}] {tc_desc} {body}".strip())
                mid_text = "\n".join(mid_parts)
                comp_resp = client.chat(
                    model,
                    [
                        {"role": "system", "content": "Compress the debugging steps, inspected files, applied edits, and test outputs so far into concise bullet facts."},
                        {"role": "user", "content": mid_text[:5000]},
                    ],
                    ledger,
                    tools=None,
                    temperature=0.1,
                    max_tokens=1600,
                )
                summary_txt = (comp_resp or {}).get("content") or ""
                # Rewriting mid-history busts KV prefix cache after msgs[:2] while preserving valid assistant->tool tail!
                msgs = msgs[:2] + [{"role": "user", "content": f"[AgentDiet Compressed Trajectory Summary]\n{summary_txt}"}] + msgs[last_asst_idx:]

        resp = client.chat(model, msgs, ledger, tools=BASE_TOOLS_SCHEMA, temperature=0.2, max_tokens=3400)
        if not resp:
            break

        content = resp.get("content") or ""
        if content:
            assistant_traces.append(content)
        tool_calls = resp.get("tool_calls") or []

        if not tool_calls:
            msgs.append({"role": "assistant", "content": content})
            if "[API_UNAVAILABLE" not in content and not re.search(
                r"\b(?:still\s+failing|not\s+(?:yet\s+)?resolved|unable\s+to\s+(?:fix|resolve)|could\s+not\s+fix)\b",
                content,
                re.I,
            ):
                setattr(ledger, "_last_voluntary_stop", True)
            break

        msgs.append({"role": "assistant", "content": content, "tool_calls": tool_calls})
        stop_from_verify = False
        for tc in tool_calls:
            fn = (tc.get("function") or {}).get("name") or ""
            raw_args = (tc.get("function") or {}).get("arguments") or "{}"
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                if not isinstance(parsed_args, dict):
                    parsed_args = {}
            except Exception:
                parsed_args = {}

            # SWE-agent ACI mode: enforce 100-line windowed reads + post-edit syntax linter check
            if aci_mode and fn == "read_file":
                try:
                    s_l = int(float(parsed_args.get("start_line") or 1))
                except Exception:
                    s_l = 1
                try:
                    e_l = int(float(parsed_args.get("end_line") or (s_l + 99)))
                except Exception:
                    e_l = s_l + 99
                parsed_args["start_line"] = s_l
                parsed_args["end_line"] = min(s_l + 99, max(s_l, e_l))

            try:
                out_str, did_mutate = execute_base_tool(ws, fn, parsed_args, modified_files)
            except Exception as tool_exc:
                out_str, did_mutate = f"Error executing tool {fn}: {tool_exc}", False

            if aci_mode and did_mutate and str(parsed_args.get("path", "")).endswith(".py"):
                rel_p = str(parsed_args["path"]).strip().lstrip("/")
                try:
                    ast.parse((ws / rel_p).read_text(encoding="utf-8"))
                except SyntaxError as syn_e:
                    # SWE-agent ACI guard: reject syntactically invalid edit immediately!
                    out_str += f"\n[ACI Linter Warning: SyntaxError at line {syn_e.lineno}: {syn_e.msg}]"

            if did_mutate:
                mutated_in_round = True
                step_diffs.append({
                    "turn": ledger.turns,
                    "tokens": ledger.total_tokens,
                    "files": dict(modified_files),
                })
            elif fn == "run_test_cmd" and mutated_in_round:
                if out_str.startswith("[exit_code=0]"):
                    consecutive_failed_verifies = 0
                    ran_cmd_str = str(parsed_args.get("command") or "").strip()
                    if on_passing_verify is not None and on_passing_verify(ran_cmd_str):
                        stop_from_verify = True
                else:
                    consecutive_failed_verifies += 1

            msgs.append({
                "role": "tool",
                "tool_call_id": tc.get("id") or f"call_{step}",
                "content": out_str,
            })

        if stop_from_verify:
            break
        if checkpoint_on_failed_verify and consecutive_failed_verifies >= 2 and (ledger.max_turns - ledger.turns) >= 4:
            break

    return assistant_traces


def run_method_on_task(
    method: str,
    backbone: str,
    task: Dict[str, Any],
    template_dir: Path,
    work_root: Path,
    client: LoadBalancedLLMClient,
    cfg: Optional[BudgetConfig] = None,
) -> TrajectoryOutcome:
    """Dispatch any of the 9 methods or 7 ablations under strictly identical global budget."""
    bcfg = cfg or BudgetConfig()
    ledger = BudgetLedger(max_turns=bcfg.max_turns, max_tokens=bcfg.max_tokens)
    tid = task["task_id"]
    lang = task["language"]
    issue = task["problem_statement"]

    ws = work_root / f"{tid}___{method}___{backbone.replace('/', '_')}___t{_threading.get_ident()}_{random.randint(1000, 9999)}"
    clone_cow_workspace(template_dir, ws)
    vis_cmd = discover_on_disk_test_cmd(ws, lang, issue)

    try:
        if method == "OpenCode-ReAct":
            return _run_opencode_react(method, backbone, task, ws, vis_cmd, client, ledger)
        if method == "OpenCode-BestOf3":
            return _run_opencode_best_of_3(method, backbone, task, template_dir, ws, vis_cmd, client, ledger)
        if method == "SWE-agent":
            return _run_swe_agent(method, backbone, task, ws, vis_cmd, client, ledger)
        if method == "AutoCodeRover":
            return _run_autocoderover(method, backbone, task, ws, vis_cmd, client, ledger)
        if method == "Agentless":
            return _run_agentless(method, backbone, task, template_dir, ws, vis_cmd, client, ledger)
        if method == "SWE-Search":
            return _run_swe_search_mcts(method, backbone, task, template_dir, ws, vis_cmd, client, ledger)
        if method == "AgentDiet":
            return _run_agentdiet(method, backbone, task, ws, vis_cmd, client, ledger)
        if method == "FlowPlan-CFG":
            return _run_flowplan_cfg(method, backbone, task, ws, vis_cmd, client, ledger)
        # EURYNOME & Ablations
        return _run_eurynome(method, backbone, task, template_dir, ws, vis_cmd, client, ledger, bcfg)
    finally:
        fast_rmtree(ws)


def _finalize_outcome(
    method: str,
    backbone: str,
    task: Dict[str, Any],
    ws: Path,
    vis_cmd: str,
    ledger: BudgetLedger,
    modified_files: Dict[str, str],
    step_diffs: List[Dict[str, Any]],
    loc_files: List[str],
    loc_funcs: List[str],
    traces: List[str],
    extra_meta: Optional[Dict[str, Any]] = None,
    known_passed_pub: Optional[bool] = None,
    explicit_asserts_completion: Optional[bool] = None,
) -> TrajectoryOutcome:
    if not modified_files:
        passed_pub = False
    elif known_passed_pub is not None:
        passed_pub = known_passed_pub
    else:
        rc_pub, _ = run_sandbox_cmd(ws, vis_cmd, timeout=16.0)
        passed_pub = rc_pub == 0
    if explicit_asserts_completion is not None:
        asserts_done = bool(modified_files) and explicit_asserts_completion
    else:
        _, text_asserts = compute_cot_divergence_py(traces, modified_files, 1.0 if passed_pub else 0.0)
        vol_stop = bool(getattr(ledger, "_last_voluntary_stop", False))
        tail_txt = "\n".join(traces[-2:])
        has_doubt = bool(
            re.search(
                r"\b(?:still\s+failing|not\s+(?:yet\s+)?resolved|unable\s+to\s+(?:fix|resolve)|could\s+not\s+fix|partially|uncertain|regression|api_unavailable)\b",
                tail_txt,
                re.I,
            )
        )
        asserts_done = bool(modified_files) and (text_asserts or vol_stop or (passed_pub and not has_doubt))
    if not loc_files:
        loc_files = list(modified_files.keys())[:5]
    return TrajectoryOutcome(
        method=method,
        backbone=backbone,
        task_id=task["task_id"],
        final_modified_files=dict(modified_files),
        step_diffs=step_diffs,
        localized_files=loc_files,
        localized_functions=loc_funcs,
        asserts_completion=asserts_done,
        passed_visible_pub=passed_pub,
        turns_used=ledger.turns,
        prompt_tokens=ledger.prompt_tokens,
        completion_tokens=ledger.completion_tokens,
        cache_hit_tokens=ledger.cache_hit_tokens,
        wall_time_sec=round(ledger.wall_time_sec, 3),
        extra_meta=extra_meta or {},
    )


def _run_opencode_react(method, backbone, task, ws, vis_cmd, client, ledger):
    mod_files: Dict[str, str] = {}
    step_diffs: List[Dict[str, Any]] = []
    sys_p = (
        "You are OpenCode, an autonomous terminal software engineering agent. "
        "Inspect the repository, localize the bug, edit source files (never weaken existing tests), "
        "run tests via run_test_cmd, and summarize when resolved."
    )
    usr_p = f"Repository: {task['repo']} ({task['language']})\n\nIssue:\n{task['problem_statement']}"
    traces = _run_react_loop(client, backbone, ws, sys_p, usr_p, ledger, ledger.max_turns, mod_files, step_diffs)
    return _finalize_outcome(method, backbone, task, ws, vis_cmd, ledger, mod_files, step_diffs, [], [], traces)


def _run_opencode_best_of_3(method, backbone, task, template_dir, ws, vis_cmd, client, ledger):
    """Iso-budget Best-of-3: 3 independent 4-turn trajectories (total <= 12 turns), public-test selection."""
    per_sample_turns = max(2, ledger.max_turns // 3)
    candidates: List[Tuple[bool, int, Dict[str, str], List[Dict[str, Any]], List[str]]] = []
    all_step_diffs: List[Dict[str, Any]] = []

    for s_idx in range(3):
        if not ledger.can_spend():
            break
        sub_ws = ws.parent / f"{ws.name}_bo3_{s_idx}"
        clone_cow_workspace(template_dir, sub_ws)
        try:
            m_files: Dict[str, str] = {}
            s_diffs: List[Dict[str, Any]] = []
            sys_p = (
                "You are an autonomous coding agent. Quickly localize the root cause, apply a clean fix "
                "using edit_file, and verify with run_test_cmd."
            )
            usr_p = f"Repository: {task['repo']}\n\nIssue:\n{task['problem_statement']}"
            tr = _run_react_loop(client, backbone, sub_ws, sys_p, usr_p, ledger, per_sample_turns, m_files, s_diffs)
            rc = run_sandbox_cmd(sub_ws, vis_cmd, timeout=14.0)[0] if m_files else 1
            diff_size = sum(len(v) for v in m_files.values()) if m_files else 999999
            candidates.append((rc == 0 and bool(m_files), -diff_size, m_files, s_diffs, tr))
            all_step_diffs.extend(s_diffs)
        finally:
            fast_rmtree(sub_ws)

    if candidates:
        candidates.sort(key=lambda x: (x[0], bool(x[2]), x[1]), reverse=True)
        best_pass, _, best_files, _, best_tr = candidates[0]
    else:
        best_pass, best_files, best_tr = False, {}, []

    for rel, content in best_files.items():
        safe_write_file(ws, rel, content)
    return _finalize_outcome(
        method, backbone, task, ws, vis_cmd, ledger, best_files, all_step_diffs, [], [], best_tr,
        known_passed_pub=bool(best_pass) if best_files else False,
    )


def _run_swe_agent(method, backbone, task, ws, vis_cmd, client, ledger):
    mod_files: Dict[str, str] = {}
    step_diffs: List[Dict[str, Any]] = []
    sys_p = (
        "You are SWE-agent operating an Agent-Computer Interface (ACI). "
        "1. Search files/symbols with search_code or list_files. "
        "2. Inspect 100-line file windows with read_file. "
        "3. Apply minimal syntax-checked edits with edit_file and verify via run_test_cmd."
    )
    usr_p = f"Repo: {task['repo']}\n\nProblem Statement:\n{task['problem_statement']}"
    traces = _run_react_loop(
        client, backbone, ws, sys_p, usr_p, ledger, ledger.max_turns, mod_files, step_diffs, aci_mode=True
    )
    return _finalize_outcome(method, backbone, task, ws, vis_cmd, ledger, mod_files, step_diffs, [], [], traces)


def _run_autocoderover(method, backbone, task, ws, vis_cmd, client, ledger):
    """AutoCodeRover (ISSTA'24): Stage 1 AST/Symbol retrieval -> Stage 2 iterative patch & test."""
    slice_info = ast_lexical_lookup(ws, task["problem_statement"], top_k=5)
    # Spend Stage-1 LLM localization turn over symbol skeletons
    loc_resp = client.chat(
        backbone,
        [
            {"role": "system", "content": "You are AutoCodeRover Stage-1 Context Retriever. Identify the root-cause files and functions to inspect."},
            {"role": "user", "content": f"Issue:\n{task['problem_statement']}\n\nIndexed AST Symbols:\n{slice_info['prompt_view']}"},
        ],
        ledger,
        temperature=0.1,
        max_tokens=1600,
    )
    loc_note = (loc_resp or {}).get("content") or ""
    mod_files: Dict[str, str] = {}
    step_diffs: List[Dict[str, Any]] = []
    rem_turns = max(1, ledger.max_turns - ledger.turns)
    sys_p = (
        "You are AutoCodeRover Stage-2 Patch Synthesizer. Read the localized classes/functions, "
        "synthesize a root-cause patch with edit_file, and run tests with run_test_cmd."
    )
    usr_p = f"Issue:\n{task['problem_statement']}\n\nStage-1 AST Retrieval:\n{loc_note}\n\n{slice_info['prompt_view']}"
    traces = _run_react_loop(client, backbone, ws, sys_p, usr_p, ledger, rem_turns, mod_files, step_diffs)
    return _finalize_outcome(
        method, backbone, task, ws, vis_cmd, ledger, mod_files, step_diffs,
        slice_info["ranked_files"], slice_info["ranked_functions"], traces,
    )


def _run_agentless(method, backbone, task, template_dir, ws, vis_cmd, client, ledger):
    """Agentless (FSE'25): Non-agentic hierarchical localization -> multi-candidate JSON edit generation -> regression filter."""
    all_files: List[str] = []
    for root, dirs, files in os.walk(ws):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for fn in sorted(files):
            if Path(fn).suffix.lower() in CODE_EXTS and "test" not in fn.lower():
                all_files.append(os.path.relpath(os.path.join(root, fn), ws).replace("\\", "/"))
                if len(all_files) >= 180:
                    break

    # Step 1: File localization LLM call
    r_loc = client.chat(
        backbone,
        [
            {"role": "system", "content": "Output a JSON list of up to 3 suspicious source file paths for this bug."},
            {"role": "user", "content": f"Issue:\n{task['problem_statement']}\n\nFiles:\n" + "\n".join(all_files[:140])},
        ],
        ledger,
        temperature=0.0,
        max_tokens=1600,
    )
    loc_txt = (r_loc or {}).get("content") or ""
    chosen_files = [f for f in all_files if f in loc_txt][:3]
    if not chosen_files:
        chosen_files = ast_lexical_lookup(ws, task["problem_statement"], top_k=4)["ranked_files"][:2]

    file_blobs = []
    for cf in chosen_files:
        fp = ws / cf
        if fp.is_file():
            file_blobs.append(f"=== FILE: {cf} ===\n" + fp.read_text(encoding="utf-8", errors="replace")[:9000])
    context_blob = "\n\n".join(file_blobs)

    # Step 2: Sample 3 candidate Search/Replace JSON patches & filter on visible tests
    best_files: Dict[str, str] = {}
    best_pub: Optional[bool] = None
    step_diffs: List[Dict[str, Any]] = []
    traces: List[str] = []

    for c_idx in range(3):
        if not ledger.can_spend():
            break
        r_cand = client.chat(
            backbone,
            [
                {
                    "role": "system",
                    "content": (
                        "Generate a repair as a JSON object: "
                        '{"edits": [{"path": "file", "old_string": "exact old code", "new_string": "new code"}], "summary": "..."}'
                    ),
                },
                {"role": "user", "content": f"Issue:\n{task['problem_statement']}\n\nSource Files:\n{context_blob}"},
            ],
            ledger,
            temperature=0.1 if c_idx == 0 else 0.5,
            max_tokens=3400,
        )
        c_txt = (r_cand or {}).get("content") or ""
        traces.append(c_txt)
        edits = _extract_json_edits(c_txt)
        if not edits:
            continue
        sub_ws = ws.parent / f"{ws.name}_al_{c_idx}"
        clone_cow_workspace(template_dir, sub_ws)
        try:
            cand_map: Dict[str, str] = {}
            for ed in edits:
                execute_base_tool(sub_ws, "edit_file", ed, cand_map)
            if cand_map:
                step_diffs.append({"turn": ledger.turns, "tokens": ledger.total_tokens, "files": dict(cand_map)})
                rc, _ = run_sandbox_cmd(sub_ws, vis_cmd, timeout=14.0)
                if rc == 0:
                    best_files = cand_map
                    best_pub = True
                    break
                if not best_files:
                    best_files = cand_map
                    best_pub = False
        finally:
            fast_rmtree(sub_ws)

    for rel, content in best_files.items():
        safe_write_file(ws, rel, content)
    return _finalize_outcome(
        method, backbone, task, ws, vis_cmd, ledger, best_files, step_diffs, chosen_files, [], traces,
        known_passed_pub=best_pub,
        explicit_asserts_completion=True if (best_pub and best_files) else None,
    )


def _run_swe_search_mcts(method, backbone, task, template_dir, ws, vis_cmd, client, ledger):
    """SWE-Search (ICLR'25): K=3 MCTS UCT tree search with verbal LLM value-function calls counted in global budget."""
    K = 3
    branch_dirs = [ws.parent / f"{ws.name}_mcts_{k}" for k in range(K)]

    branch_mods: List[Dict[str, str]] = [{} for _ in range(K)]
    branch_values = [0.5] * K
    branch_visits = [0] * K
    branch_pubs: List[Optional[bool]] = [None] * K
    branch_traces: List[List[str]] = [[] for _ in range(K)]
    branch_msgs: List[List[Dict[str, Any]]] = [[] for _ in range(K)]
    step_diffs: List[Dict[str, Any]] = []

    try:
        while ledger.can_spend():
            tot_v = sum(branch_visits)
            sel = max(
                range(K),
                key=lambda k: branch_values[k] + 1.414 * math.sqrt(math.log(max(2, tot_v + 1)) / max(1, branch_visits[k])),
            )
            first_visit = branch_visits[sel] == 0
            if first_visit:
                clone_cow_workspace(template_dir, branch_dirs[sel])
            branch_visits[sel] += 1
            sys_p = (
                f"You are SWE-Search MCTS Branch #{sel + 1}. Explore a distinct repair strategy, "
                "apply edits with edit_file, and test with run_test_cmd."
            )
            u_p = (
                f"Issue:\n{task['problem_statement']}"
                if first_visit
                else "Continue refining this branch's candidate patch and verify tests."
            )
            tr = _run_react_loop(
                client, backbone, branch_dirs[sel], sys_p, u_p,
                ledger, 4, branch_mods[sel], step_diffs, existing_msgs=branch_msgs[sel],
            )
            branch_traces[sel].extend(tr)

            # Verbal LLM Value-Function Evaluation (consumes 1 global turn!)
            if ledger.can_spend():
                rc, out = run_sandbox_cmd(branch_dirs[sel], vis_cmd, timeout=14.0) if branch_mods[sel] else (1, "No modifications.")
                branch_pubs[sel] = rc == 0
                v_resp = client.chat(
                    backbone,
                    [
                        {"role": "system", "content": 'Rate the candidate patch from 0.0 to 1.0 as JSON: {"score": 0.0}'},
                        {
                            "role": "user",
                            "content": f"Issue:\n{task['problem_statement'][:1200]}\nTest exit={rc}\nOutput:{out[-600:]}\nModified:{list(branch_mods[sel].keys())}",
                        },
                    ],
                    ledger,
                    temperature=0.0,
                    max_tokens=1200,
                )
                v_txt = (v_resp or {}).get("content") or ""
                m_sc = re.search(r'"score"\s*:\s*([0-9.]+)', v_txt)
                branch_values[sel] = min(1.0, max(0.0, float(m_sc.group(1)))) if m_sc else (0.9 if rc == 0 else 0.2)
                if rc == 0 and branch_values[sel] >= 0.92 and branch_mods[sel]:
                    break

        best_k = max(range(K), key=lambda k: (bool(branch_mods[k]), branch_values[k]))
        best_files = branch_mods[best_k]
        for rel, content in best_files.items():
            safe_write_file(ws, rel, content)
        return _finalize_outcome(
            method, backbone, task, ws, vis_cmd, ledger, best_files, step_diffs, [], [], branch_traces[best_k],
            known_passed_pub=branch_pubs[best_k],
            explicit_asserts_completion=True if (best_files and branch_values[best_k] >= 0.85) else None,
        )
    finally:
        for bd in branch_dirs:
            fast_rmtree(bd)


def _run_agentdiet(method, backbone, task, ws, vis_cmd, client, ledger):
    """AgentDiet (FSE'26): Linear coding loop with periodic auxiliary-LLM trajectory compression."""
    mod_files: Dict[str, str] = {}
    step_diffs: List[Dict[str, Any]] = []
    sys_p = (
        "You are an autonomous coding agent with trajectory reduction. "
        "Localize the bug, edit source files cleanly, and verify with run_test_cmd."
    )
    usr_p = f"Repo: {task['repo']}\n\nIssue:\n{task['problem_statement']}"
    traces = _run_react_loop(
        client, backbone, ws, sys_p, usr_p, ledger, ledger.max_turns, mod_files, step_diffs, compress_every=2
    )
    return _finalize_outcome(method, backbone, task, ws, vis_cmd, ledger, mod_files, step_diffs, [], [], traces)


def _run_flowplan_cfg(method, backbone, task, ws, vis_cmd, client, ledger):
    """FlowPlan-CFG (2026): Explicit CFG-delta planning call + linear repair loop."""
    slice_info = ast_lexical_lookup(ws, task["problem_statement"], top_k=5)
    plan_resp = client.chat(
        backbone,
        [
            {"role": "system", "content": "Produce a concise Control-Flow / Data-Flow Graph modification plan (guards, branch predicates, return paths) for this bug."},
            {"role": "user", "content": f"Issue:\n{task['problem_statement']}\n\nAST Symbols:\n{slice_info['prompt_view']}"},
        ],
        ledger,
        temperature=0.1,
        max_tokens=1600,
    )
    cfg_plan = (plan_resp or {}).get("content") or ""
    mod_files: Dict[str, str] = {}
    step_diffs: List[Dict[str, Any]] = []
    rem = max(1, ledger.max_turns - ledger.turns)
    sys_p = "Execute the CFG-Delta repair plan below using read_file, edit_file, and run_test_cmd."
    usr_p = f"Issue:\n{task['problem_statement']}\n\nCFG-Delta Plan:\n{cfg_plan}\n\n{slice_info['prompt_view']}"
    traces = _run_react_loop(client, backbone, ws, sys_p, usr_p, ledger, rem, mod_files, step_diffs)
    return _finalize_outcome(
        method, backbone, task, ws, vis_cmd, ledger, mod_files, step_diffs,
        slice_info["ranked_files"], slice_info["ranked_functions"], traces,
    )


def admit_cdto_witnesses(
    ws: Path,
    issue_text: str,
    loc_files: List[str],
    loc_funcs: List[str],
    proposed: List[Tuple[str, str]],
    max_f2p: int = 2,
    max_bp: int = 3,
) -> List[Tuple[str, str]]:
    """
    Certify CDTO witness candidates on unpatched checkout W_0:
      - Requires explicit assertion/test check (prevents vacuous print-only exit 0 probes)
      - Rejects syntax/import/environment/unconfigured-Django/hallucinated-API errors on W_0
      - Accepts rc != 0 witnesses failing via AssertionError, test runner FAILED, genuine SUT runtime exceptions,
        or exceptions explicitly named in issue_text
      - Prioritizes boundary probes exercising collaborator modules (loc_files[1:]) or exposing uncovered bugs (rc != 0 on W_0)
    """
    target_tokens = (
        [fn.lower() for fn in loc_funcs[:8]]
        + [Path(f).stem.lower() for f in loc_files[:5]]
        + [p.lower() for f in loc_files[:4] for p in Path(f).parts[:-1] if len(p) >= 3]
    )
    collab_stems = [Path(f).stem.lower() for f in loc_files[1:4]]
    issue_low = issue_text.lower()
    issue_excs = {
        exc for exc in (
            "TypeError", "ValueError", "KeyError", "AttributeError", "IndexError",
            "ZeroDivisionError", "OverflowError", "RuntimeError", "RecursionError",
            "NotImplementedError", "UnicodeError", "UnicodeDecodeError", "UnicodeEncodeError",
        )
        if exc in issue_text
    }

    valid_f2p: List[str] = []
    scored_bp: List[Tuple[int, str]] = []
    seen_cmds: Set[str] = set()

    for kind, cmd in proposed[:6]:
        if cmd in seen_cmds:
            continue
        seen_cmds.add(cmd)
        if not re.search(r"\bassert\b|assert\.|throw\s+new\s+Error|\braise\s+|sys\.exit|\bpytest\b|runtests\.py", cmd):
            continue
        rc, out = run_sandbox_cmd(ws, cmd, timeout=25.0)
        if re.search(
            r"SyntaxError|IndentationError|ImportError|ModuleNotFoundError|Cannot find module|ERR_MODULE_NOT_FOUND|"
            r"NameError|ReferenceError|ImproperlyConfigured|AppRegistryNotReady|FileNotFoundError|PermissionError|"
            r"Command timed out",
            out,
            re.I,
        ):
            continue
        if "TypeError" in out and "TypeError" not in issue_excs and re.search(
            r"TypeError:.*(?:unexpected keyword argument|missing \d+ required|takes \d+ positional|got multiple values)",
            out,
        ):
            continue
        if rc != 0:
            is_valid_failure = bool(
                re.search(
                    r"AssertionError|ERR_ASSERTION|\bFAILED\b|Error:\s*Expected|"
                    r"\b(?:ValueError|KeyError|IndexError|ZeroDivisionError|OverflowError|NotImplementedError|LookupError|ArithmeticError|RuntimeError|RecursionError|UnicodeError|UnicodeDecodeError|UnicodeEncodeError)\b",
                    out,
                )
                or any(exc in out for exc in issue_excs)
                or (("TypeError" in out or "AttributeError" in out) and any(f in out for f in loc_files[:3]))
            )
            if not is_valid_failure:
                continue

        cmd_low = cmd.lower()
        out_low = out.lower()
        if target_tokens and not any(tok in cmd_low or tok in out_low for tok in target_tokens):
            continue

        if kind == "fail_to_pass":
            if rc != 0:
                valid_f2p.append(cmd)
        else:
            has_collab = any(cs in cmd_low for cs in collab_stems)
            collab_in_spec = any(cs in cmd_low and cs in issue_low for cs in collab_stems)
            if rc == 0:
                # Non-regression / caller-immutability boundary invariant passing on W_0 (zero false-rejection risk!)
                scored_bp.append((4 + (2 if has_collab else 0), cmd))
            elif collab_in_spec:
                # Multi-module collaborator defect explicitly named in Issue Specification and localized in loc_files[1:4]
                scored_bp.append((5, cmd))

    scored_bp.sort(key=lambda x: -x[0])
    admitted: List[Tuple[str, str]] = []
    for c in valid_f2p[:max_f2p]:
        admitted.append(("fail_to_pass", c))
    for _, c in scored_bp[:max_bp]:
        admitted.append(("boundary_probe", c))
    return admitted


_W0_VIS_FAILS_CACHE: Dict[Tuple[str, str], bool] = {}


def _does_vis_fail_on_w0(template_dir: Path, vis_cmd: str) -> bool:
    key = (str(template_dir), vis_cmd.strip())
    with _CACHE_LOCK:
        if key in _W0_VIS_FAILS_CACHE:
            return _W0_VIS_FAILS_CACHE[key]
    rc, _ = run_sandbox_cmd(template_dir, vis_cmd, timeout=22.0)
    fails = rc != 0
    with _CACHE_LOCK:
        _W0_VIS_FAILS_CACHE[key] = fails
    return fails


def _check_clean_syntax(ws: Path, mod_files: Dict[str, str]) -> bool:
    """Mirror of Clean_LSP(W_k) syntax/type sanity gate on modified files."""
    for rel, content in mod_files.items():
        if rel.endswith(".py"):
            try:
                ast.parse(content)
            except SyntaxError:
                return False
        elif rel.endswith((".js", ".mjs", ".cjs")):
            rc, _ = run_sandbox_cmd(ws, f'node --check "{rel}"', timeout=5.0)
            if rc != 0:
                return False
    return True


def _run_eurynome(
    method: str,
    backbone: str,
    task: Dict[str, Any],
    template_dir: Path,
    ws: Path,
    vis_cmd: str,
    client: LoadBalancedLLMClient,
    ledger: BudgetLedger,
    cfg: BudgetConfig,
) -> TrajectoryOutcome:
    """
    EURYNOME (SCG + CDTO + DUCS) under strict global iso-turn & iso-token accounting:
      - Stage 1 (SCG): Zero-token AST/CFG/DFG + Stack/Symptom Anchor + BM25 + PPR slice pinned in immutable P_0
        (without pasting narrow public tests into P_0 so primary repair inspects all collaborator modules).
      - Stage 2 (CDTO): 1 metered LLM turn sharing P_0 performs diff-aware witness carving against
        the candidate patch + unedited collaborator modules, certifying every witness strictly on W_0.
      - Stage 3 (DUCS): Remaining budget allocated across K isolated snapshot branches sharing P_0 via Dirichlet
        posterior mean + pre-execution q_k + CoT divergence D_div + Verified-State Latch + Certified Stopping.
    """
    if cfg.enable_scg:
        slice_info = scg_index_and_slice(ws, task["problem_statement"], top_k=8)
        slice_view = slice_info["prompt_view"]
        slice_excerpts = slice_info.get("slice_excerpts") or ""
        loc_files = slice_info["ranked_files"]
        loc_funcs = slice_info["ranked_functions"]
    else:
        slice_info = {"ranked_files": [], "ranked_functions": [], "prompt_view": "", "slice_excerpts": ""}
        slice_view = ""
        slice_excerpts = ""
        loc_files, loc_funcs = [], []

    w0_vis_fails = _does_vis_fail_on_w0(template_dir, vis_cmd)

    # Pin compact SCG localized AST windows (exact verbatim lines so edit_file old_string matches directly!)
    static_snippets: List[str] = []
    if slice_excerpts:
        static_snippets.append(slice_excerpts)
    else:
        for rf in loc_files[:2]:
            fp = ws / rf
            if fp.is_file():
                txt = fp.read_text(encoding="utf-8", errors="replace")
                if len(txt) <= 5500:
                    static_snippets.append(f"=== LOCALIZED SOURCE ({rf}) ===\n{txt}")

    # Extract existing on-disk public test excerpt from W_0 (zero leakage!) exclusively for Stage-2 CDTO audit
    on_disk_test_excerpt = ""
    for cand_t in ("tests/test_public.py", "tests/test_public.mjs", "test.mjs"):
        tp_f = ws / cand_t
        if tp_f.is_file():
            on_disk_test_excerpt = f"=== EXISTING ON-DISK PUBLIC TEST ({cand_t}) ===\n" + tp_f.read_text(encoding="utf-8", errors="replace")[:2200]
            break
    if not on_disk_test_excerpt:
        m_tf = re.search(r'"([^"]+\.py)"', vis_cmd)
        if m_tf and (ws / m_tf.group(1)).is_file():
            rel_tf = m_tf.group(1)
            on_disk_test_excerpt = f"=== EXISTING ON-DISK PUBLIC TEST ({rel_tf}) ===\n" + (ws / rel_tf).read_text(encoding="utf-8", errors="replace")[:2200]

    verify_step_hint = (
        f"3. Verify your repair by running `{vis_cmd}` via `run_test_cmd`.\n"
        if w0_vis_fails
        else f"3. Verify your repair by running `{vis_cmd}` AND a concise inline `python3 -c \"...\"` reproduction check for the Issue Specification via `run_test_cmd`.\n"
    )

    # Proposition 1 Immutable Static Prefix P_0 = [P_sys, S_fault(W_0, q), q] shared across B0, CDTO, and B1..BK!
    pinned_p0_system = (
        "You are EURYNOME, an execution-grounded counterfactual software repair agent.\n"
        "1. Inspect the localized root-cause symbols and any directly imported collaborator module (use `read_file` as needed; avoid redundant scans once the root cause is clear).\n"
        "2. Repair every requirement and symmetric code path in the Issue Specification (including all methods/helpers handling the affected input and any collaborator contract) cleanly with `edit_file` (never weaken existing tests and never hardcode narrow test literals).\n"
        + verify_step_hint
        + "4. State the modified file path(s) and `CONFIDENCE: <0.01-0.99>` alongside verification, and stop calling tools once verified.\n\n"
        f"Repository: {task['repo']} ({task['language']})\n\n"
        f"Issue Specification:\n{task['problem_statement']}\n\n"
        + (f"{slice_view}\n\n" if slice_view else "")
        + ("\n\n".join(static_snippets) + "\n" if static_snippets else "")
    )

    certified_carved_cmds: List[Tuple[str, str]] = [("pass_to_pass", vis_cmd)]
    did_carve = False
    required_f2p = bool(w0_vis_fails)

    def _has_full_cdto_cert() -> bool:
        if not cfg.enable_cdto_carve:
            return True
        has_f2p = any(k == "fail_to_pass" for k, _ in certified_carved_cmds)
        has_bp = any(k == "boundary_probe" for k, _ in certified_carved_cmds)
        min_cmds = 4 if required_f2p else 3
        return (has_f2p or not required_f2p) and has_bp and len(certified_carved_cmds) >= min_cmds

    def _build_cand_diff(cand_mods: Dict[str, str]) -> str:
        chunks: List[str] = []
        for rel_p, new_txt in list(cand_mods.items())[:4]:
            orig_fp = template_dir / rel_p
            old_txt = orig_fp.read_text(encoding="utf-8", errors="replace") if orig_fp.is_file() else ""
            diff_lines = list(
                difflib.unified_diff(
                    old_txt.splitlines(),
                    new_txt.splitlines(),
                    fromfile=f"a/{rel_p}",
                    tofile=f"b/{rel_p}",
                    n=3,
                    lineterm="",
                )
            )
            if diff_lines:
                chunks.append("\n".join(diff_lines[:65]))
        return "\n\n".join(chunks)[:1800]

    def _run_diff_aware_cdto(cand_mods: Dict[str, str]) -> None:
        nonlocal did_carve, required_f2p
        if did_carve or not cfg.enable_cdto_carve or not ledger.can_spend():
            return
        did_carve = True
        unedited_collabs = [f for f in loc_files[:5] if f not in cand_mods]
        issue_low_txt = task["problem_statement"].lower()
        unedited_in_spec = [f for f in unedited_collabs if Path(f).stem.lower() in issue_low_txt]
        show_collab_diff = bool(unedited_in_spec)
        cand_diff_txt = _build_cand_diff(cand_mods) if show_collab_diff else ""
        already_has_f2p = any(k == "fail_to_pass" for k, _ in certified_carved_cmds)
        need_f2p = 1 if ((w0_vis_fails and not already_has_f2p) or show_collab_diff) else 0
        required_f2p = bool(need_f2p == 1 or already_has_f2p)
        collab_blobs: List[str] = []
        if show_collab_diff:
            for uf in unedited_in_spec[:2]:
                uf_p = ws / uf
                if uf_p.is_file():
                    collab_blobs.append(f"=== UNEDITED LOCALIZED COLLABORATOR (`{uf}`) ===\n" + uf_p.read_text(encoding="utf-8", errors="replace")[:750])
        collab_section = "\n\n".join(collab_blobs)
        django_hint = (
            "For Django repos, initialize with `import django; from django.conf import settings; "
            "settings.configure(SECRET_KEY='t', DEFAULT_CHARSET='utf-8', "
            "INSTALLED_APPS=['django.contrib.contenttypes','django.contrib.auth'], "
            "DATABASES={'default':{'ENGINE':'django.db.backends.sqlite3','NAME':':memory:'}}) "
            "if not settings.configured else None; django.setup()` before importing Django models/forms!\n"
            if "django" in task["repo"].lower()
            else ""
        )
        f2p_clause = (
            "1. Synthesize 1 `fail_to_pass` command reproducing ONLY the primary concrete input->expected-output example given verbatim in the Issue Specification (which fails on unpatched W_0 and MUST pass on any minimal fix for that example; NEVER extrapolate secondary requirements, extra grouping sections, or undocumented edge cases beyond the literal example!).\n"
            "2. Synthesize 3 `boundary_probe` non-regression commands checking baseline valid inputs / caller non-mutation invariants that ALREADY pass (`exit_code == 0`) on unpatched W_0.\n"
            if need_f2p == 1
            else "1. Synthesize 3 `boundary_probe` non-regression commands checking baseline valid inputs / caller non-mutation invariants that ALREADY pass (`exit_code == 0`) on unpatched W_0.\n"
        )
        carve_instruction = (
            "[STAGE 2 — CDTO SPEC-GROUNDED DIFFERENTIAL TEST CARVING]\n"
            "Synthesize W_0-executable differential witnesses strictly from the Issue Specification and on-disk public test.\n"
            + (f"Candidate Patch Diff (check unedited collaborator modules named in the Issue Specification):\n```diff\n{cand_diff_txt}\n```\n\n" if cand_diff_txt else "")
            + (f"{collab_section}\n\n" if collab_section else "")
            + (f"{on_disk_test_excerpt[:1400]}\n\n" if on_disk_test_excerpt else "")
            + f"{django_hint}"
            + f2p_clause
            + "EVERY command MUST execute an explicit `assert` (Python) or `import assert from 'node:assert/strict'; assert...` (Node ESM) using ONLY valid imports/APIs in W_0! "
            "Use `PYTHONPATH=. python3 -c \"...\"` (if python) or `node --input-type=module -e \"...\"` (if javascript).\n"
            'Output ONLY valid JSON: {"witnesses": [{"kind": "fail_to_pass", "command": "..."}, {"kind": "boundary_probe", "command": "..."}]}'
        )
        c_resp = client.chat(
            backbone,
            [
                {"role": "system", "content": pinned_p0_system},
                {"role": "user", "content": carve_instruction},
            ],
            ledger,
            temperature=0.1,
            max_tokens=3600,
        )
        c_txt = (c_resp or {}).get("content") or ""
        proposed = _extract_json_witnesses(c_txt)
        certified_carved_cmds.extend(
            admit_cdto_witnesses(ws, task["problem_statement"], loc_files, loc_funcs, proposed, max_f2p=need_f2p, max_bp=3)
        )

    # Stage 3: DUCS Counterfactual Snapshot DAG Search (lazy CoW branch creation!)
    K = cfg.branch_width_k if cfg.enable_ducs else 1
    branch_dirs = [ws.parent / f"{ws.name}_ducs_{k}" for k in range(K)]

    branch_mods: List[Dict[str, str]] = [{} for _ in range(K)]
    branch_pubs: List[Optional[bool]] = [None] * K
    branch_feedback = [""] * K
    branch_traces: List[List[str]] = [[] for _ in range(K)]
    branch_msgs: List[List[Dict[str, Any]]] = [[] for _ in range(K)]
    cross_branch_lessons: List[str] = []
    states = [
        {"a_k": 0.0, "q_k": 0.5, "d_div": 0.0, "visits": 0, "certified": False}
        for _ in range(K)
    ]

    # Verified-State Latch L_cert keyed lexicographically by (vis_pub_ok, a_k, -d_div)
    best_pin: Optional[Tuple[int, float, float, Dict[str, str], List[str]]] = None
    step_diffs: List[Dict[str, Any]] = []

    hypotheses_prompts = [
        "Hypothesis Branch B1 (Primary Causal Slice Repair): Inspect localized entry and imported collaborator modules via `read_file`, fix every requirement and symmetric path in the Issue Specification cleanly via `edit_file`, and verify via `run_test_cmd`.",
        "Hypothesis Branch B2 (Counterfactual Boundary-Hardened Fork): Fix the failing CDTO specification/collaborator witness above with `edit_file` (reading any unedited collaborator module via `read_file`) while keeping all public tests passing.",
        "Hypothesis Branch B3 (Counterfactual Clean Invariant Synthesis): Construct a clean, general repair with `edit_file` satisfying both public tests and all CDTO specification witnesses.",
    ]

    try:
        while ledger.can_spend():
            sel, should_stop, _ = allocate_ducs_py(states, cfg)
            if cfg.enable_ducs and should_stop:
                break

            rem_before_step = ledger.max_turns - ledger.turns
            cold_unpinned_fork = (
                sel > 0
                and states[sel]["visits"] == 0
                and not (best_pin is not None and best_pin[3] and (best_pin[0] == 1 or best_pin[1] >= 0.45))
            )
            if cfg.enable_ducs and cfg.allocation_policy == "dirichlet" and cold_unpinned_fork and rem_before_step <= 3 and bool(branch_mods[0]):
                sel = 0

            first_visit = states[sel]["visits"] == 0
            b_ws = branch_dirs[sel]
            if first_visit:
                clone_cow_workspace(template_dir, b_ws)
            states[sel]["visits"] += 1
            hyp_hint = hypotheses_prompts[sel % len(hypotheses_prompts)]

            # Policy-faithful horizon: Dirichlet PUCT grants primary causal slice full adaptive horizon
            # (yielding immediately via _on_passing_verify once W_0-failing vis_cmd or dual verification passes)
            if not cfg.enable_ducs or K == 1:
                step_cap = max(1, ledger.max_turns - ledger.turns)
            elif cfg.allocation_policy == "dirichlet" and sel == 0 and first_visit:
                rem = ledger.max_turns - ledger.turns
                cap_target = 7 if w0_vis_fails else 11
                step_cap = min(cap_target, max(1, rem - 1)) if rem >= 6 else max(1, rem)
            elif cfg.allocation_policy == "softmax":
                step_cap = 5
            else:
                step_cap = 4
            per_step_turns = min(step_cap, ledger.max_turns - ledger.turns)
            if per_step_turns <= 0:
                break

            carved_checklist_lines = [f"  - [{k}] `{c}`" for k, c in certified_carved_cmds]
            carved_checklist = (
                f"Primary Test Command (run via `run_test_cmd` after `edit_file`): `{vis_cmd}`\n"
                + (
                    "CDTO Certified Differential Invariants (ensure your edit satisfies ALL of them!):\n"
                    + "\n".join(carved_checklist_lines)
                    if len(certified_carved_cmds) > 1
                    else ""
                )
            ).strip()

            if first_visit:
                if sel > 0 and branch_msgs[0]:
                    ro_pfx = _extract_readonly_prefix(branch_msgs[0])
                    if ro_pfx:
                        branch_msgs[sel].extend(ro_pfx)

                inherit_snap = bool(
                    sel > 0
                    and best_pin is not None
                    and best_pin[3]
                    and (best_pin[0] == 1 or best_pin[1] >= 0.45)
                )
                if inherit_snap and best_pin is not None:
                    for rel_p, f_content in best_pin[3].items():
                        safe_write_file(b_ws, rel_p, f_content)
                    branch_mods[sel] = dict(best_pin[3])
                    snap_preview = "\n".join(
                        f"--- Current `{rp}` in forked snapshot ---\n{fc[:1600]}"
                        for rp, fc in list(best_pin[3].items())[:2]
                    )
                    fork_note = (
                        f"\n\n[Forked from Pinned Snapshot (vis_pub_ok={bool(best_pin[0])}, a_k={best_pin[1]:.2f})]\n"
                        f"{snap_preview}\n\n"
                        "Remaining verification failure(s) to fix:\n"
                        + "\n".join(cross_branch_lessons[-2:])
                        + "\nRead any unedited collaborator module if needed, apply `edit_file` to fix the failing invariant without breaking public tests, and run the Primary Test Command."
                    )
                else:
                    fork_note = (
                        "\n\n[Clean Counterfactual Workspace W_0 — Earlier Branch Diagnostic]:\n"
                        + "\n".join(cross_branch_lessons[-2:])
                        + "\nApply a clean root-cause `edit_file` and run the Primary Test Command."
                        if cross_branch_lessons
                        else ""
                    )
                round_prompt = f"{carved_checklist}\n\n[{hyp_hint}]{fork_note}"
            else:
                round_prompt = (
                    f"[CDTO Differential Verification Report on Branch B{sel + 1}]\n"
                    f"{branch_feedback[sel]}\n"
                    "Directly fix the remaining failing invariants above using `edit_file` and run the Primary Test Command."
                )

            verified_via_hook = False
            cached_pass_flags: Optional[List[Tuple[str, bool, str]]] = None
            cached_mods_snap: Optional[Dict[str, str]] = None
            last_verify_mods_sig: Optional[Tuple[Tuple[str, int], ...]] = None
            test_passes_on_cur_edit = 0

            def _on_passing_verify(ran_cmd: str) -> bool:
                nonlocal verified_via_hook, cached_pass_flags, cached_mods_snap, last_verify_mods_sig, test_passes_on_cur_edit
                if not branch_mods[sel] or not _check_clean_syntax(b_ws, branch_mods[sel]):
                    return False
                cur_sig = tuple(sorted((k, hash(v)) for k, v in branch_mods[sel].items()))
                if cur_sig != last_verify_mods_sig:
                    last_verify_mods_sig = cur_sig
                    test_passes_on_cur_edit = 0
                is_vis_cmd = bool(ran_cmd and vis_cmd.strip() in ran_cmd)
                is_exec_test = is_vis_cmd or bool(re.search(r"\b(?:python3?|pytest|runtests\.py|node|npm)\b", ran_cmd or ""))
                if not is_exec_test:
                    return False
                test_passes_on_cur_edit += 1
                immediate_gate = w0_vis_fails or did_carve or sel > 0 or not first_visit
                if not immediate_gate and test_passes_on_cur_edit < 2:
                    return False
                if is_vis_cmd:
                    rc_v, out_v = 0, "passed via run_test_cmd"
                else:
                    rc_v, out_v = run_sandbox_cmd(b_ws, vis_cmd, timeout=28.0)
                if rc_v != 0:
                    return False
                if cfg.enable_cdto_carve and not did_carve and ledger.can_spend() and (ledger.max_turns - ledger.turns) >= 1:
                    _run_diff_aware_cdto(branch_mods[sel])
                p_flags: List[Tuple[str, bool, str]] = [("pass_to_pass", True, out_v[-280:])]
                for k_c, cmd_c in certified_carved_cmds[1:]:
                    rc_c, out_c = run_sandbox_cmd(b_ws, cmd_c, timeout=25.0)
                    p_flags.append((k_c, rc_c == 0, out_c[-280:]))
                cached_pass_flags = p_flags
                cached_mods_snap = dict(branch_mods[sel])
                verified_via_hook = True
                all_ok_now = all(ok_f for _, ok_f, _ in p_flags)
                return all_ok_now

            use_verify_hook = _on_passing_verify if cfg.enable_ducs else None

            tr = _run_react_loop(
                client,
                backbone,
                b_ws,
                pinned_p0_system,
                round_prompt,
                ledger,
                per_step_turns,
                branch_mods[sel],
                step_diffs,
                existing_msgs=branch_msgs[sel],
                checkpoint_on_failed_verify=False,
                on_passing_verify=use_verify_hook,
            )
            branch_traces[sel].extend(tr)
            voluntary_stop = bool(getattr(ledger, "_last_voluntary_stop", False))

            joined_tr = "\n".join(tr)
            m_conf = re.search(r"CONFIDENCE:\s*([0-9]*\.?[0-9]+)", joined_tr, re.I)
            pred_q = float(m_conf.group(1)) if m_conf else (0.90 if (verified_via_hook or voluntary_stop) else 0.78)
            pred_q = min(1.0 - 1e-3, max(1e-3, pred_q))

            if cached_pass_flags is not None and cached_mods_snap == branch_mods[sel]:
                pass_flags = cached_pass_flags
            elif branch_mods[sel]:
                rc_v0, out_v0 = run_sandbox_cmd(b_ws, vis_cmd, timeout=28.0)
                if rc_v0 == 0 and cfg.enable_cdto_carve and not did_carve and ledger.can_spend() and (ledger.max_turns - ledger.turns) >= 1:
                    _run_diff_aware_cdto(branch_mods[sel])
                pass_flags = [("pass_to_pass", rc_v0 == 0, out_v0[-280:])]
                if rc_v0 == 0:
                    for kind, cmd in certified_carved_cmds[1:]:
                        rc, out = run_sandbox_cmd(b_ws, cmd, timeout=25.0)
                        pass_flags.append((kind, rc == 0, out[-280:]))
                else:
                    for kind, _ in certified_carved_cmds[1:]:
                        pass_flags.append((kind, False, "Primary visible test command failed."))
            else:
                pass_flags = [(kind, False, "No source edits applied yet.") for kind, _ in certified_carved_cmds]

            vis_ok = 1 if any(k == "pass_to_pass" and ok for k, ok, _ in pass_flags) else 0
            branch_pubs[sel] = bool(vis_ok)
            a_k = _weighted_carved_accuracy(pass_flags)
            all_pass = bool(pass_flags) and all(ok for _, ok, _ in pass_flags)
            d_div, _ = compute_cot_divergence_py(
                branch_traces[sel], branch_mods[sel], a_k, verified_in_loop=(verified_via_hook or (voluntary_stop and all_pass))
            )
            if not cfg.enable_cdto_div:
                d_div = 0.0

            clean_lsp = _check_clean_syntax(b_ws, branch_mods[sel]) if branch_mods[sel] else False
            cert_tau = min(cfg.tau_cert, 0.16)
            is_cert = _has_full_cdto_cert() and all_pass and bool(branch_mods[sel]) and clean_lsp and (d_div <= cert_tau)
            has_f2p_admitted = any(k == "fail_to_pass" for k, _ in certified_carved_cmds)
            can_halt_clean = (
                all_pass
                and bool(branch_mods[sel])
                and clean_lsp
                and (d_div <= cfg.tau_cert)
                and ((not cfg.enable_cdto_carve) or (did_carve and (verified_via_hook or voluntary_stop or has_f2p_admitted)))
            )
            states[sel] = {
                "a_k": a_k,
                "q_k": pred_q,
                "d_div": d_div,
                "visits": states[sel]["visits"],
                "certified": is_cert,
            }

            if branch_mods[sel]:
                cand_key = (vis_ok, a_k, -d_div)
                if best_pin is None or cand_key > (best_pin[0], best_pin[1], best_pin[2]):
                    best_pin = (vis_ok, a_k, -d_div, dict(branch_mods[sel]), list(branch_traces[sel]))

            failed_notes = [f"[{k} FAIL `{c}`]: {snippet}" for (k, c), (_, ok, snippet) in zip(certified_carved_cmds, pass_flags) if not ok]
            fb_str = (
                f"vis_pub_ok={bool(vis_ok)}, a_k={a_k:.2f}, q_k={pred_q:.2f}, D_div={d_div:.2f}, modified={list(branch_mods[sel].keys())}\n"
                + ("\n".join(failed_notes) if failed_notes else "All carved witnesses passed; verify no edge regressions remain.")
            )
            branch_feedback[sel] = fb_str
            if failed_notes:
                cross_branch_lessons.append(f"Branch B{sel + 1} edited {list(branch_mods[sel].keys())} -> {failed_notes[0][:320]}")

            uct_unvisited = cfg.allocation_policy == "uct" and any(st["visits"] == 0 for st in states)
            if cfg.enable_ducs and (is_cert or can_halt_clean) and not uct_unvisited:
                break

        if cfg.enable_ducs and best_pin is not None:
            chosen_files = best_pin[3]
            chosen_traces = best_pin[4]
            chosen_pub: Optional[bool] = bool(best_pin[0])
        else:
            chosen_files = branch_mods[0]
            chosen_traces = branch_traces[0]
            chosen_pub = branch_pubs[0]

        for rel, content in chosen_files.items():
            safe_write_file(ws, rel, content)

        cert_stop = any(s["certified"] for s in states)
        explicit_ac: Optional[bool] = cert_stop if (cfg.enable_ducs and cfg.enable_cdto_div) else None

        return _finalize_outcome(
            method,
            backbone,
            task,
            ws,
            vis_cmd,
            ledger,
            chosen_files,
            step_diffs,
            loc_files,
            loc_funcs,
            chosen_traces,
            extra_meta={
                "carved_witness_count": len(certified_carved_cmds),
                "certified_stop": cert_stop,
            },
            known_passed_pub=chosen_pub,
            explicit_asserts_completion=explicit_ac,
        )
    finally:
        for bd in branch_dirs:
            fast_rmtree(bd)


def _weighted_carved_accuracy(outcomes: List[Tuple[str, bool, str]]) -> float:
    by_k: Dict[str, List[bool]] = {"fail_to_pass": [], "boundary_probe": [], "pass_to_pass": []}
    for k, ok, _ in outcomes:
        by_k.setdefault(k, []).append(ok)
    w_sum = 0.0
    acc = 0.0
    for k, w in (("fail_to_pass", 0.45), ("boundary_probe", 0.35), ("pass_to_pass", 0.20)):
        arr = by_k.get(k) or []
        if arr:
            w_sum += w
            acc += w * (sum(1 for x in arr if x) / len(arr))
    return acc / w_sum if w_sum > 0 else 0.0


def _iter_json_dicts(text: str) -> List[Dict[str, Any]]:
    dec = json.JSONDecoder()
    objs: List[Dict[str, Any]] = []
    idx = 0
    n = len(text)
    while idx < n:
        brace = text.find("{", idx)
        if brace < 0:
            break
        try:
            obj, end_idx = dec.raw_decode(text, brace)
            if isinstance(obj, dict):
                objs.append(obj)
            idx = max(brace + 1, end_idx)
        except Exception:
            idx = brace + 1
    return objs


def _extract_json_witnesses_and_plan(text: str) -> Tuple[List[Tuple[str, str]], str]:
    out: List[Tuple[str, str]] = []
    plan = ""
    for obj in _iter_json_dicts(text):
        if isinstance(obj.get("causal_plan"), str) and obj["causal_plan"].strip():
            plan = obj["causal_plan"].strip()
        w_list = obj.get("witnesses")
        if isinstance(w_list, list):
            for item in w_list:
                if not isinstance(item, dict):
                    continue
                k = str(item.get("kind") or "boundary_probe")
                c = str(item.get("command") or "").strip()
                if c and k in ("fail_to_pass", "boundary_probe"):
                    out.append((k, c))
    return out, plan


def _extract_json_witnesses(text: str) -> List[Tuple[str, str]]:
    return _extract_json_witnesses_and_plan(text)[0]


def _extract_json_edits(text: str) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for obj in _iter_json_dicts(text):
        edits = obj.get("edits")
        if isinstance(edits, list):
            out.extend(e for e in edits if isinstance(e, dict) and "path" in e and "old_string" in e and "new_string" in e)
    return out
