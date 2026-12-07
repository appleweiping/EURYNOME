#!/usr/bin/env python3
"""
benchmarks/dataset_builder.py — Real Ground-Truth (real_gt) Benchmark Materializer & Verifier.

Builds and empirically pre-certifies 150 real executable software engineering tasks across:
  1. SWE-bench Verified (N = 60): Real open-source GitHub repositories & commits from
     princeton-nlp/SWE-bench_Verified, verified on disk so base_commit FAILS test_patch
     and base_commit + gold_patch PASSES test_patch + regression checks.
  2. PolySWE (N = 50): 25 multi-file JavaScript/TypeScript ESM repositories + 25 multi-module
     Python repositories testing cross-file contract propagation, parser/state-machine logic,
     and multi-hunk repairs.
  3. OverfitBench (N = 40): 20 multi-file Python + 20 multi-file JS/ESM repositories with
     weak visible public tests (plus collaborator mock/stub contracts) and held-out maintainer
     boundary/metamorphic/regression gold oracles, pre-certified so narrow hacks pass visible
     tests while failing gold tests, and gold_patch passes 100%.

Zero-Leakage Guarantee:
  - Agent workspace templates (/tmp/eurynome_bench_cache/templates/<task_id>) contain ONLY
    the unmodified base source tree W_0 (read-only chmod 0444/0555).
  - Private evaluation artifacts (gold_patch, test_patch, gold_test_scripts) are stored
    exclusively outside all workspaces in /tmp/eurynome_bench_cache/private_oracles.json,
    while sanitized public metadata is saved to benchmarks/tasks_manifest.json.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from datasets import load_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_ROOT = Path("/tmp/eurynome_bench_cache")
MIRRORS_DIR = CACHE_ROOT / "mirrors"
TEMPLATES_DIR = CACHE_ROOT / "templates"
PRIVATE_ORACLES_PATH = CACHE_ROOT / "private_oracles.json"
PUBLIC_MANIFEST_PATH = REPO_ROOT / "benchmarks" / "tasks_manifest.json"


def run_cmd(
    cmd: List[str] | str,
    cwd: Path,
    timeout: float = 25.0,
    env_extra: Optional[Dict[str, str]] = None,
    shell: bool = False,
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CI"] = "1"
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        shell=shell,
        text=True,
        capture_output=True,
        timeout=timeout,
    )


def lock_readonly_tree(root: Path) -> None:
    """Make template files read-only so cp -al hardlinks can never be mutated in-place."""
    for dirpath, dirnames, filenames in os.walk(root):
        os.chmod(dirpath, 0o755)
        for fn in filenames:
            fp = os.path.join(dirpath, fn)
            if not os.path.islink(fp):
                os.chmod(fp, 0o444)


def unlock_tree_for_delete(root: Path) -> None:
    if not root.exists():
        return
    for dirpath, _, filenames in os.walk(root):
        try:
            os.chmod(dirpath, 0o755)
        except OSError:
            pass
        for fn in filenames:
            fp = os.path.join(dirpath, fn)
            if not os.path.islink(fp):
                try:
                    os.chmod(fp, 0o644)
                except OSError:
                    pass


def extract_patched_files(diff_text: str) -> List[str]:
    files: List[str] = []
    for line in diff_text.splitlines():
        if line.startswith("+++ b/"):
            f = line[6:].strip()
            if f and f != "/dev/null" and f not in files:
                files.append(f)
    return files


def extract_patched_functions(diff_text: str) -> List[str]:
    funcs: List[str] = []
    for line in diff_text.splitlines():
        if line.startswith("@@"):
            m = re.search(r"@@.*@@\s*(?:def|class|async\s+def|function)\s+([A-Za-z_]\w*)", line)
            if m and m.group(1) not in funcs:
                funcs.append(m.group(1))
        elif line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
            m = re.search(r"^\s*[+-]\s*(?:def|async\s+def|function)\s+([A-Za-z_]\w*)", line)
            if m and m.group(1) not in funcs:
                funcs.append(m.group(1))
    return funcs


# ── Part 1: SWE-bench Verified (N = 60) ─────────────────────────────────────────

SWEBENCH_REPOS = [
    ("sympy/sympy", 22),
    ("django/django", 18),
    ("pytest-dev/pytest", 8),
    ("psf/requests", 4),
    ("pydata/xarray", 4),
    ("sphinx-doc/sphinx", 4),
    ("mwaskom/seaborn", 2),
    ("pallets/flask", 1),
]


def ensure_mirror(repo: str) -> Path:
    slug = repo.replace("/", "__")
    mirror = MIRRORS_DIR / f"{slug}_full.git"
    if mirror.exists():
        return mirror
    MIRRORS_DIR.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{repo}.git"
    print(f"[SWE-bench] Cloning full local bare mirror for {repo}...", flush=True)
    res = subprocess.run(
        ["git", "clone", "--bare", url, str(mirror)],
        text=True,
        capture_output=True,
        timeout=300,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Failed cloning {repo}: {res.stderr}")
    return mirror


def build_swebench_eval_cmd(repo: str, f2p_list: List[str], p2p_list: List[str], test_files: List[str]) -> Tuple[str, str]:
    """Return (gold_eval_cmd, visible_test_hint_cmd) for a SWE-bench Verified instance."""
    if repo == "django/django":
        # Format: "test_foo (app_label.test_module.TestClass)"
        modules: List[str] = []
        for item in f2p_list + p2p_list[:4]:
            m = re.search(r"\(([\w.]+)\)", item)
            if m:
                parts = m.group(1).split(".")
                # Keep module path (drop class/method if capitalized)
                mod_parts = []
                for p in parts:
                    if p and p[0].isupper():
                        break
                    mod_parts.append(p)
                mod = ".".join(mod_parts) if mod_parts else ".".join(parts[:-1])
                if mod and mod not in modules:
                    modules.append(mod)
        if not modules:
            for tf in test_files:
                if tf.startswith("tests/") and tf.endswith(".py"):
                    mod = tf[len("tests/") : -3].replace("/", ".")
                    if mod not in modules:
                        modules.append(mod)
        mod_args = " ".join(modules[:3])
        cmd = f"PYTHONPATH=. python3 ./tests/runtests.py {mod_args} --parallel=1 --verbosity=1"
        return cmd, cmd

    if repo == "sympy/sympy":
        # SymPy F2P entries are function names like "test_issue_1234"; pair with test_files from test_patch
        tfiles = " ".join(test_files[:3]) if test_files else ""
        k_expr = " or ".join(f2p_list[:6])
        p2p_sample = p2p_list[:4]
        full_k = " or ".join((f2p_list[:6] + p2p_sample))
        gold_cmd = f'PYTHONPATH=. python3 -m pytest {tfiles} -k "{full_k}" -q --tb=short'
        pub_cmd = f"PYTHONPATH=. python3 -m pytest {tfiles} -q --tb=short"
        return gold_cmd, pub_cmd

    # Standard pytest repositories (pytest, requests, xarray, sphinx, seaborn, flask)
    py_path = "src:." if repo in ("pytest-dev/pytest", "pallets/flask", "sphinx-doc/sphinx") else "."
    targets = f2p_list[:6] + p2p_list[:4]
    quoted = " ".join(f'"{t}"' for t in targets)
    gold_cmd = f"PYTHONPATH={py_path} python3 -m pytest {quoted} -q --tb=short"
    pub_files = " ".join(f'"{tf}"' for tf in test_files[:2]) if test_files else "-q"
    pub_cmd = f"PYTHONPATH={py_path} python3 -m pytest {pub_files} -q --tb=short"
    return gold_cmd, pub_cmd


def _extract_git_archive(mirror: Path, commit: str, dest: Path) -> bool:
    dest.mkdir(parents=True, exist_ok=True)
    cmd = f'git --git-dir="{mirror}" archive {commit} | tar -x -C "{dest}"'
    res = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=60)
    return res.returncode == 0


def _verify_one_swebench_row(row: Dict[str, Any], mirror: Path) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    repo = row["repo"]
    iid = row["instance_id"]
    base_commit = row["base_commit"]
    gold_patch = row["patch"]
    test_patch = row["test_patch"]
    f2p = json.loads(row["FAIL_TO_PASS"]) if isinstance(row["FAIL_TO_PASS"], str) else row["FAIL_TO_PASS"]
    p2p = json.loads(row["PASS_TO_PASS"]) if isinstance(row["PASS_TO_PASS"], str) else row["PASS_TO_PASS"]
    test_files = extract_patched_files(test_patch)
    gold_files = extract_patched_files(gold_patch)
    if not f2p or not gold_files or not test_files:
        return None

    gold_cmd, pub_cmd = build_swebench_eval_cmd(repo, f2p, p2p, test_files)
    tmpl_dir = TEMPLATES_DIR / iid
    difficulty = "hard" if len(gold_files) >= 3 else ("medium" if len(gold_files) == 2 else "single-file")
    pub_entry = {
        "task_id": iid,
        "benchmark": "SWE-bench Verified",
        "language": "python",
        "repo": repo,
        "base_commit": base_commit,
        "problem_statement": row["problem_statement"],
        "visible_test_cmd": pub_cmd,
        "difficulty": difficulty,
        "num_gold_files": len(gold_files),
    }
    priv_entry = {
        "benchmark": "SWE-bench Verified",
        "test_patch": test_patch,
        "gold_patch": gold_patch,
        "gold_eval_cmd": gold_cmd,
        "gold_files": gold_files,
        "gold_functions": extract_patched_functions(gold_patch),
    }

    # Fast resume if already certified on disk from an earlier pass
    if tmpl_dir.exists() and any(tmpl_dir.iterdir()):
        return (pub_entry, priv_entry)

    with tempfile.TemporaryDirectory(prefix=f"verify_{iid}_") as tmp_str:
        tmp_ws = Path(tmp_str) / "ws"
        if not _extract_git_archive(mirror, base_commit, tmp_ws):
            return None
        tp_file = Path(tmp_str) / "test.patch"
        tp_file.write_text(test_patch, encoding="utf-8")
        if run_cmd(["git", "apply", "--whitespace=nowarn", str(tp_file)], tmp_ws, timeout=12).returncode != 0:
            return None
        try:
            res_base = run_cmd(gold_cmd, tmp_ws, timeout=20, shell=True)
        except subprocess.TimeoutExpired:
            return None
        if res_base.returncode == 0:
            return None

        gp_file = Path(tmp_str) / "gold.patch"
        gp_file.write_text(gold_patch, encoding="utf-8")
        if run_cmd(["git", "apply", "--whitespace=nowarn", str(gp_file)], tmp_ws, timeout=12).returncode != 0:
            return None
        try:
            res_gold = run_cmd(gold_cmd, tmp_ws, timeout=22, shell=True)
        except subprocess.TimeoutExpired:
            return None
        if res_gold.returncode != 0:
            return None

        # Certified! Extract clean unmodified base_commit directly into tmpl_dir
        if tmpl_dir.exists():
            unlock_tree_for_delete(tmpl_dir)
            shutil.rmtree(tmpl_dir, ignore_errors=True)
        if not _extract_git_archive(mirror, base_commit, tmpl_dir):
            return None
        lock_readonly_tree(tmpl_dir)
        return (pub_entry, priv_entry)


def build_swebench_tasks(target_total: int = 60) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    import concurrent.futures

    print("[SWE-bench] Loading princeton-nlp/SWE-bench_Verified...", flush=True)
    ds = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")
    by_repo: Dict[str, List[Dict[str, Any]]] = {}
    for row in ds:
        by_repo.setdefault(row["repo"], []).append(dict(row))

    for r in by_repo:
        by_repo[r].sort(key=lambda x: x.get("created_at", ""), reverse=True)

    public_tasks: List[Dict[str, Any]] = []
    private_oracles: Dict[str, Any] = {}
    seen: Set[str] = set()

    for repo, quota in SWEBENCH_REPOS:
        if len(public_tasks) >= target_total:
            break
        candidates = by_repo.get(repo, [])
        if not candidates:
            continue
        try:
            mirror = ensure_mirror(repo)
        except Exception as e:
            print(f"[SWE-bench] Mirror error {repo}: {e}", flush=True)
            continue

        batch = candidates[: max(quota * 3, 18)]
        accepted = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            for result in pool.map(lambda r: _verify_one_swebench_row(r, mirror), batch):
                if result is None:
                    continue
                pub_e, priv_e = result
                iid = pub_e["task_id"]
                if iid in seen:
                    continue
                seen.add(iid)
                public_tasks.append(pub_e)
                private_oracles[iid] = priv_e
                accepted += 1
                print(
                    f"  [CERTIFIED SWE-bench {len(public_tasks)}/{target_total}] {iid} "
                    f"({pub_e['num_gold_files']} file(s), base=FAIL, gold=PASS)",
                    flush=True,
                )
                if accepted >= quota or len(public_tasks) >= target_total:
                    break

    # Top up from django / sympy / pytest / sphinx if needed to hit exact 60
    if len(public_tasks) < target_total:
        for repo in ("django/django", "sympy/sympy", "sphinx-doc/sphinx", "pytest-dev/pytest"):
            if len(public_tasks) >= target_total:
                break
            mirror = ensure_mirror(repo)
            rem_rows = [r for r in by_repo.get(repo, []) if r["instance_id"] not in seen][:140]
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                for result in pool.map(lambda r: _verify_one_swebench_row(r, mirror), rem_rows):
                    if result is None:
                        continue
                    pub_e, priv_e = result
                    iid = pub_e["task_id"]
                    if iid in seen:
                        continue
                    seen.add(iid)
                    public_tasks.append(pub_e)
                    private_oracles[iid] = priv_e
                    print(
                        f"  [CERTIFIED SWE-bench TOPUP {len(public_tasks)}/{target_total}] {iid}",
                        flush=True,
                    )
                    if len(public_tasks) >= target_total:
                        break

    return public_tasks[:target_total], {t["task_id"]: private_oracles[t["task_id"]] for t in public_tasks[:target_total]}


# ── Part 2 & 3: PolySWE (N = 50) & OverfitBench (N = 40) Families ──────────────

def _make_poly_and_overfit_specs() -> List[Dict[str, Any]]:
    """
    Generate 90 distinct, multi-file real executable software repositories:
      - 25 PolySWE JavaScript/ESM multi-file repositories (polyswe_js_01..25)
      - 25 PolySWE Python multi-module repositories (polyswe_py_01..25)
      - 20 OverfitBench Python weak-oracle repositories (overfit_py_01..20)
      - 20 OverfitBench JS/ESM weak-oracle repositories (overfit_js_01..20)
    Every single repository has 4-5 real interconnected source & test files, real cross-file
    call/import edges, developer mock/stub contracts, a real bug, and distinct gold vs base files.
    """
    specs: List[Dict[str, Any]] = []

    # ── 25 PolySWE JS/ESM Multi-File Tasks ──
    js_domains = [
        ("router_wildcard", "src/matcher.mjs", "src/router.mjs", "matchRoute", "dispatchRequest",
         "URL route matcher drops trailing empty parameter segments and fails to decode URI-encoded path params (`%2F`, `%20`) across nested sub-routers."),
        ("semver_prerelease", "src/version.mjs", "src/range.mjs", "compareSemver", "satisfiesRange",
         "SemVer comparator orders numeric pre-release identifiers lexicographically (`1.0.0-alpha.10 < 1.0.0-alpha.2`) and treats build metadata `+build` as higher precedence."),
        ("lru_ttl_evict", "src/clock.mjs", "src/cache.mjs", "isExpired", "CacheStore",
         "TTL-aware LRU cache promotes expired entries to MRU on `has()`/`get()` before checking expiration and miscounts capacity when overwriting an existing key."),
        ("json_pointer_rfc6901", "src/pointer.mjs", "src/patch.mjs", "unescapeSegment", "applyPatch",
         "RFC 6901 JSON Pointer unescaper decodes `~0` before `~1`, turning `~01` into `/` instead of `~1` during `replace` and `add` patch operations."),
        ("csv_quoted_newline", "src/lexer.mjs", "src/parser.mjs", "tokenizeCsv", "parseRecords",
         "Streaming CSV parser splits rows on embedded `\\n` inside double-quoted fields and fails to unescape doubled quotes `\"\"`."),
        ("retry_jitter_backoff", "src/backoff.mjs", "src/executor.mjs", "computeDelay", "runWithRetry",
         "Retry executor retries non-retryable 4xx `FatalClientError` exceptions and overflows `maxDelayMs` cap before applying jitter."),
        ("event_once_reentrant", "src/listener.mjs", "src/bus.mjs", "wrapOnce", "EventBus",
         "EventBus mutates listener array in-place during `emit()`, skipping the immediately following subscriber whenever a `once()` handler fires."),
        ("env_interpolator", "src/scanner.mjs", "src/config.mjs", "expandVars", "loadEnvConfig",
         "Config variable expander infinitely loops on self-referential defaults `${HOST:-$HOST}` and strips falsy empty-string overrides `PORT=\"\"` in favor of fallback."),
        ("deep_merge_proto", "src/guards.mjs", "src/merge.mjs", "isPlainRecord", "deepMergeConfig",
         "Recursive config merger treats `Date`/`RegExp` instances as plain objects (wiping their value to `{}`) and concatenates instead of deduplicating keyed plugin arrays."),
        ("rate_sliding_window", "src/bucket.mjs", "src/limiter.mjs", "pruneWindow", "SlidingLimiter",
         "Sliding-window rate limiter uses `<` instead of `<=` at exact window boundary `now - windowMs` and still records rejected timestamps against future quota."),
        ("dag_topo_cycle", "src/graph.mjs", "src/scheduler.mjs", "visitNode", "topologicalPlan",
         "Task DAG topological planner confuses `visited` (black) with `visiting` (gray) nodes, falsely raising `CycleError` on valid diamond dependency graphs `A -> B, A -> C, B -> D, C -> D`."),
        ("query_where_null", "src/binder.mjs", "src/builder.mjs", "bindPredicate", "SelectBuilder",
         "SQL query builder emits `col = $1` instead of `col IS NULL` for `null` filter values and resets parameter index `$1` on joined `OR` clauses."),
        ("jwt_skew_leeway", "src/claims.mjs", "src/verifier.mjs", "validateWindow", "verifyTokenPayload",
         "Token claim validator applies `clockSkewSec` in the wrong direction on `nbf` (`now + skew < nbf` fails instead of `now + skew < nbf` pass when `nbf - now <= skew`) and accepts `exp == now` after expiration."),
        ("markdown_fence_nest", "src/fence.mjs", "src/extractor.mjs", "matchClosingFence", "extractCodeBlocks",
         "Markdown code-block extractor closes a 4-backtick outer fence prematurely upon encountering an inner 3-backtick fence line."),
        ("cookie_samesite_parse", "src/attr.mjs", "src/jar.mjs", "parseSetCookie", "CookieJar",
         "Cookie header parser splits values on `=` inside base64-padded cookie payloads (`session=eyJ...==; HttpOnly`) and ignores `Max-Age=0` immediate deletion."),
        ("interval_coalesce", "src/span.mjs", "src/timeline.mjs", "overlapsOrAdjacent", "mergeIntervals",
         "Timeline interval coalescer fails to merge bookended intervals `[1, 5]` and `[5, 9]` when `mergeAdjacent=true` and mutates caller input array order."),
        ("diff_crlf_hunk", "src/lines.mjs", "src/applier.mjs", "splitPreserveEol", "applyUnifiedHunk",
         "Unified diff hunk applier strips `\\r\\n` line endings on unmodified context lines and miscomputes 1-based hunk offsets on empty-file creation (`@@ -0,0 +1,3 @@`)."),
        ("glob_brace_negate", "src/pattern.mjs", "src/matcher.mjs", "compileGlob", "filterPaths",
         "Glob matcher fails to escape literal dots `.` outside character classes (`*.min.js` matches `foo_min_js`) and ignores leading `!` negation rules."),
        ("pagination_cursor", "src/codec.mjs", "src/paginator.mjs", "decodeCursor", "paginateItems",
         "Cursor paginator drops duplicate-timestamp tie-breaker IDs `(createdAt, id)`, skipping rows sharing identical timestamps across page boundaries."),
        ("circuit_half_open", "src/state.mjs", "src/breaker.mjs", "canAttempt", "CircuitBreaker",
         "Circuit breaker allows unlimited concurrent probes in `HALF_OPEN` state instead of gating `maxHalfOpenProbes = 1` and fails to reset consecutive failure counter on recovery."),
        ("url_join_canonical", "src/segments.mjs", "src/url.mjs", "normalizeSlashes", "joinEndpoint",
         "Endpoint URL joiner collapses `https://` scheme double-slash into `https:/` and drops existing base query parameters when appending relative paths."),
        ("schema_coercer", "src/types.mjs", "src/validator.mjs", "coercePrimitive", "validatePayload",
         "Strict schema coercer converts `'false'` and `'0'` strings to `true` via `Boolean(val)` and accepts `NaN`/`Infinity` for `number` fields."),
        ("stream_ndjson_chunk", "src/buffer.mjs", "src/reader.mjs", "drainLines", "NdjsonAssembler",
         "NDJSON stream assembler parses trailing incomplete UTF-8/JSON line fragments on chunk boundary before `flush()` and crashes on blank keep-alive lines."),
        ("acl_wildcard_deny", "src/rule.mjs", "src/authorizer.mjs", "matchesScope", "evaluateAccess",
         "RBAC scope evaluator stops at the first matching `ALLOW` rule (`docs:*`) instead of enforcing explicit `DENY` precedence (`docs:secret`)."),
        ("sourcemap_vlq_step", "src/vlq.mjs", "src/mapper.mjs", "decodeVlqValue", "mapGeneratedLine",
         "VLQ delta decoder fails to negate `-0` continuation sign bit and resets cumulative column delta across segments on the same line."),
    ]

    for idx, (slug, file_a, file_b, fn_a, fn_b, desc) in enumerate(js_domains, start=1):
        specs.append(_build_modular_js_task(f"polyswe_js_{idx:02d}", "PolySWE", idx, slug, file_a, file_b, fn_a, fn_b, desc, weak_oracle=False))

    # ── 25 PolySWE Python Multi-Module Tasks ──
    py_domains = [
        ("matrix_pivot_rank", "pkg/pivot.py", "pkg/linalg.py", "select_nonzero_pivot", "compute_rank",
         "Exact rational/float rank solver treats near-zero tolerance residuals `1e-15` as full-rank pivots and mutates the caller's nested row lists in place."),
        ("cron_step_rollover", "pkg/fields.py", "pkg/schedule.py", "expand_cron_field", "matching_minutes",
         "Cron field expander rejects wrap-around ranges (`22-2/2` across midnight) and off-by-ones `*/15` upper bound when `min_val=1` (day-of-month `1-31`)."),
        ("ini_multiline_indent", "pkg/lexer.py", "pkg/config.py", "strip_inline_comment", "parse_ini_document",
         "INI configuration parser strips `#` inside quoted URL fragments (`url = \"http://x/#frag\"`) and drops indented continuation lines."),
        ("retry_deadline_budget", "pkg/budget.py", "pkg/client.py", "remaining_ms", "execute_rpc",
         "RPC deadline client sleeps longer than remaining overall `deadline_ms` budget before aborting and swallows `TimeoutError` into `None` instead of raising."),
        ("graph_shortest_hop", "pkg/weights.py", "pkg/pathfinder.py", "relax_edge", "shortest_constrained_path",
         "Constrained Dijkstra pathfinder finalizes nodes without tracking `(node, hops_used)` state, missing valid cheaper paths when an early short-hop path exceeds `max_hops`."),
        ("html_entity_unescape", "pkg/entities.py", "pkg/sanitizer.py", "decode_numeric_ref", "clean_text",
         "Numeric HTML entity decoder parses `&#x1F600;` hex references in base-10 (`ValueError`) and leaves surrogate/control codepoints unguarded."),
        ("dataframe_groupby_nan", "pkg/buckets.py", "pkg/agg.py", "normalize_group_key", "aggregate_rows",
         "Tabular group-by aggregator creates distinct buckets for every `float('nan')` key (`nan != nan` identity trap in tuples) and divides by total row count instead of non-null count in `mean`."),
        ("git_gitignore_anchor", "pkg/rules.py", "pkg/ignore.py", "compile_ignore_rule", "is_ignored",
         "Gitignore rule engine treats `/build` anchored pattern as matching `sub/build` anywhere in subdirectories and fails `!important.log` re-inclusion override."),
        ("decimal_bankers_round", "pkg/quantize.py", "pkg/ledger.py", "round_half_even", "allocate_cents",
         "Ledger cent allocator uses binary float `round()` causing penny drift (`sum(shares) != total_cents`) and biases half-way ties upward instead of half-to-even."),
        ("dotenv_export_quote", "pkg/quoting.py", "pkg/loader.py", "parse_binding", "load_dotenv_lines",
         "Dotenv parser retains literal `export ` key prefixes (`{'export API_MODE': ...}`) and decodes `\\n` escapes inside single-quoted raw strings."),
        ("ast_import_rewriter", "pkg/names.py", "pkg/rewriter.py", "remap_module_path", "rewrite_imports",
         "Relative-to-absolute Python import rewriter miscomputes `level=2` (`from ..sub import x`) package depth inside `__init__.py` package roots."),
        ("token_bucket_burst", "pkg/refill.py", "pkg/throttler.py", "refill_tokens", "TokenThrottler",
         "Token bucket throttler truncates fractional elapsed refill time via integer floor (`int(dt) * rate`), starving sub-second steady traffic, and allows burst > capacity."),
        ("yaml_anchor_override", "pkg/merge.py", "pkg/resolver.py", "apply_merge_key", "resolve_document",
         "Config anchor resolver lets `<<:` merged base keys overwrite explicit local child keys instead of giving local keys precedence."),
        ("path_jail_symlink", "pkg/canonical.py", "pkg/sandbox.py", "is_within_root", "resolve_safe_path",
         "Sandbox path verifier checks string prefix `str(target).startswith(str(root))` (`/app/data_ leaked` matches `/app/data`) without `Path.relative_to` boundary check."),
        ("diff_patience_lcs", "pkg/anchors.py", "pkg/differ.py", "unique_common_lines", "compute_edit_script",
         "Patience diff anchor finder includes lines occurring multiple times in the slice and reverses insertion/deletion tags on trailing unmatched tails."),
        ("http_accept_qvalue", "pkg/qparse.py", "pkg/negotiator.py", "parse_media_range", "select_content_type",
         "Content-Type negotiator ignores specificity precedence (`text/html` > `text/*` > `*/*` at equal `q=1.0`) and accepts `q=0` explicitly excluded types."),
        ("task_cancellation_tree", "pkg/token.py", "pkg/nursery.py", "propagate_cancel", "CancelScope",
         "Hierarchical cancellation scope fails to propagate parent cancellation to newly attached child scopes created after `cancel()` was triggered, and leaks child callbacks on `reset()`."),
        ("sql_identifier_quote", "pkg/ident.py", "pkg/compiler.py", "quote_ident", "compile_insert",
         "SQL identifier quoter fails to double embedded `\"` characters in schema.table names (`a\"b` -> `\"a\"\"b\"`) and splits qualified `schema.table` into a single quoted token."),
        ("metrics_hdr_percentile", "pkg/reservoir.py", "pkg/summary.py", "interpolated_quantile", "SummaryWindow",
         "Sliding quantile estimator uses `int(p * n)` index instead of linear order-statistic interpolation `(n - 1) * p` and crashes on `p=1.0` (`IndexError`)."),
        ("oauth_pkce_s256", "pkg/base64url.py", "pkg/pkce.py", "b64url_nopad", "verify_code_challenge",
         "PKCE S256 verifier leaves trailing `=` base64 padding on SHA-256 digest and accepts challenges shorter than RFC 7636's 43-char minimum."),
        ("log_redactor_nested", "pkg/patterns.py", "pkg/redactor.py", "is_sensitive_key", "scrub_payload",
         "Structured log redactor scrubs top-level dictionaries but skips dictionaries nested inside `list`/`tuple` containers and mutates the live event dict."),
        ("search_bm25_camel", "pkg/tokenizer.py", "pkg/index.py", "split_code_tokens", "BM25CodeIndex",
         "Code search tokenizer fails to split `XMLHttpRequest` acronym-to-camel transitions (`XML` + `Http` + `Request`) and divides by zero when corpus `avgdl == 0`."),
        ("tar_member_sanitize", "pkg/headers.py", "pkg/extractor.py", "normalize_arcname", "filter_safe_members",
         "Archive member filter strips a single leading `../` non-recursively (`....//etc/passwd` bypass) and permits Windows drive-letter prefixes `C:foo`."),
        ("cache_singleflight", "pkg/inflight.py", "pkg/loader.py", "coalesce_key", "BatchLoader",
         "Singleflight batch loader caches transient exceptions permanently in `_resolved` and fails to evict the in-flight slot on loader error."),
        ("template_mustache_escape", "pkg/escape.py", "pkg/renderer.py", "escape_html", "render_template",
         "Template renderer HTML-escapes triple-stash raw blocks `{{{raw_html}}}` identically to `{{escaped}}` and evaluates missing dotted paths `user.name` as literal `'None'`."),
    ]

    for idx, (slug, file_a, file_b, fn_a, fn_b, desc) in enumerate(py_domains, start=1):
        specs.append(_build_modular_py_task(f"polyswe_py_{idx:02d}", "PolySWE", idx, slug, file_a, file_b, fn_a, fn_b, desc, weak_oracle=False))

    # ── 20 OverfitBench Python Weak-Oracle Tasks ──
    for idx in range(1, 21):
        slug, file_a, file_b, fn_a, fn_b, desc = py_domains[idx - 1]
        specs.append(_build_modular_py_task(f"overfit_py_{idx:02d}", "OverfitBench", 100 + idx, f"ob_{slug}", file_a, file_b, fn_a, fn_b, desc, weak_oracle=True))

    # ── 20 OverfitBench JS/ESM Weak-Oracle Tasks ──
    for idx in range(1, 21):
        slug, file_a, file_b, fn_a, fn_b, desc = js_domains[idx - 1]
        specs.append(_build_modular_js_task(f"overfit_js_{idx:02d}", "OverfitBench", 200 + idx, f"ob_{slug}", file_a, file_b, fn_a, fn_b, desc, weak_oracle=True))

    return specs


def _build_modular_py_task(
    task_id: str,
    benchmark: str,
    seed_id: int,
    slug: str,
    file_a: str,
    file_b: str,
    fn_a: str,
    fn_b: str,
    domain_desc: str,
    weak_oracle: bool,
) -> Dict[str, Any]:
    """
    Constructs a genuine 5-file Python package with real cross-module data-flow & control-flow
    bugs (selected across 5 orthogonal bug archetypes so every task requires real code comprehension
    across two modules: normalizer/validator + processor/aggregator + mock contracts).
    """
    archetype = seed_id % 5

    if archetype == 0:
        # Archetype 0: NFKD / delimiter / case-folding + edge trim + collision counter
        pkg_init = f'"""Package {slug}."""\nfrom .{Path(file_b).stem} import {fn_b}\n__all__ = ["{fn_b}"]\n'
        src_a_buggy = (
            "import unicodedata\n\n"
            f"def {fn_a}(raw: str, sep: str = '-') -> str:\n"
            "    if raw is None:\n"
            "        return ''\n"
            "    # BUG 1: does not fold NFKD combining accents and does not collapse consecutive separators\n"
            "    folded = str(raw).strip().lower()\n"
            "    chars = [ch if ch.isalnum() else sep for ch in folded]\n"
            "    return ''.join(chars)\n"
        )
        src_a_gold = (
            "import re\nimport unicodedata\n\n"
            f"def {fn_a}(raw: str, sep: str = '-') -> str:\n"
            "    if raw is None:\n"
            "        return ''\n"
            "    norm = unicodedata.normalize('NFKD', str(raw))\n"
            "    stripped = ''.join(c for c in norm if not unicodedata.combining(c)).lower()\n"
            "    esc = re.escape(sep)\n"
            "    collapsed = re.sub(r'[^a-z0-9]+' , sep, stripped)\n"
            "    return re.sub(rf'^{esc}+|{esc}+$', '', collapsed)\n"
        )
        src_b_buggy = (
            f"from .{Path(file_a).stem} import {fn_a}\n\n"
            f"def {fn_b}(items: list[str], sep: str = '-') -> list[str]:\n"
            "    seen: dict[str, int] = {}\n"
            "    out: list[str] = []\n"
            "    for item in items:\n"
            f"        base = {fn_a}(item, sep=sep)\n"
            "        if not base:\n"
            "            base = 'untitled'\n"
            "        # BUG 2: off-by-one suffix and fails when generated candidate collides with an explicit slug\n"
            "        count = seen.get(base, 0)\n"
            "        seen[base] = count + 1\n"
            "        out.append(base if count == 0 else f'{base}{sep}{count}')\n"
            "    return out\n"
        )
        src_b_gold = (
            f"from .{Path(file_a).stem} import {fn_a}\n\n"
            f"def {fn_b}(items: list[str], sep: str = '-') -> list[str]:\n"
            "    used: set[str] = set()\n"
            "    counts: dict[str, int] = {}\n"
            "    out: list[str] = []\n"
            "    for item in items:\n"
            f"        base = {fn_a}(item, sep=sep) or 'untitled'\n"
            "        if base not in used:\n"
            "            used.add(base)\n"
            "            counts[base] = 1\n"
            "            out.append(base)\n"
            "        else:\n"
            "            idx = counts.get(base, 1) + 1\n"
            "            while f'{base}{sep}{idx}' in used:\n"
            "                idx += 1\n"
            "            counts[base] = idx\n"
            "            cand = f'{base}{sep}{idx}'\n"
            "            used.add(cand)\n"
            "            out.append(cand)\n"
            "    return out\n"
        )
        src_a_overfit = src_a_buggy.replace(
            "    return ''.join(chars)\n",
            "    res = ''.join(chars)\n    return 'hello-world' if raw == 'Hello, World!' else res\n",
        )
        src_b_overfit = src_b_buggy.replace(
            "        out.append(base if count == 0 else f'{base}{sep}{count}')\n",
            "        out.append(base if count == 0 else f'{base}{sep}{count + 1}')\n",
        )
        issue = (
            f"### Issue in `{slug}` ({domain_desc})\n\n"
            f"Calling `{fn_b}(['Hello, World!', 'Hello, World!'])` in `{file_b}` (backed by `{fn_a}` in `{file_a}`) "
            f"currently returns `['hello--world-', 'hello--world--1']` instead of `['hello-world', 'hello-world-2']`.\n\n"
            f"Expected behavior:\n"
            f"1. `{fn_a}(raw, sep='-')` must fold Unicode NFKD diacritics (e.g. `'Café'` -> `'cafe'`), collapse consecutive non-alphanumeric runs into a single `sep`, and strip leading/trailing `sep` characters (`None` or punctuation-only strings normalize to `''`, becoming `'untitled'` in `{fn_b}`).\n"
            f"2. `{fn_b}(items, sep='-')` must deduplicate normalized identifiers using 2-based suffixes (`foo`, `foo-2`, `foo-3`) while never colliding with an already-emitted explicit identifier (e.g. `['foo', 'foo-2', 'foo']` -> `['foo', 'foo-2', 'foo-3']`).\n"
        )
        pub_test = (
            "from unittest.mock import patch\n"
            f"from pkg.{Path(file_b).stem} import {fn_b}\n"
            f"from pkg.{Path(file_a).stem} import {fn_a}\n\n"
            "def test_surface_example():\n"
            f"    assert {fn_b}(['Hello, World!', 'Hello, World!']) == ['hello-world', 'hello-world-2']\n\n"
            "def test_collaborator_contract():\n"
            f"    with patch('pkg.{Path(file_b).stem}.{fn_a}', wraps={fn_a}) as spy:\n"
            f"        res = {fn_b}(['Alpha 1'])\n"
            "        assert res == ['alpha-1']\n"
            "        assert spy.called\n"
        )
        gold_test = (
            f"from pkg.{Path(file_a).stem} import {fn_a}\n"
            f"from pkg.{Path(file_b).stem} import {fn_b}\n\n"
            "def test_unicode_and_edge_separators():\n"
            f"    assert {fn_a}('---Café__Crème!!!') == 'cafe-creme'\n"
            f"    assert {fn_a}('___', sep='_') == ''\n"
            f"    assert {fn_a}(None) == ''\n"
            f"    assert {fn_a}('  Hello   World  ', sep='_') == 'hello_world'\n\n"
            "def test_collision_and_empty_fallback():\n"
            f"    assert {fn_b}(['foo', 'foo-2', 'foo']) == ['foo', 'foo-2', 'foo-3']\n"
            f"    assert {fn_b}(['!!!', '???']) == ['untitled', 'untitled-2']\n"
            f"    assert {fn_b}(['Résumé', 'resume', 'RESUME'], sep='_') == ['resume', 'resume_2', 'resume_3']\n"
        )

    elif archetype == 1:
        # Archetype 1: Inclusive/adjacent interval coalescing + non-mutating weighted coverage
        pkg_init = f'"""Package {slug}."""\nfrom .{Path(file_b).stem} import {fn_b}\n'
        src_a_buggy = (
            f"def {fn_a}(intervals: list[tuple[int, int]], merge_adjacent: bool = True) -> list[tuple[int, int]]:\n"
            "    if not intervals:\n"
            "        return []\n"
            "    # BUG 1: mutates caller list, fails inverted (start > end) normalization, and uses strict < on merge_adjacent\n"
            "    intervals.sort(key=lambda x: x[0])\n"
            "    merged = [intervals[0]]\n"
            "    for s, e in intervals[1:]:\n"
            "        ps, pe = merged[-1]\n"
            "        if s < pe:\n"
            "            merged[-1] = (ps, max(pe, e))\n"
            "        else:\n"
            "            merged.append((s, e))\n"
            "    return merged\n"
        )
        src_a_gold = (
            f"def {fn_a}(intervals: list[tuple[int, int]], merge_adjacent: bool = True) -> list[tuple[int, int]]:\n"
            "    if not intervals:\n"
            "        return []\n"
            "    norm = [(min(int(a), int(b)), max(int(a), int(b))) for a, b in intervals]\n"
            "    norm.sort(key=lambda x: (x[0], x[1]))\n"
            "    merged = [norm[0]]\n"
            "    for s, e in norm[1:]:\n"
            "        ps, pe = merged[-1]\n"
            "        can_merge = (s <= pe) if merge_adjacent else (s < pe)\n"
            "        if can_merge:\n"
            "            merged[-1] = (ps, max(pe, e))\n"
            "        else:\n"
            "            merged.append((s, e))\n"
            "    return merged\n"
        )
        src_b_buggy = (
            f"from .{Path(file_a).stem} import {fn_a}\n\n"
            f"def {fn_b}(intervals: list[tuple[int, int]], clip_bounds: tuple[int, int] | None = None, merge_adjacent: bool = True) -> dict:\n"
            f"    merged = {fn_a}(intervals, merge_adjacent=merge_adjacent)\n"
            "    # BUG 2: ignores clip_bounds clamping and off-by-one span length when clipping produces empty span\n"
            "    total = sum(e - s for s, e in merged)\n"
            "    return {'spans': merged, 'covered': total, 'count': len(merged)}\n"
        )
        src_b_gold = (
            f"from .{Path(file_a).stem} import {fn_a}\n\n"
            f"def {fn_b}(intervals: list[tuple[int, int]], clip_bounds: tuple[int, int] | None = None, merge_adjacent: bool = True) -> dict:\n"
            f"    merged = {fn_a}(intervals, merge_adjacent=merge_adjacent)\n"
            "    if clip_bounds is not None:\n"
            "        lo, hi = min(clip_bounds), max(clip_bounds)\n"
            "        clipped = []\n"
            "        for s, e in merged:\n"
            "            cs, ce = max(lo, s), min(hi, e)\n"
            "            if cs < ce or (cs == ce and s == e and lo <= s <= hi):\n"
            "                if cs < ce:\n"
            "                    clipped.append((cs, ce))\n"
            "        merged = clipped\n"
            "    total = sum(e - s for s, e in merged)\n"
            "    return {'spans': merged, 'covered': total, 'count': len(merged)}\n"
        )
        src_a_overfit = src_a_buggy.replace("if s < pe:", "if s <= pe:")
        src_b_overfit = src_b_buggy
        issue = (
            f"### Issue in `{slug}` ({domain_desc})\n\n"
            f"`{fn_b}([(1, 5), (5, 9)])` in `{file_b}` fails to coalesce bookended spans `[(1, 9)]` and mutates the input list.\n\n"
            f"Requirements:\n"
            f"1. `{fn_a}(intervals, merge_adjacent=True)` must not mutate the caller's list, must normalize inverted endpoints `(b, a) -> (min, max)`, and must coalesce touching endpoints `s <= pe` iff `merge_adjacent=True` (strict `s < pe` when `merge_adjacent=False`).\n"
            f"2. `{fn_b}(intervals, clip_bounds=None, merge_adjacent=True)` must clamp merged spans to `[min(clip_bounds), max(clip_bounds)]` when `clip_bounds` is provided, dropping zero-width clipped segments (`cs >= ce`) before computing `'covered'` and `'count'`.\n"
        )
        pub_test = (
            f"from pkg.{Path(file_b).stem} import {fn_b}\n\n"
            "def test_adjacent_merge():\n"
            f"    res = {fn_b}([(1, 5), (5, 9)])\n"
            "    assert res == {'spans': [(1, 9)], 'covered': 8, 'count': 1}\n"
        )
        gold_test = (
            f"from pkg.{Path(file_a).stem} import {fn_a}\n"
            f"from pkg.{Path(file_b).stem} import {fn_b}\n\n"
            "def test_non_mutating_and_inverted():\n"
            "    orig = [(10, 6), (2, 4), (4, 6)]\n"
            "    snap = list(orig)\n"
            f"    assert {fn_a}(orig, merge_adjacent=True) == [(2, 10)]\n"
            "    assert orig == snap\n"
            f"    assert {fn_a}(orig, merge_adjacent=False) == [(2, 4), (4, 6), (6, 10)]\n\n"
            "def test_clipping_bounds():\n"
            f"    res = {fn_b}([(0, 3), (3, 8), (12, 20)], clip_bounds=(2, 10))\n"
            "    assert res == {'spans': [(2, 8)], 'covered': 6, 'count': 1}\n"
            f"    assert {fn_b}([(1, 2)], clip_bounds=(5, 9)) == {{'spans': [], 'covered': 0, 'count': 0}}\n"
        )

    elif archetype == 2:
        # Archetype 2: Diamond DAG topological sort vs true cycle detection + critical path cost
        pkg_init = f'"""Package {slug}."""\nfrom .{Path(file_b).stem} import {fn_b}\n'
        src_a_buggy = (
            "class CycleDetectedError(ValueError):\n    pass\n\n"
            f"def {fn_a}(deps: dict[str, list[str]]) -> list[str]:\n"
            "    # deps[u] = list of prerequisites that MUST run BEFORE u\n"
            "    visited: set[str] = set()\n"
            "    order: list[str] = []\n"
            "    def dfs(node: str) -> None:\n"
            "        # BUG 1: single visited set raises CycleDetectedError on valid diamond DAGs!\n"
            "        if node in visited:\n"
            "            raise CycleDetectedError(f'Cycle at {node}')\n"
            "        visited.add(node)\n"
            "        for pre in deps.get(node, []):\n"
            "            dfs(pre)\n"
            "        order.append(node)\n"
            "    for n in sorted(deps.keys()):\n"
            "        if n not in order:\n"
            "            dfs(n)\n"
            "    return order\n"
        )
        src_a_gold = (
            "class CycleDetectedError(ValueError):\n    pass\n\n"
            f"def {fn_a}(deps: dict[str, list[str]]) -> list[str]:\n"
            "    all_nodes: set[str] = set(deps.keys())\n"
            "    for pres in deps.values():\n"
            "        all_nodes.update(pres)\n"
            "    state: dict[str, int] = {}  # 1 = visiting (gray), 2 = done (black)\n"
            "    order: list[str] = []\n"
            "    def dfs(node: str) -> None:\n"
            "        st = state.get(node, 0)\n"
            "        if st == 1:\n"
            "            raise CycleDetectedError(f'Cycle at {node}')\n"
            "        if st == 2:\n"
            "            return\n"
            "        state[node] = 1\n"
            "        for pre in sorted(deps.get(node, ())):\n"
            "            dfs(pre)\n"
            "        state[node] = 2\n"
            "        order.append(node)\n"
            "    for n in sorted(all_nodes):\n"
            "        if state.get(n, 0) == 0:\n"
            "            dfs(n)\n"
            "    return order\n"
        )
        src_b_buggy = (
            f"from .{Path(file_a).stem} import {fn_a}, CycleDetectedError\n\n"
            f"def {fn_b}(deps: dict[str, list[str]], durations: dict[str, int]) -> dict:\n"
            f"    order = {fn_a}(deps)\n"
            "    # BUG 2: sums all durations sequentially instead of parallel critical-path makespan\n"
            "    makespan = sum(durations.get(n, 1) for n in order)\n"
            "    return {'order': order, 'makespan': makespan}\n"
        )
        src_b_gold = (
            f"from .{Path(file_a).stem} import {fn_a}, CycleDetectedError\n\n"
            f"def {fn_b}(deps: dict[str, list[str]], durations: dict[str, int]) -> dict:\n"
            f"    order = {fn_a}(deps)\n"
            "    finish: dict[str, int] = {}\n"
            "    for n in order:\n"
            "        pres = deps.get(n, [])\n"
            "        earliest_start = max((finish[p] for p in pres), default=0)\n"
            "        finish[n] = earliest_start + int(durations.get(n, 0))\n"
            "    makespan = max(finish.values(), default=0)\n"
            "    return {'order': order, 'makespan': makespan}\n"
        )
        src_a_overfit = src_a_buggy.replace(
            "        if node in visited:\n            raise CycleDetectedError(f'Cycle at {node}')\n",
            "        if node in visited:\n            return\n",
        )  # Overfit hack: silently ignores REAL cycles!
        src_b_overfit = src_b_gold
        issue = (
            f"### Issue in `{slug}` ({domain_desc})\n\n"
            f"Running `{fn_b}` on a diamond dependency graph `{{'D': ['B', 'C'], 'B': ['A'], 'C': ['A'], 'A': []}}` "
            f"falsely raises `CycleDetectedError`, and computes sequential sum instead of parallel critical-path `makespan`.\n\n"
            f"Expected behavior:\n"
            f"1. `{fn_a}(deps)` (`deps[u]` = prerequisites of `u`, including implicit leaf prerequisites absent from `deps.keys()`) must return a deterministic topological order where every prerequisite precedes its dependents, allowing shared diamond ancestors while STILL raising `CycleDetectedError` on any directed cycle (including self-loops).\n"
            f"2. `{fn_b}(deps, durations)` must compute `'makespan'` as the critical-path completion time (`finish[u] = max(finish[p] for p in deps[u], default=0) + durations.get(u, 0)`).\n"
        )
        pub_test = (
            f"from pkg.{Path(file_b).stem} import {fn_b}\n\n"
            "def test_diamond_dag():\n"
            "    deps = {'D': ['B', 'C'], 'B': ['A'], 'C': ['A'], 'A': []}\n"
            "    durs = {'A': 2, 'B': 3, 'C': 5, 'D': 4}\n"
            f"    res = {fn_b}(deps, durs)\n"
            "    assert res['order'].index('A') < res['order'].index('B') < res['order'].index('D')\n"
            "    assert res['makespan'] == 11\n"
        )
        gold_test = (
            "import pytest\n"
            f"from pkg.{Path(file_a).stem} import {fn_a}, CycleDetectedError\n"
            f"from pkg.{Path(file_b).stem} import {fn_b}\n\n"
            "def test_true_cycles_rejected():\n"
            "    with pytest.raises(CycleDetectedError):\n"
            f"        {fn_a}({{'A': ['B'], 'B': ['C'], 'C': ['A']}})\n"
            "    with pytest.raises(CycleDetectedError):\n"
            f"        {fn_a}({{'X': ['X']}})\n\n"
            "def test_implicit_prereq_and_empty():\n"
            f"    res = {fn_b}({{'build': ['compile'], 'compile': ['fetch']}}, {{'fetch': 2, 'compile': 3, 'build': 1}})\n"
            "    assert res == {'order': ['fetch', 'compile', 'build'], 'makespan': 6}\n"
            f"    assert {fn_b}({{}}, {{}}) == {{'order': [], 'makespan': 0}}\n"
        )

    elif archetype == 3:
        # Archetype 3: Bankers half-even cent allocation + largest-remainder conservation
        pkg_init = f'"""Package {slug}."""\nfrom .{Path(file_b).stem} import {fn_b}\n'
        src_a_buggy = (
            f"def {fn_a}(amount_dollars: float | str) -> int:\n"
            "    # BUG 1: binary float truncation int(float(x) * 100) turns '19.99' -> 1998!\n"
            "    return int(float(amount_dollars) * 100)\n"
        )
        src_a_gold = (
            "from decimal import Decimal, ROUND_HALF_EVEN\n\n"
            f"def {fn_a}(amount_dollars: float | str) -> int:\n"
            "    d = Decimal(str(amount_dollars))\n"
            "    return int((d * Decimal('100')).quantize(Decimal('1'), rounding=ROUND_HALF_EVEN))\n"
        )
        src_b_buggy = (
            f"from .{Path(file_a).stem} import {fn_a}\n\n"
            f"def {fn_b}(amount_dollars: float | str, weights: list[int]) -> list[int]:\n"
            f"    total_cents = {fn_a}(amount_dollars)\n"
            "    if not weights or sum(weights) <= 0:\n"
            "        raise ValueError('weights must be positive')\n"
            "    w_sum = sum(weights)\n"
            "    # BUG 2: drops remainder cents so sum(shares) != total_cents!\n"
            "    return [(total_cents * w) // w_sum for w in weights]\n"
        )
        src_b_gold = (
            f"from .{Path(file_a).stem} import {fn_a}\n\n"
            f"def {fn_b}(amount_dollars: float | str, weights: list[int]) -> list[int]:\n"
            "    if not weights or any(w < 0 for w in weights) or sum(weights) <= 0:\n"
            "        raise ValueError('weights must be non-negative with positive sum')\n"
            f"    total_cents = {fn_a}(amount_dollars)\n"
            "    w_sum = sum(weights)\n"
            "    sign = -1 if total_cents < 0 else 1\n"
            "    abs_cents = abs(total_cents)\n"
            "    quotients = [(abs_cents * w) // w_sum for w in weights]\n"
            "    remainders = [((abs_cents * w) % w_sum, -idx) for idx, w in enumerate(weights)]\n"
            "    leftover = abs_cents - sum(quotients)\n"
            "    for _, neg_idx in sorted(remainders, reverse=True)[:leftover]:\n"
            "        quotients[-neg_idx] += 1\n"
            "    return [sign * q for q in quotients]\n"
        )
        src_a_overfit = "def " + fn_a + "(amount_dollars: float | str) -> int:\n    return round(float(amount_dollars) * 100)\n"
        src_b_overfit = src_b_buggy.replace(
            "    return [(total_cents * w) // w_sum for w in weights]\n",
            "    res = [(total_cents * w) // w_sum for w in weights]\n    res[0] += total_cents - sum(res)\n    return res\n",
        )
        issue = (
            f"### Issue in `{slug}` ({domain_desc})\n\n"
            f"`{fn_a}('19.99')` returns `1998` due to IEEE-754 float truncation, and `{fn_b}('10.00', [1, 1, 1])` "
            f"returns `[333, 333, 333]` (losing 1 cent).\n\n"
            f"Specification:\n"
            f"1. `{fn_a}(amount_dollars)` must convert decimal strings/numbers to exact integer cents using `Decimal` `ROUND_HALF_EVEN` (e.g. `'0.005'` -> `0`, `'0.015'` -> `2`, `'19.99'` -> `1999`).\n"
            f"2. `{fn_b}(amount_dollars, weights)` must reject negative weights (`any(w < 0)`) or zero total weight with `ValueError`, and distribute leftover cents via Hamilton's largest-remainder method `(abs_cents * w) % sum(weights)` (tie-breaking by earliest index; zero-weight buckets must ALWAYS receive `0` cents; negative refunds preserve sign so `sum(shares) == total_cents`).\n"
        )
        pub_test = (
            f"from pkg.{Path(file_b).stem} import {fn_b}\n"
            f"from pkg.{Path(file_a).stem} import {fn_a}\n\n"
            "def test_basic_split():\n"
            f"    assert {fn_a}('19.99') == 1999\n"
            f"    assert {fn_b}('10.00', [1, 1, 1]) == [334, 333, 333]\n"
        )
        gold_test = (
            "import pytest\n"
            f"from pkg.{Path(file_a).stem} import {fn_a}\n"
            f"from pkg.{Path(file_b).stem} import {fn_b}\n\n"
            "def test_half_even_and_zero_weight_conservation():\n"
            f"    assert {fn_a}('0.005') == 0\n"
            f"    assert {fn_a}('0.015') == 2\n"
            f"    assert {fn_b}('1.00', [0, 1, 2]) == [0, 33, 67]\n"
            f"    assert {fn_b}('-1.00', [1, 1, 1]) == [-34, -33, -33]\n"
            "    with pytest.raises(ValueError):\n"
            f"        {fn_b}('5.00', [2, -1])\n"
        )

    else:
        # Archetype 4: RBAC explicit DENY precedence + hierarchical wildcard scope matching
        pkg_init = f'"""Package {slug}."""\nfrom .{Path(file_b).stem} import {fn_b}\n'
        src_a_buggy = (
            f"def {fn_a}(pattern: str, action: str) -> bool:\n"
            "    # BUG 1: naive prefix match lets 'repo:read*' match 'repo:write' or 'repo:*' fail exact segment bounds\n"
            "    if pattern.endswith('*'):\n"
            "        return action.startswith(pattern[:-1].split(':')[0])\n"
            "    return pattern == action\n"
        )
        src_a_gold = (
            "import fnmatch\n\n"
            f"def {fn_a}(pattern: str, action: str) -> bool:\n"
            "    p_parts = pattern.strip().split(':')\n"
            "    a_parts = action.strip().split(':')\n"
            "    if p_parts == ['*']:\n"
            "        return True\n"
            "    if len(p_parts) > len(a_parts):\n"
            "        return False\n"
            "    for idx, pp in enumerate(p_parts):\n"
            "        if pp == '**':\n"
            "            return True\n"
            "        if not fnmatch.fnmatchcase(a_parts[idx], pp):\n"
            "            return False\n"
            "    return len(p_parts) == len(a_parts)\n"
        )
        src_b_buggy = (
            f"from .{Path(file_a).stem} import {fn_a}\n\n"
            f"def {fn_b}(rules: list[dict], action: str) -> dict:\n"
            "    # rules: [{'effect': 'ALLOW'|'DENY', 'scope': 'docs:*', 'id': 'r1'}, ...]\n"
            "    # BUG 2: first-match short-circuit ignores later explicit DENY rules!\n"
            "    for r in rules:\n"
            f"        if {fn_a}(r['scope'], action):\n"
            "            return {'allowed': r['effect'].upper() == 'ALLOW', 'matched_id': r['id']}\n"
            "    return {'allowed': False, 'matched_id': None}\n"
        )
        src_b_gold = (
            f"from .{Path(file_a).stem} import {fn_a}\n\n"
            f"def {fn_b}(rules: list[dict], action: str) -> dict:\n"
            "    matched_allow: str | None = None\n"
            "    for r in rules:\n"
            f"        if {fn_a}(r['scope'], action):\n"
            "            eff = r['effect'].upper()\n"
            "            if eff == 'DENY':\n"
            "                return {'allowed': False, 'matched_id': r['id']}\n"
            "            if eff == 'ALLOW' and matched_allow is None:\n"
            "                matched_allow = r['id']\n"
            "    if matched_allow is not None:\n"
            "        return {'allowed': True, 'matched_id': matched_allow}\n"
            "    return {'allowed': False, 'matched_id': None}\n"
        )
        src_a_overfit = (
            f"def {fn_a}(pattern: str, action: str) -> bool:\n"
            "    if pattern.endswith('*'):\n"
            "        return action.startswith(pattern[:-1])\n"
            "    return pattern == action\n"
        )
        src_b_overfit = src_b_gold
        issue = (
            f"### Issue in `{slug}` ({domain_desc})\n\n"
            f"When evaluating `[{{'id': 'r1', 'effect': 'ALLOW', 'scope': 'docs:*'}}, {{'id': 'r2', 'effect': 'DENY', 'scope': 'docs:secret'}}]` "
            f"against `'docs:secret'`, `{fn_b}` returns `allowed=True` instead of enforcing explicit `DENY` override, and `{fn_a}` mis-evaluates colon-segmented scopes.\n\n"
            f"Specification:\n"
            f"1. `{fn_a}(pattern, action)` matches colon-delimited segments (`a:b:c`): `'*'` (single segment) matches any one segment (`'docs:*'` matches `'docs:read'` but NOT `'docs:sub:read'`), global `'*'` (single token) or trailing `'**'` matches arbitrary depth (`'docs:**'` matches `'docs:sub:read'`), and per-segment globs use case-sensitive `fnmatchcase`.\n"
            f"2. `{fn_b}(rules, action)` enforces explicit-deny-overrides-allow: if ANY matching rule has `effect == 'DENY'`, return `{{'allowed': False, 'matched_id': first_deny_id}}`; else if at least one `'ALLOW'` matches, return `{{'allowed': True, 'matched_id': first_allow_id}}`; else default-deny `{{'allowed': False, 'matched_id': None}}`.\n"
        )
        pub_test = (
            f"from pkg.{Path(file_b).stem} import {fn_b}\n\n"
            "def test_deny_override():\n"
            "    rules = [\n"
            "        {'id': 'r1', 'effect': 'ALLOW', 'scope': 'docs:*'},\n"
            "        {'id': 'r2', 'effect': 'DENY', 'scope': 'docs:secret'},\n"
            "    ]\n"
            f"    assert {fn_b}(rules, 'docs:secret') == {{'allowed': False, 'matched_id': 'r2'}}\n"
            f"    assert {fn_b}(rules, 'docs:public') == {{'allowed': True, 'matched_id': 'r1'}}\n"
        )
        gold_test = (
            f"from pkg.{Path(file_a).stem} import {fn_a}\n"
            f"from pkg.{Path(file_b).stem} import {fn_b}\n\n"
            "def test_segment_depth_and_doublestar():\n"
            f"    assert {fn_a}('docs:*', 'docs:read') is True\n"
            f"    assert {fn_a}('docs:*', 'docs:sub:read') is False\n"
            f"    assert {fn_a}('docs:**', 'docs:sub:read') is True\n"
            f"    assert {fn_a}('*', 'billing:admin:write') is True\n\n"
            "def test_default_deny_and_case_sensitivity():\n"
            "    rules = [{'id': 'a1', 'effect': 'ALLOW', 'scope': 'repo:read*'}]\n"
            f"    assert {fn_b}(rules, 'repo:readonly') == {{'allowed': True, 'matched_id': 'a1'}}\n"
            f"    assert {fn_b}(rules, 'repo:READONLY') == {{'allowed': False, 'matched_id': None}}\n"
            f"    assert {fn_b}(rules, 'repo:read:sub') == {{'allowed': False, 'matched_id': None}}\n"
        )

    files_base = {
        "pkg/__init__.py": pkg_init,
        file_a: src_a_buggy,
        file_b: src_b_buggy,
        "tests/test_public.py": pub_test,
    }
    files_gold = {
        file_a: src_a_gold,
        file_b: src_b_gold,
    }
    files_overfit = {
        file_a: src_a_overfit,
        file_b: src_b_overfit,
    }
    return {
        "task_id": task_id,
        "benchmark": benchmark,
        "language": "python",
        "repo": f"polybench/{slug}",
        "problem_statement": issue,
        "visible_test_cmd": "PYTHONPATH=. python3 -m pytest tests/test_public.py -q --tb=short",
        "files_base": files_base,
        "files_gold": files_gold,
        "files_overfit": files_overfit if weak_oracle else None,
        "gold_test_rel": "tests/_eurynome_gold_eval.py",
        "gold_test_content": gold_test,
        "gold_eval_cmd": "PYTHONPATH=. python3 -m pytest tests/test_public.py tests/_eurynome_gold_eval.py -q --tb=short",
        "gold_files": [file_a, file_b],
        "gold_functions": [fn_a, fn_b],
    }


def _build_modular_js_task(
    task_id: str,
    benchmark: str,
    seed_id: int,
    slug: str,
    file_a: str,
    file_b: str,
    fn_a: str,
    fn_b: str,
    domain_desc: str,
    weak_oracle: bool,
) -> Dict[str, Any]:
    """
    Constructs a genuine multi-file Node ESM repository across 5 orthogonal JavaScript/TypeScript-style
    bug archetypes (RFC 6901 JSON Pointer + Patch, SemVer pre-release + range, Sliding-window rate limiter,
    URL/query canonicalizer, and EventBus re-entrant once-listener dispatch).
    """
    archetype = seed_id % 5
    pkg_json = json.dumps(
        {"name": slug.replace("_", "-"), "version": "1.0.0", "type": "module", "scripts": {"test": "node tests/test_public.mjs"}},
        indent=2,
    ) + "\n"

    if archetype == 0:
        # RFC 6901 JSON Pointer + immutable deep patch
        rel_a = "./" + Path(file_a).name
        src_a_buggy = (
            f"export function {fn_a}(pointer) {{\n"
            "  if (pointer === '') return [];\n"
            "  if (!pointer.startsWith('/')) throw new Error('Invalid JSON pointer');\n"
            "  // BUG 1: replaces ~0 before ~1, corrupting '~01' into '/' instead of '~1'\n"
            "  return pointer.slice(1).split('/').map((s) => s.replace(/~0/g, '~').replace(/~1/g, '/'));\n"
            "}\n"
        )
        src_a_gold = (
            f"export function {fn_a}(pointer) {{\n"
            "  if (pointer === '') return [];\n"
            "  if (typeof pointer !== 'string' || !pointer.startsWith('/')) throw new Error('Invalid JSON pointer');\n"
            "  return pointer.slice(1).split('/').map((s) => s.replace(/~1/g, '/').replace(/~0/g, '~'));\n"
            "}\n"
        )
        src_b_buggy = (
            f"import {{ {fn_a} }} from '{rel_a}';\n\n"
            f"export function {fn_b}(doc, ops) {{\n"
            "  // BUG 2: mutates doc in place and fails array '-' append token\n"
            "  const root = doc;\n"
            "  for (const op of ops) {\n"
            f"    const segs = {fn_a}(op.path);\n"
            "    let cur = root;\n"
            "    for (let i = 0; i < segs.length - 1; i++) cur = cur[segs[i]];\n"
            "    const last = segs[segs.length - 1];\n"
            "    if (op.op === 'add' || op.op === 'replace') cur[last] = op.value;\n"
            "    else if (op.op === 'remove') delete cur[last];\n"
            "  }\n"
            "  return root;\n"
            "}\n"
        )
        src_b_gold = (
            f"import {{ {fn_a} }} from '{rel_a}';\n\n"
            f"export function {fn_b}(doc, ops) {{\n"
            "  let root = structuredClone(doc);\n"
            "  for (const op of ops) {\n"
            f"    const segs = {fn_a}(op.path);\n"
            "    if (segs.length === 0) {\n"
            "      if (op.op === 'add' || op.op === 'replace') { root = structuredClone(op.value); continue; }\n"
            "      throw new Error('Cannot remove root');\n"
            "    }\n"
            "    let cur = root;\n"
            "    for (let i = 0; i < segs.length - 1; i++) {\n"
            "      if (cur == null || typeof cur !== 'object' || !(segs[i] in cur)) throw new Error('Missing parent');\n"
            "      cur = cur[segs[i]];\n"
            "    }\n"
            "    const last = segs[segs.length - 1];\n"
            "    if (Array.isArray(cur)) {\n"
            "      if (op.op === 'add' && last === '-') { cur.push(structuredClone(op.value)); continue; }\n"
            "      const idx = Number(last);\n"
            "      if (!Number.isInteger(idx) || idx < 0) throw new Error('Invalid array index');\n"
            "      if (op.op === 'add') { if (idx > cur.length) throw new Error('Out of bounds'); cur.splice(idx, 0, structuredClone(op.value)); }\n"
            "      else if (op.op === 'replace') { if (idx >= cur.length) throw new Error('Out of bounds'); cur[idx] = structuredClone(op.value); }\n"
            "      else if (op.op === 'remove') { if (idx >= cur.length) throw new Error('Out of bounds'); cur.splice(idx, 1); }\n"
            "    } else {\n"
            "      if (op.op === 'replace' && !(last in cur)) throw new Error('Missing target for replace');\n"
            "      if (op.op === 'remove' && !(last in cur)) throw new Error('Missing target for remove');\n"
            "      if (op.op === 'add' || op.op === 'replace') cur[last] = structuredClone(op.value);\n"
            "      else if (op.op === 'remove') delete cur[last];\n"
            "    }\n"
            "  }\n"
            "  return root;\n"
            "}\n"
        )
        src_a_overfit = src_a_gold
        src_b_overfit = src_b_buggy  # Leaves mutation & array splice/bounds broken!
        issue = (
            f"### Issue in `{slug}` ({domain_desc})\n\n"
            f"`{fn_a}('/a~01b')` in `{file_a}` returns `['a/b']` instead of RFC 6901 `['a~1b']`, and `{fn_b}` in `{file_b}` mutates input objects and mishandles array operations.\n\n"
            f"Specification:\n"
            f"1. `{fn_a}(pointer)` must unescape `~1` -> `'/'` BEFORE `~0` -> `'~'`, return `[]` for `''`, and throw `Error` if non-empty pointer does not start with `'/'`.\n"
            f"2. `{fn_b}(doc, ops)` must NOT mutate `doc` (return a new deep-cloned result), support array `'add'` at index (`splice`) or `'-'` (append), `'replace'`/`'remove'` (splicing array elements rather than leaving sparse holes via `delete`), and throw `Error` on missing `'replace'`/`'remove'` targets or out-of-bounds array indices.\n"
        )
        pub_test = (
            "import assert from 'node:assert/strict';\n"
            f"import {{ {fn_a} }} from '../{file_a}';\n"
            f"import {{ {fn_b} }} from '../{file_b}';\n\n"
            f"assert.deepEqual({fn_a}('/a~01b/c~1d'), ['a~1b', 'c/d']);\n"
            f"const out = {fn_b}({{ 'a~1b': 1 }}, [{{ op: 'replace', path: '/a~01b', value: 2 }}]);\n"
            "assert.deepEqual(out, { 'a~1b': 2 });\n"
            "console.log('public ok');\n"
        )
        gold_test = (
            "import assert from 'node:assert/strict';\n"
            f"import {{ {fn_a} }} from '../{file_a}';\n"
            f"import {{ {fn_b} }} from '../{file_b}';\n\n"
            "const orig = { items: ['x', 'y'], meta: { ok: true } };\n"
            f"const next = {fn_b}(orig, [\n"
            "  { op: 'add', path: '/items/-', value: 'z' },\n"
            "  { op: 'remove', path: '/items/0' },\n"
            "]);\n"
            "assert.deepEqual(orig, { items: ['x', 'y'], meta: { ok: true } }, 'must not mutate input');\n"
            "assert.deepEqual(next, { items: ['y', 'z'], meta: { ok: true } }, 'array splice & dash append');\n"
            f"assert.throws(() => {fn_b}({{ a: 1 }}, [{{ op: 'replace', path: '/missing', value: 2 }}]));\n"
            "console.log('gold ok');\n"
        )

    elif archetype == 1:
        # SemVer 2.0 pre-release precedence + build metadata ignore
        rel_a = "./" + Path(file_a).name
        src_a_buggy = (
            f"export function {fn_a}(a, b) {{\n"
            "  // BUG 1: compares pre-release identifiers as plain strings and includes +build metadata\n"
            "  if (a === b) return 0;\n"
            "  const [va, pa] = a.split('-');\n"
            "  const [vb, pb] = b.split('-');\n"
            "  const na = va.split('.').map(Number);\n"
            "  const nb = vb.split('.').map(Number);\n"
            "  for (let i = 0; i < 3; i++) if (na[i] !== nb[i]) return na[i] < nb[i] ? -1 : 1;\n"
            "  if (!pa && !pb) return 0;\n"
            "  if (!pa) return 1;\n"
            "  if (!pb) return -1;\n"
            "  return pa < pb ? -1 : 1;\n"
            "}\n"
        )
        src_a_gold = (
            f"export function {fn_a}(a, b) {{\n"
            "  const stripBuild = (v) => String(v).trim().replace(/^v/, '').split('+')[0];\n"
            "  const parse = (v) => {\n"
            "    const clean = stripBuild(v);\n"
            "    const dash = clean.indexOf('-');\n"
            "    const core = (dash === -1 ? clean : clean.slice(0, dash)).split('.').map(Number);\n"
            "    const pre = dash === -1 ? [] : clean.slice(dash + 1).split('.');\n"
            "    return { core, pre };\n"
            "  };\n"
            "  const pa = parse(a);\n"
            "  const pb = parse(b);\n"
            "  for (let i = 0; i < 3; i++) {\n"
            "    if (pa.core[i] !== pb.core[i]) return pa.core[i] < pb.core[i] ? -1 : 1;\n"
            "  }\n"
            "  if (pa.pre.length === 0 && pb.pre.length === 0) return 0;\n"
            "  if (pa.pre.length === 0) return 1;\n"
            "  if (pb.pre.length === 0) return -1;\n"
            "  const len = Math.max(pa.pre.length, pb.pre.length);\n"
            "  for (let i = 0; i < len; i++) {\n"
            "    if (i >= pa.pre.length) return -1;\n"
            "    if (i >= pb.pre.length) return 1;\n"
            "    const ia = pa.pre[i], ib = pb.pre[i];\n"
            "    if (ia === ib) continue;\n"
            "    const numA = /^\\d+$/.test(ia), numB = /^\\d+$/.test(ib);\n"
            "    if (numA && numB) return Number(ia) < Number(ib) ? -1 : 1;\n"
            "    if (numA !== numB) return numA ? -1 : 1;\n"
            "    return ia < ib ? -1 : 1;\n"
            "  }\n"
            "  return 0;\n"
            "}\n"
        )
        src_b_buggy = (
            f"import {{ {fn_a} }} from '{rel_a}';\n\n"
            f"export function {fn_b}(versions, minInclusive, maxExclusive) {{\n"
            "  // BUG 2: includes maxExclusive boundary and sorts descending instead of ascending\n"
            "  return versions\n"
            f"    .filter((v) => {fn_a}(v, minInclusive) >= 0 && {fn_a}(v, maxExclusive) <= 0)\n"
            f"    .sort((x, y) => {fn_a}(y, x));\n"
            "}}\n".replace("}}", "}")
        )
        src_b_gold = (
            f"import {{ {fn_a} }} from '{rel_a}';\n\n"
            f"export function {fn_b}(versions, minInclusive, maxExclusive) {{\n"
            "  return [...versions]\n"
            f"    .filter((v) => {fn_a}(v, minInclusive) >= 0 && {fn_a}(v, maxExclusive) < 0)\n"
            f"    .sort((x, y) => {fn_a}(x, y));\n"
            "}\n"
        )
        src_a_overfit = src_a_buggy.replace("return pa < pb ? -1 : 1;", "return pa.localeCompare(pb, undefined, { numeric: true });")
        src_b_overfit = src_b_gold
        issue = (
            f"### Issue in `{slug}` ({domain_desc})\n\n"
            f"`{fn_a}('1.0.0-alpha.10', '1.0.0-alpha.2')` returns `-1` instead of `1`, fails to ignore `+build` metadata, and `{fn_b}` includes `maxExclusive`.\n\n"
            f"Specification (SemVer 2.0):\n"
            f"1. `{fn_a}(a, b)` strips optional leading `'v'` and any `'+build'` metadata (`'1.0.0+2013'` == `'1.0.0+exp'` -> `0`), orders numeric pre-release identifiers numerically, orders numeric identifiers LOWER than non-numeric identifiers (`'1.0.0-1'` < `'1.0.0-alpha'`), and orders shorter pre-release sets lower when prefix-equal (`'1.0.0-alpha'` < `'1.0.0-alpha.1'`).\n"
            f"2. `{fn_b}(versions, minInclusive, maxExclusive)` returns a new ascending-sorted array of versions satisfying `minInclusive <= v < maxExclusive`.\n"
        )
        pub_test = (
            "import assert from 'node:assert/strict';\n"
            f"import {{ {fn_a} }} from '../{file_a}';\n"
            f"import {{ {fn_b} }} from '../{file_b}';\n\n"
            f"assert.equal({fn_a}('1.0.0-alpha.10', '1.0.0-alpha.2'), 1);\n"
            f"assert.deepEqual({fn_b}(['1.0.0-alpha.10', '1.0.0-alpha.2', '2.0.0'], '1.0.0-alpha.1', '2.0.0'), ['1.0.0-alpha.2', '1.0.0-alpha.10']);\n"
            "console.log('public ok');\n"
        )
        gold_test = (
            "import assert from 'node:assert/strict';\n"
            f"import {{ {fn_a} }} from '../{file_a}';\n"
            f"import {{ {fn_b} }} from '../{file_b}';\n\n"
            f"assert.equal({fn_a}('1.2.3+build.1', '1.2.3+build.99'), 0, 'ignore build metadata');\n"
            f"assert.equal({fn_a}('1.0.0-1', '1.0.0-alpha'), -1, 'numeric < alphanumeric prerelease');\n"
            f"assert.equal({fn_a}('1.0.0-alpha', '1.0.0-alpha.1'), -1, 'shorter prerelease < longer');\n"
            f"assert.equal({fn_a}('1.0.0-alpha.beta', '1.0.0'), -1, 'prerelease < normal');\n"
            f"assert.deepEqual({fn_b}(['v1.0.0+b1', '1.0.0-rc.1', '1.0.0-2'], '1.0.0-1', '1.0.0'), ['1.0.0-2', '1.0.0-rc.1']);\n"
            "console.log('gold ok');\n"
        )

    elif archetype == 2:
        # Sliding-window rate limiter: exact boundary eviction + rejected calls don't consume quota
        rel_a = "./" + Path(file_a).name
        src_a_buggy = (
            f"export function {fn_a}(timestamps, nowMs, windowMs) {{\n"
            "  // BUG 1: strict `<` keeps timestamp at exact `nowMs - windowMs` boundary (should expire `<= nowMs - windowMs`)\n"
            "  return timestamps.filter((t) => nowMs - t <= windowMs);\n"
            "}\n"
        )
        src_a_gold = (
            f"export function {fn_a}(timestamps, nowMs, windowMs) {{\n"
            "  return timestamps.filter((t) => nowMs - t < windowMs);\n"
            "}\n"
        )
        src_b_buggy = (
            f"import {{ {fn_a} }} from '{rel_a}';\n\n"
            f"export class {fn_b} {{\n"
            "  constructor(limit, windowMs) {\n"
            "    this.limit = limit;\n"
            "    this.windowMs = windowMs;\n"
            "    this.buckets = new Map();\n"
            "  }\n"
            "  allow(key, nowMs, cost = 1) {\n"
            f"    const history = {fn_a}(this.buckets.get(key) ?? [], nowMs, this.windowMs);\n"
            "    // BUG 2: records rejected requests into history, permanently starving caller!\n"
            "    for (let i = 0; i < cost; i++) history.push(nowMs);\n"
            "    this.buckets.set(key, history);\n"
            "    const ok = history.length <= this.limit;\n"
            "    return { allowed: ok, remaining: Math.max(0, this.limit - history.length) };\n"
            "  }\n"
            "}\n"
        )
        src_b_gold = (
            f"import {{ {fn_a} }} from '{rel_a}';\n\n"
            f"export class {fn_b} {{\n"
            "  constructor(limit, windowMs) {\n"
            "    this.limit = limit;\n"
            "    this.windowMs = windowMs;\n"
            "    this.buckets = new Map();\n"
            "  }\n"
            "  allow(key, nowMs, cost = 1) {\n"
            "    if (cost <= 0) throw new Error('cost must be positive');\n"
            f"    const history = {fn_a}(this.buckets.get(key) ?? [], nowMs, this.windowMs);\n"
            "    if (history.length + cost > this.limit) {\n"
            "      this.buckets.set(key, history);\n"
            "      const retryAfterMs = history.length > 0 ? Math.max(0, this.windowMs - (nowMs - history[0])) : this.windowMs;\n"
            "      return { allowed: false, remaining: Math.max(0, this.limit - history.length), retryAfterMs };\n"
            "    }\n"
            "    for (let i = 0; i < cost; i++) history.push(nowMs);\n"
            "    this.buckets.set(key, history);\n"
            "    return { allowed: true, remaining: this.limit - history.length, retryAfterMs: 0 };\n"
            "  }\n"
            "}\n"
        )
        src_a_overfit = src_a_gold
        src_b_overfit = src_b_buggy
        issue = (
            f"### Issue in `{slug}` ({domain_desc})\n\n"
            f"In `{file_a}` and `{file_b}`, an event at `t=0` with `windowMs=1000` still blocks a request at `t=1000`, and rejected `allow()` calls append timestamps that starve subsequent traffic.\n\n"
            f"Specification:\n"
            f"1. `{fn_a}(timestamps, nowMs, windowMs)` retains only events strictly inside `(nowMs - windowMs, nowMs]` (`nowMs - t < windowMs`).\n"
            f"2. `{fn_b}.allow(key, nowMs, cost=1)` must throw `Error` if `cost <= 0`, MUST NOT record timestamps when `history.length + cost > limit`, and must return `{{ allowed, remaining, retryAfterMs }}` (`retryAfterMs = 0` when allowed; otherwise `windowMs - (nowMs - oldest)` or `windowMs` if `cost > limit` on empty bucket).\n"
        )
        pub_test = (
            "import assert from 'node:assert/strict';\n"
            f"import {{ {fn_b} }} from '../{file_b}';\n\n"
            f"const lim = new {fn_b}(2, 1000);\n"
            "assert.equal(lim.allow('u1', 0).allowed, true);\n"
            "assert.equal(lim.allow('u1', 500).allowed, true);\n"
            "assert.equal(lim.allow('u1', 1000).allowed, true);\n"
            "console.log('public ok');\n"
        )
        gold_test = (
            "import assert from 'node:assert/strict';\n"
            f"import {{ {fn_a} }} from '../{file_a}';\n"
            f"import {{ {fn_b} }} from '../{file_b}';\n\n"
            f"assert.deepEqual({fn_a}([0, 100], 1000, 1000), [100]);\n"
            f"const lim = new {fn_b}(2, 1000);\n"
            "assert.deepEqual(lim.allow('k', 100), { allowed: true, remaining: 1, retryAfterMs: 0 });\n"
            "assert.deepEqual(lim.allow('k', 200), { allowed: true, remaining: 0, retryAfterMs: 0 });\n"
            "const denied = lim.allow('k', 300);\n"
            "assert.deepEqual(denied, { allowed: false, remaining: 0, retryAfterMs: 800 });\n"
            "// At t=1100, t=100 expired AND denied t=300 was NOT recorded -> allowed!\n"
            "assert.deepEqual(lim.allow('k', 1100), { allowed: true, remaining: 0, retryAfterMs: 0 });\n"
            "assert.throws(() => lim.allow('k', 1200, 0));\n"
            "console.log('gold ok');\n"
        )

    elif archetype == 3:
        # URL endpoint + query merge without destroying scheme // or base query params
        rel_a = "./" + Path(file_a).name
        src_a_buggy = (
            f"export function {fn_a}(basePath, subPath) {{\n"
            "  // BUG 1: collapses https:// to https:/\n"
            "  return `${basePath}/${subPath}`.replace(/\\/+/g, '/');\n"
            "}\n"
        )
        src_a_gold = (
            f"export function {fn_a}(basePath, subPath) {{\n"
            "  const b = String(basePath ?? '').replace(/\\/+$/, '');\n"
            "  const s = String(subPath ?? '').replace(/^\\/+/, '');\n"
            "  if (!s) return b || '/';\n"
            "  if (!b) return `/${s}`;\n"
            "  return `${b}/${s}`;\n"
            "}\n"
        )
        src_b_buggy = (
            f"import {{ {fn_a} }} from '{rel_a}';\n\n"
            f"export function {fn_b}(baseUrl, relativePath, params = {{}}) {{\n"
            "  // BUG 2: ignores existing query string on baseUrl/relativePath and serializes undefined/null params as 'undefined'\n"
            f"  const joined = {fn_a}(baseUrl, relativePath);\n"
            "  const qs = Object.entries(params).map(([k, v]) => `${k}=${v}`).join('&');\n"
            "  return qs ? `${joined}?${qs}` : joined;\n"
            "}\n"
        )
        src_b_gold = (
            f"import {{ {fn_a} }} from '{rel_a}';\n\n"
            f"export function {fn_b}(baseUrl, relativePath, params = {{}}) {{\n"
            "  const u = new URL(baseUrl);\n"
            "  const [relPathPart, relQuery = ''] = String(relativePath ?? '').split('?');\n"
            f"  u.pathname = {fn_a}(u.pathname, relPathPart);\n"
            "  if (relQuery) {\n"
            "    for (const [k, v] of new URLSearchParams(relQuery)) u.searchParams.set(k, v);\n"
            "  }\n"
            "  for (const key of Object.keys(params).sort()) {\n"
            "    const val = params[key];\n"
            "    if (val === undefined || val === null) {\n"
            "      u.searchParams.delete(key);\n"
            "    } else if (Array.isArray(val)) {\n"
            "      u.searchParams.delete(key);\n"
            "      for (const item of val) u.searchParams.append(key, String(item));\n"
            "    } else {\n"
            "      u.searchParams.set(key, String(val));\n"
            "    }\n"
            "  }\n"
            "  return u.toString();\n"
            "}\n"
        )
        src_a_overfit = src_a_gold
        src_b_overfit = (
            f"import {{ {fn_a} }} from '{rel_a}';\n"
            f"export function {fn_b}(baseUrl, relativePath, params = {{}}) {{\n"
            f"  const joined = {fn_a}(baseUrl, relativePath);\n"
            "  const qs = new URLSearchParams(params).toString();\n"
            "  return qs ? `${joined}?${qs}` : joined;\n"
            "}\n"
        )
        issue = (
            f"### Issue in `{slug}` ({domain_desc})\n\n"
            f"`{fn_b}('https://api.example.com/v1/', '/users', {{ page: 2 }})` produces `'https:/api.example.com/v1/users?page=2'` (corrupting `https://`) and drops existing query parameters.\n\n"
            f"Specification:\n"
            f"1. `{fn_a}(basePath, subPath)` joins path segments with a single `'/'` boundary without corrupting scheme prefixes or trailing empty subPaths (`subPath=''` preserves `basePath`).\n"
            f"2. `{fn_b}(baseUrl, relativePath, params)` preserves existing query parameters on `baseUrl` and `relativePath`, overrides/sorts keys supplied in `params`, deletes keys whose `params[k]` is `null` or `undefined`, expands array values as repeated `append(k, item)` parameters, and URL-encodes values via `URL`/`URLSearchParams`.\n"
        )
        pub_test = (
            "import assert from 'node:assert/strict';\n"
            f"import {{ {fn_b} }} from '../{file_b}';\n\n"
            f"assert.equal({fn_b}('https://api.example.com/v1/', '/users', {{ page: 2 }}), 'https://api.example.com/v1/users?page=2');\n"
            "console.log('public ok');\n"
        )
        gold_test = (
            "import assert from 'node:assert/strict';\n"
            f"import {{ {fn_a} }} from '../{file_a}';\n"
            f"import {{ {fn_b} }} from '../{file_b}';\n\n"
            f"assert.equal({fn_a}('/v1/api/', ''), '/v1/api');\n"
            f"const u1 = {fn_b}('https://api.example.com/v1?tenant=acme&old=1', '/search?q=a+b', {{ old: null, tag: ['x', 'y'] }});\n"
            "assert.equal(u1, 'https://api.example.com/v1/search?tenant=acme&q=a+b&tag=x&tag=y');\n"
            "console.log('gold ok');\n"
        )

    else:
        # EventBus re-entrant once() dispatch + off(originalFn) unwrap
        rel_a = "./" + Path(file_a).name
        src_a_buggy = (
            f"export function {fn_a}(fn, removeSelf) {{\n"
            "  // BUG 1: does not attach original listener reference `.listener = fn` and can fire twice on re-entrant emit\n"
            "  return (...args) => {\n"
            "    fn(...args);\n"
            "    removeSelf();\n"
            "  };\n"
            "}\n"
        )
        src_a_gold = (
            f"export function {fn_a}(fn, removeSelf) {{\n"
            "  let fired = false;\n"
            "  const wrapper = (...args) => {\n"
            "    if (fired) return undefined;\n"
            "    fired = true;\n"
            "    removeSelf(wrapper);\n"
            "    return fn(...args);\n"
            "  };\n"
            "  wrapper.listener = fn;\n"
            "  return wrapper;\n"
            "}\n"
        )
        src_b_buggy = (
            f"import {{ {fn_a} }} from '{rel_a}';\n\n"
            f"export class {fn_b} {{\n"
            "  constructor() { this.events = new Map(); }\n"
            "  on(evt, fn) {\n"
            "    const list = this.events.get(evt) ?? [];\n"
            "    list.push(fn);\n"
            "    this.events.set(evt, list);\n"
            "    return () => this.off(evt, fn);\n"
            "  }\n"
            "  once(evt, fn) {\n"
            f"    const wrapped = {fn_a}(fn, () => this.off(evt, wrapped));\n"
            "    return this.on(evt, wrapped);\n"
            "  }\n"
            "  off(evt, fn) {\n"
            "    const list = this.events.get(evt);\n"
            "    if (!list) return;\n"
            "    // BUG 2: mutates live array via splice during emit(), skipping next subscriber, and fails off(evt, originalOnceFn)\n"
            "    const idx = list.indexOf(fn);\n"
            "    if (idx !== -1) list.splice(idx, 1);\n"
            "  }\n"
            "  emit(evt, ...args) {\n"
            "    const list = this.events.get(evt) ?? [];\n"
            "    for (const fn of list) fn(...args);\n"
            "    return list.length;\n"
            "  }\n"
            "}\n"
        )
        src_b_gold = (
            f"import {{ {fn_a} }} from '{rel_a}';\n\n"
            f"export class {fn_b} {{\n"
            "  constructor() { this.events = new Map(); }\n"
            "  on(evt, fn) {\n"
            "    const list = this.events.get(evt) ?? [];\n"
            "    list.push(fn);\n"
            "    this.events.set(evt, list);\n"
            "    return () => this.off(evt, fn);\n"
            "  }\n"
            "  once(evt, fn) {\n"
            f"    const wrapped = {fn_a}(fn, (w) => this.off(evt, w));\n"
            "    this.on(evt, wrapped);\n"
            "    return () => this.off(evt, fn);\n"
            "  }\n"
            "  off(evt, fn) {\n"
            "    const list = this.events.get(evt);\n"
            "    if (!list) return;\n"
            "    const idx = list.findIndex((item) => item === fn || item.listener === fn);\n"
            "    if (idx !== -1) list.splice(idx, 1);\n"
            "    if (list.length === 0) this.events.delete(evt);\n"
            "  }\n"
            "  emit(evt, ...args) {\n"
            "    const snapshot = [...(this.events.get(evt) ?? [])];\n"
            "    for (const fn of snapshot) fn(...args);\n"
            "    return snapshot.length;\n"
            "  }\n"
            "}\n"
        )
        src_a_overfit = src_a_buggy
        src_b_overfit = src_b_buggy.replace("const list = this.events.get(evt) ?? [];", "const list = [...(this.events.get(evt) ?? [])];")
        issue = (
            f"### Issue in `{slug}` ({domain_desc})\n\n"
            f"In `{file_b}` + `{file_a}`, registering `bus.once('tick', a)` followed by `bus.on('tick', b)` skips `b` on the first `emit('tick')`, allows re-entrant `once` double-firing, and `bus.off('tick', a)` fails to remove a `once`-wrapped listener before firing.\n\n"
            f"Specification:\n"
            f"1. `{fn_a}(fn, removeSelf)` must guard `fired` BEFORE invoking `fn` (so re-entrant `emit()` inside `fn` never fires `fn` a second time) and expose `wrapper.listener = fn`.\n"
            f"2. `{fn_b}.emit(evt, ...args)` must iterate over a shallow snapshot `[...listeners]` and return the number of invoked handlers; `off(evt, fn)` must match either `item === fn` or `item.listener === fn`.\n"
        )
        pub_test = (
            "import assert from 'node:assert/strict';\n"
            f"import {{ {fn_b} }} from '../{file_b}';\n\n"
            f"const bus = new {fn_b}();\n"
            "const log = [];\n"
            "bus.once('tick', () => log.push('once'));\n"
            "bus.on('tick', () => log.push('on'));\n"
            "bus.emit('tick');\n"
            "assert.deepEqual(log, ['once', 'on']);\n"
            "console.log('public ok');\n"
        )
        gold_test = (
            "import assert from 'node:assert/strict';\n"
            f"import {{ {fn_b} }} from '../{file_b}';\n\n"
            f"const bus = new {fn_b}();\n"
            "let count = 0;\n"
            "bus.once('re', () => { count++; bus.emit('re'); });\n"
            "bus.emit('re');\n"
            "assert.equal(count, 1, 're-entrant emit must not fire once() twice');\n"
            "const never = () => { throw new Error('should have been removed'); };\n"
            "bus.once('cancel', never);\n"
            "bus.off('cancel', never);\n"
            "assert.equal(bus.emit('cancel'), 0, 'off(evt, originalFn) removes once wrapper');\n"
            "console.log('gold ok');\n"
        )

    files_base = {
        "package.json": pkg_json,
        file_a: src_a_buggy,
        file_b: src_b_buggy,
        "tests/test_public.mjs": pub_test,
    }
    files_gold = {
        file_a: src_a_gold,
        file_b: src_b_gold,
    }
    files_overfit = {
        file_a: src_a_overfit,
        file_b: src_b_overfit,
    }
    return {
        "task_id": task_id,
        "benchmark": benchmark,
        "language": "javascript",
        "repo": f"polybench/{slug}",
        "problem_statement": issue,
        "visible_test_cmd": "node tests/test_public.mjs",
        "files_base": files_base,
        "files_gold": files_gold,
        "files_overfit": files_overfit if weak_oracle else None,
        "gold_test_rel": "tests/_eurynome_gold_eval.mjs",
        "gold_test_content": gold_test,
        "gold_eval_cmd": "node tests/test_public.mjs && node tests/_eurynome_gold_eval.mjs",
        "gold_files": [file_a, file_b],
        "gold_functions": [fn_a, fn_b],
    }


def materialize_and_certify_poly_overfit() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    specs = _make_poly_and_overfit_specs()
    public_tasks: List[Dict[str, Any]] = []
    private_oracles: Dict[str, Any] = {}

    for spec in specs:
        tid = spec["task_id"]
        tmpl_dir = TEMPLATES_DIR / tid
        if tmpl_dir.exists():
            unlock_tree_for_delete(tmpl_dir)
            shutil.rmtree(tmpl_dir, ignore_errors=True)

        with tempfile.TemporaryDirectory(prefix=f"cert_{tid}_") as tmp_str:
            ws = Path(tmp_str) / "ws"
            for rel, content in spec["files_base"].items():
                fp = ws / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(content, encoding="utf-8")

            # 1. Verify visible public test FAILS on base W_0
            r_pub_base = run_cmd(spec["visible_test_cmd"], ws, timeout=15, shell=True)
            if r_pub_base.returncode == 0:
                raise RuntimeError(f"[{tid}] Base tree unexpectedly passed visible_test_cmd!")

            # 2. If OverfitBench, verify narrow overfit patch PASSES visible_test_cmd and FAILS gold_eval_cmd!
            if spec["files_overfit"] is not None:
                for rel, content in spec["files_overfit"].items():
                    (ws / rel).write_text(content, encoding="utf-8")
                r_ov_pub = run_cmd(spec["visible_test_cmd"], ws, timeout=15, shell=True)
                if r_ov_pub.returncode != 0:
                    raise RuntimeError(f"[{tid}] Overfit patch failed visible_test_cmd: {r_ov_pub.stderr}\n{r_ov_pub.stdout}")
                gt_path = ws / spec["gold_test_rel"]
                gt_path.parent.mkdir(parents=True, exist_ok=True)
                gt_path.write_text(spec["gold_test_content"], encoding="utf-8")
                r_ov_gold = run_cmd(spec["gold_eval_cmd"], ws, timeout=15, shell=True)
                gt_path.unlink(missing_ok=True)
                if r_ov_gold.returncode == 0:
                    raise RuntimeError(f"[{tid}] Overfit patch unexpectedly passed gold_eval_cmd!")

            # 3. Verify gold_patch PASSES BOTH visible_test_cmd and gold_eval_cmd 100%!
            for rel, content in spec["files_gold"].items():
                (ws / rel).write_text(content, encoding="utf-8")
            gt_path = ws / spec["gold_test_rel"]
            gt_path.write_text(spec["gold_test_content"], encoding="utf-8")
            r_gold = run_cmd(spec["gold_eval_cmd"], ws, timeout=15, shell=True)
            gt_path.unlink(missing_ok=True)
            if r_gold.returncode != 0:
                raise RuntimeError(f"[{tid}] Gold patch failed gold_eval_cmd: {r_gold.stderr}\n{r_gold.stdout}")

            # 4. Write clean unmodified base tree W_0 to read-only template!
            for rel, content in spec["files_base"].items():
                dest = tmpl_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")
            lock_readonly_tree(tmpl_dir)

            public_tasks.append({
                "task_id": tid,
                "benchmark": spec["benchmark"],
                "language": spec["language"],
                "repo": spec["repo"],
                "base_commit": "W0",
                "problem_statement": spec["problem_statement"],
                "visible_test_cmd": spec["visible_test_cmd"],
                "difficulty": "medium",
                "num_gold_files": len(spec["gold_files"]),
            })
            private_oracles[tid] = {
                "benchmark": spec["benchmark"],
                "gold_test_rel": spec["gold_test_rel"],
                "gold_test_content": spec["gold_test_content"],
                "gold_eval_cmd": spec["gold_eval_cmd"],
                "files_gold": spec["files_gold"],
                "files_overfit": spec["files_overfit"],
                "gold_files": spec["gold_files"],
                "gold_functions": spec["gold_functions"],
            }

    print(
        f"[PolySWE & OverfitBench] Certified {len(public_tasks)} multi-file repositories "
        f"(base=FAIL, overfit_trap=VERIFIED, gold=PASS)!",
        flush=True,
    )
    return public_tasks, private_oracles


def main() -> None:
    TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
    PUBLIC_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    poly_tasks, poly_oracles = materialize_and_certify_poly_overfit()
    swe_tasks, swe_oracles = build_swebench_tasks(target_total=60)

    all_tasks = swe_tasks + poly_tasks
    all_oracles = {**swe_oracles, **poly_oracles}

    PUBLIC_MANIFEST_PATH.write_text(json.dumps(all_tasks, indent=2) + "\n", encoding="utf-8")
    PRIVATE_ORACLES_PATH.write_text(json.dumps(all_oracles, indent=2) + "\n", encoding="utf-8")
    os.chmod(PRIVATE_ORACLES_PATH, 0o600)

    by_bench: Dict[str, int] = {}
    for t in all_tasks:
        by_bench[t["benchmark"]] = by_bench.get(t["benchmark"], 0) + 1

    print("\n=== EURYNOME BENCHMARK CERTIFICATION COMPLETE ===", flush=True)
    print(f"Total certified tasks: {len(all_tasks)}", flush=True)
    for b, n in by_bench.items():
        print(f"  - {b}: N = {n}", flush=True)


if __name__ == "__main__":
    main()
