#!/usr/bin/env python3
"""
benchmarks/run_experiments.py — Multi-Key Concurrent Real-GT Benchmark Runner & Offline Grader.

Executes:
  - Wave 1 (main): 75 stratified tasks x 9 methods x 2 primary backbones (gpt-6-astra, gpt-5.6-sol)
  - Wave 2 (ablation): Identical 75 tasks (30 SWE-bench Verified + 25 PolySWE + 20 OverfitBench) x 7 ablations
    on gpt-6-astra (paired against full EURYNOME on the exact same 75 tasks)
  - Wave 3 (scaling): Nested 30-task stratified subset x budget and sensitivity sweeps
  - Wave 4 (frontier): Nested 30-task stratified subset x frontier backbones (gpt-6.2-astra, gpt-6.1-sol)
    comparing OpenCode-ReAct, SWE-agent, SWE-Search, and EURYNOME
  - Wave 5 (concordance): Offline patch-level validation of CDTO certification concordance across
    45 reference gold patches and 40 pre-authored OverfitBench overfitted fixture patches

Strict Secret Hygiene:
  - Reads credentials ONLY from /tmp/.eurynome_eval_secret.json (outside repo).
  - Never logs or writes base_url or API keys anywhere.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from harnesses import (
    BudgetConfig,
    LoadBalancedLLMClient,
    TrajectoryOutcome,
    clone_cow_workspace,
    discover_on_disk_test_cmd,
    fast_rmtree,
    run_method_on_task,
    run_sandbox_cmd,
    safe_write_file,
    save_ast_caches,
    scg_index_and_slice,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_ROOT = Path("/tmp/eurynome_bench_cache")
TEMPLATES_DIR = CACHE_ROOT / "templates"
PRIVATE_ORACLES_PATH = CACHE_ROOT / "private_oracles.json"
WORK_SAND_ROOT = Path("/tmp/eurynome_live_sandboxes")
SECRET_PATH = Path("/tmp/.eurynome_eval_secret.json")

MANIFEST_PATH = REPO_ROOT / "benchmarks" / "tasks_manifest.json"
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
RAW_JSONL_PATH = RESULTS_DIR / "raw_runs.jsonl"
CONCORDANCE_PATH = RESULTS_DIR / "cdto_concordance.json"

MAIN_METHODS = [
    "OpenCode-ReAct",
    "OpenCode-BestOf3",
    "SWE-agent",
    "AutoCodeRover",
    "Agentless",
    "SWE-Search",
    "AgentDiet",
    "FlowPlan-CFG",
    "EURYNOME",
]

ABLATION_CONFIGS: Dict[str, BudgetConfig] = {
    "EURYNOME-w/o-SCG": BudgetConfig(enable_scg=False),
    "EURYNOME-w/o-CDTO-Carve": BudgetConfig(enable_cdto_carve=False),
    "EURYNOME-w/o-CDTO-Div": BudgetConfig(enable_cdto_div=False),
    "EURYNOME-w/o-DUCS": BudgetConfig(enable_ducs=False, branch_width_k=1),
    "EURYNOME-DUCS-Thompson": BudgetConfig(allocation_policy="thompson"),
    "EURYNOME-DUCS-UCT": BudgetConfig(allocation_policy="uct"),
    "EURYNOME-DUCS-Softmax": BudgetConfig(allocation_policy="softmax"),
}


def load_eval_client() -> LoadBalancedLLMClient:
    if not SECRET_PATH.exists():
        raise FileNotFoundError("Missing evaluation credential file in /tmp")
    sec = json.loads(SECRET_PATH.read_text(encoding="utf-8"))
    return LoadBalancedLLMClient(base_url=sec["base_url"], api_keys=sec["keys"], default_timeout=165.0)


def _prepare_gold_eval_sandbox(task_id: str, oracle: Dict[str, Any], eval_tag: str) -> Tuple[Path, bool, str]:
    tmpl = TEMPLATES_DIR / task_id
    eval_ws = WORK_SAND_ROOT / f"eval_{task_id}_{eval_tag}_{threading.get_ident()}"
    clone_cow_workspace(tmpl, eval_ws)
    if oracle["benchmark"] == "SWE-bench Verified":
        tp_path = eval_ws.parent / f"tp_{task_id}_{threading.get_ident()}.patch"
        tp_path.write_text(oracle["test_patch"], encoding="utf-8")
        try:
            for line in oracle["test_patch"].splitlines():
                if line.startswith("+++ b/"):
                    tf = eval_ws / line[6:].strip()
                    if tf.exists():
                        cur_txt = tf.read_text(encoding="utf-8", errors="replace")
                        safe_write_file(eval_ws, line[6:].strip(), cur_txt)
            ap = subprocess.run(
                ["git", "apply", "--whitespace=nowarn", str(tp_path)],
                cwd=str(eval_ws),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=12,
            )
            if ap.returncode != 0:
                return eval_ws, False, ""
        finally:
            tp_path.unlink(missing_ok=True)
    else:
        safe_write_file(eval_ws, oracle["gold_test_rel"], oracle["gold_test_content"])

    gold_cmd = oracle["gold_eval_cmd"]
    if "pytest" in gold_cmd and " -x" not in gold_cmd:
        gold_cmd = gold_cmd.replace("pytest ", "pytest -x ", 1)
    return eval_ws, True, gold_cmd


def grade_trajectory_offline(
    outcome: TrajectoryOutcome,
    task: Dict[str, Any],
    oracle: Dict[str, Any],
    wave: str,
    sweep_tag: str = "default",
) -> Dict[str, Any]:
    tid = task["task_id"]
    snaps = outcome.step_diffs
    if len(snaps) <= 1:
        snaps_to_check = snaps
    else:
        idxs = sorted({0, len(snaps) // 2, len(snaps) - 1})
        snaps_to_check = [snaps[i] for i in idxs]

    has_any_edits = bool(outcome.final_modified_files) or any(bool(s["files"]) for s in snaps_to_check)
    first_pass_turn: Optional[int] = None
    had_any_gold_pass = False
    resolved = False

    if has_any_edits:
        tmpl = TEMPLATES_DIR / tid
        eval_ws, ok_prep, gold_cmd = _prepare_gold_eval_sandbox(tid, oracle, f"grade_{outcome.method}")
        try:
            if ok_prep:
                eval_memo: Dict[int, bool] = {}
                prev_written: List[str] = []

                def _eval_snapshot(mod_map: Dict[str, str]) -> bool:
                    nonlocal prev_written
                    if not mod_map:
                        return False
                    h_key = hash(json.dumps(mod_map, sort_keys=True))
                    if h_key in eval_memo:
                        return eval_memo[h_key]
                    # Restore any file modified by previous snapshot that is absent in current mod_map
                    for old_rel in prev_written:
                        if old_rel not in mod_map:
                            orig_fp = tmpl / old_rel
                            if orig_fp.is_file():
                                safe_write_file(eval_ws, old_rel, orig_fp.read_text(encoding="utf-8", errors="replace"))
                            elif (eval_ws / old_rel).exists():
                                (eval_ws / old_rel).unlink(missing_ok=True)
                    for rel, content in mod_map.items():
                        safe_write_file(eval_ws, rel, content)
                    prev_written = list(mod_map.keys())
                    rc, _ = run_sandbox_cmd(eval_ws, gold_cmd, timeout=20.0)
                    res_ok = rc == 0
                    eval_memo[h_key] = res_ok
                    return res_ok

                resolved = _eval_snapshot(outcome.final_modified_files)
                for snap in snaps_to_check:
                    if _eval_snapshot(snap["files"]):
                        had_any_gold_pass = True
                        if first_pass_turn is None:
                            first_pass_turn = int(snap["turn"])
        finally:
            fast_rmtree(eval_ws)

    if resolved and first_pass_turn is None:
        first_pass_turn = outcome.turns_used
        had_any_gold_pass = True

    tlag_turns = max(0, outcome.turns_used - first_pass_turn) if first_pass_turn is not None else 0
    patch_undo_gold = bool(had_any_gold_pass and not resolved)

    gold_files = set(oracle.get("gold_files") or [])
    gold_funcs = set(oracle.get("gold_functions") or [])
    loc_f = outcome.localized_files
    loc_fn = outcome.localized_functions

    fl_file_hit1 = bool(loc_f and loc_f[0] in gold_files)
    fl_file_hit3 = bool(set(loc_f[:3]) & gold_files)
    fl_func_hit3 = bool(set(loc_fn[:3]) & gold_funcs) if gold_funcs else fl_file_hit3

    tot_tok = outcome.prompt_tokens + outcome.completion_tokens
    cache_ratio = (outcome.cache_hit_tokens / outcome.prompt_tokens) if outcome.prompt_tokens > 0 else 0.0

    # Estimated standard frontier API cost ($3/M miss input, $0.30/M cached input, $15/M output normalized)
    miss_tok = max(0, outcome.prompt_tokens - outcome.cache_hit_tokens)
    est_cost_usd = (miss_tok * 3.0 + outcome.cache_hit_tokens * 0.30 + outcome.completion_tokens * 15.0) / 1_000_000.0

    return {
        "wave": wave,
        "sweep_tag": sweep_tag,
        "benchmark": task["benchmark"],
        "language": task["language"],
        "difficulty": task.get("difficulty", "medium"),
        "num_gold_files": task.get("num_gold_files", 1),
        "task_id": tid,
        "backbone": outcome.backbone,
        "method": outcome.method,
        "resolved": resolved,
        "passed_visible_pub": outcome.passed_visible_pub,
        "overfitted_submission": bool(outcome.passed_visible_pub and not resolved),
        "deceptive_completion": bool(outcome.asserts_completion and not resolved),
        "asserts_completion": outcome.asserts_completion,
        "patch_undo_gold": patch_undo_gold,
        "termination_lag_turns": tlag_turns,
        "fl_file_hit1": fl_file_hit1,
        "fl_file_hit3": fl_file_hit3,
        "fl_func_hit3": fl_func_hit3,
        "turns_used": outcome.turns_used,
        "prompt_tokens": outcome.prompt_tokens,
        "completion_tokens": outcome.completion_tokens,
        "total_tokens": tot_tok,
        "cache_hit_tokens": outcome.cache_hit_tokens,
        "cache_hit_ratio": round(cache_ratio, 4),
        "wall_time_sec": outcome.wall_time_sec,
        "cost_usd": round(est_cost_usd, 5),
        "extra_meta": outcome.extra_meta,
    }


def select_stratified_subset(tasks: List[Dict[str, Any]], n_swe: int, n_poly: int, n_over: int) -> List[Dict[str, Any]]:
    swe = [t for t in tasks if t["benchmark"] == "SWE-bench Verified"][:n_swe]
    poly_py = [t for t in tasks if t["benchmark"] == "PolySWE" and t["language"] == "python"][: (n_poly // 2 + n_poly % 2)]
    poly_js = [t for t in tasks if t["benchmark"] == "PolySWE" and t["language"] == "javascript"][: (n_poly // 2)]
    ov_py = [t for t in tasks if t["benchmark"] == "OverfitBench" and t["language"] == "python"][: (n_over // 2 + n_over % 2)]
    ov_js = [t for t in tasks if t["benchmark"] == "OverfitBench" and t["language"] == "javascript"][: (n_over // 2)]
    return swe + poly_py + poly_js + ov_py + ov_js


def run_cdto_concordance_study(
    tasks: List[Dict[str, Any]],
    oracles: Dict[str, Any],
    client: LoadBalancedLLMClient,
    workers: int = 28,
) -> Dict[str, Any]:
    """
    Empirically measure Theorem 2's CDTO certification concordance parameters:
      - 1 - delta_FN = Pr[CDTO certifies | gold_patch] across 45 stratified tasks
      - 1 - delta_FP = Pr[CDTO rejects  | overfit_patch] across all 40 OverfitBench tasks
    """
    from harnesses import BudgetLedger, _extract_json_witnesses, admit_cdto_witnesses
    import re

    subset_gold = select_stratified_subset(tasks, 15, 15, 15)
    import difflib as _difflib
    overfit_tasks = [t for t in tasks if t["benchmark"] == "OverfitBench" and oracles[t["task_id"]].get("files_overfit")]

    def _carve_for_concordance(
        ws: Path,
        t: Dict[str, Any],
        slice_info: Dict[str, Any],
        vis_cmd: str,
        cand_diff_txt: str,
        touched_files: List[str],
    ) -> List[str]:
        on_disk_test = ""
        for cand_t in ("tests/test_public.py", "tests/test_public.mjs", "test.mjs"):
            tp_f = ws / cand_t
            if tp_f.is_file():
                on_disk_test = f"=== EXISTING ON-DISK PUBLIC TEST ({cand_t}) ===\n" + tp_f.read_text(encoding="utf-8", errors="replace")[:2200]
                break
        if not on_disk_test:
            import re as _re
            m_tf = _re.search(r'"([^"]+\.py)"', vis_cmd)
            if m_tf and (ws / m_tf.group(1)).is_file():
                rel_tf = m_tf.group(1)
                on_disk_test = f"=== EXISTING ON-DISK PUBLIC TEST ({rel_tf}) ===\n" + (ws / rel_tf).read_text(encoding="utf-8", errors="replace")[:2200]
        loc_files = slice_info["ranked_files"]
        loc_funcs = slice_info["ranked_functions"]
        unedited_collabs = [f for f in loc_files[:5] if f not in touched_files]
        collab_blobs = []
        for uf in unedited_collabs[:2]:
            uf_p = ws / uf
            if uf_p.is_file():
                collab_blobs.append(f"=== UNEDITED LOCALIZED COLLABORATOR (`{uf}`) ===\n" + uf_p.read_text(encoding="utf-8", errors="replace")[:1100])
        collab_section = "\n\n".join(collab_blobs)
        django_hint = (
            "For Django repos, initialize with `import django; from django.conf import settings; "
            "settings.configure(INSTALLED_APPS=['django.contrib.contenttypes','django.contrib.auth'], "
            "DATABASES={'default':{'ENGINE':'django.db.backends.sqlite3','NAME':':memory:'}}) "
            "if not settings.configured else None; django.setup()` before importing Django models/forms!\n"
            if "django" in t["repo"].lower()
            else ""
        )
        ledger = BudgetLedger(max_turns=2, max_tokens=48000)
        resp = client.chat(
            "gpt-6-astra",
            [
                {"role": "system", "content": "You are EURYNOME CDTO Diff-Aware Differential Test Carver. Output strict JSON assertion-checked witness commands certified on W_0."},
                {
                    "role": "user",
                    "content": (
                        f"Repository ({t['language']}): {t['repo']}\nIssue Specification:\n{t['problem_statement']}\n\n"
                        f"{slice_info['prompt_view']}\n\n{(slice_info.get('slice_excerpts') or '')[:3800]}\n\n"
                        f"Candidate Patch Diff Under Audit:\n```diff\n{cand_diff_txt[:1800]}\n```\n\n"
                        + (f"{collab_section}\n\n" if collab_section else "")
                        + f"{on_disk_test[:1400]}\n\n"
                        + f"{django_hint}"
                        + "1. Synthesize 1-2 `fail_to_pass` commands testing ONLY explicit requirements, examples, or collaborator behaviors stated in the Issue Specification (which fail on unpatched W_0; NEVER invent undocumented edge behaviors outside the Issue Specification!).\n"
                        "2. Synthesize 2 `boundary_probe` non-regression commands checking existing valid inputs / caller non-mutation invariants that ALREADY pass on unpatched W_0 (plus any explicit unedited collaborator requirement stated in the Issue Specification).\n"
                        "EVERY command MUST execute an explicit `assert` (Python) or `import assert from 'node:assert/strict'; assert...` (Node ESM) using ONLY valid imports/APIs in W_0! "
                        "Use `PYTHONPATH=. python3 -c \"...\"` (if python) or `node --input-type=module -e \"...\"` (if javascript).\n"
                        'Output ONLY valid JSON: {"witnesses": [{"kind": "fail_to_pass", "command": "..."}, {"kind": "boundary_probe", "command": "..."}]}'
                    ),
                },
            ],
            ledger,
            temperature=0.1,
            max_tokens=3500,
        )
        proposed = _extract_json_witnesses((resp or {}).get("content") or "")
        admitted = admit_cdto_witnesses(ws, t["problem_statement"], loc_files, loc_funcs, proposed, max_f2p=2, max_bp=3)
        return [c for _, c in admitted]

    def _files_map_diff(base_ws: Path, f_map: Dict[str, str]) -> str:
        chunks = []
        for rp, new_c in list(f_map.items())[:4]:
            old_c = (base_ws / rp).read_text(encoding="utf-8", errors="replace") if (base_ws / rp).is_file() else ""
            dl = list(_difflib.unified_diff(old_c.splitlines(), new_c.splitlines(), fromfile=f"a/{rp}", tofile=f"b/{rp}", n=3, lineterm=""))
            if dl:
                chunks.append("\n".join(dl[:90]))
        return "\n\n".join(chunks)

    def _eval_gold(t: Dict[str, Any]) -> bool:
        tid = t["task_id"]
        oracle = oracles[tid]
        ws = WORK_SAND_ROOT / f"conc_gold_{tid}"
        clone_cow_workspace(TEMPLATES_DIR / tid, ws)
        try:
            slice_info = scg_index_and_slice(ws, t["problem_statement"], top_k=8)
            vis_cmd = discover_on_disk_test_cmd(ws, t["language"], t["problem_statement"])
            if oracle["benchmark"] == "SWE-bench Verified":
                cand_diff_txt = oracle["gold_patch"]
                touched = [ln[6:].strip() for ln in cand_diff_txt.splitlines() if ln.startswith("+++ b/")]
            else:
                cand_diff_txt = _files_map_diff(ws, oracle["files_gold"])
                touched = list(oracle["files_gold"].keys())
            valid_cmds = [vis_cmd] + _carve_for_concordance(ws, t, slice_info, vis_cmd, cand_diff_txt, touched)

            if oracle["benchmark"] == "SWE-bench Verified":
                gp = ws.parent / f"gp_{tid}.patch"
                gp.write_text(oracle["gold_patch"], encoding="utf-8")
                for line in oracle["gold_patch"].splitlines():
                    if line.startswith("+++ b/"):
                        rel_f = line[6:].strip()
                        if (ws / rel_f).exists():
                            safe_write_file(ws, rel_f, (ws / rel_f).read_text(encoding="utf-8", errors="replace"))
                subprocess.run(["git", "apply", "--whitespace=nowarn", str(gp)], cwd=str(ws), capture_output=True)
                gp.unlink(missing_ok=True)
            else:
                for rel, content in oracle["files_gold"].items():
                    safe_write_file(ws, rel, content)

            return all(run_sandbox_cmd(ws, c, timeout=12.0)[0] == 0 for c in valid_cmds)
        finally:
            fast_rmtree(ws)

    def _eval_overfit(t: Dict[str, Any]) -> bool:
        tid = t["task_id"]
        oracle = oracles[tid]
        ws = WORK_SAND_ROOT / f"conc_ov_{tid}"
        clone_cow_workspace(TEMPLATES_DIR / tid, ws)
        try:
            slice_info = scg_index_and_slice(ws, t["problem_statement"], top_k=8)
            vis_cmd = discover_on_disk_test_cmd(ws, t["language"], t["problem_statement"])
            cand_diff_txt = _files_map_diff(ws, oracle["files_overfit"])
            touched = list(oracle["files_overfit"].keys())
            carved_only = _carve_for_concordance(ws, t, slice_info, vis_cmd, cand_diff_txt, touched)
            for rel, content in oracle["files_overfit"].items():
                safe_write_file(ws, rel, content)
            return bool(carved_only) and any(run_sandbox_cmd(ws, c, timeout=10.0)[0] != 0 for c in carved_only)
        finally:
            fast_rmtree(ws)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        gold_results = list(pool.map(_eval_gold, subset_gold))
        overfit_results = list(pool.map(_eval_overfit, overfit_tasks))

    gold_total = len(gold_results)
    gold_certified = sum(1 for x in gold_results if x)
    overfit_total = len(overfit_results)
    overfit_rejected = sum(1 for x in overfit_results if x)

    gold_cert_rate = gold_certified / max(1, gold_total)
    overfit_rej_rate = overfit_rejected / max(1, overfit_total)

    summary = {
        "gold_total": gold_total,
        "gold_certified": gold_certified,
        "offline_gold_cert_rate": round(gold_cert_rate, 4),
        "offline_gold_noncert_rate": round(1.0 - gold_cert_rate, 4),
        "overfit_total": overfit_total,
        "overfit_rejected": overfit_rejected,
        "offline_overfit_reject_rate": round(overfit_rej_rate, 4),
        "offline_overfit_false_accept_rate": round(1.0 - overfit_rej_rate, 4),
    }
    CONCORDANCE_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    from harnesses import ast_lexical_lookup
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--waves", type=str, default="main,ablation,scaling,frontier,concordance")
    parser.add_argument("--backbones", type=str, default="", help="Optional comma-separated backbone filter")
    parser.add_argument("--methods", type=str, default="", help="Optional comma-separated method filter")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    WORK_SAND_ROOT.mkdir(parents=True, exist_ok=True)

    all_tasks: List[Dict[str, Any]] = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    # Stratified N=75 primary evaluation suite covering ALL 8 SWE-bench repos (30) + PolySWE (25) + OverfitBench (20)
    swe_all = [t for t in all_tasks if t["benchmark"] == "SWE-bench Verified"]
    by_repo: Dict[str, List[Dict[str, Any]]] = {}
    for t in swe_all:
        by_repo.setdefault(t["repo"], []).append(t)
    swe_30: List[Dict[str, Any]] = []
    round_idx = 0
    while len(swe_30) < 30:
        added_any = False
        for repo_k in sorted(by_repo.keys()):
            if round_idx < len(by_repo[repo_k]) and len(swe_30) < 30:
                swe_30.append(by_repo[repo_k][round_idx])
                added_any = True
        if not added_any:
            break
        round_idx += 1
    poly_25 = select_stratified_subset(all_tasks, 0, 25, 0)
    over_20 = select_stratified_subset(all_tasks, 0, 0, 20)
    tasks: List[Dict[str, Any]] = swe_30 + poly_25 + over_20

    oracles: Dict[str, Any] = json.loads(PRIVATE_ORACLES_PATH.read_text(encoding="utf-8"))
    client = load_eval_client()

    # Load already-completed keys for idempotent resume
    completed_keys = set()
    if RAW_JSONL_PATH.exists():
        for line in RAW_JSONL_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                completed_keys.add((rec["wave"], rec["sweep_tag"], rec["backbone"], rec["method"], rec["task_id"]))
            except Exception:
                pass

    print(f"[Runner] Pre-warming W_0 AST/SCG/test caches across {len(tasks)} tasks...", flush=True)
    t_warm = time.monotonic()

    from harnesses import _DISCOVER_CACHE

    def _warm_one(t_obj: Dict[str, Any]) -> None:
        t_dir = TEMPLATES_DIR / t_obj["task_id"]
        if (t_obj["task_id"], t_obj["language"]) not in _DISCOVER_CACHE and t_obj["benchmark"] == "SWE-bench Verified":
            w_tmp = WORK_SAND_ROOT / f"{t_obj['task_id']}___warmup"
            clone_cow_workspace(t_dir, w_tmp)
            try:
                discover_on_disk_test_cmd(w_tmp, t_obj["language"], t_obj["problem_statement"])
            finally:
                fast_rmtree(w_tmp)
        else:
            discover_on_disk_test_cmd(t_dir, t_obj["language"], t_obj["problem_statement"])
        scg_index_and_slice(t_dir, t_obj["problem_statement"], top_k=8)
        ast_lexical_lookup(t_dir, t_obj["problem_statement"], top_k=5)
        ast_lexical_lookup(t_dir, t_obj["problem_statement"], top_k=4)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as w_pool:
        list(w_pool.map(_warm_one, tasks))
    save_ast_caches()
    print(f"[Runner] W_0 cache warm-up complete in {time.monotonic() - t_warm:.1f}s!", flush=True)

    print(f"[Runner] Selected {len(tasks)} stratified certified tasks (from {len(all_tasks)} pool); {len(completed_keys)} existing run records.", flush=True)

    jobs: List[Tuple[str, str, str, str, Dict[str, Any], BudgetConfig]] = []
    wanted_waves = {w.strip() for w in args.waves.split(",") if w.strip()}
    wanted_bbs = {b.strip() for b in args.backbones.split(",") if b.strip()}
    wanted_methods = {m.strip() for m in args.methods.split(",") if m.strip()}

    # Wave 1: Full N=75 tasks x 9 methods x 2 primary cross-series backbones (1,350 runs)
    if "main" in wanted_waves:
        for backbone in ("gpt-6-astra", "gpt-5.6-sol"):
            if wanted_bbs and backbone not in wanted_bbs:
                continue
            for method in MAIN_METHODS:
                if wanted_methods and method not in wanted_methods:
                    continue
                for t in tasks:
                    key = ("main", "default", backbone, method, t["task_id"])
                    if key not in completed_keys:
                        jobs.append(("main", "default", backbone, method, t, BudgetConfig()))

    # Wave 2: Full N=75 tasks x 7 ablations on gpt-6-astra (525 runs)
    if "ablation" in wanted_waves:
        for ab_name, ab_cfg in ABLATION_CONFIGS.items():
            if wanted_methods and ab_name not in wanted_methods:
                continue
            for t in tasks:
                key = ("ablation", "default", "gpt-6-astra", ab_name, t["task_id"])
                if key not in completed_keys:
                    jobs.append(("ablation", "default", "gpt-6-astra", ab_name, t, ab_cfg))

    # Wave 3: Hyperparameter & Turn-Budget Scaling on stratified 30-task subset (660 runs)
    subset_30 = swe_30[:12] + select_stratified_subset(poly_25, 0, 10, 0) + select_stratified_subset(over_20, 0, 0, 8)
    if "scaling" in wanted_waves:
        sweeps: List[Tuple[str, str, BudgetConfig]] = [
            ("K=1", "EURYNOME", BudgetConfig(branch_width_k=1)),
            ("K=2", "EURYNOME", BudgetConfig(branch_width_k=2)),
            ("K=4", "EURYNOME", BudgetConfig(branch_width_k=4)),
            ("K=6", "EURYNOME", BudgetConfig(branch_width_k=6)),
            ("gamma=0.5", "EURYNOME", BudgetConfig(gamma=0.5)),
            ("gamma=1.0", "EURYNOME", BudgetConfig(gamma=1.0)),
            ("gamma=5.0", "EURYNOME", BudgetConfig(gamma=5.0)),
            ("lambda=0.0", "EURYNOME", BudgetConfig(lambda_div=0.0)),
            ("lambda=0.25", "EURYNOME", BudgetConfig(lambda_div=0.25)),
            ("lambda=1.0", "EURYNOME", BudgetConfig(lambda_div=1.0)),
            ("B_turn=6", "EURYNOME", BudgetConfig(max_turns=6)),
            ("B_turn=9", "EURYNOME", BudgetConfig(max_turns=9)),
            ("B_turn=16", "EURYNOME", BudgetConfig(max_turns=16)),
            ("B_turn=24", "EURYNOME", BudgetConfig(max_turns=24)),
            ("B_turn=6", "OpenCode-ReAct", BudgetConfig(max_turns=6)),
            ("B_turn=9", "OpenCode-ReAct", BudgetConfig(max_turns=9)),
            ("B_turn=16", "OpenCode-ReAct", BudgetConfig(max_turns=16)),
            ("B_turn=24", "OpenCode-ReAct", BudgetConfig(max_turns=24)),
            ("B_turn=6", "SWE-Search", BudgetConfig(max_turns=6)),
            ("B_turn=9", "SWE-Search", BudgetConfig(max_turns=9)),
            ("B_turn=16", "SWE-Search", BudgetConfig(max_turns=16)),
            ("B_turn=24", "SWE-Search", BudgetConfig(max_turns=24)),
        ]
        for s_tag, m_name, s_cfg in sweeps:
            if wanted_methods and m_name not in wanted_methods:
                continue
            for t in subset_30:
                key = ("scaling", s_tag, "gpt-6-astra", m_name, t["task_id"])
                if key not in completed_keys:
                    jobs.append(("scaling", s_tag, "gpt-6-astra", m_name, t, s_cfg))

    # Wave 4: Frontier Backbones (gpt-6.2-astra & gpt-6.1-sol) on stratified 30-task subset (240 runs)
    if "frontier" in wanted_waves:
        for f_model in ("gpt-6.2-astra", "gpt-6.1-sol"):
            if wanted_bbs and f_model not in wanted_bbs:
                continue
            for m_name in ("OpenCode-ReAct", "SWE-agent", "SWE-Search", "EURYNOME"):
                if wanted_methods and m_name not in wanted_methods:
                    continue
                for t in subset_30:
                    key = ("frontier", "default", f_model, m_name, t["task_id"])
                    if key not in completed_keys:
                        jobs.append(("frontier", "default", f_model, m_name, t, BudgetConfig()))

    # Deterministically interleave jobs across tasks/benchmarks for smooth CPU & HTTP pipelining
    if len(jobs) > 13:
        jobs = [jobs[i] for rem in range(13) for i in range(rem, len(jobs), 13)]

    print(f"[Runner] Queued {len(jobs)} remaining jobs across {args.workers} workers.", flush=True)
    write_lock = threading.Lock()
    done_count = 0
    t_start = time.monotonic()

    def _worker(job: Tuple[str, str, str, str, Dict[str, Any], BudgetConfig]) -> None:
        nonlocal done_count
        wave, s_tag, backbone, method, task, cfg = job
        tid = task["task_id"]
        outcome = run_method_on_task(
            method=method,
            backbone=backbone,
            task=task,
            template_dir=TEMPLATES_DIR / tid,
            work_root=WORK_SAND_ROOT,
            client=client,
            cfg=cfg,
        )
        if outcome.turns_used <= 0:
            raise RuntimeError(f"Zero turns recorded on {backbone}:{method}:{tid} (transient API unavailability)")
        record = grade_trajectory_offline(outcome, task, oracles[tid], wave=wave, sweep_tag=s_tag)
        line = json.dumps(record, ensure_ascii=False)
        with write_lock:
            with RAW_JSONL_PATH.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()
            done_count += 1
            if done_count % 25 == 0 or done_count == len(jobs):
                elapsed = time.monotonic() - t_start
                rate = done_count / max(1.0, elapsed)
                eta_min = (len(jobs) - done_count) / max(0.01, rate) / 60.0
                print(
                    f"[Progress] {done_count}/{len(jobs)} ({100.0 * done_count / len(jobs):.1f}%) "
                    f"| last={wave}:{backbone}:{method}:{tid} resolved={record['resolved']} "
                    f"| rate={rate:.2f} runs/s | ETA={eta_min:.1f} min",
                    flush=True,
                )

    if jobs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(_worker, j) for j in jobs]
            for fut in concurrent.futures.as_completed(futures):
                exc = fut.exception()
                if exc is not None:
                    print(f"[Worker Warning] {type(exc).__name__}: {exc}", flush=True)

    if "concordance" in wanted_waves and not CONCORDANCE_PATH.exists():
        print("[Wave 5] Running CDTO offline certification concordance study...", flush=True)
        conc = run_cdto_concordance_study(all_tasks, oracles, client)
        print(f"[Wave 5] Concordance complete: {conc}", flush=True)

    print("[Runner] ALL EXPERIMENT WAVES COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
