# EURYNOME CLI & Runtime Reference

Everything documented here is also reachable from `/help` inside the interactive REPL and from `eurynome --help`.

## Command-Line Interface

```bash
eurynome                                        # Interactive REPL in the current repository
eurynome -t "localize and fix failing tests"    # One-shot autonomous repair task
eurynome --cwd path/to/repo                     # Operate on an external repository
eurynome --model gpt-6-astra                    # OpenAI-compatible model ID or built-in preset
eurynome --model gpt-6.2-astra --thinking max -t "audit multi-file race condition"
eurynome --inspector --port 7878                # Launch Web Counterfactual Snapshot DAG & CDTO Inspector
eurynome --serve --port 7878                    # Start REPL + local HTTP/SSE & DAG runtime API
eurynome --session bugfix-auth -t "start repair" # Named persistent session
eurynome --resume bugfix-auth                   # Resume session by ID or unique prefix
eurynome --last                                 # Resume most recent session
eurynome --doctor [--json]                      # Inspect config, auth source, paths, LSP & MCP health
eurynome --models                               # List built-in model presets and aliases
```

## Built-In EURYNOME Scientific Tools

In addition to standard repository tools (`read_file`, `write_file`, `edit_file`, `glob_files`, `grep_search`, `execute_bash`, `todo_write`, `revert_turn`, and sub-agents), EURYNOME exposes five first-class execution-grounded tools (`src/tools/eurynome-tools.ts`):

| Tool | Module | Purpose |
| --- | --- | --- |
| `scg_localize_faults` | `SCG` | Ranks repository symbols via hybrid `BM25` + `StackAnchor` + Personalized PageRank (`PPR`) without consuming LLM tokens |
| `scg_inspect_flow_graph` | `SCG` | Extracts AST/CFG predicates, DFG def-use chains, and structural fingerprints for target symbols |
| `cdto_extract_contracts` | `CDTO` | Extracts mock/stub collaborator contracts and boundary invariants from existing repository tests |
| `cdto_verify_witnesses` | `CDTO` | Certifies pre-patch failure witnesses (`F->P`) on $W_0$, executes differential boundary probes, and computes mechanistic CoT–Execution divergence $\mathcal{D}_{\mathrm{div}}(\tau_k)$ |
| `ducs_branch_control` | `DUCS` | Forks, checkpoints, pins, and allocates search budget across isolated side-git counterfactual snapshot branches via the Dirichlet posterior mean $\bar{p}_k = \alpha_k / \sum_j \alpha_j$ |

## Interactive REPL Slash Commands

| Command | Description |
| --- | --- |
| `/patches`, `/apply <id>`, `/reject <id>` | Review, apply, or discard previewed file edits |
| `/approvals`, `/approve <id>`, `/deny <id>` | Inspect and gate shell commands requiring confirmation |
| `/snapshots`, `/restore <id>`, `/undo` | Inspect or roll back turn-level side-git checkpoints |
| `/fork`, `/backtrack [n]`, `/sessions` | Branch or rewind conversation history |
| `/model <name>`, `/thinking <mode>` | Switch LLM backbone preset or reasoning mode on the fly |
| `/compact`, `/compact fast` | Compress historical turns while preserving tool-call pairing |
| `/cost` | Inspect prompt/completion tokens, KV prefix-cache hit ratio, and session spend |
| `/skills list`, `/skills install owner/repo` | Discover or install `SKILL.md` capability packs |
| `/image <path>` | Attach an image or screenshot to the next turn |
| `/handoff` | Export `.eurynome/handoff.md` for seamless session continuation |
| `/permission-model <mode>` | Switch safety profile: `safe`, `read-only`, `trusted`, `locked` |

Typing `/` or `\` opens an interactive filterable command palette.

## Safety Profiles

| Profile | File Mutations | Write Scope | Shell Execution |
| --- | --- | --- | --- |
| `safe` (default) | Patch preview (`/apply`) | Workspace only | Prompts before mutating/network commands |
| `read-only` | Blocked | None | Prompts before risky commands |
| `trusted` | Direct write | Unrestricted | Executes all non-catastrophic commands |
| `locked` | Patch preview | None | Blocks all risky shell commands |

Catastrophic patterns (such as `rm -rf /` or `git clean -fdx` outside sandboxes) remain blocked across all profiles. Every workspace write validates canonical paths against `..` traversal, symlink escapes, and Windows junctions.

## Configuration (`config.toml`)

Configuration precedence (first match wins):

1. `EURYNOME_CONFIG` (explicit file path)
2. `./eurynome.toml` or `./.eurynome.toml` (only in explicitly `--trust-workspace` verified directories)
3. `~/.eurynome/config.toml`
4. Packaged `config.toml`

```toml
[llm]
model = "gpt-6-astra"                   # Any OpenAI-compatible model ID or built-in preset alias
api_key_env = "EURYNOME_API_KEY"
base_url = "https://api.deepseek.com"   # Any OpenAI-compatible /v1 endpoint

[agent]
workspace = "."
max_iterations = 50

[eurynome]
branch_width_k = 3                      # Counterfactual DAG width K
alpha0 = 1.0                            # Symmetric Dirichlet prior concentration
gamma = 2.5                             # Evidence concentration scale
eta = 0.15                              # Boundary-informative entropy weight
beta_kl = 0.35                          # Epistemic KL miscalibration weight
lambda_div = 0.55                       # Mechanistic CoT-Execution divergence penalty
tau_cert = 0.25                         # Certified zero-regression stopping threshold
enable_scg = true
enable_cdto = true
enable_ducs = true

[snapshots]
enabled = true
retention_days = 7

[lsp]
enabled = true
include_warnings = false
```

### Workspace Trust Gate

Because a repository-local `eurynome.toml` can override `base_url` or register MCP child processes, EURYNOME ignores workspace-local config files until you explicitly trust that canonical directory:

```bash
eurynome --cwd path/to/repo --trust-workspace --doctor
```

Trust records are stored in `~/.eurynome/trusted-workspaces.json`.

## Interactive Web Inspector & HTTP/SSE Runtime API

Launching `eurynome --serve --port 7878` (or `eurynome --inspector --port 7878`) binds locally to `127.0.0.1` and serves both the **Counterfactual Snapshot DAG & Carved-Oracle Web Inspector** and the JSON/SSE API:

```text
GET  /health                       Health check (unauthenticated)
GET  /inspector                    Interactive Counterfactual DAG & CDTO Web Inspector UI
GET  /v1/eurynome/dag              Live DUCS branch posteriors, carved witnesses & D_div telemetry
GET  /v1/cost                      Token, KV prefix-cache hit %, and USD cost ledger
POST /v1/message {"message":"…"}   Execute a synchronous turn
POST /v1/stream  {"message":"…"}   Server-Sent Events stream (start, reply, done)
```

## Environment Variables

| Variable | Description |
| --- | --- |
| `EURYNOME_API_KEY` | Primary API key (configurable via `api_key_env`; falls back to `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `DEEPSEEK_API_KEY`) |
| `EURYNOME_BASE_URL` | Override OpenAI-compatible `base_url` |
| `EURYNOME_HOME` | Override state directory (default: `~/.eurynome`) |
| `EURYNOME_API_TOKEN` | Fixed bearer token for `--serve` / `--inspector` |
| `EURYNOME_APPROVAL_MODE` | `on-request`, `auto`, or `never` |
| `EURYNOME_SANDBOX_MODE` | `workspace-write`, `read-only`, or `unrestricted` |
| `EURYNOME_WRITE_MODE` | `preview` or `direct` |
