# Configuration — device host / H20 terminal

Default: Linux Bash inside the platform terminal or on the matching chip host. This Markdown is not sourced automatically: resolve values in the real environment, then export them. Do not execute unresolved placeholders.

| Variable | Value to resolve |
|---|---|
| `WORKSPACE` | Absolute writable project directory on the device host; prefer persistent storage |
| `INPUT_PATH` | Single `.py`, operator directory, `.zip`, `.tar`, `.tar.gz` or `.tgz` |
| `BASELINE_PATH` | Optional separately supplied baseline; missing evidence blocks final acceptance, not integration |
| `BATCH_ID` | Unique identifier for this invocation, including single-input ones |
| `TASK_MANIFEST` | Coordinator-owned manifest under workspace; see `references/input-handling.md` |
| `TASK_ID` | Unique task identifier; used in branch, worktree and output names |
| `TASK_KIND` | `new-operator` / `existing-operator-change` / `legacy-migration` — decided from `upstream/master` |
| `TARGET_REPO` | Always `flagos-ai/FlagGems` |
| `TARGET_BASE` | Always `master` (exception: `kernelgen-dev` for KernelGen test-infrastructure work only) |
| `REPO_DIR` | Existing `flagos-ai/FlagGems` clone; `origin` = user's fork, `upstream` = `flagos-ai/FlagGems` |
| `PACKAGE_DIR` | Input staging directory; single-file inputs need no archive or extraction |
| `PYTHON` | One executable path from the active environment (`command -v python3`); verify ≥ 3.10 and deps |
| `OP` | Current operator identifier |
| `BRANCH` | Unique task branch, e.g. `op/<op>-h20` or `fix/<area>-<op>` |
| `BASE_COMMIT` | `git rev-parse upstream/master` at branch time |
| `TASK_DIR` | Isolated task worktree under workspace |
| `OPERATORS_JSON` | Included IDs, e.g. `["detach_copy", "detach_copy_out"]` |
| `RUN_DIR` | Unique evidence directory per attempt, outside Git worktrees |
| `ARCHIVE` | Persistent results Markdown under workspace |
| `TEST_COMMIT` | Local commit being tested, recorded after Phase 3 |
| `FORK_OWNER` | User's fork owner of **FlagGems**, needed at publication |
| `PR_TITLE` | Must start `[KernelGen][<Vendor>] `; see SKILL.md Phase 5 |
| `PR_BODY_FILE` | Generated PR body under the run directory |
| `CHIP_DOC` | Chip-specific document link/identifier, if supplied |
| `MAX_SUBAGENTS` | Parallel-batch worker ceiling, default 8; effective value respects runtime slots and CPU/RAM |
| `MAX_PARALLEL` | Legacy optional ceiling; preserve an existing explicit value and cap `MAX_SUBAGENTS` by it |
| `SCHEDULER_TICK_SECONDS` | Default 15; maximum wait before reconciliation/refill; prefer completion events |
| `MAX_INFLIGHT_CI` | Default 1 active publication gate; confirmed infrastructure-only exceptions release the next gate while the affected PR stays in deferred CI tracking |
| `PR_MIN_INTERVAL_SECONDS` | Default 60; minimum spacing between CI-triggering publications |
| `CI_POLL_SECONDS` | Minimum 30 between polls; a live watch is typically ~5 minutes. Respect API backoff and rate limits |
| `CI_WAIT_TIMEOUT_SECONDS` | Default 3600 per admitted PR; expiry triggers diagnosis, not an automatic infrastructure exception or pass |
| `CI_REQUIRED_CHECKS` | Default `code-style rule-check-required unittest-required`; re-read the current ruleset |
| `GPU_POOL` | Coordinator's full GPU UUIDs or platform job slots; never inferred from host GPU count |
| `GPU_UUID` | Physical GPU leased exclusively to this worker |
| `COORDINATION_DIR` | Shared coordinator/lease records visible to all participating sessions |
| `CACHE_DIR` | Per-task writable runtime cache outside the worktree |
| `BENCHMARK_MODE` | `isolated` by default; concurrent benchmarks only after an interference check |

Record package checksum, required cases, baseline tolerances/comparison and speedup aggregation in the report. Threshold is 0.8; aggregation comes from the acceptance documents. Default nonpassing behavior is archival.

## First-run checks

- Verify the terminal is inside the intended allocation/container; check device identity and what Python actually sees.
- Record working directory, Git/Python and PyTorch/Triton versions. Confirm imports resolve to the task worktree, not another checkout.
- Use the existing environment. Report missing dependencies; task-local installs only when authorized. No global installations.
- Store results persistently and download before the allocation is released. Browser reconnection does not guarantee process survival.
- Verify fork remote and authentication at publication time. Never store passwords/tokens in configuration or reports.
- Multiple sessions must share one coordinator/resource registry. Do not assign the same GPU twice or overwrite another worker's editable install. See `references/parallel-h20.md`.

Outside the device host? Provide code, exact commands and the required outputs for transfer, and wait for real evidence before marking steps complete. Editing a workstation copy does not install anything on the platform.
