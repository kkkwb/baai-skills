# Main-repository CI: what green actually proves

Everything here was true on 2026-10-23 and must be re-checked against the current `.github/workflows/` and ruleset. Workflow names, labels and gate logic change.

## The gate that matters

Current required status contexts: **`code-style`**, **`rule-check-required`**, **`unittest-required`**. The ruleset that lists them is currently `enforcement: disabled`: **they are not mechanically merge-blocking.** Treat them as reviewer expectations — never describe them to the user as enforced branch protection.

| Check | Workflow | Covers |
|---|---|---|
| `code-style` | `linter.yml` | pre-commit: yaml, EOF, whitespace, flake8 (max 120), isort `--profile black`, black, sort-exports, check-init-exports, check-operators-yaml |
| `rule-check-required` | `rule-check.yaml` | `check-operators-yaml`, `check-init-exports`, `check-kernelgen-tests`, `check-operator-markers`, `check-aten-operators` (blocking); `check-api-logs`, `check-performance-reference` warn only |
| `unittest-required` | `unittest.yaml` | aggregator over `preprocess`, `cpp-op`, `python-op`, `examples`, `backend-tests`, `alpha-ops` |

`triage` only labels. `build-doc`, `cpp-op`, `python-op`, `examples`, `backend-tests`, `alpha-ops` are label-gated and **skipped** for most PRs.

Older ledgers in this skill record "required 4/4" with `triage` as the fourth — that is a historical list, not the current gate. `preprocess` is folded into `unittest-required`, so a cancelled or failed preprocess already shows up as a red gate; `pr_gate.sh` only avoids double-reporting it.

## The trap: `unittest-required` is green when nothing ran

The gate counts `success` and `skipped` as passing:

```text
[.[] | select(.result != "success" and .result != "skipped")] | length
```

and `python-op` only starts when the PR carries the `tests` label; `backend-tests` only runs for the backend's own label. So:

- A green `unittest-required` with `python-op = skipped` means **your operator test never ran**.
- Before claiming CI validation, list the actual jobs and confirm `python-op` ran and selected your test.
- The label is not something you can always set yourself. If it is missing, say so; do not claim the gate covered the operator.

```bash
gh pr checks <N>                       # statuses per check
gh run view <RUN_ID> --log-failed      # only after reading which step failed
```

## Publication

Prepare locally in parallel; admit new PRs serially through the current-head CI gate. A confirmed infrastructure-only failure or demonstrably infrastructure-stalled CI may be recorded as `deferred-infra` so the next eligible PR can proceed; unknown, slow, mixed or code-related failures hold the gate. The affected PR remains failed/pending and must be followed up. Follow the evidence and shared-concurrency safeguards in [batch-coordination.md](batch-coordination.md#classification-and-exception).

```bash
scripts/pr_gate.sh <PR> --sha "<expected head>"
```

Exit `0` reports the configured checks green; `1` reports failure; `2` pending/unknown; `3` invalid arguments or missing credential. This script does not classify infrastructure or establish mergeability, so inspect the actual current-head job/step logs and PR merge state separately. A nonzero status is never a pass. Required check sets and skipped jobs must be verified against the current ruleset/workflows.

For confirmed infrastructure failure record the run and job URLs, failing step and signature, head/base, attempts, next action and retry owner. Distinguish failed checkout due to unavailable network from bad credentials, incorrect paths or test failures. Re-run only when existing access and authorization permit; otherwise leave `deferred-infra` for follow-up. Do not add an empty commit as a default recovery; any new head requires fresh evidence and CI evaluation.

## What a 2/N result means

`pull_request` workflows do not start while the PR has a merge conflict. A small number of successful checks is therefore a conflict signal, not a pass. Resolve:

1. Read `mergeable` / `mergeable_state` on the current PR object. `false`/`dirty` = confirmed conflict. `null` = unknown, re-query.
2. `blocked` alone is not a conflict — it can be a missing review.
3. With no conflict, check path filters, label gates, fork approval, disabled workflows and queueing.

Authoritative conflict test without touching the worktree (git ≥ 2.38):

```bash
git merge-tree --write-tree --name-only "$MASTER_TIP" "$PR_HEAD"; echo $?
```

Exit `129`/usage output means the local git is too old → `unknown`, never "clean".

## Master moves

Two different rules, two different triggers:

- **Before creating a branch or opening a PR** — align to the current `upstream/master`. A stale base manufactures conflicts in the shared registration files. Real case: a branch 142 commits behind conflicted at commit 122, because `atleast_2d` and `atleast_3d` insert next to each other in yaml and both `__init__.py` files. Aligning earlier made the conflict impossible.
- **Immediately before pushing** — re-read the master tip; if it advanced, re-merge and re-verify affected code. Do not push a merge resolved against an old tip. If the new commits touch none of this PR's files, that is a recorded exception, not a silent skip.

What is **not** a trigger: "the branch is behind". Behind-by-N does not imply conflict; only `merge-tree` says. Do not click "Update branch" on a PR that is already green — it creates a merge commit and a fresh CI round, and on an unstable CI day that usually buys a red.

Hunk shapes when resolving: a hunk with one empty side is mechanical; a hunk with content on both sides needs line-by-line review. Never take a whole-file ours/theirs on `conf/operators.yaml` or either `__init__.py`.

A confirmed merge conflict blocks the batch gate and must be resolved with affected evidence revalidated. If a maintainer is actively updating that PR, avoid racing their changes; keep independent local work going and re-check the current head before resuming.

## Someone else moved the head

If the PR head changed and it was not your push (`committer=GitHub`, `author=someone-else`, second parent = master tip):

1. Every CI verdict, comment verdict and prepared reply tied to the old head is void. Record `head-moved <old>→<new>`.
2. `git fetch origin <branch>` (assert the return code) and `git merge --ff-only origin/<branch>`. If that fails, stop and report — do not `reset --hard`, do not round-trip a stash.
3. Re-derive any sentence pinned to a SHA, and any recomputable number. Write diffstats as "commit `<sha>` itself: N files +X −Y", not "this PR changes N files" — the latter is false the moment they merge master.
4. Do not revert their merge, do not force-push over it, do not reopen the PR. It usually means they are preparing to merge; stop adding merges of your own.

## Per-backend testing

`backend-tests` is label-gated per backend (`backends.json` decides which are enabled). A Nvidia runner passing says nothing about Hygon, Ascend, MetaX or Kunlunxin. Match the device claim to the device that produced the evidence.
