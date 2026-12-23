# Legacy migration: recovering content from retired Experimental PRs

Only for the frozen backlog — merged `flagos-ai/FlagGems-Experimental` PRs whose content never reached `flagos-ai/FlagGems`. New work is never routed to Experimental and is never "synced back" from it.

Trigger: the user names operators, PRs or a chip whose work is known to exist only in Experimental. Do not go prospecting on your own; Experimental is not a source of truth any more.

## Decision before any cherry-pick

For each candidate, decide from content, not presence:

1. Get the PR object: `merged_at`, `merge_commit_sha`, commit list, files.
2. Compare the vendor paths against `upstream/master` byte-for-byte, and trace the PR through `merge_commit_sha`. A file with the same name may have been renamed on either side, may have evolved independently, or may not exist at all.
3. Outcomes: **already covered** (record evidence, skip), **migrate selected paths**, **needs adaptation**, or **blocked** (write down the missing evidence).

`git log --cherry`, `patch-id`, and the `(#N)` suffix in commit messages are hints only. A squash-merged PR, a force-pushed branch or a rebuilt history breaks them.

## Preserving authors

Pick the commit that actually landed, then keep its author identity:

```bash
git cherry-pick -x "$SOURCE_SHA"          # all paths in scope
git show --no-patch --format=fuller HEAD  # name, email, date, timezone
```

For a commit touching several chips or the generic layer, do not cherry-pick it whole:

```bash
PRE_PICK_SHA=$(git rev-parse HEAD)
git cherry-pick --no-commit "$SOURCE_SHA"
# restore every out-of-scope path from PRE_PICK_SHA, staged and worktree
git restore --source="$PRE_PICK_SHA" --staged --worktree -- <path...>
git diff --name-only --diff-filter=U       # must be empty
git commit -C "$SOURCE_SHA"                # reuses author + original message
```

Then append the complete `(cherry picked from commit <full-sha>)` trailer and a one-line note about the filtered paths, keeping any `Co-authored-by` trailers at the end. One source commit per target commit; never fold several authors into one.

New compatibility code you wrote is authored by you, in its own commit, and explained in the PR body. Copying files and adding a fake cherry-pick trailer is not allowed.

The migration branch and the maintainer's merge are different things: if they squash, per-commit authorship may not survive. Report branch authorship and post-merge traceability separately; do not claim "authors preserved" without checking the merge result.

## Registration files

`ops/__init__.py` is where most conflicts come from: every source PR appended to the same sorted list while master evolved on its own.

1. Start from the target side (`git show :2:INIT`).
2. Compute the source's delta by AST (imports and `__all__`), not by line matching — multi-line parenthesised imports break line-oriented parsing.
3. Insert imports at the correct casefold position, not at the end.
4. Run `tools/ci_checks/sort_exports.py --fix` and `check_init_exports.py`, then isort/black. Skipping this turns an otherwise-green baseline red.
5. Bind to the symbol names in `_FULL_CONFIG`. The resolver looks up the function `__name__` from `_FULL_CONFIG` in the backend module, so a renamed export needs an alias (`ldl_factor = run`).

## After the pick

Run the full chain in [verification.md](verification.md) against the final head, not against the source commit. Then the device test in [device-testing.md](device-testing.md), then [main-repo-ci.md](main-repo-ci.md).

## PR shape

One chip per PR (`<Vendor>` = the chip whose code is migrated, from the evidence), multiple commits allowed, each keeping its own author.

```text
[KernelGen][<Vendor>] Cherry-pick N operators from Experimental
```

The body must answer, per operator: source PR link, source SHA, target SHA, author, and any path filtering or adaptation. Then the verification results, hardware CI URL and head SHA, and the exclusions/blockers. Include a line-by-line account of why N PRs produced M commits — the first question reviewers ask is where the difference went.

Never publish a migration PR without a ledger of source→target mapping; missing entries are how content silently disappears.
