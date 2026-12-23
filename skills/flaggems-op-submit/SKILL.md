---
name: flaggems-op-submit
description: Use when submitting, fixing, tuning or maintaining a FlagGems operator PR against flagos-ai/FlagGems master — triggers on 提交算子PR, 主仓PR, 新增算子, 已有算子修复, backend import 报错, PR 审阅回复, 冲突处理, H20 测试, 多芯片并行, 容器镜像复测, 遗留 cherry-pick 迁移.
---

# FlagGems Operator PR Submission

Every **operator** PR targets **`flagos-ai/FlagGems`**, base **`master`**. (The one exception, KernelGen test infrastructure on `kernelgen-dev`, is not an operator submission.) Accept a single operator file, an operator directory, an archive, or a defect report; classify it, integrate, verify, and publish with evidence. **Default execution is Linux Bash on the H20 platform terminal or another chip host. PR publication requires user authorization, including an already authorized batch.**

**`flagos-ai/FlagGems-Experimental` is retired.** It is not a submission target, not a sync target, and not a migration source for new work. Never route a PR there, and never answer "also sync Experimental" — the answer is no.

## Classify the task before Phase 1

| `TASK_KIND` | Test on `upstream/master` | Change shape |
|---|---|---|
| `new-operator` | Operator module absent, or present but unregistered | Full integration: implementation, two registrations, test, benchmark, `conf/operators.yaml` — [integration-spec.md](references/integration-spec.md) |
| `existing-operator-change` | Operator exists **and** is registered | Focused diff, no new artifacts — [existing-op-change.md](references/existing-op-change.md) |
| `legacy-migration` | A merged Experimental PR has content that never reached `master`, and the user asks to recover it | Cherry-pick preserving original authors — [legacy-migration.md](references/legacy-migration.md) |

Input form does not classify. A `.py` delivered as "a new operator" may already exist; an archive may contain fixes. Run the check:

```bash
git -C "$REPO_DIR" fetch upstream master
git -C "$REPO_DIR" grep -n "$OP" upstream/master -- src/flag_gems/__init__.py conf/operators.yaml | head
git -C "$REPO_DIR" ls-tree -r --name-only upstream/master -- src/flag_gems/ops | grep -i "$OP"
```

Operator already integrated and the input adds nothing? Record `already-fixed-in-target` and stop. Do not manufacture a diff, and do not retitle a duplicate as a fix.

## Target facts to re-resolve every run

Examples in this skill age. Confirm at execution time and record the values in the manifest:

| Fact | Where to confirm |
|---|---|
| Default branch is `master`; it is the PR base | `git ls-remote --symref upstream HEAD` |
| Required status checks | ruleset `GET /repos/flagos-ai/FlagGems/rulesets`, or the newest merged PR's check list |
| Which jobs actually ran | `gh pr checks <N>` on your own PR — see [main-repo-ci.md](references/main-repo-ci.md) |
| Fork is the user's, and is a fork **of FlagGems** | `git remote -v` |
| `infra-ci` is Experimental's default branch, never a FlagGems intake | do not target it even if it still resolves |

## Phase 0: Inputs and acceptance

- Follow [input-handling.md](references/input-handling.md): classify `INPUT_PATH`, discover entry points, dependencies and overloads, create `TASK_MANIFEST`. A single `.py` is valid; an archive is not mandatory. Preserve originals and checksums.
- Record `TASK_KIND`, `TARGET_REPO=flagos-ai/FlagGems`, `TARGET_BASE=master`, operator, included overloads, required shapes/dtypes/tolerances, baseline comparison method.
- Acceptance: `new-operator` and perf changes need baseline-matching accuracy and **speedup ≥ 0.8** under the package's documented aggregation rule. `existing-operator-change` needs the defect reproduced on `BASE_COMMIT`, absent on `TEST_COMMIT`, and existing tests still passing; no speedup gate unless performance is the claim. Unspecified aggregation ⇒ collect per-case numbers, mark `blocked-acceptance`.
- Check repository and Python dependencies. GitHub credentials are needed only for publishing.

Batch runs: read [batch-coordination.md](references/batch-coordination.md) and [parallel-h20.md](references/parallel-h20.md) before dispatch. One coordinator keeps a continuous worker pool; workers return Phase 1–4 evidence, the coordinator reviews and publishes. CI waiting never stops local dispatch.

## Phase 1: Isolated workspace

Run the three environment checks first — they have silently invalidated whole rounds before:

```bash
git -C "$REPO_DIR" remote -v                 # non-empty, origin=fork, upstream=flagos-ai/FlagGems
git -C "$REPO_DIR" config user.name          # must be the human, never "Migration Bot"
git -C "$REPO_DIR" config user.email         # must be a GitHub-verified address; check it HERE, not at Phase 5
git -C "$REPO_DIR" rev-parse upstream/master # must resolve
```

`user.email` is checked here because a wrong address makes CLA stay `pending` forever, and the only cure is rewriting every commit's author and force-pushing — a history rewrite you cannot undo once the branch is public. The safe form is `<id>+<login>@users.noreply.github.com`; an unbound corporate address is not.

Fetch with an explicit return-code assertion; a failed fetch otherwise looks like "branch is empty" (see [verification.md](references/verification.md#envelope)).

Align to the current base **before** creating the branch — stale bases manufacture conflicts in the shared registration files:

```bash
git -C "$REPO_DIR" fetch upstream master
BASE_COMMIT=$(git -C "$REPO_DIR" rev-parse upstream/master)
git -C "$REPO_DIR" worktree add -b "$BRANCH" "$TASK_DIR" "$BASE_COMMIT"
cd "$TASK_DIR"
```

One worktree, one branch, one writer per task. On resume, inspect the existing branch and evidence instead of recreating it; preserve unrelated edits.

## Phase 2: Integrate

- `new-operator` → [integration-spec.md](references/integration-spec.md) and [conversion-guide.md](references/conversion-guide.md).
- `existing-operator-change` → [existing-op-change.md](references/existing-op-change.md): fix the defect where it lives; do not rewrite the generic layer to patch a backend alias, and do not expand a one-line repair into a refactor.
- `legacy-migration` → [legacy-migration.md](references/legacy-migration.md).

Use [review-preflight.md](references/review-preflight.md) while generating code and tests. Inspect existing implementations and shared shape/config helpers before duplicating them; map every included overload, dtype class, dispatch branch, boundary and output to a test.

## Phase 3: Pre-check, then freeze a commit

Run from the task root. `OPERATORS_JSON` holds this task's IDs, not the whole batch's. For `existing-operator-change`, run the subset covering the touched files and treat absent new-operator artifacts as expected.

```bash
"$PYTHON" tools/ci_checks/sort_exports.py --fix
"$PYTHON" tools/ci_checks/check_operators_yaml.py --operators "$OPERATORS_JSON"
"$PYTHON" tools/ci_checks/check_init_exports.py
"$PYTHON" tools/ci_checks/check_operator_markers.py --operators "$OPERATORS_JSON"
"$PYTHON" tools/ci_checks/check_aten_operators.py --operators "$OPERATORS_JSON"
"$PYTHON" tools/ci_checks/check_kernelgen_tests.py --operators "$OPERATORS_JSON"
"$PYTHON" tools/ci_checks/check_performance_reference.py --operators "$OPERATORS_JSON"
"$PYTHON" tools/ci_checks/sort_exports.py --check
"$PYTHON" -m py_compile "src/flag_gems/ops/$OP.py" "tests/test_$OP.py" "benchmark/test_$OP.py"
```

Inspect **every** exit code; the last command proves nothing about the earlier ones. `--operators '["<op>"]'` needs the inner quotes — an unquoted list silently validates zero operators and still returns 0.

Then the **code-style** gate. CI's `linter.yml → code-style` job is `python3 -m pre_commit run --all-files`, so one unformatted file fails the whole PR no matter what the ci_checks said. These are the exact hook invocations from `.pre-commit-config.yaml`:

```bash
CHANGED=$(git diff --name-only --diff-filter=ACMR "$BASE_COMMIT" -- '*.py')
"$PYTHON" -m black --version   # must print "black, 26.5.1" — the pinned rev; assert, don't assume
"$PYTHON" -m black --check --diff $CHANGED
"$PYTHON" -m isort --profile black -o packaging --check-only --diff $CHANGED
"$PYTHON" -m flake8 --ignore=F405,E731,W503,E203,E701,E704 --max-line-length=120 $CHANGED
```

If `isort`/`flake8` are missing on this host, install them to a private target and run again — never skip the check:

```bash
"$PYTHON" -m pip install --quiet --target /data/runs/pyfmt isort==5.12.0 flake8==7.4.1
PYTHONPATH=/data/runs/pyfmt "$PYTHON" -m isort --profile black -o packaging --check-only --diff $CHANGED
PYTHONPATH=/data/runs/pyfmt "$PYTHON" -m flake8 --ignore=F405,E731,W503,E203,E701,E704 --max-line-length=120 $CHANGED
```

**`sort_exports --check` is not isort.** It orders `__all__` and never reads import statements. After a `git mv` or module rename, `ops/__init__.py` keeps the import in its old slot, every ci_check stays green, and CI then fails on the isort hook (#7341). Both gates are required.

For `new-operator` work, run the four-layer verification chain in [verification.md](references/verification.md) before committing. Registration is not proven by `hasattr` or by a passing direct-call test; the op must resolve to a real aten name **and** a real overload, inside `with flag_gems.use_gems():`.

Stage explicit paths only, inspect the staged diff, and create a **local commit before device testing**; record `BASE_COMMIT` and `TEST_COMMIT`. This does not authorize publishing. Missing Git identity requires the user's identity.

## Phase 4: Test on the target device

Follow [device-testing.md](references/device-testing.md): verify the imported implementation resolves to this worktree, run accuracy first, then benchmark, preserving full logs. Bind a leased GPU per [parallel-h20.md](references/parallel-h20.md); never overlap a benchmark with another task's GPU work on the same card.

Two things are required before any number counts, both mechanical (device-testing.md §2):

- **The `--override` candidate was actually invoked.** `✓ Overridden …` is printed by the loader, not the measurement; a name that differs from the harness's `op_name` silently benchmarks stock code. The proof is `candidate_calls["flag_gems.<op>"] > 0` in the accuracy JSON and `candidate_source == "override"` in the benchmark JSON.
- **The accuracy verdict is per operator, not per test file.** One `tests/test_<x>.py` covers sibling operators; only the overridden one runs your code. A whole-file tally misattributes every sibling failure.

**The declared vendor is retested in its own official container.** `[KernelGen][<Vendor>]` names the chip whose evidence this PR carries; that vendor's image, pulled and run on that vendor's host, is the environment Phase 5 accepts. An H20 run is not another vendor's evidence, and neither is an unrecorded container — without a pinned image and digest there is nothing to reproduce. Follow [container-retest.md](references/container-retest.md). Required vendors are exactly the declared ones: if the diff also touches other vendor backends, each is declared and each must pass. The result is bound to one commit — any later code, test, config or autotune change invalidates it.

Pass uses the Phase 0 criterion for this task kind. Archive nonpassing results; there is no open-ended tuning loop. Complete the runtime contract review in [review-preflight.md](references/review-preflight.md): all outputs, mutation/aliasing contracts, and that baseline and candidate timings cover the same operation. A speedup-shaped string or a reference-only test cannot close a validation issue.

## Phase 5: Publish

Verify `HEAD == TEST_COMMIT`, tree clean, evidence current, and that `origin` is the user's **FlagGems** fork. Prepare the file list, tests, speedups and PR title/body for review. **Honor existing authorization for a scoped batch; do not re-ask per in-scope task.** Without authorization, present the concrete result and mark `pending-confirmation`.

**Batch publication is serial by default:** after creating a PR, track the required CI for its current head; only after it passes may the next eligible PR be published. A confirmed infrastructure-only failure or demonstrably infrastructure-stalled CI may exceptionally release the next publication, without marking the affected PR green. Classify using actual job/step evidence; an unknown, missing or merely slow check is not proof. Code/test failures and mixed/uncertain causes hold the queue. Keep tracking and repairing every deferred PR independently. See [batch-coordination.md](references/batch-coordination.md#authorization-and-publication-gate).

Check each PR's own verdict on the current head; a failed/unknown gate alone cannot classify infrastructure:


```bash
export GH_CREDENTIAL_FILE=/root/.git-credentials-flaggems   # git-credentials format: https://user:<token>@github.com
scripts/pr_gate.sh <PR> --sha "$TEST_COMMIT"
```

Before pushing, re-check that `master` has not moved; if it has, re-merge and re-verify affected code rather than pushing a conflict waiting to happen.

```bash
git push origin "$BRANCH"
gh pr create --repo flagos-ai/FlagGems --base master --head "$FORK_OWNER:$BRANCH" \
  --title "$PR_TITLE" --body-file "$PR_BODY_FILE"
```

`gh` is not installed on the Kunlunxin or Enflame chip hosts (verified 2026-11-02), so from there Phase 5 has to publish over REST. Do not invent a one-off script per PR; reuse this shape, which is how #8030 and #8108 were opened:

```bash
TOKEN=$(sed -E 's#.*://[^:]+:([^@]+)@.*#\1#' /root/.git-credentials-flaggems | head -1)
"$PYTHON" -c "import json,sys; print(json.dumps({'title': sys.argv[1], 'head': sys.argv[2] + ':' + sys.argv[3], 'base': 'master', 'body': open(sys.argv[4]).read()}))" \
  "$PR_TITLE" "$FORK_OWNER" "$BRANCH" "$PR_BODY_FILE" > /tmp/pr.json
curl -sS -o /tmp/pr_resp.json -w 'http=%{http_code}\n' -X POST \
  -H "Authorization: Bearer $TOKEN" -H 'Accept: application/vnd.github+json' \
  -H 'Content-Type: application/json' \
  https://api.github.com/repos/flagos-ai/FlagGems/pulls -d @/tmp/pr.json
"$PYTHON" -c "import json; d=json.load(open('/tmp/pr_resp.json')); print(d.get('html_url') or d.get('message'))"
```

Read the response: `201` plus an `html_url` is a created PR; anything else is a non-created PR and the message says why.

**Every PR title starts with `[KernelGen][<Vendor>] ` — fixes, perf and cherry-picks included.** `<Vendor>` is the chip whose code/evidence this PR carries, taken from the evidence — never guessed, never copied from a previous PR; chip-agnostic work validated on H20 uses `Nvidia`.

| Chip | Token | Chip | Token | Chip | Token |
|---|---|---|---|---|---|
| Nvidia (H20) | `Nvidia` | Kunlunxin | `Kunlunxin` | Iluvatar | `Iluvatar` |
| Hygon | `Hygon` | MetaX | `MetaX` | THead | `THead` |
| MThreads | `MThreads` | Ascend | `Ascend` | Enflame | `Enflame` |

Shapes: `[KernelGen][Nvidia] Add <op> operator with Triton kernel`; `[KernelGen][Hygon] Fix ldl_factor alias in backend import`; `[KernelGen][<Vendor>] Cherry-pick …` ([legacy-migration.md](references/legacy-migration.md)). Never `Add … operator` for a fix.

Assert before `gh pr create` — non-zero exit **blocks publication**:

```bash
printf '%s\n' "$PR_TITLE" | grep -Eq '^\[KernelGen\]\[(Nvidia|Hygon|Kunlunxin|MetaX|MThreads|Ascend|Iluvatar|THead|Enflame)\] ' || { echo "BLOCKED: invalid PR_TITLE: $PR_TITLE" >&2; exit 1; }
```

Follow `.github/PULL_REQUEST_TEMPLATE.md` (Category, Type of Change, Description, Issue, Progress, Performance).

**A green `unittest-required` does not prove your operator test ran** — that gate treats `skipped` as success, and `python-op` only runs with the `tests` label. Confirm the label is present and the job actually executed, per [main-repo-ci.md](references/main-repo-ci.md).

## Phase 6: Archive and maintain

Write per-task results in `RUN_DIR`; the coordinator alone updates `TASK_MANIFEST`, `ARCHIVE` and the chip document. Include batch/task IDs, input checksum and leased GPU UUID. Archive row per operator:

```text
| operator | task kind | test commit | test status | speedup + rule | PR status / URL | failure or blocker | evidence | date |
```

Test states: `pass`, `fail`, `blocked-h20`, `blocked-acceptance`, `blocked-environment`. PR states: `not-created`, `already-fixed-in-target`, `pending-confirmation`, `pending-publication`, `created`, `blocked-ci`. Keep test verdict, PR existence and CI status separate. A passing benchmark does not erase a registration or delivery blocker. For a vendor-declared task the `evidence` cell carries the container row from [container-retest.md](references/container-retest.md#6-record) — image digest, host/container, device name.

Post-publication work — comment handling, conflict resolution, someone else moving the head, master advancing — follows [pr-maintenance.md](references/pr-maintenance.md). Record new, evidenced lessons append-only in [lessons.md](references/lessons.md).

## Hard rules

- One repository: `flagos-ai/FlagGems` @ `master`. Never open a PR against `FlagGems-Experimental`; never `kernelgen-dev` unless the change is KernelGen test infrastructure.
- Every PR title matches `^\[KernelGen\]\[(Nvidia|Hygon|Kunlunxin|MetaX|MThreads|Ascend|Iluvatar|THead|Enflame)\] `; the Phase 5 assert failing blocks publication.
- Classify by what exists on `master`, not by how the input was packaged and not by where a previous PR went.
- Push only to the user's fork feature branch within explicit authorization; never push upstream, never auto-merge, never force-push without `--force-with-lease` on a live SHA.
- Stage explicit paths only; no global pip installs or system changes.
- Missing logs, unknown criteria, non-device measurements or mismatched commits cannot support a passing submission.
- Full logs are required. File existence, truncated output and PR URLs are not test evidence.
- `sort_exports --check` does not cover imports. `code-style` runs `pre-commit --all-files`, so black/isort/flake8 must be green on every changed file at the pinned revs before pushing.
- `✓ Overridden` is a loader message, not a measurement. Without `candidate_calls[...] > 0` (accuracy) or `candidate_source == "override"` (benchmark), the run measured stock code.
- The vendor in the title is retested in that vendor's official image on that vendor's host ([container-retest.md](references/container-retest.md)); a result from another chip, or from a container whose image and digest were never recorded, is not that vendor's evidence.
- `done`/`LGTM` in a comment is not verification. Check the current head's actual conclusions.
