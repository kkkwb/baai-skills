# Continuous dispatch and streaming PR publication

Read for every multi-operator run. The main agent is the coordinator; workers implement and test one assigned task at a time. Use the execution environment's actual subagent/background-job tools. This document is a protocol, not an installed daemon: do not invent tool names or claim jobs will continue after the agent runtime stops.

## Two independent queues

- Work queue: ready tasks -> running workers -> returned results -> coordinator review. A worker returns artifacts after Phase 4 and releases its agent slot; it does not wait for publication or GitHub CI.
- Publication queue: reviewed, passing and authorized tasks -> one publisher -> CI admission tracking -> archive. Enqueue each eligible result immediately; do not wait for the entire batch. Workers never push, create PRs or update shared manifest files.

The coordinator owns both queues and remains active while runnable work, live workers or actionable publication/CI work exists. CI waiting does not reserve a subagent or GPU. Resource limits and authorization are independent gates.

## Capacity and immediate refill

Set `MAX_SUBAGENTS=8` by default for a requested parallel batch. Effective capacity is the minimum of that request, actual available worker slots in the runtime (reserve the main agent if it counts), and CPU/RAM limits. If an existing `MAX_PARALLEL` value is present, also use it as a ceiling; do not silently raise a user's previous limit. Report requested and effective capacity separately.

GPU capacity is separate: acquire a GPU lease only for GPU phases, obey [parallel-h20.md](parallel-h20.md), and release it only after all owning GPU processes end. A worker waiting for a GPU still counts as a live agent. CPU-only preparation can proceed without a GPU; do not over-spawn agents because they are waiting. Isolated timing pauses GPU/heavy-host dispatch, not eligible light preparation.

**Whenever a worker finishes, fails, or becomes blocked, reconcile its actual process state and refill every available agent slot from eligible ready tasks before waiting on other workers or undertaking lengthy review.** A task failure is recorded; it does not shrink the target pool. A blocked worker must save a checkpoint and return when safe, so another task can use the slot. Do not abandon live child jobs or release their GPU lease just because an agent sent a final message.

Use completion events / wait-any, with a maximum `SCHEDULER_TICK_SECONDS` wait between reconciliation passes. Never wait for the slowest member of the initial group before replacing completed members. If the runtime retains finished sessions against its capacity, reuse an idle session for the next isolated task or close it with the runtime's supported operation before spawning; verify slot availability. Do not recursively spawn workers.

Example: effective capacity 6, two of six workers finish, 20 eligible tasks remain -> dispatch two replacements in the same reconciliation pass, restoring 6. Capacity 8 with only four eligible tasks -> run four and record why other tasks are blocked; never create duplicate work to fill slots.

## Coordinator loop

The following is tool-neutral pseudocode, not a shell script:

```text
recover manifest, runtime jobs, leases, existing PRs and CI state
while pending work exists:
    collect completion events; checkpoint results and actual job ownership
    free only confirmed available agent slots / GPU leases
    dispatch eligible tasks into ALL available agent slots
    review one returned result (bounded step); enqueue if ready to publish
    refresh CI observations when next_poll_at is due (one bounded query)
    if publication gate opens: publish at most ONE eligible task
    atomically save state, next actions and reasons for unused capacity
    if immediate work exists: continue
    if all remaining items need external input/action and no jobs run:
        report blockers and exact resume points; stop without claiming done
    wait for ANY event or next timer, at most SCHEDULER_TICK_SECONDS
```

Long checks/retests use managed jobs and re-enter the work queue. Do not run a blocking `gh pr checks --watch`, a wait-all call, or an unbounded sleep inside this loop. A local, not-yet-published task failure does not prevent other local work; publication remains subject to the current PR CI gate. A publication pause affects only the publisher. When all work ends, enumerate unrun/failed/blocked tasks as well as successes.

## Authorization and publication gate

An explicit request to automatically submit this batch authorizes in-scope passing PRs; record the user instruction, task IDs, target repo/base and permitted changes in the manifest. Do not demand a new yes per PR within that scope. Preparing a batch, choosing concurrency, or editing this skill alone is not publication authorization. If authorization is absent, finish the concrete PR/evidence and mark `pending-confirmation`; keep preparing other tasks.

Immediately before admitting a NEW PR, require ALL of the following. Updates/retries of an already admitted PR follow the recovery paragraph below; they still require authorization, current evidence and a single publisher.

1. Phase 5 delivery review passed, authorization covers this task, tested SHA equals current HEAD, working tree clean and evidence current. Recheck upstream/master; after relevant changes or rebase, retest affected code and return the new result to review.
2. No other publish operation is active — a single publisher avoids two pushes racing on the same branch. Minimum spacing since the previous CI-triggering publication is `PR_MIN_INTERVAL_SECONDS` (default 60 seconds); this is a rate limit on the API, not a cap on open PRs.
3. The immediately preceding admitted PR must either have its applicable required CI pass on the current head, or have an explicit `deferred-infra` disposition supported by the evidence rules below. Pending, unknown, a timeout, a red check without diagnosis, and a conflict hold the gate. A deferred PR remains open and tracked; this is permission to publish the next PR, not CI success or permission to merge.
4. Check the current workflows for shared concurrency groups. Do not publish if the next run would cancel another PR's active run or worsen a confirmed shared cancellation/rate-limit hazard. Keep the default 60-second publication interval.

Each newly published PR becomes the next gate. Earlier infrastructure-deferred PRs continue to be tracked in parallel and do not themselves occupy that gate, unless new evidence reveals code failure, mixed causes, or a shared cancellation hazard; in those cases pause new publication and diagnose. This exception never waives the next PR's own accuracy, performance, evidence, authorization, or conflict checks.

Before first publication, inspect the current `.github/workflows` and available checks to record `CI_WORKFLOWS` (names/paths), relevant triggers and shared concurrency groups. A workflow-wide cancellation group can cause different PRs to cancel one another; in this repo the `linter` group is per-PR (`linter-<pr number>`), so parallel PRs do not cancel each other — verify rather than assume, because that is the one mechanism that makes a cap technically necessary. If inspection shows a shared `preprocess` job, track its actual conclusion. Do not hardcode historical workflow names/run IDs as current truth. This batch cannot control publications made by other users.

## CI observations, failures and bounded waits

For each PR store its current head SHA and the applicable workflow run IDs, attempts, statuses and conclusions. Match the correct PR/event: if a run uses a synthetic merge SHA, verify the associated PR head, not a guessed equality. Recheck head before consuming a successful result. A green run for an older head never opens the gate. A newer rerun attempt replaces the old observation.

CI admission begins at publication, before any run is visible. Recheck the PR state, current head and mergeability: confirmed conflict pauses the queue until resolved and retested; unknown mergeability waits. No visible checks, ordinary queued/running, skipped, API error, auth/rate limit, or elapsed time alone are not infrastructure diagnosis and never count as green.

### Classification and exception

For a failed or unusually stalled required check inspect the actual run, attempt, job and failing step, current-head linkage and full available logs; record URL, timestamp, concise signature and why it is independent of this PR's changes. Confirmed examples include a runner failing to download a public dependency or reach GitHub during checkout, with no code/test step implicated; corroborate with an independent same-signature run or an authoritative incident when the log alone does not establish infrastructure cause. A queued runner shortage qualifies only with a specific reliable platform/runner status or event establishing the outage, not just a long wait. An optional check failing does not automatically diagnose a required failure.

| Current-head evidence | State | Effect on next new PR |
|---|---|---|
| All applicable required checks pass and no unresolved conflict | `green` | Release after publication interval and other gates |
| Infrastructure-only failure/stall confirmed; no known content failure; no shared cancellation hazard | `deferred-infra` | Release next PR, keep this PR failed/pending and follow up |
| Code, test, configuration, permission or mixed failure | `blocked-ci` | Pause; fix same PR and retest before release |
| Pending/unknown, no logs, API outage, timeout, unconfirmed cancellation, or unclear/mixed cause | `blocked-ci-unknown` | Pause and diagnose; do not assume infrastructure |

For `deferred-infra`, persist PR URL, tested/current head, base, run/job/attempt and log URLs, failed or stalled step, evidence and classification, time, next poll, retry owner and next action. Notify/report it separately from green. Re-query head and newest attempts; later code-related failure supersedes deferral and pauses new publication. A new head invalidates old checks and classification; pause new publication until the new head is re-evaluated. Observe each deferred PR to a terminal verdict; it remains outstanding if a session ends, and must be resumed rather than forgotten. Do not automatically merge, claim CI passed, or resolve reviewer threads.

Poll no more often than `CI_POLL_SECONDS` (default 30); respect API backoff and rate limits. `CI_WAIT_TIMEOUT_SECONDS` (default 3600) triggers diagnosis: no elapsed-time-only bypass. A confirmed outage may be deferred even while pending, but a running test without specific outage evidence cannot. Use bounded reruns only with existing permissions and authorization; do not change code or push empty commits merely to disguise an infrastructure failure. If no safe rerun is available, preserve the blocker and report the needed external action. Independent local work continues throughout.

## Persistent state and restart

Keep [input-handling.md](input-handling.md)'s task states and add these coordinator-owned fields under the manifest or an explicitly linked state file in `COORDINATION_DIR`:

| Record | Fields |
|---|---|
| Batch | resolved limits; authorization scope; queue order; last publication time; publisher hold/reason; next poll time |
| Worker | task ID; agent/session ID; process/job IDs; phase; checkpoint; GPU lease; last observed state |
| Returned result | task ID; attempt ID; source/base/test SHA; result paths; review state and blockers |
| Publication | task ID; fork/head/base; tested SHA; PR URL/number; publish intent/outcome; CI admission time |
| CI | PR head SHA; expected workflows; run ID/attempt; entry-job result; status/conclusion; observed time; blocker/disposition |

Use a single coordinator writer and atomic file replacement. Record publication intent before the external write. On crash or API timeout, look up the PR by target repo/base and fork owner/head branch, inspect its actual SHA, and reconcile pushed refs before retrying. An unknown create result is not permission to create another PR. Resume existing PRs; do not recreate them or publish the rest because in-memory counters were lost. Reconstruct admission occupancy from remote state. Unknown ownership/run state stays blocked until reconciled.

Each progress update should include ready/running/returned counts, effective worker ceiling, publish-ready count, current gate PR and deferred-infra PRs, and concrete reasons for idle slots or publisher pauses. This makes a legitimate resource wait distinguishable from forgotten refill.

## Decision scenarios

| Evidence for current gate | Expected decision |
|---|---|
| Current-head required checks pass, interval elapsed | Publish one next eligible PR |
| Checkout fails with network logs and no code failure; evidence identifies infrastructure | Record `deferred-infra`; publish one next eligible PR when other gates allow |
| Required runner queued indefinitely, no outage evidence | Hold; time alone is not proof |
| Confirmed runner outage, no code failure or shared cancellation hazard | Record `deferred-infra`; release next PR |
| Assertion failure plus network failure | Hold; diagnose/fix code failure |
| API 403, unknown head, missing checks, or ambiguous cancellation | Hold; classify or repair access first |
| Earlier deferred PR later reports code failure | Pause new publishing, fix/retest that PR |
| Deferred PR gets a new head | Invalidate old evidence and re-evaluate |
| Next CI run risks cancelling another PR's run | Hold until shared concurrency hazard is resolved |
| 6 workers, 2 complete, tasks ready | Refill both slots without waiting for CI |
| Create request timed out but PR may exist | Reconcile remote state; never duplicate |
| No eligible tasks, an isolated benchmark, or worker slot cap | Record the applicable reason and stop/wait without over-allocation |
