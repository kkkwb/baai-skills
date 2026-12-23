# Review findings and submission gates

Scope: help deliver the current operator PR. This policy distills submission-relevant lessons from the user-provided 2026-09-15 historical-review/checker report and the PR-comments project summary covering 2026-08-04–06. Both analyze main FlagGems; the checked-out rules of `flagos-ai/FlagGems` `master` remain authoritative for this task. Reported dataset sizes, precision and recall are not independently verified here and are not guarantees of checker quality.

Do not import comment crawlers, taxonomy annotation, clustering, reviewer ranking, statistics workbooks or a new review-monitoring service. The F001–F015 checker and its routing/data files are not bundled in this skill. Never claim these rules ran when the executable and results are absent. No missing external analysis tool may become an extra submission prerequisite.

## Three layers

| Layer | Use | Decision |
|---|---|---|
| Applicable deterministic checks | Target-repo registration/exports, markers, license/format and syntax checks | Confirm an actual current-rule violation before treating it as a blocker; environmental inability to run is a validation gap, not a code defect |
| Heuristic checks plus Agent review | Changed implementation without changed tests, boundary probes, name/decorator patterns, launch constants and autotune counts | Inspect full relevant context and existing tests, not just diff keywords. A signal requires adjudication, not automatic failure |
| Semantic review and runtime evidence | API/mutation/aliasing, numerical oracle, all outputs, real compute, dispatch and equivalent benchmark work | Record concrete code/contract evidence; use H20 results where static inspection cannot establish behavior |

If an optional checker is later supplied, inspect its actual CLI, version, applicability and representative positive/negative cases before use. Record the version and invocation. Small-sample zero false positives, zero triggers or recall on two cases do not justify universal blocking. In particular, an F015-style boundary warning is a reason to inspect/add applicable tests, not proof that every flagged operator is wrong. Target repository mandatory checks still apply independently.

## Per-task findings

Split independent problems into separate findings. Do not mark an entire multi-issue comment resolved after fixing only one issue. Deduplicate repeated evidence for the same issue. Use a compact JSON record under `RUN_DIR/review-findings.json`; the worker owns it and the coordinator only summarizes it into shared state.

Example structure, to replace with real observations (not a preset finding to emit):

```json
{
  "task_id": "example-task",
  "reviewed_revision": "<commit-or-working-diff-checksum>",
  "pending_validation": ["H20 accuracy and benchmark for the final test commit"],
  "findings": [
    {
      "id": "R001",
      "category": "test_validation",
      "severity": "high",
      "confidence": "high",
      "stage": "phase3",
      "status": "open",
      "blocks_submission": true,
      "evidence": [{"file": "tests/test_example.py", "line": 42, "detail": "Only return identity is asserted for the mutating API."}],
      "reason": "The test does not establish that the input values were updated correctly.",
      "suggested_fix": "Use independent reference/candidate inputs and compare post-call values and required identity.",
      "validation": {"method": "Run the corrected inplace cases on H20", "result": "pending", "artifact": null, "revision": null}
    }
  ]
}
```

Use only useful categories: `correctness_api`, `test_validation`, `registration_compatibility`, `performance_evidence`, `style_maintenance`, `delivery_scope`. These organize task findings; do not rebuild a 34/36-class research taxonomy.

Keep severity (impact), confidence (strength of evidence) and status separate. Status is `open`, `fixed_pending_validation`, `resolved`, or `dismissed`. A suspected signal must cite the context still needed; it is not a confirmed defect solely because severity is high. Dismissal requires a code/contract-based explanation. Nonblocking open findings need an explicit disposition in the review summary. `resolved` requires relevant verification at the recorded revision, not an author's `fixed` reply.

## Stage-aware gates

- Phase 2–3: fix confirmed implementation/design or mandatory mechanical failures before freezing the test version. Runtime-dependent validation may remain pending and proceeds to Phase 4. A design fix can be `fixed_pending_validation` while its corrected test is queued; this does not prevent running that test.
- Phase 4: obtain H20 accuracy, contract and fair benchmark evidence. Keep acceptance unknown if required baseline/aggregation is missing. Reopen affected findings/evidence after relevant code, test or configuration changes.
- Phase 5: all confirmed blockers and required validation must be resolved. Review any still-suspected correctness/acceptance issue to establish whether it blocks; do not submit by silently lowering its confidence. A passing test verdict and PR readiness are separate states.
- If requirements or evidence cannot be obtained, record the task's blocker and next action while continuing unrelated tasks. The review record complements existing manifest/test states; it is not a new permission gate or authorization to publish.

When history/examples conflict, inspect the target checkout: do not blindly require `use_gems()`, CUDA-fp32-only coverage, a universal `@libentry`, fixed block/warp values, or a rebase to master. Preserve required dtype/branch coverage and exact API behavior. A status-only message normally creates no technical finding; an actual failed required check or merge conflict can still block delivery and should be recorded from its current evidence.
