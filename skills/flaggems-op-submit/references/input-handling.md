# Input normalization: one file or operator package

## Supported inputs

| Input | Route |
|---|---|
| One `.py` | Inspect public entry point/signature and imports; create one task for the operator and selected related overloads |
| Operator directory | Locate implementation(s), helper modules, tests, documentation and baselines; a directory is not necessarily one operator |
| `.zip`, `.tar`, `.tar.gz`, `.tgz` | Inspect archive contents, extract into a new staging directory and then follow directory discovery |

A single-file submission does not require inventing a zip or fabricating package metadata. Accept baseline documents separately via `BASELINE_PATH`. A package may contain one operator or many; do not require exactly 66 entries. Input form and repository PR change format are separate concerns.

Before extraction, reject paths that escape the destination, absolute member paths and unsafe links; preserve the original archive. Inspect Python as text/AST before executing it; discovery should not import every candidate and initialize GPUs or run module side effects. Stage originals read-only by convention.

## Discover operator tasks

1. Locate candidate entry points from docs, signatures and ATen mapping. Support competition `run(...)` wrappers and already structured FlagGems functions. Filenames alone are insufficient: one `.py` may be a helper or contain several unrelated operators.
2. Map each operator to all required source files, local imports, selected overloads, baseline files and acceptance scripts. Exclude test files, benchmark files, utilities and `__init__.py` from the operator count. Resolve same-name candidates by relative path/checksum; never silently overwrite or select one.
3. For several independent operators, make separate tasks. Related base/out/inplace variants may share one task when within scope. A truly coupled implementation needs an explicit grouping decision; do not split in a way that breaks dependencies or assume one giant PR.
4. Validate dependencies before dispatch. Missing helper modules produce `blocked-input` for that task. Missing baseline permits integration and reference testing but leaves final acceptance `blocked-acceptance`. Ask only for information needed by the affected task; continue independent tasks.
5. Classify change kind per task against `upstream/master`: a new operator needs the integration/test/metadata files; an existing operator needs a focused update without duplicate registrations. A backend specialization is a distinct kind. The default target for new work is `src/flag_gems/ops/`; do not silently move an H20 task into another vendor's backend because a recent PR does so. Record `task_kind` (`new-operator` / `existing-operator-change` / `legacy-migration`), `target_repo` and `target_base`; see the classification table in SKILL.md.

Default PR policy: one task/operator with its related overloads per PR. A package is a batch source, not an instruction to upload the archive or combine all operators in one PR.

When multiple candidates map to the same canonical operator/overload, deduplicate identical implementations while preserving provenance. For differing implementations, record alternatives and resolve the intended version before dispatching that operator; unique task IDs alone do not justify competing duplicate PRs. Continue other unambiguous tasks.

## Task manifest

The coordinator writes `TASK_MANIFEST` before dispatch and owns subsequent updates. JSON example (illustrative values, not an executable config):

```json
{
  "batch_id": "h20-batch-example",
  "input_path": "/workspace/inputs/operators.zip",
  "input_kind": "archive",
  "input_sha256": "<archive-or-file-checksum>",
  "base_commit": "<verified-upstream-master-sha>",
  "tasks": [
    {
      "task_id": "detach-copy-source-a",
      "task_kind": "new-operator",
      "target_repo": "flagos-ai/FlagGems",
      "target_base": "master",
      "operator": "detach_copy",
      "source_files": ["extracted/detach_copy.py", "extracted/helpers.py"],
      "source_sha256": {"extracted/detach_copy.py": "<sha>", "extracted/helpers.py": "<sha>"},
      "overloads": ["detach_copy", "detach_copy_out"],
      "baseline_files": [],
      "acceptance_status": "missing-baseline",
      "branch": "op/h20-batch-example/detach-copy-source-a",
      "task_dir": "/workspace/tasks/h20-batch-example/detach-copy-source-a",
      "run_dir": "/workspace/results/h20-batch-example/detach-copy-source-a/attempt-1",
      "gpu_uuid": null,
      "job_id": null,
      "execution_state": "ready",
      "test_status": "not-run",
      "pr_status": "not-created"
    }
  ]
}
```

For directory inputs, use relative-path/content checksums for all relevant files rather than claiming the directory itself is a file checksum. Extend each record with case manifest, acceptance rule, test commit, environment and evidence after execution.

For batches, persist worker/session ownership, returned-result review state, publication intent and CI admission records as specified in [batch-coordination.md](batch-coordination.md). `finished` means worker execution ended, not that coordinator review, publication or CI passed.

Keep lifecycle separate from test verdict: `ready`, `running`, `finished`, `blocked-input` describe dispatch; `not-run`, `pass`, `fail`, `blocked-h20`, `blocked-acceptance`, `blocked-environment` describe evidence. Publication and document-sync states are separate again.

## Partial results and resume

- A single input uses the same manifest with one task; no batch-only special acceptance rules.
- One task's failure does not erase or block independent successes. The batch summary enumerates every discovered task, including blocked input and unrun items. Never report the entire package passing if only a subset ran.
- Resume from manifest plus actual worktree/job state. Match source/dependency checksums, base/test commit and test configuration; reuse evidence only when still applicable. Check existing branch/PR before creating replacements.
- If source/common helper changes, invalidate all dependent task results. Shared source does not imply shared writable working directories.
- Prepare passing PRs independently and enqueue each reviewed result without a whole-batch barrier. Use the authorization and CI backpressure gates in [batch-coordination.md](batch-coordination.md). An explicitly authorized automatic batch needs no repeated per-PR permission; package discovery alone is not authorization.
