# Existing-operator change: focused diff

Applies when the operator already exists **and is registered** on `upstream/master`. Target is always `flagos-ai/FlagGems` @ `master`. The new-operator artifacts in [integration-spec.md](integration-spec.md) do not apply.

## Principle

Fix the defect where it lives, in the smallest change that removes it. Every changed line traces to the reported symptom. A one-line alias repair stays a one-line alias repair.

## 1. Confirm the defect on the target base

```bash
git -C "$REPO_DIR" fetch upstream master
git -C "$REPO_DIR" grep -n "$OP" upstream/master -- src/flag_gems/__init__.py conf/operators.yaml
git -C "$REPO_DIR" ls-tree -r --name-only upstream/master -- src/flag_gems/ops src/flag_gems/runtime/backend | grep -i "$OP"
```

Then reproduce the reported failure against a clean `upstream/master` checkout. Two outcomes:

- **Reproduces** → prepare the fix.
- **Does not reproduce** → record `already-fixed-in-target` with the evidence (the grep/ls output), report it, and stop. Do not manufacture a diff.

Import-time failures reproduce without the device; device-specific failures need that backend's environment. Without it, record `blocked-environment` and do not claim device validation from a different chip's run.

## 2. Locate the defect site

| Symptom | Usual site |
|---|---|
| `import flag_gems` fails on backend X | `src/flag_gems/runtime/backend/_<vendor>/ops/__init__.py` and the module it imports from |
| Wrong numerics / dtype on backend X | that vendor's override, not the generic op |
| Registration/export mismatch | `src/flag_gems/ops/__init__.py`, `src/flag_gems/__init__.py` |
| Slow path | the implementation (perf change: benchmark required) |

Read the generic implementation and the vendor override before choosing. Do not "fix" a backend alias by changing the generic layer when the generic layer is correct. Sibling backends are references for intent, not proof of identical semantics.

## 3. Allowed and forbidden files

Allowed:
- The module containing the defect.
- A registration/export line, only when that line **is** the defect.
- The existing test file, when a regression case is warranted.

Not added without evidence that this change requires them:
- A new `tests/test_<op>.py` — coverage exists; extend it.
- A new `benchmark/test_<op>.py` — no perf claim, no benchmark.
- `conf/operators.yaml` / `conf/ci_test_aliases.yaml` entries — duplicates are an anti-pattern.
- A new `_FULL_CONFIG` tuple or `__all__` entry for an already-registered operator.
- Refactors, renames, formatting sweeps, unrelated annotations, dead-code removal.

## 4. Regression evidence

Record the failing command and its error on `BASE_COMMIT`, then the same command succeeding on `TEST_COMMIT`. A missing alias or import is verified by importing the module — not by inventing a marker-decorated operator test.

If performance is the claim, a benchmark is required and the speedup criterion applies ([device-testing.md](device-testing.md)).

## 5. Pre-checks

Run the `tools/ci_checks/` subset covering the touched files, plus:

```bash
"$PYTHON" -m py_compile <changed .py files>
git -C "$TASK_DIR" diff --stat "$BASE_COMMIT"
```

`git diff --stat` must list only intended files. Investigate every extra file; do not keep it "because it was already there".

If the change touches an `__init__.py` or yaml, also run the four-layer chain in [verification.md](verification.md) — a green sort does not prove the module imports.

## 6. PR body and title

Order: failing command and error; which module and symbol are wrong; the fix and why it is sufficient; before/after evidence; residual risk (e.g. other backends with the same gap). Do not claim tests or devices that were not run.

Title describes the defect and keeps the required prefix: `[KernelGen][Hygon] Fix ldl_factor alias in backend import`, `[KernelGen][<Vendor>] fix: …`, `[KernelGen][<Vendor>] perf(<area>): …`; `<Vendor>` from the evidence. Never `Add … operator`.

## 7. Worked example

`flagos-ai/FlagGems-Experimental#737` (pre-retirement): `_hygon/ops/__init__.py` imported `ldl_factor` from `linalg_ldl_factor`, but that module defined only `linalg_ldl_factor`. One file, +3/−1: restore `ldl_factor = run`. The generic layer needed no change and the operator's existing tests already covered runtime behavior.

Under the current policy the destination would have been `flagos-ai/FlagGems` @ `master`. Check first: as of 2026-10-23 `master` and `kernelgen-dev` already contain that alias, so that exact change there is `already-fixed-in-target`, not a PR.
