# Submission review checklist

Use during generation, pre-check, H20 validation and final PR preparation. Check only applicable items and record why an item does not apply. Follow [review-policy.md](review-policy.md) for findings and gates. Historical reviewer examples motivate these questions; they are not automatically the current rules of `flagos-ai/FlagGems` @ `master`.

## Phase 2–3: Code and test design, before H20 execution

- [ ] Existing implementations and shared shape/config definitions were checked for suitable reuse; the diff does not introduce a redundant kernel or unnecessary vendor specialization
- [ ] Each included public overload has matching implementation/export/schema/YAML and test/benchmark coverage, reusing valid existing artifacts where appropriate. No invented overloads or duplicate registrations
- [ ] Naming, full license header, truthful generation marker, logging, decorators and ordering match the current target checkout. No accidental debug prints/breakpoints, dead helpers, commented-out pseudo-registration or unrelated generated logs; intentional test/harness output is not automatically debug residue
- [ ] A coverage matrix maps overload × supported dtype class × actual dispatch branch × relevant shape/layout/domain cases to test IDs. Do not require the full Cartesian product when representative cases establish coverage, but do not omit required acceptance cases
- [ ] Parameterized values actually reach the implementation branch being tested. QUICK_MODE does not masquerade as full acceptance or silently discard required fp16/bf16/int/bool coverage
- [ ] Boundary cases follow operator semantics: applicable empty/scalar/size-1 inputs, zeros/sign changes, NaN/Inf, domain endpoints and numerical branch transitions. A generic list or `randn` alone is not coverage; unsupported inputs should follow the reference error/NaN behavior
- [ ] All relevant outputs are checked. For mathematical outputs with nonunique representations, compare the appropriate invariant/reconstruction rather than demanding identical representation (e.g. eigenvector signs)
- [ ] Reference uses the corresponding PyTorch/ATen contract and suitable repository helpers. Dtype/upcast/tolerances and reduction scaling are justified; no ad hoc oracle chosen just because it agrees with the implementation
- [ ] Inplace/reference inputs are independent before either operation; helper aliasing cannot contaminate the candidate input. Tests check mutated values and required return identity, not identity alone
- [ ] Out buffers are checked for written values and return identity; resize/casting/device rules match the exact contract. View/copy APIs preserve required aliasing, shape and stride behavior. Exceptions use meaningful assertions, not `assert <generator expression>`
- [ ] Output-producing compute paths use real Triton computation or approved reuse. Metadata/view paths obey their semantics and repository policy; an unused/no-op kernel does not establish a valid implementation
- [ ] Generic code uses supported backend-neutral APIs. Launch/autotune choices are justified by shape/hardware needs; do not mechanically flag every constant or enforce one universal warp/block size
- [ ] Benchmark definitions exist for included overloads; resolver/callback design selects the candidate. Baseline and candidate plan equivalent work, including outputs and forward/backward scope

At this stage record runtime checks as pending. Fix confirmed design/mechanical blockers first, then enter Phase 4 to obtain runtime evidence. Do not demand H20 numbers before allowing H20 testing.

## Phase 4: Validate actual execution

- [ ] Recorded H20 device assignment, import/call path, commit and environment identify the submitted implementation. A direct call or wrapper's presence alone does not prove dispatch
- [ ] Tests executed required cases with documented skips and complete output/API checks. Baseline comparison and precision criteria are satisfied; missing baseline is reported separately from successful reference tests
- [ ] Every included overload has valid measured performance evidence. The benchmark does not measure PyTorch/reference twice; inspect the resolver or explicit callback as supported by the harness
- [ ] Timed paths perform equivalent work: matching forward/backward scope, inputs/dtypes, outputs, synchronization and allocation/reset policy. Mutating benchmarks start from equivalent inputs under the harness's documented reset policy
- [ ] All relevant asynchronous work is included in completion; no side-stream timing bypass, missing outputs or reference-only extra work inflates speedup
- [ ] Raw logs and per-case latency/speedup data agree with the report. The agreed threshold/aggregation applies; selective case omission, nonfinite data or a numeric-looking PR string is not evidence
- [ ] Runtime findings are updated with validation artifacts for the tested version. Any fix that changes relevant code/tests/config creates a new version and affected reruns

## Phase 5: Submission readiness

- [ ] No unresolved confirmed blocker or required evidence gap remains; warnings have been adjudicated with reasons, not mechanically promoted or ignored
- [ ] Diff scope matches this task, required CI/pre-checks are accounted for, and normalization did not add unrelated changes. Existing PR conflicts/failures are checked against the actual current state
- [ ] Title, category and PR body follow the target template and accurately describe implementation/provenance. No unsupported all-tests-passed or multi-chip claims; progress boxes reflect observed completion
- [ ] Performance table links to the H20 run/test commit and includes the acceptance rule, cases, units and relevant limitations. The PR uses the tested code; rebasing/repair triggers appropriate revalidation
- [ ] Base is `flagos-ai/FlagGems` `master` (except KernelGen test-infrastructure work, which may use `kernelgen-dev`) and the push target is the user's fork of **FlagGems**. No PR targets `FlagGems-Experimental`, and no fix is offered as an Experimental sync
- [ ] Concrete PR and evidence are ready, and publication is covered by user authorization (including a scoped automatic batch). Otherwise present for confirmation. Batches follow [batch-coordination.md](batch-coordination.md) for bounded CI tracking and streaming publication; no automatic merge, comment harvesting or indefinite review monitoring

For an existing PR, `done`/`LGTM` is not verification of a fix. Routine bot/status reports are not automatically defects, but failed required checks and conflicts can be delivery blockers. Use the actual check/log evidence; do not post trigger comments unless that external action is explicitly authorized.
