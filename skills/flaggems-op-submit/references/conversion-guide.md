# Conversion Guide — competition format → FlagGems format

Competition operator files (e.g. `<PACKAGE_DIR>/<op>.py` in the H20 environment) have this shape:

```python
@triton.jit
def _some_kernel(...): ...

def run(self, ...):        # entry point, often tensor-method style or with global state
    ...
```

FlagGems requires: plain torch-style functions with type hints, explicit overloads, device guards, logging. Conversion steps:

## 1. Extract the kernel bodies

Start from the supplied implementation, preserving provenance and any actual baseline evidence. A standalone source or package is not automatically a validated kernel. Inspect data flow, correctness and existing repository implementations before reuse; retain working computation where appropriate, but repair confirmed defects and validate changes on H20. Follow current repository naming/formatting rather than treating source names as mandatory.

## 2. Split `run()` into overloads

Map the competition entry to FlagGems signatures:
- Functional form → `def op(self: torch.Tensor, ...) -> torch.Tensor`
- If the task includes an out variant and ATen has the corresponding schema → add `def op_out(self, ..., *, out: torch.Tensor) -> torch.Tensor`; schema existence alone does not expand the task scope
- In-place semantics (mutates `self`, returns it) → keep suffix `_` in name, assert mutation actually happens (reviewer rejection: "How come this is called an in-place operator if A is not changed at all?")

Check which overloads ATen actually has — register ONLY real ones (`torch.ops.aten.<name>` must resolve; reviewer rejection for registering nonexistent `rrelu_with_noise_functional_`).

## 3. Add production hardening (competition code omits it)

- Logging and decorators follow the current generic/backend scope and repository convention; do not copy a vendor-specific prefix or require `@libentry` solely from an unrelated historical comment
- Device guard `with torch_device_fn.device(inp.device):` around every kernel launch
- Validate dtype/device/shape, out resizing and aliasing against the exact ATen contract; sibling operators are implementation references, not proof of identical semantics
- Empty-tensor short-circuit before launching
- Keep the original dispatch logic (contiguous vs strided paths) but move it into a private `_launch_<op>(...)` helper called by both overloads

## 4. Metadata ops without real compute

Some operators query metadata or return views without device computation. Preserve their actual return, aliasing and mutation semantics. Do not add an empty/trivial kernel to claim a Triton implementation, or preserve side-stream work whose purpose is to hide cost from timing. For a compute operator, verify the output-producing path performs the required Triton computation or approved reuse. For a pure metadata/view operator, check the target repository's acceptance policy; if a required Triton constraint cannot be reconciled with its semantics, record the issue instead of disguising it with a no-op. Include all real asynchronous work in benchmark completion.

## 5. Multi-chip portability ban

`src/flag_gems/ops/` is the GENERIC path — imports there must not use CUDA-only APIs:
- NO `tl.extra.cuda.libdevice.*` (reviewer rejection: will ImportError on other backends) — use `triton.language.extra.libdevice` or math primitives
- NO `torch.cuda.*` direct calls except through `torch_device_fn`
- Reviewer-verifiable property: the generic path uses supported backend-neutral APIs; compute paths perform real Triton computation or approved reuse. Metadata/view paths follow the preceding policy, not an artificial kernel requirement

## 6. Numerical reference rules for tests

- Prefer the exact PyTorch/ATen operator with the repository reference helpers over an ad hoc formula. Match supported dtype and precision/tolerance rules; do not weaken tolerances just to pass
- Pass the correct dtype and, where required by the assertion helper, `reduce_dim=` for reductions
- For inplace tests, create independent reference/test inputs before either mutation; do not assume `to_reference` always copies. Verify post-call values as well as object/storage identity
- Cover all relevant outputs and applicable branch/domain boundaries. Match skip reasons to actual backend limitations and required acceptance coverage; missing mandatory cases remains a gap

## 7. Performance expectation

Speedup target ≥ 0.8 against the documented baseline, measured on H20 under the agreed acceptance rule. Historical performance on another device is not H20 evidence. Verify both benchmark paths do equivalent work and that the implementation path really resolves to the submitted operator. Nonpassing results follow the main skill's archive/explicitly requested repair policy; this guide does not authorize an open-ended tuning loop.
