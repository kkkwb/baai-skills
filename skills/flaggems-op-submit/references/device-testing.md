# Device testing — H20 and other chip hosts

Execute in Linux Bash **on the device host** (H20 web terminal, or an SSH session on the matching chip host). No transfer step is required when integration and testing share the task worktree. Resolve [config.local.md](../config.local.md) variables first.

For concurrent tasks, apply [parallel-h20.md](parallel-h20.md) before importing PyTorch/FlagGems — but that file's isolation mechanics (`CUDA_VISIBLE_DEVICES`, `nvidia-smi`, UUID leases) are NVIDIA-shaped. On Ascend use `ASCEND_RT_VISIBLE_DEVICES` + `npu-smi info`; on MThreads `MUSA_VISIBLE_DEVICES`; on Hygon `HIP_VISIBLE_DEVICES`. Resolve the vendor's own variable from the probe's device name before leasing. All device-touching commands for one task run in its allocated process environment, including pre-checks, compilation, accuracy and performance.

## 0. Which accelerator is actually present

`torch.cuda.is_available()` answers "is the CUDA backend usable", not "is there an accelerator". Four chips return **True** — Nvidia, plus Hygon, MetaX and Iluvatar, whose vendor runtimes reuse the CUDA namespace. Two return **False** despite a healthy device: Ascend and MThreads. Never conclude "no device" from a False.

| Chip | PyTorch backend | `cuda.is_available()` | `flag_gems.device` (measured) | Truth source |
|---|---|---|---|---|
| Nvidia (H20) | CUDA | True | `cuda` | `nvidia-smi`; `torch.version.cuda` set |
| Hygon 海光 | HIP / DTK | **True** | **`cuda`** | `torch.version.hip` set, `cuda` is None; name `BW`; `hy-smi` |
| MetaX 沐曦 | MACA | **True** | **`cuda`** | name `MetaX C550`; `mx-smi` |
| Iluvatar 天数 | CoreX | **True** | **`cuda`** | name `Iluvatar BI-V150`; `ixsmi` |
| Ascend 昇腾 | `torch.npu` | **False** | **`npu`** | `torch.npu.is_available()`; `npu-smi info` |
| MThreads 摩尔 | `torch.musa` | **False** | **`musa`** | `torch.musa.is_available()`; `mthreads-gmi` |
| Kunlunxin 昆仑芯 | XPU | verify per image | verify | `xpu-smi`; confirm `import torch` first |

Four vendors resolve `flag_gems.device` to the string `"cuda"`. It names the **API path**, not the hardware — Hygon, MetaX and Iluvatar tensor types all report `device(type='cuda')`. So a passing test on `"cuda"` says nothing about which vendor produced the number, and the device **name** from the probe is the only proof of the chip.

Probe all four signals before trusting any of them — the device **name** is the reliable one:

```python
import torch, importlib.util
print("torch", torch.__version__,
      "cuda", getattr(torch.version, "cuda", None),
      "hip", getattr(torch.version, "hip", None))
print("cuda.avail", torch.cuda.is_available(), "count", torch.cuda.device_count())
for m in ("npu", "musa", "xpu"):
    if getattr(torch, m, None) is None and importlib.util.find_spec("torch_" + m):
        __import__("torch_" + m)          # torch_npu / torch_musa register torch.<m> on import
    mod = getattr(torch, m, None)
    if mod is not None:
        print(m, "avail", mod.is_available(), "count", mod.device_count())
for i in range(torch.cuda.device_count()):
    print("name", i, torch.cuda.get_device_name(i))
import flag_gems
print("flag_gems.device", flag_gems.device, repr(torch.empty(1, device=flag_gems.device).device))
```

The last line is the only evidence that matters for testing: a canary tensor on `flag_gems.device`. Usable device = that line exits 0 **and** the matching count above is > 0. Anything else is `blocked-h20` after the SMI cross-check. `flag_gems.device` is `runtime.device.name`, resolved from the detected vendor — a **string**, never hardcode `"cuda"` or `"npu"` in its place.

## 1. Verify environment and test identity

- From `TASK_DIR`, verify HEAD equals `TEST_COMMIT` and `git status --porcelain` is empty. Keep logs outside the repository.
- Run the probe above and record its full output. Cross-check with the chip's SMI command from the table; if the SMI is absent, rely on the device name plus the platform allocation, and say which you used. Do not assume the model.
- Record task/batch IDs, input kind and checksum, leased physical device UUID, visible device mapping, Python/PyTorch/Triton versions, base/test commits and acceptance rule.
- Timing code synchronizes through the abstraction, never `torch.cuda.*`: `from flag_gems.runtime import torch_device_fn`, then `torch_device_fn.synchronize()`. It resolves to `torch.<vendor device module>` — verified as `cuda` (Nvidia, Hygon, MetaX, Iluvatar), `npu` (Ascend) and `musa` (MThreads) — so the same line is valid on every chip. `torch.cuda.synchronize()` on an NPU host either raises or silently does not wait, producing a fake speedup. With the repository harness, its own `self.device` is authoritative — assert once that it equals `flag_gems.device` rather than adding a second sync around `bench.run()`.
- Inspect `flag_gems.__file__` and operator module path. Both must resolve to task code. Correct a different checkout using the repo-supported task-local import/install method.
- Check dependencies/benchmark options. No system package changes. Queue performance tests on the same device; busy allocation means wait or environment blocker.
- Create a fresh `RUN_DIR` for each attempt and record commands. Never mix old results into a new verdict.

## 2. Accuracy first

Run supplied acceptance scripts (from a package or separate baseline) in addition to required repository tests. For a single source with no baseline, run repository/reference checks and retain results, but do not assert package-baseline equivalence. Default repository command with configured `OP`, `PYTHON`, `RUN_DIR`:

```bash
set +e
set -o pipefail
"$PYTHON" -m pytest "tests/test_$OP.py" -v \
  --override "$OP:$CANDIDATE:$RUN_FUNC" \
  --record=json --output "$RUN_DIR/$OP.acc.json" \
  --junitxml="$RUN_DIR/accuracy.xml" \
  > "$RUN_DIR/accuracy.log" 2>&1
accuracy_rc=$?
printf '%s\n' "$accuracy_rc" > "$RUN_DIR/accuracy.exitcode"
cat "$RUN_DIR/accuracy.log"
```

`--record=json` is not optional: the JSON is where the per-node `candidate_calls` hit proof lives (§2.1). Drop `--override` only when the task worktree itself is the candidate; then that proof does not exist and the verdict below cannot be reached.

Use a dedicated Bash task shell; this block disables errexit to capture failures. Inspect the saved code before proceeding; cat success is not test success. Interrupted runs without completion evidence never pass.

Require nonzero executed tests and coverage of required cases; every node that called your candidate must have passed (§2.2). Exit code 0 is required when the run covers only your operator. When the test file also covers sibling operators, the exit code cannot carry your operator's verdict — the §2.2 aggregator decides, and a nonzero exit code is the expected outcome. Explain skips; all-skipped/missing required cases cannot pass. Compare the package baseline using its inputs/tolerances. If pytest lacks numerical evidence, obtain it from supplied acceptance scripts or a structured report. Repository assertions alone do not prove baseline equivalence.

Complete [review-preflight.md](review-preflight.md)'s runtime contract checks: all meaningful outputs, post-mutation values and required return/storage identity. Ensure the reference input could not alias and contaminate the candidate input. Evidence of a passing identity assertion alone is insufficient for inplace correctness. Update per-task findings with the test IDs/results and revision.

If baseline evidence is absent, record reference-test outcomes separately and leave final acceptance blocked. Diagnostic benchmarks may run after reference accuracy succeeds, but cannot turn incomplete baseline acceptance into a pass. An actual accuracy mismatch still stops benchmarking.

On mismatch, do not proceed to performance; save cases, actual/expected and tolerances. Missing baseline criteria means `blocked-acceptance`.

## 2.1 The override is only real if the JSON says it was called

`--override <op>:<file>:<fn>` does `setattr(flag_gems, <op>, fn)`. That always succeeds and always prints `✓ Overridden …`, **even when `<op>` names nothing**. The candidate is then resolved as `override_registry.get_override("flag_gems." + self.op_name)`, where `self.op_name` is the **benchmark/test class's** name — which may differ from the file name, the directory name, and the aten name (leading-underscore variants). When they differ, `benchmark/base.py::_candidate_call` falls back to `self.gems_op` and the run still reports `SUCCESS`. The only complaint is an `AssertionError` from `restore_all()` at session teardown — after the numbers are already in the log and JSON.

So `✓ Overridden` plus a `SUCCESS` line is **not** evidence that your implementation was measured. Two machine-checkable proofs are already emitted:

| Run | Field | Reads as |
|---|---|---|
| accuracy (`--record=json`) | `candidate_calls["flag_gems.<op>"]`, per test node | `0` or absent ⇒ that node ran stock code |
| benchmark (`--record=json`) | `candidate_source`, per metric | absent ⇒ speedup is stock-vs-torch |

Real cost of missing this: `nested_view_from_jagged_copy` was recorded at geomean 0.1181 because both sides measured stock code under a mismatched override name; the true baseline was 0.3504.

## 2.2 A whole-file tally is not a per-operator verdict

One `tests/test_<x>.py` usually covers sibling operators — `test_float_power.py` covers `float_power_tensor_tensor`, `_tensor_scalar` and `_scalar_tensor`, and only the overridden one runs your code. A `113 failed, 50 passed` summary therefore charges other operators' failures to yours, and `--tb=line` names the sibling in the traceback. Aggregating per operator instead reclassified **132 of 142** Enflame operators from "fail" to "pass".

Verdict for `<op>` = only the nodes where `candidate_calls["flag_gems.<op>"] > 0`. Write the accuracy JSON as `*.acc.json` (as in §2) so this glob never picks up the benchmark JSON in the same `RUN_DIR`:

```bash
"$PYTHON" - "$RUN_DIR" "$OP" <<'PY'
import glob, json, os, sys
run_dir, op = sys.argv[1], sys.argv[2]
key = "flag_gems." + op
hit = [(n, r.get("result"))
       for f in glob.glob(os.path.join(run_dir, "*.acc.json"))
       for n, r in json.load(open(f)).items()
       if isinstance(r, dict) and r.get("candidate_calls", {}).get(key, 0) > 0]
if not hit:
    sys.exit(f"BLOCKED: {key} never invoked - wrong --override name")
bad = [(n, r) for n, r in hit if r != "passed"]
print(f"{key}: {len(hit)} nodes hit, {len(hit) - len(bad)} passed, {len(bad)} not")
for n, r in bad[:10]:
    print("   ", r, n)
sys.exit(1 if bad else 0)
PY
```

- exit 0 with ≥1 hit ⇒ candidate accuracy passes
- exit 1 ⇒ candidate fails; quote the offending node ids
- `BLOCKED` ⇒ nothing was measured: `blocked-acceptance`, never `pass`

## 3. Performance

After accuracy passes, benchmark the same code/environment:

```bash
set +e
set -o pipefail
"$PYTHON" -m pytest "benchmark/test_$OP.py" -s \
  --override "$OP:$CANDIDATE:$RUN_FUNC" \
  --record=json --output "$RUN_DIR/$OP.bench.json" \
  > "$RUN_DIR/benchmark.log" 2>&1
benchmark_rc=$?
printf '%s\n' "$benchmark_rc" > "$RUN_DIR/benchmark.exitcode"
cat "$RUN_DIR/benchmark.log"
```

Apply the same exit-code handling. You ran with `--override`, so before reading any latency, confirm `candidate_source` equals `"override"` for every measured case — otherwise the speedup compares stock code against torch (§2.1):

```bash
"$PYTHON" - "$RUN_DIR/$OP.bench.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
srcs = [m.get("candidate_source")
        for rec in data.values() if isinstance(rec, dict)
        for d in rec.get("details", [])
        for m in d.get("result", [])]
print("candidate_source counts:", {s: srcs.count(s) for s in set(srcs)})
if not srcs or any(s != "override" for s in srcs):
    sys.exit("BLOCKED: benchmark did not measure the injected candidate")
PY
```

`details[].result[]` is the shape `_emit_result` writes; adjust only if a custom benchmark class overrides it. Prefer structured export; otherwise parse the **complete** log. Save every overload, shape, dtype, baseline/implementation latencies and speedup. Verify harness exercises submitted code and includes asynchronous device work in the measured completion interval.

Inspect the actual harness resolver/callback to exclude measuring the reference twice. Both sides must cover the same operation, output set and forward/backward scope, with comparable allocation/input-reset rules and equivalent starting inputs for mutating operators. A fast result from less work is invalid evidence. Resolve these issues before using the speedup for acceptance or PR claims.

Speedup = baseline latency / implementation latency. Threshold is 0.8 under the documented acceptance rule; do not assume geometric mean or discard slow cases. Missing cases, nonpositive/invalid latencies or nonfinite numbers cannot pass. Save harness settings and raw logs with parsed results.

## 4. Terminal disconnects and execution timeout

Prefer platform managed jobs/sessions for long runs; record identifier/result directory before closing browser. Otherwise keep terminal connected; reconnection does not prove process survival. Do not launch untracked background processes.

Before tests, configure per-invocation execution timeout via platform facility or available local timeout tool (default 30 minutes unless package instructions differ). A local wrapper goes before Python invocation above; retain its exit code. Platform jobs must retain termination status. Bare examples do not automatically enforce timeout.

Timeout, interruption or absent completion evidence means `blocked-environment`. Check whether prior process still runs before retrying to avoid duplicate GPU work. Preserve logs/resume point. Web/connection timeout is not execution timeout.

## 5. Verdict and handoff

| Evidence | Outcome |
|---|---|
| Baseline matches; accepted speedup >= 0.8 | `pass`; prepare PR |
| Accuracy mismatch or insufficient speedup | `fail`; archive details |
| No usable device allocation (any chip) | `blocked-h20` |
| Unresolved baseline/aggregation | `blocked-acceptance` |
| Dependencies, timeout, interruption, incomplete logs | `blocked-environment` |

Recheck HEAD/tree before accepting results. Relevant code/test/autotune changes require new test version and affected reruns. Archive all outcomes in Phase 6.

Finish pending runtime validations in the task's review record. Keep test outcome separate from PR readiness: passing measurements cannot override unresolved confirmed API, registration or delivery blockers. See [review-policy.md](review-policy.md).

If the device host cannot publish, download a verified Git bundle of tested branch, complete logs, parsed results and PR body through platform. Publishing workstation must verify same commit and publication authorization; batches also use the CI gate in [batch-coordination.md](batch-coordination.md). Handoff files do not mean a PR exists or a chip document was updated.
