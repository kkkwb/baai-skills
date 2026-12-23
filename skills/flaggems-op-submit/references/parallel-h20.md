# Parallel operator tasks on an eight-GPU H20 host

This is a GPU execution protocol for agents/platform jobs, not a bundled scheduler. For a requested parallel batch, the coordinator uses actual available subagent/job tools and follows the continuous refill loop in [batch-coordination.md](batch-coordination.md). A configured ceiling alone does not launch workers. A workstation agent without access to the web terminal can prepare instructions but cannot verify the allocation or launch platform work on its own.

## Capacity and ownership

1. Determine the GPUs actually allocated to this user/container from the platform and current CUDA visibility. `nvidia-smi -L` alone may show more than the allocated devices. Record full physical GPU UUIDs and existing visibility mapping. Do not clear platform masks or widen access.
2. Agent capacity follows `MAX_SUBAGENTS` and any explicit legacy `MAX_PARALLEL` ceiling. GPU phases additionally require exclusive GPU slots and sufficient host resources. Acquire devices by phase; CPU-only preparation needs no GPU. Eight installed cards do not prove eight usable slots. Start no GPU phase before allocation/isolation checks; GPU and agent slot counts are separate.
3. Multi-GPU/collective operators are not eight independent single-GPU jobs. Keep them out of this pool until their complete device set is reserved and their harness supports it.
4. Use platform-exclusive GPU job allocations when available. Otherwise one coordinator exclusively assigns the pool and maintains task -> UUID -> process/job ownership in `COORDINATION_DIR`. All skill sessions sharing those cards must participate. Independent coordinators require a common atomic lease mechanism, such as scheduler resource leases or verified filesystem locks keyed by UUID. If coordination cannot be established, do not start competing workers.
5. A visibility setting is not a lock; a momentary utilization check is not a reservation. These rules cannot exclude unrelated platform jobs, so use dedicated allocation or recheck/report interference. Release a card only after the owning job and all GPU-using children have actually ended. Browser disconnect does not release ownership.

## Isolation before worker startup

The coordinator pins the base and prepares branches/worktrees serially, with unique batch/task IDs. Each worker gets its own task directory, branch, run directory and cache directory. Workers may edit registration/YAML independently in their worktrees; they must not edit a shared checkout or one another's branches.

Use separate virtual environments when dependencies/install state differ. Never have eight workers run editable installs into the same mutable environment: the last install could redirect all imports to one checkout. A shared read-only dependency environment is acceptable only with a verified task-specific import path for every worker. Check imported operator paths before tests.

Set process-local device visibility **before starting Python or importing any GPU library**. Resolve `GPU_UUID` from the assigned pool; ensure it is within the original platform allocation. Example setup for one already-reserved whole-GPU worker:

```bash
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export CUDA_CACHE_PATH="$CACHE_DIR/cuda"
mkdir -p "$CUDA_CACHE_PATH"
```

Inside that process the single visible GPU is logical device 0, even when its host index is 7. Verify the mapping; use logical `cuda:0`/the library default, not the original host ordinal. Do not apply this whole-GPU example blindly to platform MIG mappings.

Also isolate Triton/autotune writable caches using the installed version's supported settings (commonly `TRITON_CACHE_DIR`; verify locally), and account for cache warmup before timing. Cache/autotune artifacts that influence the implementation must be recorded and versioned or snapshotted with the evidence; disposable compilation caches do not replace source/config provenance.

Apply the assignment to all GPU initialization, pre-checks, accuracy, compilation/autotune and benchmark processes for the task. Do not use pytest-xdist or additional GPU children on the same card during benchmark. Multiple terminal tabs by themselves provide no isolation.

## Benchmark scheduling and shared host resources

- Different leased GPUs can run independent tasks concurrently. A benchmark owns its GPU exclusively: no other task's accuracy, compilation warmup, tuning or benchmark workload may run on that card.
- Default `BENCHMARK_MODE=isolated`: the coordinator waits for its other GPU phases to finish and holds new GPU dispatch and heavy host work during final timing. Other workers may do light CPU-only preparation. Do not suspend arbitrary processes mid-kernel or interfere with unrelated jobs. This is a conservative measurement mode, not a pytest option.
- To enable final benchmarks concurrently on distinct GPUs, first compare representative warmed-up runs in isolated and concurrent modes, using repeated measurements. Record CPU/thread load, RAM, I/O, GPU clocks/power and variance. Accept concurrency only if differences are within the benchmark's agreed measurement tolerance; if unknown or unstable, retain isolated final timing. Do not invent a new acceptance tolerance.
- CPU, RAM, disk and power are shared even across GPUs; eight workers need not yield eightfold throughput. Reduce worker count or stagger compilation when those resources contend.
- Preserve both baseline and implementation timings from the same worker/environment. Results near the acceptance threshold or with unexplained variance should be remeasured under isolated conditions, retaining all attempts and the documented aggregation rule.

## Coordinator-owned state and publication

Workers save per-task result files only. The coordinator is the single writer for batch manifest, archive and chip-document updates, merging results by task ID/test commit. Do not let workers append concurrently to one Markdown/JSON file or overwrite shared PR-body files.

The coordinator publishes reviewed, authorized PRs using [batch-coordination.md](batch-coordination.md): one publisher at a time, a minimum interval, and the serial current-PR CI gate with the documented confirmed-infrastructure exception. Workers return their evidence and become available for the next task without waiting for publication/CI. Each branch is based on the pinned master base, not on another task's unmerged branch. Shared registration/YAML edits may still conflict as other PRs merge; resolve on the affected branch, rerun relevant checks/tests and update evidence. Do not auto-merge or force-push other workers' branches.

After interruption, inspect process/job ownership and actual GPU activity before restarting or releasing a slot. Do not kill another user's job to free a card. Keep failed/blocked tasks in the manifest and continue independent ready work.

## Source for CUDA mapping

[NVIDIA CUDA environment variables](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html) documents UUID-based `CUDA_VISIBLE_DEVICES`, logical device renumbering and `CUDA_CACHE_PATH`. These controls configure a process; they do not schedule jobs or grant ownership.
