# Container retest — the declared vendor's official image

Every vendor ships a FlagOS image. A PR whose title declares `[KernelGen][<Vendor>]` is retested **inside that vendor's image, on that vendor's host**; that run, and only that run, is the evidence Phase 5 accepts. A passing H20 run is not another vendor's evidence, and neither is "some Enflame box someone gave me" — without a pinned image there is nothing to reproduce.

Retest **only the vendors the PR declares**. If the diff also touches `src/flag_gems/runtime/backend/_<other>/...`, that vendor is declared too and must be retested as well.

## Images

`CONTAINER_IMAGE` per vendor. Tokens are the Phase 5 title tokens.

| Vendor | Token | `CONTAINER_IMAGE` |
|---|---|---|
| Nvidia (H20) | `Nvidia` | `harbor.baai.ac.cn/flagos-app/vllm0.24.0-generic-13.3:2.2.0-0.3.0` |
| Iluvatar 天数 | `Iluvatar` | `harbor.baai.ac.cn/flagos-app/vllm0.24.0-iluvatar-corex4.5.0:2.2.0-0.3.0` |
| Hygon 海光 | `Hygon` | `harbor.baai.ac.cn/flagos-app/vllm0.24.0-hygon-dtk26.04:2.2.0-0.3.0` |
| MThreads 摩尔 | `MThreads` | `harbor.baai.ac.cn/flagos-app/vllm0.24.0-mthreads-musa5.2.0:2.2.0-0.3.0` |
| MetaX 沐曦 | `MetaX` | `harbor.baai.ac.cn/flagos-app/vllm0.24.0-metax-maca3.8.1.3:2.2.0-0.3.0` |
| THead 平头哥 | `THead` | `harbor.baai.ac.cn/flaggems/flaggems-test-thead-ppu-zw810e:20261015` |
| Kunlunxin 昆仑芯 | `Kunlunxin` | `harbor.baai.ac.cn/flagos-app/vllm0.24.0-kunlunxin-xre5.37.1:2.2.0-0.3.0` |
| Enflame 燧原 | `Enflame` | `harbor.baai.ac.cn/flagos-app/vllm0.24.0-enflame-tops1.10.6:2.2.0-0.3.0` |
| Ascend 昇腾 910B | `Ascend` | `harbor.baai.ac.cn/flagos-app/vllm0.24.0-ascend-cann9.0.0:2.2.0-0.3.0` |

**The Ascend row was wrong until 2026-11-02** — it carried the Kunlunxin image string and was marked "confirmed". A Kunlunxin image is XPU and cannot serve an Ascend 910B at all; the registry carries four real Ascend images (`vllm0.24.0-ascend-cann{8.5.0,9.0.0}` plus `-910c` variants). `cann9.0.0` is the one in use here. The repository and tag are registry-verified; the mapping to a specific Ascend host is not, so confirm with `docker inspect --format '{{.Config.Image}}' <ascend-container>` before treating the row as established.

Three properties of the table matter operationally:

- **The tag is not a vendor marker.** Nearly every row carries `2.2.0-0.3.0`. The repository path is the only discriminator, so a command copied with the wrong path silently pulls a different chip's stack.
- **THead is a FlagGems test image, not a `vllm` app image**, and its only tag is a date. Its in-container layout may differ — probe before assuming a path exists.
- **A running container is not automatically this table's image.** If your session is already inside a vendor container, that is acceptable evidence only if you record its name, its actual image, and the device probe in the same row, and name it as the deviation. What the gate rejects is an unrecorded environment, not a particular image string.

Re-verify a row before relying on it — a typo, a moved tag or a wrong vendor all fail the same way:

```bash
# anonymous token is enough; prints the repo's tag list or NOT_FOUND
H=https://harbor.baai.ac.cn; R=flagos-app/vllm0.24.0-enflame-tops1.10.6
TOK=$(curl -sS "$H/service/token?service=harbor-registry&scope=repository:$R:pull" \
      | sed -E 's/.*"token":"([^"]+)".*/\1/')
curl -sS -H "Authorization: Bearer $TOK" "$H/v2/$R/tags/list"
```

Every row above was registry-verified this way on 2026-11-02.

## 1. Host and pin

Run on the host that owns the chip. An image pulled on the H20 host says nothing about Kunlunxin, and a container started on the wrong host either fails its device probe or quietly runs on the host's own chip. Host aliases and credentials stay in the operator's SSH configuration — never in this skill, a repo, or a PR.

```bash
docker login harbor.baai.ac.cn                 # credentials stay out of the repo and out of reports
docker pull "$CONTAINER_IMAGE"
docker image inspect --format '{{index .RepoDigests 0}}' "$CONTAINER_IMAGE"
```

Record the **digest**. Tags are mutable and nearly all of them collide, so the digest is what ties a result to an image. Login failure, 401/403, an unreachable registry or a pull timeout is `blocked-environment` — not a content failure, and it never opens the gate.

## 2. Start with the worktree mounted

Device passthrough is vendor-specific (`--gpus`, `--device=/dev/...`, `--privileged`, `--shm-size`, `--ipc=host` all differ across CUDA/HIP/MUSA/NPU/XPU). Take the flags from the vendor's documentation or the platform's launch template and **record the full `docker run` you actually used**. Do not copy a CUDA-shaped command to another vendor: the failure mode is a container that starts, sees no device, and reports it as an operator failure.

- Mount `$TASK_DIR` at the **same absolute path** inside the container, and keep `$RUN_DIR` on a mounted path. Divergent layouts produce logs nobody can join to a commit.
- One container per task; do not share a running container between two tasks' benchmarks.

## 3. Prove the environment before testing it

The image ships its own `flag_gems` in `dist-packages`. Without pinning `PYTHONPATH` and asserting the resolved path you measure the image's copy, not your commit — this has produced a complete false positive (lessons L-013). Follow [verification.md](verification.md); never launch with `-I`, `-E` or `-S`, which strip `PYTHONPATH`.

Then run the probe in [device-testing.md](device-testing.md#0-which-accelerator-is-actually-present), and cross-check with the vendor SMI. The probe's device **name** must match the declared vendor. **When the name and the image disagree, the container is not the declared vendor's**: record `blocked-environment` and fix the host or the image — do not proceed. This is the check that catches a wrong table row, so it is not optional when you had to write the image down yourself.

## 4. Accuracy, then performance

Same lanes and same verdict rules as [device-testing.md](device-testing.md) §2, §2.1, §2.2 and §3 — including the `candidate_calls` / `candidate_source` hit proof. Keep accuracy and benchmark in the same container and the same process environment; a benchmark run in a second container is a different environment.

## 5. Verdict

| Evidence | Outcome |
|---|---|
| Declared vendor's probe matches; accuracy passes; speedup meets the Phase 0 criterion (≥ 0.8 when performance is claimed) | `pass` for that vendor; the gate opens |
| Accuracy mismatch, failing lane, or speedup below the acceptance rule | `fail`; fix, commit, and retest the **new** commit |
| Registry/login/pull failure, no usable device, name/image disagreement, incomplete logs | `blocked-environment` |
| Result obtained on another chip's host or image | Not evidence for this vendor; rerun correctly |

The retest is bound to one commit. Any later code, test, config or autotune change invalidates it — retest at the new `TEST_COMMIT` before publishing.

## 6. Record

Per vendor, in the task record and the archive:

```text
| vendor | image | image digest | host / container | device name | python / torch / vendor sdk | test commit | accuracy | speedup | verdict | log dir |
```

## Red flags

- "H20 上过了" offered as the declared vendor's evidence.
- A result from a container whose probe name was never recorded.
- A pull that "worked" — pull and `docker run` both exit 0 while the device probe never ran.
- Device flags copied between vendors without confirming the container saw the device.
- A retest reported for `TEST_COMMIT` A after committing B.
- Retitling the PR to `Nvidia` so an H20 run satisfies the gate. That changes the delivery claim and needs the user's explicit decision — it is not a test result.
