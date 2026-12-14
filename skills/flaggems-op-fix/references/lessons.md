# 经验库（append-only）

只在经验满足"有本次执行的实证、且不写下来会重复踩"时追加；不是流水账。只追加不改写：发现旧条目过时，追加修正条目并引用旧条目，不删旧的。条目必须含证据引用；无证据的猜测不入库。

类别：`环境陷阱`｜`合并残留`｜`语义边界`｜`CI 结构`

条目格式：

```markdown
## <date> <一句话标题>（<类别>）

- 现象：当时的错误表象（往往是误导性的）
- 根因：真实原因
- 识别信号：下次遇到什么特征应立即想到这条
- 处方：具体命令/判断步骤
- 证据：本次复现的关键输出（文件/行号/exit code）
```

诊断开始时先扫本文件的"识别信号"列，命中即套用处方。

---

## 2026-06-25 shallow clone 制造假 "unrelated histories" 与数千假冲突（环境陷阱）

- 现象：`git merge upstream/master` 报 `refusing to merge unrelated histories`（两棵树 root 不同：root c4c542ac17 vs 1de2def9de），强行 merge 出 4526 个文件冲突；GitHub 端显示"与 upstream/master 存在冲突"。
- 根因：仓库是 shallow clone，`.git/shallow` 把 upstream/master 截断到 6 个 commit，git 找不到 merge-base，于是认为历史无公共祖先。补全后真实冲突只有 1 个文件。
- 识别信号：冲突文件数 ≫ PR 改动文件数；"unrelated histories"；`git log upstream/master | wc -l` 只有几个 commit；`ls .git/shallow` 存在。
- 处方：`git fetch upstream --unshallow`，然后重新 merge。unshallow 之前不要相信任何"冲突很多"的结论。
- 证据：unshallow 前 upstream/master 6 commits；unshallow 后 6786 commits，merge-base = 96b464bb81，CONFLICT 仅 `src/flag_gems/ops/mul.py`。

## 2026-06-25 合并残留：陈旧 guard 与矛盾测试对共存（合并残留）

- 现象：CI 8 个失败 `test_multiply__low_precision_fp8[...]`，报 `NotImplementedError: mul_ is not implemented for fp8 inputs`，但 PR 同时新增了 fp8 正向测试。
- 根因：merge 时两边都保留——PR 早先的 fp8 拒绝 guard（`_is_fp8` + raise）+ 上游 #11447 的 fp8 支持实现（`_widen_fp8`）。guard 与正向测试 `test_multiply__low_precision_fp8` 逻辑互斥。
- 识别信号：同文件同时存在 `pytest.raises(NotImplementedError)` 和覆盖同一输入的正向测试；上游引入了新能力路径时，检查本地旧 guard 是否已过时。
- 处方：以下游语义为准删 guard；同时删配套的反向测试；`grep -rn "_is_fp8\|not implemented for fp8"` 确认零残留。mock 验证 kernel 能力：`importlib.import_module("flag_gems.ops.mul")` 确认真实模块路径（直接 `hasattr` 可能查错对象），patch 打桩后全 fp8 case bitwise-exact。
- 证据：fix commit 1b478ca376 删 mul.py guard；`test_multiply__fp8_unsupported` 从 tests/test_multiply_.py 移除；mul 系 1655 passed。

## 2026-06-25 后台 bash 任务 cwd = 启动目录而非 repo（环境陷阱）

- 现象：后台跑 pytest 报 "file or directory not found"，路径写的是相对路径。
- 根因：run_in_background 的任务 cwd 是启动 shell 的目录（/root），不是 repo 目录；且 shell 状态不跨调用持久。
- 识别信号：任何后台命令用相对路径引用 repo 内文件。
- 处方：每条后台命令显式 `cd /root/FlagGems && ...`；长任务日志落盘到 repo 外目录。
- 证据：前两次后台测试均因此失败，加 `cd` 后通过。

## 2026-06-25 gh 凭证失效与 job logs 403：切公开 REST + 本地复现（环境陷阱）

- 现象：`gh` 报 Bad credentials；unauthenticated curl 拉 job logs 报 403。
- 根因：token 过期；logs API 需要 base repo 写权限，fork PR 场景无解。
- 识别信号：gh 401 / curl 403；用户对继续探端点表示异议（"哪里出了问题"）。
- 处方：凭证问题先验一次，失败即切公开 REST（`/repos/{owner}/{repo}/pulls/<N>`、`/commits/<sha>/check-runs`，无需 token）；log 拿不到就本地复现，不重试端点。
- 证据：公开 REST 拿到 head SHA/mergeable/check-run 列表；本地 H20 复现 8 个失败 case，与 CI 失败集合一致。

## 2026-06-25 fp32 opmath、整数截断与 fp8 widen 的语义边界（语义边界）

- 现象：fp16 tensor × int32max 标量得到 inf，ATen 期望 63744；int32/int64 kernel 结果低位丢失；fp8 无法直接在 Triton 寄存器中算术。
- 根因：fp16 原生 multiply 会先把标量截到 fp16（int32max → inf）；kernel 内 fp32 promotion 把 >2^24 的整数截掉低位；Triton 无 fp8 寄存器算术。
- 识别信号：tensor-scalar 混合精度、整数 dtype 大值、fp8 dtype 出现在 PR 语义讨论中。
- 处方：fp16/bf16 tensor-scalar 用 `UPCAST_TO_FP32`（fp32 计算、store 舍入）；整数 kernel 保持原 dtype 计算；fp8 用 `_widen_fp8`（fp32 计算）+ `_store_mul_result`（mthreads 饱和 store）。边界值实测：`multiply_(fp16_tensor, 2147483647)` → 63744 非 inf。
- 证据：tests/test_multiply_.py spec-grid case（2.97e-5 × int32max → 63744）；merge 冲突按此原则保留 HEAD 的 UPCAST 分支 + 上游 `_store_mul_result`。

## 2026-06-25 聚合 gate 把 skipped 记为成功（CI 结构）

- 现象：`unittest-required` 绿，但算子测试可能根本没跑。
- 根因：聚合 job 只聚合子 job 的 success/failure，skipped 也算成功。
- 识别信号：PR 只打了部分 label；某些 backend job 显示 skipped。
- 处方：看具体 backend job 的 conclusion，不看聚合门；确认被改算子的测试真的执行了（passed 数 > 0）。
- 证据：unittest.yaml 中 `unittest-required` 为聚合 job；真实失败在 `backend-tests (nvidia-cuda133) / test`。
