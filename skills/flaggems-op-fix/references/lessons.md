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

## 2026-12-18 gems_assert_close 隐含 to_reference 前置（review 评论修复）

- 现象：把裸 `torch.testing.assert_close` 换成 `utils.gems_assert_close` 后，GPU 默认模式 280 case 全绿，但 quick-cpu（`--ref=cpu --quick`）154 failed，报 `device cpu != cuda:0`。
- 根因：`gems_assert_close` 的 `to_cpu` 只把 res 搬到 CPU（ref 在 CPU 时），而参考值是直接用 CUDA 上的 `inp` 算的（`torch.sinh(inp.float())`），ref 留在 CUDA——设备不匹配。裸 torch 调用时 res/ref 都在 CUDA 上，设备恰好一致，问题被掩盖。
- 识别信号：reviewer 评论 "use gems_assert_close"；测试里参考值直接由 `inp`（未过 `to_reference`）计算；`--ref=cpu` 模式必跑才暴露。
- 处方：换 `gems_assert_close` 时同步检查参考值计算链——惯例是配套写法 `ref_inp = utils.to_reference(inp)` → 用 `ref_inp` 算参考 → `gems_assert_close(res, ref, dtype)`。同文件的非 fp8 spec 测试（如 test_sinc.py 的 `test_sinc__spec`）和 test_not_equal.py:138 的 `spec_fp8` 都是此写法。GPU 模式下 `to_reference` 是恒等变换，不影响已验证的 GPU 结果。
- 证据：/tmp/pr11270-fix/quick-cpu.log（154 failed）→ 加 to_reference 后 quick-cpu-v2.log（1469 passed）、gpu-full.log（1624 passed）。

## 2026-12-21 fp8 range 测试换 gems_assert_close 的容差口径与设备路径（语义边界）

- 现象：9 处 fp8 range 测试直连 `torch.testing.assert_close(res.float(), ref.float(), rtol=finfo(dtype).eps, atol=1e-4, equal_nan=True)`；替换成 `utils.gems_assert_close` 后 quick-cpu 报 device mismatch（res=cpu, ref=cuda:0）。
- 根因（两层）：① 容差口径——直连版 rtol=0.125（fp8 e4m3 的 eps）比 gems 口径 rtol=1e-3 松 ~100 倍，但 fp8 量化后 kernel 与 ATen 常逐位一致（worst margin 恰为 -atol=-1e-4，50 种子实测），替换无风险；② 设备路径——参考值 `torch.arccos(inp.float())` 在 CUDA 上算、没过 `to_reference`，`--ref=cpu` 下 `to_cpu` 只移 res 不移 ref → device mismatch（210 failed）。注意 fmod 系双操作数：只包第一个操作数仍失败，必须用 `utils.ref_fmod(snapshot, other_f)`（其 TO_CPU 分支对 a、b 都 `.cpu()` 且走 fp64 rounding）。
- 识别信号：fp8 测试直连 `torch.testing.assert_close` + rtol 用 `finfo(dtype).eps`；`_make_*_input` 在 CUDA 造输入、参考直接用它算；fmod/浮点双操作数算子的 fp8 case。
- 处方：单目算子参考输入包 `utils.to_reference(inp.float())`；fmod 双操作数改用 `utils.ref_fmod(snapshot, other_f)`（不能只包一个操作数）。替换前先核对 `RESOLUTION[fp8]`=1e-3 与直连 rtol 的倍数关系，再按 ≥2 headroom 原则跑多种子校准（H20 上 5 算子 × 50 种子 worst margin=-0.0001，全 PASS）。
- 证据：/tmp/task-12356/calib_fp8.py（5 算子 worst=-0.0001）；--ref=cpu 下 210 failed（3 个 fmod 系测试）→ 改 ref_fmod 后 1523 passed/171 skipped 全绿；GPU 全量 4081 passed/172 skipped。
## 2026-12-22 per-PR 后端 job 不应用 ascend daily blacklist（CI 结构）

- 现象：PR 在 NVIDIA 本地全绿的测试，merge upstream 后 `backend-tests / ascend-cann900 / test` 首跑即红；且失败的是 daily blacklist 里已有的测试文件（test_fmod.py "MLIRCompilationError" 自 #10834 就拉黑）。
- 根因：`tools/test-op.sh:128` 的 ascend blacklist 块在 `if $FULL_RUN` 门控下，只有 daily（CHANGED_FILES == `__ALL__`）生效；per-PR 模式 CHANGED_FILES 是具体文件列表，blacklist 被完全跳过。上游 #12411/#12413 新增 per-PR Ascend 后端 job（unittest.yaml `ascend-selection`），让这些文件首次在 Ascend per-PR 上执行。
- 识别信号：PR 触及 `src/flag_gems/ops/*` 或 `tests/test_*`；上游近期改过 CI 架构（merge 后出现原本 skipped 的 backend job）；失败测试文件出现在 `tools/ascend-daily-op-blacklist.txt`。
- 处方：blacklist 排除的测试要在测试文件内显式 `pytestmark = pytest.mark.skipif(flag_gems.vendor_name == "ascend", reason=...)`（per-PR 与 daily 双生效），不要指望 CI 配置兜底。
- 证据：job 157406661505 日志（5dcb5e7d2c）：test_fmod*.py 加 pytestmark 后未再报错，失败点移到 test_arccosh.py。

## 2026-12-22 后端 override 盖掉 generic kernel 修复（CI 结构）

- 现象：PR 修 generic `ops/arctanh.py`（libdevice atanh 保 -0.0 符号），但 Ascend CI 仍会因 signbit 断言失败——修复根本没生效。
- 根因：`_ascend/ops/` 对 arctan/arcsin/arctanh/arccos 等有同名 override（ops/__init__.py 导出即接管），generic kernel 的改动在这些后端上是死代码；override 的实现（`xf < 0.0` 判符号、`0.5*log((1+x)/(1-x))`）对 -0.0 输出 +0.0，与 ATen 不符。
- 识别信号：要改的 op 在 `src/flag_gems/runtime/backend/_<vendor>/ops/` 有同名文件；测试断言的是 override 实现相关的行为（符号位、特殊值、舍入）。
- 处方：改 generic op 前先 `ls src/flag_gems/runtime/backend/_*/ops/<op>.py`；有 override 的后端要么修 override（需该后端验证环境），要么在测试里 vendor 门控该断言。宁可收窄断言也不要让修复变成不可达代码。
- 证据：`_ascend/ops/__init__.py:663-669` 导出 arccos/arcsin/arctan/arctanh；`_ascend/ops/arctan.py:57` `tl.where(xf < 0.0, -res, res)` 对 -0.0 为 False。本轮三个 special_values 测试加 `vendor_name != "ascend"` 门控后通过。

## 2026-12-22 cann libdevice 数值实现可能整体错误，不只缺符号（语义边界）

- 现象：`tl_extra_shim.acosh` 在 Ascend 上编译通过（不是缺符号），但大值返回 inf/nan：`test_arccosh_range[[0,max]-fp32-(256,)]` 118/256 失配（res inf/nan vs ref ~89）。
- 根因：CANN 9.1.1 的 libdevice.acosh 内部行为等价于朴素 `log(x + sqrt(x*x-1))`，fp32 大值溢出；符号存在 ≠ 数值正确。
- 识别信号：新用某个 `tl_extra_shim.<math>` 前先查该后端自己的 ops 是否刻意避开它（`grep -rn "libdevice" src/flag_gems/runtime/backend/_<vendor>/ops/*.py`——Ascend 自己的 acosh.py 手写 log1p 公式就是规避信号）；测试含 dtype 极值档（[0,max]）。
- 处方：非 NVIDIA vendor 走 host 侧 vendor 分派到稳定公式 kernel（照抄该后端已验证的实现，如 Ascend acosh.py 的 log1p + `x>1e19 → log(x)+ln(2)` 大值分支）；新公式先对 fp64 参考做先验数值验证，再在本地 GPU 上临时改 `device.vendor_name` 强制走新路径实测编译与精度。
- 证据：job 157406661505 失败明细（Mismatched elements: 118/256, Greatest absolute difference: inf at index (1,)）；稳定 kernel 强制路径实测 `3.4e38 → 89.41515`（ref 89.41515，max diff 6e-8）。

## 2026-12-22 fork 场景下 CI 日志获取的可行路径（环境陷阱）

- 现象：失败的 backend job 日志拿不到——本机 gh token 失效（401），unauthenticated logs API 403（需 base repo admin），公开 HTML 不含步骤日志。
- 根因：Actions 日志存放在上游 `flagos-ai/FlagGems`，下载权限跟 base repo 走，与 fork ownership 无关。
- 识别信号：gh auth status 报 invalid token；logs API 403 "Must have admin rights to Repository"。
- 处方：① 让用户用自己有效 token 登录（`gh auth login`），PR 作者若无上游权限仍可能 403——但若用户账户有权限即可直接 `gh api .../jobs/<id>/logs`；② 无凭证时代的替代证据链：check-run annotations、job steps 粒度的 conclusion、job 起止时间推断 fail-fast 位置、`/test <op>:<runner>` PR 评论触发 on-demand 运行（报告以 bot 评论公开可读）。
- 证据：用户提供 kkkwb token 后 `gh api repos/flagos-ai/FlagGems/actions/jobs/157406661505/logs` 成功（1279 行），日志直接给出失败测试与断言明细。
