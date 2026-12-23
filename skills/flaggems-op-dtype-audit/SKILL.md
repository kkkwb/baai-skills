---
name: flaggems-op-dtype-audit
description: 审查 FlagGems 算子在低精度 dtype（int8/uint8/float8_e4m3fn/float8_e5m2）下的支持情况与测试覆盖：核对 ATen native 支持矩阵、FlagGems kernel 支持矩阵与现有测试 dtype 网格，做 gap 分析并给出修复方案。触发语：检查算子 dtype 支持、低精度测例补充、int8/fp8 覆盖、dtype promotion 对齐、精度测试审查。只审查不改码；补测例与改 kernel 需用户授权；commit/push 需另行明示。
---

# FlagGems 算子 dtype 测试审查

审查目标算子在低精度 dtype（int8 / uint8 / float8_e4m3fn / float8_e5m2）下的支持情况与测试覆盖，产出：native 支持矩阵、FlagGems 支持矩阵、gap 分析、修复方案。本 skill 只负责审查与方案，不负责 PR 标题/描述拟写、不负责 CI 排查、不负责多 PR 批量调度。

## 硬规则

- **未授权不改代码；未明示不推送**。分析与方案先行，实施需授权。
- 产物（报告/日志/临时脚本/对照文件）一律写 repo 外（如 `/tmp/<task-id>/`）；任何时刻 `git status --porcelain` 不得出现 skill 产物 untracked 条目。
- 产物（报告/日志/临时脚本/对照文件）一律写 repo 外（如 `/tmp/<task-id>/`）；任何时刻 `git status --porcelain` 不得出现 skill 产物 untracked 条目。
- 分析、方案、测例写法、修复约束按 [审查清单](references/audit-checks.md)、[测例写法](references/test-writing.md)、[修复约束](references/fix-constraints.md) 执行；低精度 dtype 的语义陷阱按 [dtype 语义陷阱](references/dtype-pitfalls.md) 核对；修复后的验证按 [验证矩阵](references/verification-matrix.md) 执行。
- 历史结论（vendor 名、路径、pin 版本、ATen 语义）须现场核对，不当事实复述。

## 工作流程

### Phase 1: 输入与范围界定

最小输入：算子清单 + 仓库路径。先固定四要素并写入工作记录：

- repo 本地路径、当前 branch、head SHA、base（upstream/master）
- 用户已授权范围：默认 = 只审查。补测例需同意；改 kernel 需明示；commit/push 需另行明示。
- 产物目录：repo 外（如 `/tmp/<task-id>/`），任何 skill 产物不落 repo 内。

区分审查目标：
- **支持精度审查**：判断算子在哪些 dtype 上可用（native vs FlagGems vs 测试覆盖）。
- **dtype promotion 审查**：检查整型输入是否被截断回整型输出（ATen INT_TO_FLOAT 语义）。
- **fp8 测例审查**：检查 fp8 测例是否存在、边界是否踩坑（饱和、极点、字节级比较）。

### Phase 2: Native（ATen）支持核查

依据 `aten/src/ATen/native/native_functions.yaml`（用户指定为准，不只依赖网络来源）：

- 逐算子确认 schema：`Tensor self -> Tensor`、`Tensor self -> Tensor (a!)`、`Tensor self -> Tensor (b!)` 等
- 确认是否存在 dtype 限制（部分算子仅支持浮点）
- 确认是否 structured kernel、是否 CompositeExplicitAutograd
- 输出：**native 支持矩阵**（per-op × dtype）

### Phase 3: FlagGems 支持核查

- 读 `src/flag_gems/ops/<op>.py`
- 检查 `promotion_methods`（DEFAULT vs INT_TO_FLOAT）
- 检查 kernel 内 dtype 分支、asserts、限制
- 检查现有测试 dtype 网格（FLOAT_DTYPES / BYTE_DTYPES / FP8_DTYPES）
- 输出：FlagGems 支持矩阵

### Phase 4: Gap 分析与修复方案

per-op 对照：native 支持 vs FlagGems 支持 vs 测试覆盖。缺陷分类：

| 缺陷类别 | 特征 | 典型后果 |
|---|---|---|
| promotion 不匹配 | DEFAULT vs INT_TO_FLOAT | 整型输出截断（erf(1)→0，应 0.8427） |
| 输出 dtype 截断 | kernel 按输入 dtype 存储输出 | erfinv(1)=inf 被截断成 int8 垃圾值 |
| 过度限制 assert | float32-only 限制 | 拒绝 ATen 实际支持的输入 |
| fp8 边界饱和差异 | e4m3 无 inf → NaN；e5m2 有 inf | 与 ATen 参考 cast 语义不一致 |

测试计划：直接复用现有测例，仅换 dtype（不重复造 shape 网格）。
呈现方案，等用户同意。

### Phase 5: 实施（授权后）

- Kernel 修复：按 [修复约束](references/fix-constraints.md) 执行（最小化，不顺手重构）
- 测试新增：按 [测例写法](references/test-writing.md) 执行（`*_small_int`（BYTE_DTYPES）+ `*_float8`（FP8_DTYPES））
- 边界处理：inf 极点、零值、fp8 饱和语义、equal_nan

### Phase 6: 验证

按 [验证矩阵](references/verification-matrix.md) 执行，全绿才算修完。

### Phase 7: 经验沉淀

诊断中每确认一个根因，先把"现象/根因/处方"草稿记入工作笔记（repo 外），不阻塞主线。收尾时：

- 把有实证的条目按 [lessons.md](references/lessons.md) 格式正式追加（append-only，发现旧条目过时追加修正条目并引用旧条目）
- 回查：新条目与旧条目矛盾时追加修正，不静默并存
- 条目必须来自已验证的执行，含证据引用；无证据的猜测不入库

## 硬规则（补充）

- quick-cpu 模式不可遗漏（per-PR 必跑）。
- pre-commit 优先；降级命令必须逐 flag 等价（black pin 版本 / isort black profile `-o packaging` / flake8 ignore 集 + 120 列）。
- fp8 测例若 ATen 缺少 fp8 kernel，参考侧用 fp32 upcast 后 round-trip，再按 `view(torch.uint8)` 做字节级相等断言。
- 测试新增直接复用现有 shape 网格（如 POINTWISE_SHAPES），仅扩 dtype，不重复造网格。
