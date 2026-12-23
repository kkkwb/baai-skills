---
name: flaggems-op-test
description: 为 FlagGems 算子扩充精度测试至 spec 网格口径：算子能力盘点（overload/dtype/shape 限制实测探测）、五类型测例设计（数值范围/shape/dtype/广播/标量参数）、测试实现、运行验证（GPU 全量 + quick-cpu 模式 + pre-commit + rule-check）、过程中暴露的 kernel 语义偏差单独呈现、提交与 PR 文案。触发语：扩充测试、补测例、500 个测例、spec 网格、测试覆盖、value range、broadcast 测试、dtype 扫描、quick-cpu 下的测试。默认只出方案；改代码需用户同意，commit/push 需用户明示。
---

# FlagGems 算子测试扩充

针对一批已有 FlagGems 算子，把精度测试扩充到 spec 网格口径（用户给定目标，如每算子 500 个测例、下限 100）。输入是算子名单 + 目标测例数 + spec 口径。诊断与实现分离：方案先行，用户同意才改测试文件；测试过程中暴露的 kernel 缺陷不属于测试扩充范围，单独呈现、单独授权。

本 skill 不做算子生成、不做生成前校验、不做生成后 review、不调度批量 PR。若用户同时要求这些，各自走对应流程。

## Phase 0: 输入与现状盘点

先固定四要素并写入工作记录（repo 外目录）：

- repo 本地路径、当前 branch、head SHA、目标 base
- 用户已授权范围：默认 = 只出方案。改测试文件需同意；改 kernel 需逐项同意；commit/push 需明示
- 产物目录：repo 外（如 `/tmp/<task-id>/`），任何时刻 `git status --porcelain` 不得出现 skill 产物的 untracked 条目

逐算子盘点（写入方案依据，不凭记忆断言）：

- test 文件是否存在、pytest marker 名（`@pytest.mark.<op>` / `@pytest.mark.<op>_` 等）、现有 case 数（`pytest --collect-only -q | wc -l`）
- tests/accuracy_utils.py 已有 helper：`to_reference`、`gems_assert_close` / `gems_assert_equal` 的真实签名（rtol/atol/equal_nan/reduce_dim 哪些被固定）、`randint_in_range`、dtype 常量组（`FLOAT_DTYPES`、`BYTE_DTYPES`、`FP8_DTYPES` 等）、shape 常量组
- 实现入口：`src/flag_gems/ops/<op>.py` 有哪些 overload（op / op_ / op_out / op_scalar）、是否走 `pointwise_dynamic` 或手写 kernel、标量入口是否已接 `utils.scalar_utils.wrap_scalar_to_dtype`

## Phase 1: 算子能力实测探测

dtype 支持与 shape 限制**以当前环境实测为准**，不照抄清单、不凭历史经验：

- 对候选 dtype（int8、uint8、fp8_e4m3、fp8_e5m2、fp32、bf16、fp16、int32、int64）逐个跑最小 probe：flag 侧与 ATen 参考侧分别确认。ATen 缺 kernel 的 dtype（常见如 fp8）决定参考策略（见 [spec-grid.md](references/spec-grid.md) §参考策略）
- shape 限制从实现源码和报错信息确认（如 fliplr 要求 ≥2-d、flipud 要求 ≥1-d），spec shape 按限制截取，并在方案里写明截取依据
- 标量语义：scalar 入口是否应用 wrapped-number 语义（`int8 tensor(-1) == 255` 应为 True）；对照 ATen 实测
- 探测脚本落 repo 外，跑完即弃，不留进 repo

## Phase 2: spec 网格设计

五类型逐算子映射，每个参数化 cell 必须有明确断言意图，禁止无意义凑数。口径与生成器模板见 [spec-grid.md](references/spec-grid.md)：

1. **数值范围**：`[-1,1]`、`[0,1]`、`[-1,0]`、`[0,dtype_max]`、`[dtype_min,0]` 五区间全覆盖，两端点钉值。生成器用两侧线性映射避免 fp32 中间量溢出
2. **shape**：0–5 维全覆盖，含 `()` 与 `(1,)`；受算子限制的维度以限制为准
3. **dtype**：按 Phase 1 实测结果定，不照抄
4. **广播**：1 维与多维广播对，从 spec shape 中选可用的组合，数值范围 `[-1,1]`
5. **参数**：bool（true/false）、int（正/负/0 + 边界）、float（正/负/0.0 + 边界含 nan/inf）

追加有实证价值的族（不是凑数，每族覆盖一类真实缺陷面）：非连续布局（stride/slice 视图）、empty 与 0-dim、特殊值（nan/inf/±0.0）、错误路径（非法 expand target、维度拒绝）。

产出 case 数估算表：每族 × 维度的参数化计数，核对 ≥ 目标且无凑数用例；不足时优先加有区分力的维度（如 NaN 注入网格、特殊值 payload），不加重复区间。

## Phase 3: 方案呈现与授权

每算子输出：

- 新增测试函数清单 + 每族 case 数 + 预计总数
- 参考策略选择及依据（ATen 缺 kernel 的 dtype 怎么比）
- 探测中发现的 kernel 疑点单独列出（现象 + ATen 依据），**不在本阶段改**，逐项等用户同意
- 用户同意后实施严格限于方案；不夹带重构、不扩 scope

## Phase 4: 测试实现

遵循仓库既有测试结构（marker、parametrize、utils helper、每族注释说明测什么）：

- 参考设备约定：ref 输入一律经 `utils.to_reference()`，**不直接 `.cpu()`**（直连 `.cpu()` 硬编码 CPU baseline、绕开 TO_CPU/upcast 管线，即使设备对齐也是违规写法；需要 fp32 参考计算时用 `ref_inp.float()`）。TO_CPU/`--ref=cpu` 模式下 ref 留 GPU 而 assert 搬到 CPU 会报 device mismatch——这是高频错
- in-place 算子：断言返回身份（`res is inp`）+ 值变化；out 算子：caller 侧 out 与 ref out 独立构造，测 strided out 时逐 stride 验证
- 生成器陷阱规避见 [lessons.md](references/lessons.md) 识别信号列：fp32 溢出、int64 无 randn、退化 randint 区间、fp8 饱和
- fp8 参考：ATen 无 kernel 时用 fp32 upcast 等价参考；special-value payload 保持有限值

## Phase 5: 运行验证矩阵

全绿才算完成，任何一项红回到根因分析。逐条命令与判定标准见 [verification.md](references/verification.md)：

1. GPU 默认模式全量跑整个 test 文件（不只新增 case）
2. **quick-cpu 模式必跑**（`--ref=cpu --quick`），与 GPU 是两套路径，不可遗漏
3. **reference 管线自检**：`grep -n "\.cpu()" tests/test_<op>.py | grep -v to_reference`——reference 构造里的直连 `.cpu()` 绕过 `to_reference()`，设备已对齐时下面所有验证项都绿，只有这一步能拦住；命中即回查改写
4. case 数核对（`--collect-only -q`）
5. lint：**优先 `pre-commit run --files <changed>`**；hook 环境装不上才逐 flag 等价降级，且须声明
6. rule-check：tools/ci_checks/*.py 逐条执行、逐条看 exit code
7. git 卫生：`git status --porcelain` 只含预期改动

多种子稳定性：新增 case 至少跑 2–3 遍确认无 flake（随机 NaN 注入、随机 mask 类 case 尤其要复跑）。

## Phase 6: kernel 语义偏差处理（触发式）

测试扩充常暴露 kernel 与 ATen 的语义偏差，处理方式：

- 每个问题单独呈现：文件/行号、触发条件、ATen 依据（实测对照输出）、最小修复建议、回归验证项
- 用户逐项同意后改 kernel；每修一个补对应回归 case（放进本次测试扩充，或单独最小 case）
- kernel 改动后回到 Phase 5 重跑受影响算子的完整矩阵，不只跑新 case

已知偏差模式见 [lessons.md](references/lessons.md)：wrapped-number 标量、整型比较经 fp32 截断 2^24、fp8 编译路径、非连续 out 三元反转。

## Phase 7: 提交与 PR 文案（用户明示后）

- 显式路径 stage（`git add <具体文件>`，不用 `git add -A`），检查 staged diff
- commit message 对齐仓库惯例；默认 commit 不推送，push 需再次明示
- PR 标题 + 描述（中英双语按用户要求）：只写核心改动（kernel 修复点 + 测试扩充维度与数量），不写验证过程、参考案例等无关内容

## Phase 8: 经验沉淀

过程中每确认一个坑（生成器溢出、设备错位、参考策略、编译路径等），先把"现象/根因/识别信号/处方/证据"草稿记入 repo 外工作笔记，不阻塞主线。收尾时：

- 把有实证的条目按 [lessons.md](references/lessons.md) 格式正式追加（append-only；发现旧条目过时，追加修正条目并引用旧条目，不静默并存、不删旧的）
- 回查：新条目与旧条目矛盾时追加修正
- 无证据的猜测不入库；"疑似但未复现"写进交接说明，不写进 lessons

## 硬规则

- **未授权不改代码（含 kernel）；未明示不 commit/push**。方案先行，实施严格限于方案
- 产物（报告/日志/探测脚本/对照文件）一律写 repo 外（如 `/tmp/<task-id>/`）；任何时刻 `git status --porcelain` 不得出现 skill 产物的 untracked 条目
- quick-cpu 模式不可遗漏（per-PR 必跑）
- pre-commit 优先；降级命令必须逐 flag 等价（black pin 版本 / isort black profile `-o packaging` / flake8 ignore 集 + 120 列），且声明 pre-commit 未跑
- 探测结论（dtype 支持、shape 限制、ATen 行为、断言 helper 签名）以当前环境/当前 checkout 实测为准，不凭历史经验断言
- 禁止无意义凑数用例；每个参数化 cell 必须有明确断言意图，数量不足优先加有区分力的维度
- 经验条目 append-only、含证据引用；识别信号必须具体到可匹配的特征（报错文本、条件组合），不写"注意 dtype"这类不可操作的提示
- "未跑"、"跑了通过"、"跑了失败"三种状态严格区分，不用"应该没问题"充当验证结论

## 来源

从 2026-12 会话提炼：eq/eq_/erfinv/expand_as/fix/fix_/fliplr/flipud/fmax/fmax_out 十算子（9 个算子需求 + eq 与 eq_ 同族）测试扩充至 500+ 测例的完整执行，含 4 处 kernel 语义偏差修复（eq wrapped-number 标量、eq fp8 编译路径、fix 非连续 out、fmax 整型 fp32 精度）。历史结论（dtype 支持、shape 限制、helper 签名）须现场重新核对。
