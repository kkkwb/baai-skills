---
name: flaggems-op-fix
description: 修复 FlagGems 算子 PR 的 check fail（unit test / code-style / rule-check）、reviewer 未解决评论与 upstream/master 冲突：失败/评论定位、本地复现、最小修复、容差实测校准、修复后全量验证（含 quick-cpu 模式）、提交推送、冲突解决与经验沉淀。触发语：check fail、CI 失败、review 评论、reviewer 意见、容差修复、修复验证、和 upstream 冲突、提交推送、quick-cpu 模式、quick-cpu 下的测试。只诊断不改码；修复与推送需用户明示授权。
---

# FlagGems 算子 PR 修复

针对已存在的算子 PR（fork 分支 → flagos-ai/FlagGems master），处理两类故障：
**check fail**（测试/风格/规则检查失败）与 **upstream 冲突**。输入可以是 PR 编号、失败报告、缺陷描述或用户的一句话指令。诊断与修复分离：诊断不需要授权，改代码必须先经用户同意，commit/push 必须用户明示。

本 skill 不生成算子、不做生成前校验、不做生成后 review、不调度批量 PR。若用户同时要求这些，各自走对应流程；本 skill 只负责"已有产物修不好"这一段。

修复输入有三类触发：**check fail**（测试/风格/规则检查失败）、**reviewer 未解决评论**（CI 可能全绿但 review 未解决）、**upstream 冲突**。前两类共同走"定位 → 本地复现 → 根因"路径，第三类走 Phase 6。

## Phase 0: 输入与授权边界

最小输入（至少其一）：PR 编号/URL、CI 失败报告、缺陷描述。先固定四要素并写入工作记录：

- repo 本地路径、当前 branch、head SHA、base（upstream/master）
- 用户已授权范围：默认 = 只诊断。修复方案需同意；commit/push 需明示。
- 产物目录：repo 外（如 `/tmp/<task-id>/`），任何 skill 产物不落 repo 内

授权是逐次明确的：一次"执行"只覆盖那次方案；新发现的问题、新改的文件、push 动作都要再次确认。已授权范围内不逐项复问；范围外不夹带。

## Phase 1: 失败/冲突/评论定位

获取 PR 元数据（凭证失效时走公开 REST，见 [ci-fail-diagnosis.md](references/ci-fail-diagnosis.md)）：head SHA、`mergeable`、`mergeable_state`、check-run 列表。

失败分类决策树：

| 类别 | 判定特征 | 下一步 |
|---|---|---|
| unit test | `unittest-required` 红，但其他 check 绿 | 找到真实失败 job，不是聚合门本身 |
| code-style | `linter.yml → code-style` 红 | pre-commit，走 verification §lint |
| rule-check | `rule-check-required` 红 | tools/ci_checks/*.py，走 verification §rule-check |
| review 评论 | CI 绿但 review thread 未 resolve | [review-fix.md](references/review-fix.md) R1–R2 |
| merge conflict | `mergeable: false` / dirty | Phase 6 |
| CLA / infra | bot 报告、权限、超时 | 不改码，单独处理 |

关键：**聚合 gate 名字绿 ≠ 内容绿**。`unittest-required` 是聚合 job，把 skipped 记为成功；真实失败往往在 `backend-tests (nvidia-cuda133) / test` 这类具体 job 里。定位到具体 job 才能继续。

## Phase 2: 根因分析（本地复现）

日志不可得（gh 凭证失效、logs API 403）时**不反复探测 CI 端点**，转本地复现。先扫 [lessons.md](references/lessons.md) 的识别信号列，命中即套用处方。

后台跑测试的约定：

- bash 任务 cwd = 启动目录，命令必须显式 `cd $REPO_DIR && ...`
- 长任务用 run_in_background + TaskOutput；完整日志落 repo 外目录
- 失败复现要最小化：单文件、单 marker、单 case 逐级缩小

根因分类清单（每类都来自已复现的案例）：

- **陈旧守卫**：上游已支持某输入（如 fp8），本地旧 guard 仍在拒绝 → 删 guard，grep 残留引用
- **矛盾测试对**：`pytest.raises(NotImplementedError)` 与正向测试共存 → 以下游语义为准删反向断言
- **合并残留**：删守卫后注释/helper/测试引用未清
- **backend override 差异**：后端只 override 父 op 不 override 派生 op（如 `mul` 有 override 而 `mul_` 无）
- **验证手段**：mock patch 被测符号证明 kernel 能力（`importlib.import_module("flag_gems.ops.mul")` 确认真实模块路径，注意 `flag_gems.ops.mul` 解析路径可能不同于直觉）

每个根因记录：现象（误导性的表象）、真实原因、证据（文件/行号/输出）。

## Phase 3: 方案与授权

每个发现按 [reporting 约定](references/verification.md#报告格式) 输出：文件/行号、触发条件、后果、最小修复、回归验证项。

- 修复方案呈现 → 等用户同意 → 同意后实施严格限于方案
- 方案要能被"已验证"检验：每条方案对应一个可跑的验证项
- 不夹带：不顺手重构、不扩 scope、不替换实现路径（除非方案里写了）

## Phase 4: 验证矩阵

修复后跑 [verification.md](references/verification.md) 的矩阵，全绿才算修完：

1. GPU 默认模式全量 family tests
2. **quick-cpu 模式必跑**（`--ref=cpu --quick`，per-PR 口径对齐 tools/test-op.sh）
3. 语义抽查：关键边界值实测
4. mock 能力验证（需要时）
5. lint：**优先 `pre-commit run --files <changed>`**；hook 环境装不上才降级逐工具等价命令
6. rule-check：tools/ci_checks/*.py 逐条执行、逐条看 exit code
7. git 卫生：`git status --porcelain` 只含预期改动

任何一项红都回到 Phase 2，不开"下次再修"的口子。

## Phase 5: 提交推送（用户明示后）

- 显式路径 stage（`git add <具体文件>`，不用 `git add -A`）
- 检查 staged diff
- push 前确认 base（upstream/master）未动；动了先重取，可能引入新冲突
- push 后核对 PR head SHA 与远端一致
- commit message 对齐仓库惯例；push 目标是 fork 的 feature branch，非 upstream

## Phase 6: 冲突处理（触发式）

触发条件：`mergeable: false`、用户报告"和 upstream/master 存在冲突"、push 被拒。

按 [conflict-resolution.md](references/conflict-resolution.md) 执行：shallow clone 陷阱排查 → merge-tree 预检 → 逐文件解决 → 合并后复验 → push。

## Phase 7: Review 评论修复（触发式）

触发条件：reviewer 未解决评论，CI 可能全绿。

按 [review-fix.md](references/review-fix.md) 执行：定位未解决评论 → 惯例核实（评论指向的符号以当前 checkout 真实实现为准，读签名/委托链/被固定参数）→ 数值校准（容差类必做，本地 GPU 实测 worst × ≥2 headroom）→ 方案授权 → 实施 + 验证矩阵 → 提交推送。

## Phase 8: 经验沉淀

诊断中每确认一个根因，先把"现象/根因/处方"草稿记入工作笔记（repo 外），不阻塞主线。本阶段收尾时：

- 把有实证的条目按 [lessons.md](references/lessons.md) 格式正式追加（append-only，发现旧条目过时追加修正条目并引用旧条目）
- 回查：新条目与旧条目矛盾时追加修正，不静默并存
- 条目必须来自已验证的执行，含证据引用；无证据的猜测不入库

## 硬规则

- **未授权不改代码；未明示不推送**。诊断与修复分离，方案先行。
- 产物（报告/日志/临时脚本/对照文件）一律写 repo 外（如 `/tmp/<task-id>/`）；任何时刻 `git status --porcelain` 不得出现 skill 产物的 untracked 条目。
- quick-cpu 模式不可遗漏（per-PR 必跑）。
- pre-commit 优先；降级命令必须逐 flag 等价（black pin 版本 / isort black profile `-o packaging` / flake8 ignore 集 + 120 列）。
- gh 凭证失效是常态：先验一次，失败即切公开 REST，不重试凭证。
- 评论指的惯例以当前 checkout 真实实现为准，历史结论现场核对。
- 容差修复必须带实测校准数据；无 GPU 时不编造数字，标 pending。
- 修复仅限评论所指范围；review body 中附带的其他建议不自动升级为必改项。
- 历史结论（vendor 名、路径、pin 版本）须现场核对，不当事实复述。
- 聚合 gate 把 skipped 记为成功：`unittest-required` 绿不证明算子测试跑过，看具体 backend job。
- 经验条目 append-only，含证据引用。

## 来源

从用户 2026-06 会话提炼：PR #11270 check fail 修复（mul fp8 陈旧守卫 + 矛盾测试对）与 upstream/master 冲突解决（shallow clone 假象 + mul_scalar_kernel 冲突合并）。review 评论修复部分从 2026-12 会话提炼：PR #11363 Caeruleann "use utils.gems_assert_close" 案例（gems_assert_close 无 rtol 参数 → 域收窄 [0.01,10]→[1,10] + atol=0.25，50 种子实测 worst 0.08/0.13，~2x headroom）。历史路径、版本、案例须现场重新核对。
