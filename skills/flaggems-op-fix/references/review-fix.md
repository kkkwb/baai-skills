# Reviewer 未解决评论修复

触发：reviewer 在 PR 上留了未解决的 review comment（CI 可能全绿，但 review thread 未 resolve）。CI 决策树见 SKILL.md Phase 1；本文件只处理"评论指向"这一类输入。

## R1: 定位未解决评论

gh 先验一次，401/403 即切公开 REST，**不重试凭证**：

```bash
# PR 元数据 + review 列表 + inline comment 列表
curl -sS https://api.github.com/repos/<owner>/<repo>/pulls/<N> \
  | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['head']['sha'], d['state'])"
curl -sS https://api.github.com/repos/<owner>/<repo>/pulls/<N>/reviews
curl -sS https://api.github.com/repos/<owner>/<repo>/pulls/<N>/comments
```

"未解决"判定：review state = `CHANGES_REQUESTED`，且对应 comment thread 未 resolve。区分 review body（整体意见）与 inline comment（逐行意见）；inline comment 记 file/line + `diff_hunk`，逐条登记为待修项，不合并、不遗漏。

## R2: 惯例核实（最易出错的一步）

评论指的惯例（如"用 utils.gems_assert_close"）以**当前 checkout 的真实实现**为准，不凭记忆复述：

```bash
# 读评论指向符号的真实签名与内部行为
grep -n "def gems_assert_close" tests/accuracy_utils.py
# 顺藤摸瓜读其委托链（assert_close 内部的 rtol/atol/fp8 upcast 逻辑）
```

要回答三个问题：签名有哪些参数？内部做什么（委托给谁、哪些参数被固定）？缺什么参数？

案例：`gems_assert_close(res, ref, dtype, equal_nan=False, reduce_dim=1, atol=1e-4)` 委托 `flag_gems.testing.assert_close`，其中 rtol 由 `RESOLUTION[dtype]` 固定（fp8 = 1e-3，**不可自定义**）、内部自动 upcast fp8→fp32。这意味着：评论要求的"改用 gems_assert_close"不是改一行断言，而是牵动 rtol 语义 → 需要重新校准 atol 或收窄输入域。

约束推不出来时列 pending，不猜。

## R3: 数值校准（容差类修复必做，触发式）

触发条件：修复涉及 tolerance / atol / rtol / 输入域调整。非容差修复跳过本节。

- **本地 GPU 实测，不凭估算**：多种子 sweep（≥20 seeds）+ 边界值压力 → worst max abs diff
- **域收窄策略**：当 rtol 被固定且值域量级跨度大时，缩输入域使 atol 有意义。判据：该域上一个 dtype ULP 的绝对步长应 ≤ atol（案例：[0.01,10]→[1,10]，因 K_1 在 0.01 处 ~32，一个 e5m2 ULP ≈ 2.0）
- **atol = worst × ≥2 headroom**；校准数据（seeds 数、worst per dtype、headroom）写入 commit body 与后续回复的依据
- 无 GPU 时标 pending，不编造数字；等有 GPU 的会话再校准

## R4: 方案呈现与授权

逐条评论 → 修复点 → 验证项，一一对应呈现给用户。用户纠正事实时（如"本地有gpu"）**以事实为准重新校准**，不辩护原假设。同意后实施严格限于方案；不夹带。

## R5: 实施与验证

- 最小 diff；docstring 写 why（不是 what）
- 验证矩阵整体引用同 skill 的 [verification.md](verification.md)：GPU 全量 / **quick-cpu 必跑** / 语义抽查 / lint（**优先 `pre-commit run --files`**，装不上才降级逐工具并声明）/ rule-check 逐条 exit code / git 卫生

## R6: 提交推送（用户明示后）

- 显式路径 stage（`git add <具体文件>`，不用 `git add -A`）
- 检查 staged diff；commit message 对齐仓库惯例，body 含校准数据依据
- push 前确认 base（upstream/master）未动；动了先重取，可能引入新冲突
- push 后核对 PR head SHA 与远端一致（公开 REST `/pulls/<N>` 的 `head.sha`）

## R7: 可选后续（outward-facing，需另行授权）

- 回复 reviewer：引用实测校准数据，不空泛应答
- 更新 PR body 中已被本次修改推翻的旧口径（如旧 rtol 说明）；只列出待更新项，由用户决定是否一并改

## 经验信号

- 评论只说"use X"而 X 的签名比现断言少一个关键参数（如 rtol）→ 不是换一行，先读 X 的内部实现，看哪些参数被固定
- 固定 rtol + 大跨度输入域 → 量化/近似误差必须折进 atol，或收窄域；不能硬套旧 tolerance
- 校准数据是 commit body 与 reviewer 回复的共同依据，一次测量两处复用
