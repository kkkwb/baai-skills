# upstream 冲突处理

触发：`mergeable: false`、用户报告冲突、push 被拒。

## 1. 先排查 shallow clone 陷阱（最高优先）

**表象**：`refusing to merge unrelated histories`，或 merge 输出数千个冲突文件。
**真实原因**：仓库是 shallow clone（`.git/shallow` 存在），upstream/master 历史被截断，git 找不到 merge-base。

```bash
ls .git/shallow && git log --oneline upstream/master | wc -l
# upstream/master 只有几个 commit → 就是它
```

处方：

```bash
git fetch upstream --unshallow
```

补全后 merge-base 恢复正确，冲突文件数从数千降到个位数。**没做这步之前，不要相信任何"冲突很多"的结论，也不要尝试逐文件解 4526 个冲突。**

## 2. merge 前预检

```bash
git fetch upstream master
git merge-tree --write-tree HEAD upstream/master   # 列真实冲突文件，不落工作树
```

记录：merge-base SHA、冲突文件清单。冲突应集中在 PR 改过的文件；若出现 PR 根本没碰的文件，回到第 1 步排查 shallow。

## 3. 逐文件解决

原则（每个冲突 hunk 都过一遍）：

- **正交语义都保留**：两边各自新增且不冲突的逻辑，合并而不是二选一。案例：HEAD 的 `UPCAST_TO_FP32`（fp16/bf16 tensor-scalar 用 fp32 opmath，测试语义要求 63744 非 inf）+ 上游的 `_store_mul_result`（mthreads fp8 饱和 store），两个分支都保留，store 统一走上游的 helper，删掉 HEAD 里重复的 `.to(element_ty)`（helper 已覆盖）。
- **陈旧 guard 让位**：上游已支持某输入（如 fp8 的 `_widen_fp8`），本地旧 guard（`raise NotImplementedError`）是合并残留 → 删 guard，同时删配套的反向测试（`pytest.raises(NotImplementedError)`），grep 确认无残留引用。
- **不确定的 hunk 不猜**：查两边引入该 hunk 的 commit（`git log --follow -p -- <file>`）理解各自意图，再决定。

## 4. 合并后复验（冲突解决 ≠ 解决，验证过才算）

按 verification.md 全矩阵重跑，至少覆盖：

- 冲突文件对应的算子 family 全量测试（GPU 模式）
- quick-cpu 模式
- 冲突中保留语义的实测抽查（如 fp16 × int32max → 63744）
- lint + rule-check

另外：

```bash
git status --porcelain    # 无 unmerged 条目、无 untracked 垃圾
git diff --check
```

## 5. 提交与推送

- merge commit 默认保留（`Merge remote-tracking branch 'upstream/master' into <branch>`），不改写历史、不 rebase 已发布的分支
- push 前核对 head 仍是自己预期的 SHA
- push 后查 PR：head 更新、`mergeable: true`；`mergeable_state: unstable` 只是 CI 在跑，不是冲突

## 经验信号

- "unrelated histories" / 冲突文件数 ≫ PR 改动文件数 → shallow clone，先 unshallow
- 冲突只在合并重叠区（如同一 kernel 函数）→ 正常，逐 hunk 判正交性
- 解决后测试失败，报的是被删 guard 的反向断言 → 合并时忘了删配套测试（矛盾测试对）
