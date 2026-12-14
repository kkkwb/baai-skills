# CI 失败诊断

从 PR 元数据定位真实失败点。凭证失效是常态，公开 REST 是首选路径。

## 无凭证时的公开 REST 路径

先验一次凭证（`gh auth status` 或任一 gh 命令）；401/403 即切 curl 公开 API，**不重试凭证**：

```bash
# PR 元数据：head SHA、mergeable、mergeable_state
curl -sS https://api.github.com/repos/<owner>/<repo>/pulls/<N> \
  | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['head']['sha'], d['mergeable'], d['mergeable_state'])"

# check-run 列表：每个 check 的状态与结论
curl -sS https://api.github.com/repos/<owner>/<repo>/commits/<sha>/check-runs \
  | python3 -c "import json,sys; [print(c['name'], c['status'], c['conclusion']) for c in json.load(sys.stdin)['check_runs']]"
```

`mergeable_state` 解读：`dirty` = 冲突；`unstable` = CI 在跑或有非必需失败；`clean` = 全绿；`blocked` = 被规则挡住（审批/CLA）。`mergeable: null` 表示 GitHub 还在算，稍后重查。

## 聚合 gate 的识别

主仓 CI 用聚合 job 作为门面，名字绿不等于内容绿：

- `unittest-required`：聚合门，把 `skipped` 记为成功。真实失败在具体 backend job（如 `backend-tests (nvidia-cuda133) / test`）里。看这个 job 红/绿只能判断"有没有失败"，不能判断"算子测试跑过没有"——skipped 也算绿。
- `rule-check-required`：聚合 pre-commit + tools/ci_checks/*.py 脚本。失败要么在 pre-commit（code-style），要么在某个 check 脚本。

定位方法：列出 check-runs → 过滤 `conclusion != 'success'` 的**非聚合** job → 这个 job 才是根因所在。聚合 job 的 log 没有诊断价值。

## Job log 的可得性

- `gh run view --log` / logs API 需要对该 repo 的写权限（admin token）；fork PR 场景常 403。
- 用户明确否决继续探端点时（如"哪里出了问题"），**立即转本地复现**，不要再找日志路径。
- 本地复现的环境要素：GPU（对齐 CI 的 backend）、与 CI 一致的 pytest 口径（见 verification.md）。本地复现失败的 case 集合 = CI 失败的最小代理。

## 失败分类决策树

```
check-runs 全绿但有用户报告 → 查 mergeable_state（可能 dirty 冲突）
├─ unittest-required 红
│   ├─ 具体 backend job 红 → unit test 失败，取该 job 的测试名
│   └─ 所有 backend job 绿/灰 → 聚合门本身或 skipped 语义问题
├─ code-style 红 → pre-commit hook（black/isort/flake8/其他）
├─ rule-check-required 红 → ci_checks 脚本或 pre-commit
├─ mergeable: false → Phase 6 冲突处理
└─ CLA/coverage/bot 红 → 不改码，单独报告
```

## 不重复踩的坑

- gh 凭证 401 后换 token 重试通常仍失败；直接切公开 REST，只有发布动作（push/PR comment）才需要凭证。
- job logs API 403 不是权限能"修"的——fork PR 的 log 归 base repo 权限管。绕过它，别撞它。
- check-run 里 `status: in_progress` 的 job 会随时间变化；诊断时先记 head SHA，避免把上一个 head 的结论安到当前 head 上。
