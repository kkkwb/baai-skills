# 运行验证矩阵

六项全绿才算完成。任何一项红回到根因分析。所有输出（日志/报告）写 repo 外目录。

## 1. GPU 默认模式全量 family tests

跑整个 test 文件，不只跑新增 case——回归往往在没看的地方：

```bash
cd $REPO_DIR && python -m pytest tests/test_<op>.py -v
```

判定标准：0 failed。skipped 需逐个确认是环境/后端 skip，不是被改语义 skip。

## 2. quick-cpu 模式（不可遗漏）

per-PR CI 对改动的 test 文件跑 `--ref=cpu --quick`，这和 GPU 模式是两套路径，GPU 绿不代表 quick-cpu 绿：

```bash
cd $REPO_DIR && python -m pytest tests/test_<op>.py --ref=cpu --quick
```

口径对齐 tools/test-op.sh 的 per-PR 分支。注意排除清单（不跑 quick-cpu 的文件），被改文件在排除清单里才可跳过。

quick-cpu 下的高频错是设备错位：ref 留在 GPU 而 TO_CPU 把结果搬到 CPU，报 device mismatch。见 lessons.md「参考设备错位」条目。

## 3. case 数核对

```bash
cd $REPO_DIR && python -m pytest tests/test_<op>.py --collect-only -q | tail -1
```

对照方案估算表；实际数与估算数差得远时先查 parametrize 是否漏维度。

## 4. lint（pre-commit 优先）

CI 的 code-style job 是 `pre-commit run --all-files`。**优先跑 pre-commit 命令本身**：

```bash
cd $REPO_DIR && pre-commit run --files <changed-py-files>
```

hook 环境装不上（镜像源 403、网络受限）才降级为逐工具等价命令，**逐 flag 对齐** .pre-commit-config.yaml 的 pin，并声明"pre-commit 未跑，以下为逐工具等价"：

```bash
python -m black --check --diff <files>            # 对齐 pin 版本，先 --version 确认
python -m isort --profile black -o packaging --check-only --diff <files>
python -m flake8 --ignore=F405,E731,W503,E203,E701,E704 --max-line-length=120 <files>
```

降级清单外的 hook（如 fullwidth-punct、sort-exports）单独补跑对应 ci_check。

## 5. rule-check（逐条 exit code）

tools/ci_checks/ 下相关脚本单独执行，**逐条看 exit code**——最后一条通过不证明前面通过：

```bash
for f in check_operator_markers check_operators_yaml check_init_exports \
         check_aten_operators sort_exports; do
  python tools/ci_checks/$f.py <适用参数>; echo "$f: $?"
done
```

需要 `--operators '["<op>"]'` 的脚本注意内层引号——不引号会静默校验 0 个算子并返回 0。测试扩充类改动跑覆盖改动文件的子集即可。

## 6. git 卫生

```bash
git status --porcelain   # 只含预期改动文件；无 untracked 垃圾
git diff --check         # 无空白错误
```

skill 产物（日志/探测脚本/对照文件）一律在 repo 外；这里出现 untracked 条目即违反硬规则，先清再继续。

## 稳定性复跑

新增 case 至少跑 2–3 遍确认无 flake。随机成分（NaN 注入 mask、随机采样端点）是 flake 高发源：注入比例改小、端点改为确定性写入后复跑。

## 后台跑测试的坑

- bash 后台任务 cwd = 启动目录（可能是 /root 不是 repo），命令显式 `cd $REPO_DIR && ...`
- 长任务 run_in_background + TaskOutput；完整日志落盘（repo 外），不依赖终端回显
- pytest 失败先看完整 traceback 再定位，不凭测试名猜

## 报告格式

每项记录：命令、exit code、关键输出行（pass/fail 数、语义值）。格式：

- ✅/❌/⏸ pending + 一句结论
- 失败项附最小复现与归因
- "未跑"、"跑了通过"、"跑了失败"三种状态严格区分，不用"应该没问题"充当验证结论
