# 修复后验证矩阵

七项全绿才算修完。任何一项红回到根因分析。所有输出（日志/报告）写 repo 外目录。

## 1. GPU 默认模式全量 family tests

覆盖被改算子的完整 family（如 mul 系含 mul/mul_/multiply/multiply_）。跑整个 test 文件，不只跑失败的 case——回归往往在没看的地方。

```bash
cd $REPO_DIR && python -m pytest tests/test_<op>.py -v
```

判定标准：0 failed。skipped 需逐个确认是环境/后端 skip，不是被改语义 skip。

## 2. quick-cpu 模式（不可遗漏）

per-PR CI 对改动的 test 文件跑 `--ref=cpu --quick`，这和 GPU 模式是两套路径，GPU 绿不代表 quick-cpu 绿：

```bash
cd $REPO_DIR && python -m pytest tests/test_<op>.py --ref=cpu --quick
```

口径对齐 tools/test-op.sh 的 per-PR 分支：它对每个改动的 test 文件单独跑。注意排除清单（如 ks_tests、test_pointwise_type_promotion 等不跑 quick-cpu 的文件），被改文件在排除清单里才可跳过。

## 3. 语义抽查

关键边界值实测，不靠测试间接覆盖。典型案例：

- fp16/bf16 tensor-scalar：ATen opmath 语义 = fp32 计算、store 时舍入。`multiply_(fp16_tensor, 2147483647)` → 63744，不是 inf。inf 说明中间被截到 fp16。
- int32/int64 中间值：kernel 内 fp32 promotion 会截断 2^24 以上的整数低位。
- fp8：Triton 无 fp8 寄存器算术，须 widen（fp32 计算再 store）；对照 ATen 应 bitwise-exact。

## 4. mock 能力验证（需要时）

静态看 kernel 不下结论时，mock 打桩证明 kernel 真的被调、真的能处理该 dtype：

- 先 `importlib.import_module("flag_gems.ops.<op>")` 确认真实模块路径（`flag_gems.ops.<op>` 的解析路径可能不同于直觉，直接 hasattr 可能查错对象）
- patch 被测符号 → 调 flag_gems 入口 → 断言打桩命中且输出与 ATen 一致

## 5. lint（pre-commit 优先）

CI 的 code-style job 是 `pre-commit run --all-files`。**优先跑 pre-commit 命令本身**：

```bash
cd $REPO_DIR && pre-commit run --files <changed-py-files>
```

hook 环境装不上（镜像源 403、网络受限）才降级为逐工具等价命令，**逐 flag 对齐** .pre-commit-config.yaml 的 pin：

```bash
python -m black --check --diff <files>            # 对齐 pin 版本（如 26.5.1），先 --version 确认
python -m isort --profile black -o packaging --check-only --diff <files>
python -m flake8 --ignore=F405,E731,W503,E203,E701,E704 --max-line-length=120 <files>
```

降级时要声明"pre-commit 未跑，以下为逐工具等价"，且其他 hook（如 fullwidth-punct、sort-exports）若不在降级清单里，单独补跑对应 ci_check。

## 6. rule-check（逐条 exit code）

tools/ci_checks/ 下每个脚本单独执行，**逐条看 exit code**——最后一条通过不证明前面通过：

```bash
for f in sort_exports check_operators_yaml check_init_exports check_operator_markers \
         check_aten_operators check_kernelgen_tests check_no_torch_fallback; do
  python tools/ci_checks/$f.py <适用参数>; echo "$f: $?"
done
```

需要 `--operators '["<op>"]'` 的脚本注意内层引号——不引号会静默校验 0 个算子并返回 0。
对 `existing-operator-change` 只跑覆盖改动文件的子集；new-operator 产物缺失是预期，不算失败。

## 7. git 卫生

```bash
git status --porcelain   # 只含预期改动文件；无 untracked 垃圾
git diff --check         # 无空白错误
```

skill 产物（日志/临时脚本/对照文件）一律在 repo 外；这里出现 untracked 条目即违反硬规则，先清再继续。

## 报告格式

每项记录：命令、exit code、关键输出行（pass/fail 数、语义值）。格式：

- ✅/❌/⏸ pending + 一句结论
- 失败项附最小复现与归因
- "未跑" 与 "跑了通过" 与 "跑了失败" 三种状态严格区分，不用 "应该没问题" 充当验证结论

## 后台跑测试的坑

- bash 后台任务 cwd = 启动目录（可能是 /root 不是 repo），命令显式 `cd $REPO_DIR && ...`
- 长任务 run_in_background + TaskOutput；完整日志落盘（repo 外），不依赖终端回显
- pytest 失败先看完整 traceback 再定位，不凭测试名猜
