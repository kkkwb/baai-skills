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

### 5.1 pre-commit 跑不起来时的降级路径（已实测）

hook 环境装不上（镜像源 403、网络受限）才降级为逐工具等价命令，**逐 flag 对齐** .pre-commit-config.yaml 的 pin：

```bash
python -m black --check --diff <files>            # 对齐 pin 版本（如 26.5.1），先 --version 确认
python -m isort --profile black -o packaging --check-only --diff <files>
python -m flake8 --ignore=F405,E731,W503,E203,E701,E704 --max-line-length=120 <files>
```

降级时要声明"pre-commit 未跑，以下为逐工具等价"，且其他 hook（如 fullwidth-punct、sort-exports）若不在降级清单里，单独补跑对应 ci_check。

### 5.2 让 pre-commit 真跑起来（gitcode 403 的诊断与绕行）

**表象**：pre-commit 初始化报 `CONNECT tunnel failed, response 403`，hook 环境建不起来。
**根因**（2026-12 实测）：环境的 git 全局配置了 HTTP 代理（`git config --global --get-all http.proxy`），该代理**能通 github.com，但对 gitcode.com 返回 403**——而仓库的 `.pre-commit-config.yaml` 把 hook 仓库都托管在 gitcode 镜像源上。

诊断顺序：

```bash
# 1. 看代理配置
git config --global --get-all http.proxy
# 2. 分别测两个源
timeout 20 git ls-remote https://github.com/pre-commit/pre-commit-hooks.git HEAD
timeout 20 git ls-remote https://gitcode.com/gh_mirrors/pr/pre-commit-hooks.git HEAD
```

若 github 通、gitcode 403 → 代理选择性拒绝，有绕行方案（5.3）；两者都不通 → 无解，只能降级为逐工具等价（5.1）。

### 5.3 绕行：把 hook 源切回 github 原始仓库

前提是 5.2 里 github 通、gitcode 不通。做法：**不改 repo 的 `.pre-commit-config.yaml`**（那是 CI 的定义，不能为本地方便而改），把改了 URL 的副本写到 repo 外，用 `--config` 指定：

```bash
mkdir -p /tmp/<task-id> && sed \
  -e 's|https://gitcode.com/gh_mirrors/pr/pre-commit-hooks.git|https://github.com/pre-commit/pre-commit-hooks.git|' \
  -e 's|https://gitcode.com/pre-commit-clang/mirrors-clang-format|https://github.com/pre-commit/mirrors-clang-format|' \
  -e 's|https://gitcode.com/GitHub_Trending/is/isort|https://github.com/PyCQA/isort.git|' \
  -e 's|https://gitcode.com/GitHub_Trending/bl/black|https://github.com/psf/black.git|' \
  .pre-commit-config.yaml > /tmp/<task-id>/local-pre-commit-config.yaml

pre-commit run --config /tmp/<task-id>/local-pre-commit-config.yaml --files <changed-py-files>
```

这样跑出来的才是 pre-commit 框架本身（包括 hook 环境创建、hook 间顺序、每个 hook 的真实输入），不再是"逐工具等价"。

### 5.4 降级时的版本 pin 对齐（实测可行路径）

本环境直连 pypi 带宽极低（~20KB/s），首次 `pip install black==26.5.1` 因传输超时失败——这是网络抖动不是权限问题，**重试即可成功**。可行流程：

```bash
# 1. 先下载 wheel（带依赖，重试到成功）
pip download "black==26.5.1" -d /tmp/piptest
pip download "isort==5.12.0" -d /tmp/piptest
# 2. 离线安装 pinned 版本
pip install --no-index --find-links /tmp/piptest black==26.5.1 isort==5.12.0
# 3. 装好后必须 --version 确认，再重跑 check
black --version && isort --version-number
```

踩过的坑：
- `pip download <pkg>==<ver> --no-deps` 只拉主包，`pip install --no-index` 时缺依赖（如 pathspec）报 "No matching distribution found"——去 `--no-deps` 重下即可。
- 本机 Python 3.12 跑 black 26.5.1 会出 "cannot parse code formatted for Python 3.15" 警告——是 target-version 提示，不影响 `--check` 判定，不要据此回退版本。
- pin 版本装好后，之前用旧版本跑过的 lint 结论作废，**必须用 pinned 版本重跑**。

版本差异的残余风险评估：对"单文件、少数字符串文案改动"，black/isort 新旧版本格式化输出一致，风险接近零；但**绝对确证只有 push 后 CI 实跑**，本地这套定位是提前拦截，CI 结果是最终裁决。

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
