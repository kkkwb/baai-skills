# 验证矩阵

修复后的验证清单。任何一项红都回到根因分析，不开"下次再修"的口子。

## 1. GPU 默认模式全量 family tests

- 跑当前算子对应 test family 的全量测试（GPU 默认模式）
- 逐条记录退出码；最后一条命令的成功不证明前面都成功
- 多轮跑（≥3 次）确认非 flaky

## 2. quick-cpu 模式必跑

`--ref=cpu --quick`，per-PR 口径对齐 tools/test-op.sh。这阶段单独保存结果，不能让 quick 替代 full，也不能被 full 替代。

## 3. 语义抽查

关键边界值实测，不靠随机输入凑覆盖：
- inf 极点（erfinv(1)=+inf、erfinv(-1)=-inf、digamma(0)=-inf）
- 零值（erfinv(0)=0 精确，gammaln(1)=0 精确）
- promotion 边界（int8/uint8 输入的输出 dtype）

## 4. mock 能力验证（需要时）

`importlib.import_module("flag_gems.ops.<op>")` 确认真实模块路径；注意 `flag_gems.ops.<op>` 解析路径可能不同于直觉。mock patch 被测符号证明 kernel 能力。

## 5. lint

**优先 pre-commit**：

```bash
pre-commit run --files <changed>
```

hook 环境装不上才降级逐工具等价命令：

```bash
"$PYTHON" -m black --check --diff $CHANGED
"$PYTHON" -m isort --profile black -o packaging --check-only --diff $CHANGED
"$PYTHON" -m flake8 --ignore=F405,E731,W503,E203,E701,E704 --max-line-length=120 $CHANGED
```

## 6. rule-check

`tools/ci_checks/*.py` 逐条执行、逐条看 exit code：

- `sort_exports.py --check`
- `check_operators_yaml.py --operators "$OPERATORS_JSON"`
- `check_init_exports.py`
- `check_operator_markers.py --operators "$OPERATORS_JSON"`
- `check_aten_operators.py --operators "$OPERATORS_JSON"`
- `check_kernelgen_tests.py --operators "$OPERATORS_JSON"`
- `check_performance_reference.py --operators "$OPERATORS_JSON"`

`--operators '["<op>"]'` 需要内层引号——不加引号会静默校验 0 个算子且返回 0。

## 7. git 卫生

```bash
git status --porcelain
```

只含预期改动；不得出现 skill 产物 untracked 条目。
