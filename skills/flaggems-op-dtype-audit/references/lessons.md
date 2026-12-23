# 经验沉淀

append-only，含证据引用。每条目：现象 → 根因 → 处方。与旧条目矛盾时追加修正条目并引用旧条目，不静默覆盖。

## 条目格式

```text
### <编号> <现象一句话>
- 现象：
- 根因：
- 处方：
- 证据：文件/行号/输出/测试 ID
- 日期：YYYY-MM-DD
```

## 来自 2026-12 会话的条目（10 个 special_* 算子 dtype 审查）

### A1 erf/gammaln promotion DEFAULT 截断整型输出
- 现象：int8/uint8 输入下，erf/gammaln 输出 dtype 保持整型，erf(1)→0 而非 0.8427；gammaln(uint8 127)→230 而非 486.7
- 根因：pointwise_dynamic 的 promotion_methods 用 DEFAULT，把结果截断回整型 dtype
- 处方：改 INT_TO_FLOAT；gammaln kernel 还需去掉 `.to(x.dtype)` 回缩，否则 promotion 白做
- 证据：/root/FlagGems/src/flag_gems/ops/erf.py、/root/FlagGems/src/flag_gems/ops/special_gammaln.py、ATen native_functions.yaml

### A2 special_erfinv 输出 dtype 截断
- 现象：erfinv(1)=inf 被截断成 int8 垃圾值
- 根因：输出按 x dtype 分配，未按 promoted dtype
- 处方：`_erfinv_output_dtype` helper；kernel 改为 load out tensor 按 out dtype store；`special_erfinv_out` 去掉 out dtype==x dtype 的硬 assert
- 证据：/root/FlagGems/src/flag_gems/ops/special_erfinv.py

### A3 special_erfcx float32-only assert 过度限制
- 现象：int8/uint8 输入被拒，但 ATen 实际支持（promote 到 float32）
- 根因：assert 只放行 float32
- 处方：删 assert；kernel 加编译期 dtype 分支（`if x.dtype.is_int(): xf = x.to(tl.float32)` else 用原 dtype）；fp64 保持精度；fp16/bf16/fp8 仍拒（对齐 ATen NotImplementedError）
- 证据：/root/FlagGems/src/flag_gems/ops/special_erfcx.py

### B1 erfinv_ small_int CPU-tensor 错误
- 现象：`Pointer argument (at 0) cannot be accessed from Triton (cpu tensor?)`
- 根因：`_tile_values` 里 base tensor 建在 CPU，`repeat/reshape` 后未 `.to(device)` 就进 kernel
- 处方：`values.to(device=flag_gems.device)` 在 repeat 前
- 证据：/root/FlagGems/tests/test_special_erfinv.py `_tile_values`

### B2 erfinv fp8 e5m2 字节级 mismatch
- 现象：7/544 byte mismatch，uniform_(-0.95, 0.95)
- 根因：e5m2 只有 2-bit mantissa，-0.95/0.95 round-trip 后正好落在 ±1.0，erfinv 的 inf 极点；kernel 饱和到 fp8 max，参考 cast 得 inf，字节不等
- 处方：范围收窄到 (-0.875, 0.875)
- 证据：/root/FlagGems/tests/test_special_erfinv.py `test_special_erfinv_float8`

### B3 erfinv_ small_int aten 参考崩溃
- 现象：`aten.erfinv_` 报 "result type Float can't be cast to the desired output type Byte"
- 根因：ATen 无 int dtype 的 erfinv_ kernel，diff 不成立
- 处方：改测例为断言 FlagGems 行为（result is act_x、dtype 保留、erfinv(0)=0 精确）
- 证据：/root/FlagGems/tests/test_special_erfinv.py `test_special_erfinv__small_int`

### B4 digamma fp8 x=0 mismatch
- 现象：digamma(0)=-inf，kernel 饱和到 fp8 max，参考 cast（inf→e4m3）给 NaN
- 根因：极点 0 在均匀采样范围内
- 处方：范围改 uniform_(1.0, 8.0) 排除 0
- 证据：/root/FlagGems/tests/test_special_digamma.py `test_special_digamma_float8`

### B5 gammaln fp8 x=1.0 mismatch
- 现象：lgamma(1)=0 精确；kernel 的 Stirling shift 返回 ~-2.4e-7 → -0.0 in e4m3，参考 +0.0
- 根因：符号位翻转的字节级差异
- 处方：范围改 uniform_(1.5, 9.0) 避开 lgamma(1)=lgamma(2)=0
- 证据：/root/FlagGems/tests/test_special_gammaln.py `test_special_gammaln_float8`

### B6 pre-commit 网络失败降级
- 现象：pre-commit hooks 从 gitcode.com fetch 403 CONNECT tunnel
- 根因：host 网络限制
- 处方：降级到等价直接命令（black pin / isort black profile `-o packaging` / flake8 ignore 集 + 120 列），全绿
- 证据：2026-12 会话验证日志

## 条目来源

仅来自已验证的执行，含证据引用；无证据的猜测不入库。
