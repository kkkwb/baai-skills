# 经验库（append-only）

只在经验满足"有本次执行的实证、且不写下来会重复踩"时追加；不是流水账。只追加不改写：发现旧条目过时，追加修正条目并引用旧条目，不删旧的。条目必须含证据引用；无证据的猜测不入库。

类别：`数据生成陷阱`｜`dtype 语义`｜`参考与断言约定`｜`CI 与模式`

条目格式：

```markdown
## <date> <一句话标题>（<类别>）

- 现象：当时的错误表象（往往是误导性的）
- 根因：真实原因
- 识别信号：下次遇到什么特征应立即想到这条
- 处方：具体命令/判断步骤
- 证据：本次复现的关键输出（文件/行号/exit code）
```

设计与实现开始前先扫本文件的"识别信号"列，命中即套用处方。

---

## 2026-12-14 生成器 fp32 溢出产生 NaN 测例（数据生成陷阱）

- 现象：bf16/fp16 全 dtype 域范围（`[dtype_min, dtype_max]`）的测例里出现 NaN/inf 输入，断言在参考侧先失败。
- 根因：单侧线性映射 `low + values * (high - low)` 的中间量 `high - low` 在 fp32 里溢出（bf16 全域跨度 6.78e38 超过 fp32 max）。
- 识别信号：value range 含 `None`（dtype 极值）且 dtype 是 bf16/fp16/fp8；生成后未做 NaN 检查。
- 处方：两侧线性映射——`values < 0.5` 的部分映射 `[low, 0]`、其余映射 `[0, high]`，任何中间量不超过较大端点的绝对值（模板见 spec-grid.md 类型 1）。
- 证据：tests/test_fix.py `_make_fix_input` 两侧映射 + 注释；修正前 NaN 输入导致 `gems_assert_close` 失败的运行日志。

## 2026-12-14 int64 无 randn kernel（数据生成陷阱）

- 现象：`torch.randn(shape, dtype=torch.int64, device="cuda")` 报 `NotImplementedError: normal_kernel_cuda not implemented for 'Long'`。
- 根因：ATen 的 normal 只支持浮点 dtype；randint 只支持整型。
- 识别信号：对 int32/int64 整型 dtype 用 randn 构造输入。
- 处方：整型一律走 `utils.randint_in_range(shape, dtype)`（或带钳制的 `torch.randint`，CPU 生成后 `.to(flag_gems.device)`）；浮点需要整型分布时在 fp32 randn 后 cast。
- 证据：tests/test_fmax.py `_make_fmax_spec_input` 整型分支；异常信息原文。

## 2026-12-14 整型退化 randint 区间被拒绝（数据生成陷阱）

- 现象：uint8 在 `[dtype_min, 0]` 区间生成输入时 `torch.randint` 抛错。
- 根因：`[min,0]` 经 dtype 钳制后退化为 `[0, 0]`，`torch.randint` 拒绝 `hi == lo`。
- 识别信号：有符号/无符号窄整型（int8/uint8）配 `[0,max]`/`[min,0]` 区间。
- 处方：钳制后 `low = min(low, high)` 归一化；仍退化时用 `torch.full(shape, low, dtype=dtype)` 回退。
- 证据：spec-grid.md 类型 1 生成器整型分支的钳制行与注释。

## 2026-12-14 fp8 输出 cast 饱和 ±inf（dtype 语义）

- 现象：fp8 special-value 测例里，含 inf payload 的 case flag 与参考对不上（参考侧 inf，flag 侧 57344）。
- 根因：kernel 输出经 fp8 cast 时 ±inf 饱和到 dtype max（e5m2 → 57344），ATen 参考没有对应的饱和路径。
- 识别信号：fp8 dtype 的测例 payload 含 `float("inf")` / `float("-inf")`。
- 处方：fp8 special-value payload 保持有限值；inf 传播语义只在常规浮点 dtype（fp32/bf16/fp16）的 inf 族里测。
- 证据：tests/test_fmax.py `test_fmax_special_values` 注释与 payload 设计。

## 2026-12-14 TO_CPU 模式下参考设备错位（参考与断言约定）

- 现象：GPU 模式全绿的测例在 `--ref=cpu --quick` 下报 device mismatch。
- 根因：参考张量留在 GPU，而 TO_CPU 模式把 flag 结果搬到 CPU 再断言；两侧设备不同。
- 识别信号：测试里直接用 `torch.<op>(gpu_tensor)` 造参考、没走 `utils.to_reference()`；或 fp8 参考路径手写时漏了 `.cpu()`。
- 处方：ref 一律经 `utils.to_reference(inp)` 或构造时就留在 CPU（如 `inp.float().cpu()` 后计算）。ATen 缺 kernel 的手写参考（fp8 → fp32 upcast）特别注意。
- 证据：5 处设备错位修正记录（tests/test_fix.py fp8 分支改 `inp.float().cpu()` 等）；quick-cpu 模式修复后全绿。

## 2026-12-14 wrapped-number 标量语义（dtype 语义）

- 现象：`fp16 tensor([2048]) == 2049` flag 返回 False，ATen 返回 True。
- 根因：ATen 对 Python 标量应用 wrapped-number 语义——浮点标量提升比较、整型标量按张量 dtype 窗口转换；kernel 直接把标量截断到张量 dtype（或反之整型值经 fp32 提升）丢语义。
- 识别信号：scalar 入口（`op_scalar` / `op_` 带 Python 数）的对比测试；标量值在张量 dtype 表示窗口外或超过 2**24。
- 处方：scalar 入口接 `flag_gems.utils.scalar_utils.wrap_scalar_to_dtype(B, A.dtype)`；整型标量保持整型语义通道。测例加 wrapped-number 专项（`int8 tensor(-1) == 255` → True）。
- 证据：src/flag_gems/ops/eq.py `eq_scalar` + tests/test_eq.py `test_eq_scalar_wrapped_number`；修正前后对照输出。

## 2026-12-14 整型比较经 fp32 截断 2**24（dtype 语义）

- 现象：int64 大值（如 `-2**63` 与 `-2**63 + 1`）的 fmax 返回了错误的操作数。
- 根因：kernel 内整型走 fp32 比较通道，fp32 只能精确表示 2**24 以内的整数，超过后不同整数值比较为相等。
- 识别信号：int32/int64 dtype + 元素值可能超过 2**24 的测例（dtype 极值区间必命中）。
- 处方：kernel 整型分支固定 int64 比较通道（`x.to(tl.int64) ==/maximum y.to(tl.int64)`）；测例在 `[0,dtype_max]`/`[dtype_min,0]` 区间用整型极值钉值暴露此缺陷。
- 证据：src/flag_gems/ops/fmax.py `fmax_kernel` 整型分支注释；修正前 flag 返回 `-2**63` 而参考为 `-2**63+1` 的对照输出。

## 2026-12-14 fp8 标量入口编译失败（dtype 语义）

- 现象：fp8 张量的 eq_scalar 报 Triton CompilationError。
- 根因：标量参数 `do_not_specialize` 使运行时分支的双臂都被编译；Triton 不能把 fp8 值 cast 成 int64，整型臂 build 失败。
- 识别信号：fp8 dtype + 标量入口 + kernel 内有按 dtype 分支的 cast 链。
- 处方：分支判断之前先把 fp8 输入提升到 fp32（`if x.dtype == tl.float8e4nv or x.dtype == tl.float8e5: x = x.to(tl.float32)`），使双臂都能编译。
- 证据：src/flag_gems/ops/eq.py `eq_func_scalar` 前置 cast + 注释；修正前 CompilationError 原文。

## 2026-12-14 非连续 out 的 flat-offset kernel 三元反转（dtype 语义）

- 现象：非连续 out 张量的 fix_out 输出错误值；代码审读时一眼难辨。
- 根因：`out_contig = out.contiguous() if out.is_contiguous() else out` 条件写反——非连续 out 拿到的是原始视图，flat-offset kernel 按 dense 布局写入；连续 out 反而被多拷一次。
- 识别信号：手写 kernel 用 flat offset 索引 + 对 out 做 `.contiguous()` 分支；读这类代码时把两个分支各自推演一遍，不凭语感。
- 处方：`out if out.is_contiguous() else out.contiguous()`；非连续 out 走 copy-back（`out.copy_(out_contig)`）。测例加 strided out（如 `torch.empty(8,5)[::2]`）。
- 证据：src/flag_gems/ops/fix.py `_launch_fix_kernel` 修正前后 diff；tests/test_fmax.py `test_fmax_out_strided` 覆盖方式。

## 2026-12-15 ATen CPU bf16/fp16 向量化 fmod 参考失真（参考可信度）

- 现象：GPU 模式全绿的 fmod 测例，`--ref=cpu --quick` 下 bf16 `[min,0]`/`[0,max]` 区间批量报 NaN mismatch（53/256 元素），且只在张量元素数 ≥32 时出现。
- 根因：ATen CPU bf16 `fmod_` 向量化路径（n≥32）对商溢出 fp32 的输入（如 `fmod(-3.39e38, 0.25)`）返回 NaN；非向量化路径（n<32）、fp32、fp64 以及 ATen CUDA/libdevice 对同一输入都返回正确的带符号余数（-0.0）。fmod 是精确运算，三种精度结果本应一致——是 CPU 向量化 kernel 自身的缺陷，不是 FlagGems 的问题。
- 识别信号：quick-cpu 模式下仅 float16/bfloat16 + 全 dtype 极值区间失败，且失败率随张量大小跳变（32 元素为界）；同对输入用 1 元素张量在 CPU 上算又是正确值。
- 处方：quick-cpu 模式下 fmod 的浮点参考统一在 fp64 域计算（`tests/accuracy_utils.py` 的 `ref_fmod` 里 `TO_CPU and dtype.is_floating_point` 分支先 `.cpu().to(torch.float64)` 再 `torch.fmod`）。fmod 精确无舍入，fp64 参考对任意 dtype 都是最强参考，不会放松断言。
- 证据：`x=torch.tensor([-3.3895313892515355e+38], bf16)`, `y=0.25`：1/2/4/8/16 元素 CPU fmod → -0.0，32/64/128/256 元素 → NaN (0xffff)；fp64 → -0.0；FlagGems GPU → -0.0。修复后 quick-cpu 1523 passed / GPU 4081 passed。

## 2026-12-15 参考失真先判精度域再断言（排障方法）

- 现象：怀疑 FlagGems kernel 有 bug，反复在独立脚本里复现却"时好时坏"，pytest 内 5/5 确定性失败、单跑又通过。
- 根因：判断方向反了——先默认被测代码错，花多轮在 pytest 环境里加调试输出找"非确定性"，实际是参考实现（ATen CPU 向量化路径）按张量大小走不同代码分支，独立脚本用了小张量所以"看起来对"。
- 识别信号：同一个数学输入在不同张量尺寸下给出不同结果，而该运算在数学上与尺寸无关（fmod/trig 等逐元素 op 都属此类）。
- 处方：拿到 mismatch 先做三件事再动被测代码——(1) 用 1 元素张量单独算这对输入；(2) 用 fp64 在 CPU 上算精确值；(3) 对照被测输出、参考输出、fp64 精确值三方。三方中被测与 fp64 一致而参考不一致时，问题在参考不在 kernel。不要在 pytest 环境里加 print 循环调试。
- 证据：本轮先入为主修了 3 版测试文件的参考策略（内联 fp64 上转 hack），最后三方对照 10 分钟定位到 ATen CPU 向量化分支；正确路径应是第一步就做三方对照。

## 2026-12-15 reference 直连 `.cpu()` 绕过 `to_reference` 管线（参考与断言约定）

- 现象：GPU 全量与 quick-cpu 验证矩阵全绿，reviewer 仍点名 5 处 error：reference 计算用 `torch.<op>(inp.cpu().float())` / `aten.<op>(inp.cpu())` 直连，未走 `utils.to_reference()`。同一文件内同构写法共 7 处。
- 根因：本文件 2026-12-14"TO_CPU 模式下参考设备错位"条目的处方写了 OR 分支——"ref 一律经 `utils.to_reference(inp)` **或构造时就留在 CPU**（如 `inp.float().cpu()` 后计算）"。该条目从"设备错位导致 quick-cpu 报错"提炼，目标是设备对齐；但 `inp.cpu().float()` 恰好满足设备对齐，于是被该 OR 分支合法化并通过全部验证。设备对齐 ≠ 惯例一致：仓库惯例是 reference 输入一律经 `to_reference()` 接入 `TO_CPU`/upcast 管线（`tests/accuracy_utils.py:439`），直连 `.cpu()` 硬编码 CPU baseline、绕开管线，fp8 场景还使 `.cpu().float()` 与 GPU 侧 fp8→fp32 的输入字节路径分叉。
- 识别信号：测试文件中出现 `= torch.<op>(inp.cpu()` / `= torch.ops.aten.<op>(x.cpu()` 且参数不来自 `utils.to_reference()` 返回值。机械自检：`grep -n "\.cpu()" tests/test_<op>.py | grep -v to_reference`，提交前跑一次，命中即回查。
- 处方：reference 输入一律 `ref_inp = utils.to_reference(inp)`，需要 fp32 计算时再 `ref_inp.float()`。修正并收窄 2026-12-14 条目的处方表述：那条 OR 分支只描述"设备如何对齐"，不构成绕过 `to_reference` 的许可——**构造 reference 的输入永远走 `to_reference`，不存在"直接 `.cpu()`"这个合法选项**。验证矩阵对"能通过但不符合惯例"的写法结构性失明（设备已对齐时所有项都绿），此坑只有 grep 自检或 human review 能拦住。
- 证据：PR #11363 Caeruleann review 表格 5 处（test_special_log1p.py:169/36、test_special_modified_bessel_k1.py:180/224、test_special_sinc.py:142/55、test_special_xlog1py.py:199）+ 同构扫描补 2 处；修复 commit c0d311ad（4 files, +15/−9）；7 处改后 GPU 1960 passed / quick-cpu 197 passed 全绿，证明该写法对验证矩阵不可见。
