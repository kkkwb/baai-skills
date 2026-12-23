# dtype 语义陷阱

低精度 dtype（int8/uint8/fp8 e4m3/e5m2）下的语义陷阱清单。逐项核对，结合当前算子语义判断适用性。

## promotion 陷阱

- **DEFAULT vs INT_TO_FLOAT**：pointwise_dynamic 的 promotion_methods 决定整型输入的输出 dtype。DEFAULT 会把结果截断回整型 dtype（如 erf(1)→0，丢失 0.8427）；INT_TO_FLOAT 与 ATen 对齐，整型输入升位到 float32 输出。
- **kernel 内二次回缩**：即使 promotion_methods 正确，kernel 内部若写 `y = res.to(x.dtype)`，会把已升位的 float32 结果又截回输入 dtype，破坏 promotion。输出 dtype 应由 promotion 决定，kernel 按 out dtype 存储。
- **out-variant 的 out buffer dtype**：整型输入 + out 变体时，out buffer dtype 应与 promoted 结果一致（float32），不能要求 out dtype == input dtype。
- **inplace 变体**：`special_erfinv_` 等写回原 tensor，dtype 必然保留为整型——这类与 ATen 行为一致（ATen 也拒绝 int dtype 的 `erfinv_`），单独核对，不能套用 out-of-place 的修复。

## fp8 cast 语义

- **e4m3（float8_e4m3fn）无 inf**：过大的值 cast 到 e4m3 会得到 NaN，不是 inf。
- **e5m2（float8_e5m2）有 inf**：过大的值 cast 到 e5m2 会得到 inf，不是 NaN。
- **Triton cast 饱和**：Triton 的 fp8 cast 饱和到 fp8 max（e4m3=448，e5m2=57344），不是产生 inf。这会导致 kernel 输出与 ATen 参考 cast 不一致。
- **零值陷阱**：lgamma(1)=lgamma(2)=0 精确；kernel 用 shifted Stirling series 返回 ~-2.4e-7，round-trip 到 e4m3 是 -0.0，参考 cast 是 +0.0，字节级比较失败。测例须避开这些精确零点。
- **极点陷阱**：digamma(0)=-inf、erfinv(±1)=±inf。fp8 测例应避开极点邻域（如 digamma 用 (1.0, 8.0)，erfinv 用 (-0.875, 0.875)）。

## 字节级比较

- ATen 缺少 fp8 kernel 时，参考侧用 fp32 upcast 后 round-trip 回 fp8，再按 `view(torch.uint8)` 做字节级相等断言。
- 字节级比较对 -0.0 vs +0.0 敏感。测例范围应避开符号位翻转的边界值。

## 测试网格

- BYTE_DTYPES = [torch.int8, torch.uint8]
- FP8_DTYPES = [torch.float8_e4m3fn, torch.float8_e5m2]（有 arch 门禁：NVIDIA 需 sm89+）
- POINTWISE_SHAPES 是共享 shape 网格；补测例时直接复用，仅扩 dtype 轴。
