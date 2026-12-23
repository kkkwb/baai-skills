# 修复约束

kernel 与测例修复的边界。全部是约束，不是建议。

## Kernel 修复边界

- **最小修复**：只改审查确认的缺陷点，不顺手重构、不扩 scope、不替换实现路径（除非方案里写了）。
- **promotion 改动**：DEFAULT → INT_TO_FLOAT 是 kernel 级语义变更，必须有 ATen native_functions.yaml 证据或本会话实测证明 ATen 就是这个语义。
- **删 assert 前先核 ATen**：assert 若与 ATen 行为一致（如 fp16/bf16/fp8 的 NotImplementedError），保留；若是仓库自加的过度限制，删。
- **不动 in-place 变体**：`special_erfinv_` 等写回原 tensor，dtype 必然保留——这类与 ATen 行为一致，单独核对，不能套用 out-of-place 修复。
- **kernel 内 dtype 分支**用编译期判断（`if x.dtype.is_int():`），不引入运行时分支。

## 测例修复边界

- **直接复用现有测例**，仅换 dtype 轴；不重复造 shape 网格。
- **不重复造 helper**：`_tile_values`、`init_seed` 等已有 helper 直接用；新 helper 仅在现有 helper 不满足时加。
- **fp8 测例按先例**：ATen 缺 fp8 kernel 时，参考侧 fp32 upcast 后 round-trip，`view(torch.uint8)` 字节级断言；不另造 comparison 机制。
- **输入域收窄要有依据**：避开极点/符号翻转点时，docstring 写明排除原因；不能因为"这样能过"就收窄。
- **不删必测项**：OOM、慢、失败不是删 case 的理由；按 [dtype-pitfalls.md](dtype-pitfalls.md) 重新设计输入域，而不是绕过。

## 授权与夹带

- 修复严格限于方案里写的内容；方案外的发现记为 open issue，不顺手修。
- 已授权修复不包含降低正确性、删必测 case 或挑选更有利的性能口径。
- 方案要能被"已验证"检验：每条方案对应一个可跑的验证项。
