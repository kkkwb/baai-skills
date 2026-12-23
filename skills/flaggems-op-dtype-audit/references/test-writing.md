# 测例写法

低精度 dtype 测例的固定写法。直接复用现有测例结构，仅扩 dtype 轴；不重复造 shape 网格，不新造 helper（除非现有 helper 不满足）。

## 命名与 marker

| 测例类型 | 函数名 | marker |
|---|---|---|
| out-of-place int8/uint8 | `test_<op>_small_int` | `@pytest.mark.<op>` |
| out-variant int8/uint8 | `test_<op>_out_small_int` | `@pytest.mark.<op>_out` |
| in-place int8/uint8 | `test_<op>__small_int` | `@pytest.mark.<op>_` |
| fp8 out-of-place | `test_<op>_float8` | `@pytest.mark.<op>` |

marker 沿用该 op 现有测试文件中已注册的 marker 名；不新造 marker。

## parametrize 网格

- int8/uint8：`@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)` × `@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)`
- fp8：不加 shape 参数（固定 (32, 17)），`@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)`

## 测例结构模板（int8/uint8）

```python
@pytest.mark.<op>
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_<op>_small_int(shape, dtype):
    """int8/uint8 inputs promote to float32 (ATen INT_TO_FLOAT promotion)."""
    utils.init_seed(0)
    inp = torch.randint(<lo>, <hi>, shape, dtype=torch.int32, device=flag_gems.device).to(dtype)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.<op>(ref_inp)
    res_out = flag_gems.<op>(inp)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32)
```

要点：
- `utils.init_seed(0)` 固定种子
- 输入用 `dtype=torch.int32` 生成后 `.to(dtype)`，避免 randint 直接产 int8 的平台差异
- 显式断言输出 dtype（这是 promotion 修复的回归锚点）
- 极点值用 `_tile_values` helper 平铺到 shape（见 test_special_erfinv.py）

## fp8 测例模板

```python
@pytest.mark.<op>
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 accuracy coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_<op>_float8(dtype):
    """ATen <op> is not implemented for float8; verify the uint8 byte pattern."""
    utils.init_seed(0)
    inp = (
        torch.empty(32, 17, dtype=torch.float32, device=flag_gems.device)
        .uniform_(<lo>, <hi>)
        .to(dtype)
    )

    res_out = flag_gems.<op>(inp)

    assert res_out.dtype == dtype
    ref_inp = utils.to_reference(inp)
    ref_out = torch.<op>(ref_inp.float()).to(dtype)
    utils.gems_assert_equal(res_out.view(torch.uint8), ref_out.view(torch.uint8))
```

要点：
- 参考侧 fp32 upcast 后 round-trip 回 fp8，再 `view(torch.uint8)` 字节级相等
- 范围避开极点与符号翻转点（见 [dtype-pitfalls.md](dtype-pitfalls.md)）
- docstring 写明输入域限制及排除原因

## ATen 缺 kernel 时的测例形态

ATen 无对应 dtype kernel 时，diff 不成立。改断言 FlagGems 的文档化行为，不硬造参考：

- in-place：`assert res_out is act_x`、dtype 保留、已知精确值（erfinv(0)=0）
- 饱和/极点行为：按 fp8 cast 语义断言（e4m3 inf→NaN，e5m2 inf→inf）

## out / in-place 变体

- out 变体：`out_ref` 与 `out_act` 两侧 buffer 独立构造；promoted int 输入的 buffer dtype = float32
- in-place：断言返回身份（`res_out is act_x`），不只比数值
- CPU reference 相关视图从转换后的基张量派生，不逐个转换切断共享关系

## docstring 要求

每个新增测例的 docstring 必须回答：这个测例测什么 promotion/边界行为、输入域为何这样取、排除了哪些极点及原因。不写"test the op"这类空 docstring。

## 禁止

- 禁止 `git add -A` / `git add .`——只显式路径 stage
- 禁止用降低容差、收窄输入域之外的方式"修"失败 case
- 禁止为凑 diff 新建与现有测例重复的文件
