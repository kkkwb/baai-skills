# Spec 网格口径与生成器模板

五类型测例的定义、生成器写法和逐算子适配规则。生成器模板中的注释是实证依据，照抄时保留；参数化计数写进方案估算表。

## 类型 1：数值范围

五个区间全覆盖，两端点钉值（钉值 = 把 low/high 写进张量前 2 个元素，rand 不保证采样到端点）：

```python
VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),  # None = dtype max, resolved per dtype
    ("[min,0]", None, 0.0),
]
```

生成器（两侧线性映射 + 端点钉值 + 整型钳制）：

```python
def _make_input(dtype, shape, low, high):
    """Sample an operand in [low, high] with both ends pinned."""
    if dtype.is_floating_point:
        if high is None:
            high = float(torch.finfo(dtype).max)
        if low is None:
            low = float(torch.finfo(dtype).min)
        values = torch.rand(shape, dtype=torch.float32, device=flag_gems.device)
        # Two-sided linear map: values in [0, 0.5] cover [low, 0] and values
        # in [0.5, 1) cover [0, high], so no intermediate exceeds the larger
        # endpoint magnitude (a single low + values*(high-low) overflows fp32
        # when the range spans the full dtype, e.g. bf16 [min, max]).
        inp = torch.empty_like(values)
        lower = values < 0.5
        inp[lower] = low + values[lower] * 2 * (0.0 - low)
        inp[~lower] = (values[~lower] - 0.5) * 2 * high
        inp = inp.to(dtype)
        if inp.numel() > 1:
            edges = torch.tensor(
                [low, high], dtype=torch.float32, device=flag_gems.device
            ).to(dtype)
            inp.view(-1)[:2] = edges
        return inp
    if high is None:
        high = torch.iinfo(dtype).max
    if low is None:
        low = torch.iinfo(dtype).min
    info = torch.iinfo(dtype)
    low = max(int(low), int(info.min))
    high = min(int(high), int(info.max))
    low = min(low, high)  # degenerate range (e.g. uint8 [min, 0] -> [0, 0])
    high = min(high, torch.iinfo(torch.int64).max - 1)
    inp = torch.randint(low, high + 1, shape, dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    if inp.numel() > 1:
        edges = torch.tensor([low, high], dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        inp.view(-1)[:2] = edges
    return inp
```

退化区间（如 uint8 的 `[min,0]` 钳成 `[0,0]`）`torch.randint` 会拒绝 `hi == lo`：预钳制后若仍退化，用 `torch.full` 回退。

## 类型 2：shape

spec shape 集（0–5 维全覆盖）：

```python
# ()  (1,)  (256,)  (1024, 1024)  (20, 320, 15)  (16, 128, 64, 60)  (16, 7, 57, 32, 29)
```

适配规则：

- 算子对 shape 有硬限制时以限制为准，截取有依据（fliplr 要求 ≥2-d → 从 `(1024,1024)` 起用；flipud 要求 ≥1-d → 从 `(1,)` 起用）。截取依据写在方案的 shape 表里，来源是实现报错信息或源码 assert
- `()` 与 `(1,)` 是 0 维/退化维边界，必须保留——flat-offset kernel、scalar 提升、广播语义在这里最容易出偏差
- shape 值贴近模型真实使用（spec 给的值本身就是这个意图），不刻意构造花哨 shape

## 类型 3：dtype

候选集：int8、uint8、fp8_e4m3（`float8_e4m3fn`）、fp8_e5m2（`float8_e5m2`）、fp32、bf16、fp16、int32、int64。

- **实测决定**，不照抄清单：flag 侧与 ATen 侧逐个 probe。ATen 缺 kernel 的 dtype 是常态（如 fp8 无 fix/fmax/eq_scalar 参考路径），这不阻止测例存在，只决定参考策略
- 参考策略（按优先级）：
  1. ATen 有 kernel → `utils.to_reference(inp)` 直接比
  2. ATen 缺 kernel 但运算在 fp32 上与原 dtype 运算逐元素等价（如 fmax 是选择运算、fix 是截断）→ 参考走 fp32 upcast，两侧输出再 cast 回原 dtype 比较。注释里写明等价依据
  3. 运算非逐元素（如含 promotion/舍入路径）→ 该 dtype 的参考策略列为方案待定项，不硬套
- fp8 的 special-value payload 保持有限值：fp8 输出 cast 会把 ±inf 饱和到 dtype max（e5m2 → 57344），ATen 侧没有对应物可比

## 类型 4：广播

- 1 维与多维广播对：右操作数按 ATen 尾对齐规则对左操作数广播。spec shape 可用的对（示例，从 spec shape 派生）：

```python
BROADCAST_SHAPE_PAIRS = [
    ((1024, 1024), (1024, 1)),
    ((1024, 1024), (1, 1024)),
    ((1024, 1024), (1024,)),
    ((20, 320, 15), (20, 1, 15)),
    ((20, 320, 15), (320, 15)),
    ((20, 320, 15), (15,)),
    ((16, 128, 64, 60), (1, 128, 1, 60)),
    ((16, 128, 64, 60), (64, 60)),
    ((16, 7, 57, 32, 29), (1, 1, 57, 1, 29)),
    ((16, 7, 57, 32, 29), (32, 29)),
    ((16, 7, 57, 32, 29), (29,)),
]
```

- 数值范围 `[-1,1]`；dtype 从实测支持集选（覆盖 fp/bf16/int8/uint8/int32/int64/fp8）
- 广播语义有前置判断的算子（如 expand 系）核对合法 target 规则：prepend leading dims、stretch singleton dims、不能降秩、不能改非 singleton 维；ATen 尾对齐使 `(4,)->(3,4)` 合法。非法组合进错误路径族
- out 变体的广播：out 张量是广播后 shape，操作数保持各自 shape——分开测

## 类型 5：参数（标量入口）

| 参数类 | 覆盖 |
|---|---|
| bool | true / false |
| int | 正 / 负 / 0 + 边界（dtype 窗口外、`2**24` 上下、int64 极值） |
| float | 正 / 负 / 0.0 + 边界（含 nan、±inf、超过 dtype max 的值） |

- 标量入口先核对 wrapped-number 语义是否生效：`wrap_scalar_to_dtype(B, A.dtype)`（`src/flag_gems/utils/scalar_utils.py`）。窗口外语义差一个判例就是一个 kernel 缺陷——`int8 tensor(-1) == 255` 应为 True（255 先转 int8 = -1）；`fp16 tensor(2048) == 2049` 应为 True（浮点标量提升比较，不截断）
- 整型标量保持整型语义（大整数值不因 fp32 提升 r ound 丢精度）；浮点标量提升到浮点比较
- 数值范围 `[-1,1]`，shape/dtype 从 spec 选

## 追加族（有实证价值的补充）

每族覆盖一类真实缺陷面，不是凑数：

- **非连续布局**：slice/stride 视图输入（flat-offset kernel 必须先 materialize）与非连续 out（必须 copy back）。fp 与 int 各取一个 dtype
- **empty 与 0-dim**：`(0,)` 与 `torch.tensor(x)`——无元素可算时 shape 保持、0-dim 语义正确
- **特殊值**：nan / ±inf / ±0.0 payload（fp 类 dtype）；nan 断言用 `equal_nan=True`
- **错误路径**：非法 expand target、维度不足（fliplr 1-d 输入）→ `pytest.raises` 断言真实异常类别
- **NaN 注入网格**：随机 mask 把两操作数各自注入 NaN（约 20%），覆盖 "一边 NaN 取另一边、两边 NaN 留 NaN" 的完整语义

## case 数估算表格式

| 族 | 维度 | 计数 |
|---|---|---|
| range | 7 shapes × N dtypes × 5 ranges | 35×N |
| broadcast | 11 pairs × N dtypes | 11×N |
| special values | N dtypes × payload 组 | … |

核对：总数 ≥ 目标（如 500），且每族有独立断言意图。不足时先加有区分力的维度，不加重复区间。
