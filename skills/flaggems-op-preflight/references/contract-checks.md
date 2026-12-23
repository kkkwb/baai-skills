# 语义与覆盖检查

按算子特性选用。每条约束记录实际来源；ATen/PyTorch 版本、仓库代码和用户契约可能不同，冲突需显式解决。

## 输入和输出

- 精确 overload / signature、默认值、位置/关键字参数、返回结构、多个输出。
- 支持的 dtype、promotion/accumulation、device、layout、rank、广播与非连续 stride。
- 空张量、标量、size-1、非连续、storage offset、相关稀疏/量化属性。只要求语义允许的输入。
- 数值域、零/符号变化、NaN/Inf、端点、溢出、舍入与归约精度；容差按参考和仓库规则确定。
- 非唯一结果使用契约允许的不变量或重构比较；例如不能机械要求数学上等价的表示逐元素一致。
- 异常类别和拒绝条件一致；跨构建不要把捕获到的一整句错误消息自动视为稳定 API。

## 修改与存储

| 类型 | 需明确的行为 |
|---|---|
| inplace | 输入实际值变化、返回身份、输入别名影响 |
| out | 写入内容、返回身份、允许的 resize/casting/device/stride 行为 |
| view | 与输入的共享关系、shape/stride/offset、写入传播 |
| copy | 需要的存储独立性、值、layout 和相关属性 |
| metadata | 返回类型与值、各 layout 公式适用条件，不凭名称猜公式 |

别名验证不能仅用 `data_ptr` 相等：带 offset 的视图可共享存储却有不同指针，空张量的指针也可能缺乏区分力。按契约组合存储、offset/stride 和写入传播检查。

参考和候选不得互相污染。inplace/out 使用独立初始数据；需要保持一组视图关系时，先转换参考基张量，再从它派生参考视图，不能逐个转换破坏共享关系。

## 注册和调用链

- 查询当前 schema、仓库注册机制及已有 key 处理方式；具体 key 必须按当前构建和调用形式验证。
- Python 直接入口测试和启用仓库注册后的调用分别规划。前者证明函数行为，后者证明实际 API 到达候选。
- 稀疏 COO、压缩稀疏、量化、factory、out overload 分别确认，不把某次成功的 key 固化为通用答案。
- 注册实现中再次调用同名 Tensor 方法、ATen op 或描述符可能重入自身；改了调用语法不等于绕过 dispatcher。
- `torch._C` 等内部 API 不是通用安全旁路。验证其语义、版本适用性和调用路径。
- 多算子包记录依赖边；逐个安全不代表共同注册后无环。需要组合验证的任务在交接中列明。

## 目标仓库适配

FlagGems-Experimental 通用算子的候选检查位置：

- `src/flag_gems/ops/<op>.py`
- `src/flag_gems/ops/__init__.py`、`src/flag_gems/__init__.py`
- `tests/test_<op>.py`、`benchmark/test_<op>.py`
- `conf/operators.yaml`，以及实际需要的 aliases/autotune 配置

这是查找起点，不是固定必改七个文件的要求。已有算子、其他分支或后端可能布局不同。依据当前 checker、同类代码和用户目标制定列表，不照抄某个历史 PR 的文件数量、标签版本或设备专属 API。

生成来源标记必须真实；通用路径的 backend-neutral API、设备 guard、decorator、排序和格式按当前仓库要求执行。
