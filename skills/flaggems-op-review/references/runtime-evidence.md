# 运行验证与公平测速

这是审查/验证指南，不是自动执行脚本。只运行当前任务已要求的验证；已有日志先核对是否适用，避免无变化重测。

## 版本、环境和执行路径

记录代码 revision，未提交产物记录相关源码、测试、依赖/配置的 checksum；仅记录 HEAD 不足以描述 dirty tree。日志记录对应内容、命令、参数、环境、设备、完成状态和退出码。运行期间被修改的工作树不能继续沿用原证据。

确认 Python/container、torch/Triton 版本、`flag_gems` 与 operator 实际 import 路径。工作站 CPU 测试不能写成 H20 结果；历史某个容器名不作为硬编码配置。

运行候选直接调用测试后，集成目标还需真实公开 API 的注册路径验证。sentinel/spy/poison probe 只在隔离进程中临时执行，每种 key/配置用新进程并设界限，防止污染后续测试或进入无限递归；不把 probe 改动写入正式实现。命中证据与完整数值正确性缺一不可。

CPU-reference/full 等阶段按当前仓库脚本确定，不假定所有仓库都支持相同参数。每阶段独立保存完整日志与原命令退出码，不能用最后的 cat/tee 成功掩盖测试失败。超时/断线/缺完成状态留为 pending 或环境问题，不算通过。

## 计时与覆盖

- baseline 和 candidate 做等价工作：输入 dtype/shape、输出集合、forward/backward 范围、分配与重置策略、完成边界一致。
- 检查 harness resolver 或显式 callback，避免把参考实现测两次。
- 计时模式以当前 harness 实现和验收依据为准；仅看 `kernel`/`operator` 标签不证明具体包含哪些开销。纯 host 工作使用能测到它的计时，不能以 GPU 空区间的比值证明 host 加速。
- 异步、side-stream 工作必须计入适当的完成边界；mutating benchmark 按既定 reset 策略从等价初始状态开始。
- 首次编译、autotune、预热与稳态测量按约定处理并披露；不能只排除一侧应计入的成本。
- 性能测试期间一张 GPU 由一个 benchmark 任务独占，包含 baseline 与 candidate 测量；不要同卡混跑其他精度或性能任务。沿用平台分配，环境变量本身不是锁。多卡可各自独占，但仍检查 CPU、功耗和温度等共享干扰；纯 host/端到端测试尤需注意 CPU 负载。

## 性能结论

保存各 overload/case 的 shape、dtype、单位、baseline/candidate latency 和 speedup。要求计时有效、有限且正；speedup = baseline / candidate。

区分同一 case 的多次测量统计与跨 case 聚合。算术平均和几何平均按验收规则采用，不选能通过的一种。阈值 0.8、kernel 模式、geo_mean 是原包某批次口径，只有明确适用于当前任务时才能采用。

准确性是独立条件，任何实际精度/合同错误都不能靠性能达标覆盖。准确性不通过时先诊断；诊断性能数据不能作为通过证据。没有验收规则或包内基准时可以保留参考测试和诊断测量，但注明最终验收 pending，不杜撰“与原包一致”。

required cases 不齐、日志截断、无效数字、统计表与原始数据矛盾或版本不匹配，均不能形成性能通过结论。CI benchmark 返回码 0 只说明执行完成，不自动证明数值达到用户阈值。
