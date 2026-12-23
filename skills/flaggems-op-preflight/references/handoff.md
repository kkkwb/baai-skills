# 生成交接规格

只填真实资料，未知项明确写“待确认/待验证”。单算子可以一页，算子包逐算子填写并共享确实相同的条件。

```text
任务 / operator / included overloads:
需求与源码来源（相对路径及相关文件 checksum）:
目标仓库、revision、当前改动范围（没有则注明）:
现有实现与复用结论:

语义合同:
  签名、返回、输入限制:
  dtype/device/layout 与边界:
  mutation / alias / out / error 合同:
  参考实现与容差依据:

生成计划:
  新增或修改的文件、入口、分支:
  保留的逻辑、需要单独解决的算法问题:
  注册路径与潜在递归/组合依赖:

验证矩阵:
  overload | dtype 类 | 分支 | shape/layout/边界 | 断言 | 计划 test ID
  实际注册命中验证:
  组合注册验证（如适用）:
  仓库要求的测试阶段:

性能计划:
  baseline / case 集合 / timing mode / 计时边界:
  重复测量统计 / 跨 case 聚合 / 阈值 / 来源:
  需要的设备与资源隔离:

生成准备状态: ready / ready-with-gaps / blocked-input
未决项: 影响生成 / 影响集成 / 影响运行验证 / 仅影响最终验收
给生成 Agent 的任务描述:
```

交接描述要包含：实现范围、必须保持的契约、测试计划、禁止隐式改变的验收项及完成后的 review 请求。可以把报告直接交给现有生成 skill；不依赖固定生成工具。

`ready-with-gaps` 示例：已明确 `out` 值与身份契约，可生成实现和测试，但没有目标 H20 环境，runtime 与性能尚未验证。不能把缺少硬件错误地描述为算子设计失败。
