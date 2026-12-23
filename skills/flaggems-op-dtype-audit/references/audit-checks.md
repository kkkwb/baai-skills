# 审查清单

按当前任务范围应用。历史 PR 经验不能代替当前 checkout 和精确 operator contract。

## 实现（kernel）审查

- 检查每个 included overload 的签名、返回类型/结构、默认值、dtype/device/layout 约束，不能凭名称推断同类算子语义。
- 核对索引、mask、stride、offset、越界、空输入、标量、尾块及相关数值域。容差、upcast、accumulation/reduction 依据准确性规则，而非"这样能过"。
- 每个实际分支和有意义的输出均受检查；非唯一数学结果按允许的不变量验证。
- out/inplace 检查真实写入值与要求的返回身份；view/copy 检查值、共享/独立、shape/stride/offset 和写入传播。
- `data_ptr` 不是别名关系的唯一判据：offset view 可能不同指针，空张量指针可能不具区分力。
- 检查真实产出结果的数据流。无用 kernel、side-stream 隐藏工作、用 native 完成全部计算却声称 Triton 加速，均需给出准确归因。
- 纯 metadata/view 可以没有 GPU kernel；是否接受由目标仓库与任务契约决定，不能为了形式添加空 kernel。
- stride-0 等"更快"的替代若改变可写性、别名或特殊 tensor 属性，是语义问题。披露差异和测速达标都不能代替契约一致；限定契约变更必须有明确范围和依据，不能推广为正常通过。
- 通用路径使用仓库支持的 backend-neutral API；设备 guard、autotune、decorator 按当前实现和规则判断，不设置统一 block/warp 模板。

## 测试与参考

- coverage matrix 覆盖 included overload、dtype 类、真实分支、相关边界；已有测试有效时无需为了 diff 好看重复加文件。
- 参数确实进入目标分支，不能只增加参数名。quick 模式不替代 full 必测覆盖；OOM 不能通过减少规定 shape/dtype/case 伪装解决。
- PyTorch/ATen 参考遵循精确合同。注册替换后 reference 可能也进入候选：隔离 native reference 与 candidate，确认 oracle 独立。
- inplace/out 的两侧输入在调用前独立构造，检查 helper 是否真的复制。测试不能只验证返回身份。
- CPU reference 的相关视图从转换后的基张量派生，不逐个转换切断关系。仓库若要求 `--ref=cpu --quick`，单独保留这阶段的结果。
- 异常测试断言真实异常、拒绝条件及必要语义信息，不使用永远为真的 generator 断言，不把某个构建的整句报错普遍硬编码。
- 日志里有实际执行用例，缺必测项、全 skipped 或仅 reference 成功均不能算候选精度通过。

## 注册和集成（仅集成目标适用）

- 真实 schema、导出、注册、YAML、marker/alias 对应所有 included overload；不重复注册，不凭 schema 存在扩展范围。
- 候选入口直接调用的正确性与 dispatcher 可达性分别证明。稀疏/量化/factory/out 各自检查目标 key。
- 查看调用图：实现内调用同名方法、ATen op、Tensor 描述符可能重入。内部 API 也要验证，不能凭 `torch._C` 前缀认定安全。
- 相互依赖的多算子共同注册后做环与行为检查；单独测试的成功不能覆盖组合图改变。
- 核对当前 CI checker、模板、格式配置。license/header/generation marker 必须完整真实，debug 残留与正常测试输出分清。
- 在现有同类测试/benchmark 结构内覆盖多个 shape/branch；遵循当前每 overload 的入口约定，不照抄历史额外入口或固定文件数。
- formatter/checker 可能改文件或导入 GPU 库。review 先检查其行为；无只读模式时用独立快照运行并记录实际范围，不改用户工作树。

缺少研究报告里的 F001–F015 外部 checker 不构成新阻塞，不伪造运行结果，也不安装评论爬虫或统计分析工具。
