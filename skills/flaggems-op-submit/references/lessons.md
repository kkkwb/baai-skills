> **Scope note (2026-10-23).** This ledger predates the retirement of `flagos-ai/FlagGems-Experimental`.
> Entries that talk about the private repository, `infra-ci`, or vendor migration are **historical evidence**,
> not current policy. Current rules live in [main-repo-ci.md](main-repo-ci.md),
> [verification.md](verification.md) and the rest of this skill's
> references; where an old entry names `current-rules.md` or `workflow.md`, read the corresponding rule in
> those files instead. Performance and CI lessons still apply unchanged.

# 经验账本（append-only）

本文件是这个 Skill 的进化记录。规则文件（`current-rules.md`、`workflow.md`）是**当前应当怎么做**，
这里是**为什么这么定、曾经踩过什么**。两者冲突时以规则文件为准，并把规则更新写进对应条目。

## 追加方式

- 一条经验 = 一次真实事故/实测，必须有命令或输出做证据；没有证据的直觉不记。
- 用 `L-<三位序号>` 编号，写清：触发场景 / 教训 / 证据 / 已沉淀到哪条规则。
- 教训能落成机械检查或命令的，优先改 `current-rules.md` 或 `workflow.md`，这里只留指针。
- 推翻旧经验时不要删除旧条目，追加一条并标注 `supersedes: L-xxx`。
- 性能类经验要把**测量口径**（GPU、torch/triton 版本、do_bench 参数、上下文位置）一并记下，
  否则数字不可复现。

---

## 性能优化（`_foreach_*` 加速比，2026-10-20 起）

### L-001 用户给的验收数据可能根本没传进来
**场景**：任务描述里附了 144 行的"算子目录 + 加速比"表格，实际到达上下文时只剩占位符
`[Pasted text #1 +144 lines]`。
**教训**：不要把占位符当成"用户没给"，也不要反复追问。回到权威来源自己重建：PR 正文、
`benchmark` 的 `--record json` 输出、或直接实测。PR #5730 的正文按家族给出了
"in-place 1.35x / 函数式 0.57x / scalar 0.30x / ternary 0.21x / max·norm 0.02–0.47x /
.Tensor 0.09x" 的完整分解，足以当基线。
**证据**：`/tmp/pr5730_body.md` 的 Performance 段；本次语境中 `Pasted text #1` 无可解析内容。

### L-002 先确认基准在什么上下文里测，再谈优化
**场景**：直接测 `torch.ops.aten._foreach_sin` 得到 27µs，进 `use_gems()` 后同一行变成 106µs，
差点据此断言"上下文本身有 75µs 开销"。
**教训**：`benchmark/base.py::_measure_input` 的分工是：`latency_base` 在**上下文外**测
`self.torch_op`，`latency` 在 `with flag_gems.use_gems():` **内**测候选实现。所以两个数字本来
就来自不同上下文，不能横向比较"同一调用进上下文变慢"。要对比 gems 与 torch，必须在同一份
脚本里分别用"上下文内 gems / 上下文外 torch"。
**证据**：`benchmark/base.py:793-802`；`/data/foreach-opt/logs/base_unary.log` 的行格式。

### L-003 gems 延迟与张量大小无关 ⇒ 瓶颈在 host 侧
**场景**：pytest 基线里 `foreach_abs` 在 256²/512²/1024² 的 gems 延迟分别是 69.5/68.6/73.2µs
（fp16），而 torch 是 19.2/21.2/29.7µs。
**教训**：延迟对 size 不敏感就是固定开销。先用"改 size 看延迟曲线"把问题分成
CPU 固定成本 / GPU 带宽 / 算法缺陷三类，再决定改哪里。本次的比例是：CPU 下限 ~70µs
（决定 2/3 的验收行），GPU 带宽只影响 1024²，算法缺陷只在 max/norm/zero/.Tensor 上。
**证据**：`base_unary.log` 前 9 行；CPU 分项见下条。

### L-004 固定开销要拆到微操作级别再动手
**场景**：#5730 正文只说"per-call Python dispatch floor (~45–70µs)"，不足以指导改哪一行。
**教训**：按阶段计时（list 16、1024²、fp32）得到：`empty_like`×16 24.0µs、`torch.tensor(int64)`
4.3µs、pageable H2D 6.0µs、list 构建 3.6µs、`is_contiguous`×16 1.1µs、`data_ptr`×32 2.2µs、
triton 缓存后 launch 10.7µs，整条 `foreach_unary` 75µs。**最大单项是输出分配**，而不是选
block size 之类的 kernel 参数。
**证据**：`/data/foreach-opt/prof/prof_overhead.py` 的输出。

### L-005 测出来的是 max(CPU, GPU)，不是两者之和
**场景**：`_foreach_sin` gems 87.5µs，其中 CPU 约 70µs、GPU 约 50µs；improve 任一项到 50µs
并不会得到 20µs，只会得到 ~50µs。
**教训**：给优化定目标时要按 `max(cpu, gpu)` 估算，先分别测出 CPU 侧（launch 前的时间）与
GPU 侧（`do_bench` 单独跑 kernel 的时间）。只压 CPU 而 GPU 仍 50µs 时，收益会在 50µs 处封顶。
**证据**：`_foreach_sin` 87.5 vs `_foreach_sin_` 56.7（后者少了 16 次 `empty_like` + 回写）。

### L-006 单 CTA 串行归约是算法级缺陷，不是调参问题
**场景**：`_foreach_max` / `_foreach_norm` 实测 torch 37µs、gems 486µs（0.077x）。
`_max_kernel` / `_norm_kernel` 的 grid 是 `(NT,)`：每张量一个 program，内部
`for offset in tl.range(0, n_elements, BLOCK)` 串行 1024 次。16 张量只占 16 个 CTA（H20 78 SM）。
**教训**：多张量归约必须"分块并行 + 二阶段合并"，grid 要按 SM 数铺开，不能把"一次 launch"
误当成"并行"。
**证据**：`src/flag_gems/ops/_foreach_reduction.py:50-62,131-156`；实测数字见
`/data/foreach-opt/analysis/plan.md`。

### L-007 零拷贝广播 ≠ 不用 `.item()` 就完事
**场景**：`.Tensor` 重载为了避免 `.item()` 同步，把 0 维张量 `expand_as` 后送进需要
`is_contiguous` 的路径，结果 `_dense()` 把广播操作数物化成 16×4MB 副本，实测 190µs
（pytest 日志里更高）。
**教训**：正确做法是把"操作数是单个指针"做成 kernel 的一种模式（每 program 一次 uniform load，
用 `tl.constexpr` 切换），既不同步也不复制。
**证据**：`_foreach_binary.py:314-357` 的注释与实现；实测 190.5µs。

### L-008 复用 pinned 缓冲给异步 launch 会静默损坏数据
**场景**：#5730 试过把 meta 放在复用的 pinned 缓冲里直接交给 kernel，24 次调用中 21 次被后续
launch 覆盖。
**教训**：device 端 meta 必须每次新分配；CPU 侧缓冲可以复用，但要保证在 `copy_` 之前不被改写。
任何"为了省几微秒而复用 device 可见缓冲"的方案，先证明它不会与在途 launch 竞争，否则放弃。
**证据**：`src/flag_gems/utils/foreach.py` `_launch_group` 里记录该探测结果的注释。

### L-009 修复者不自验
**场景**：本类优化既改 host 派发又改 kernel，作者自己的 microbench 很容易只覆盖"改了的路径"，
漏掉 in-place 返回 `None`、`.out` 分解、广播提升、非连续回退。
**教训**：实现与验证分属不同 agent；验证方用独立脚本 + 仓库自带测试双重确认，并核对
"注册成功 ≠ kernel 被走到"。
**证据**：用户 2026-09-28 明确要求；本次按 P0/P1 主题拆 agent，另设测量/验证 agent。

### L-010 每次调用新建 `@triton.jit` 会把 launch 缓存全废掉
**场景**：144 个 `_foreach_*` 里最差的一个是 `foreach_pow_scalar_and_tensor`（H800 0.0349x，
比同族其它标量算子差 7 倍以上）。它的 kernel 与 `pow.Scalar` 完全相同，差异只在
`_foreach_pow_ScalarAndTensor` 把 `_rpow` 定义在函数体内。
**教训**：`@triton.jit` 必须定义在模块层。每次调用新建 `JITFunction` 会付出
`__init__` + `compute_cache_key` + 空 per-function 缓存三笔开销。实测单独构造一次 64.6µs；
整条调用 host 侧从 143µs 涨到 397µs（254µs 全是 host，GPU 被完全隐藏）。
**判据**：`awk` 扫描"缩进的 `@triton.jit`"即可机检——本仓库四个 `_foreach_*.py` 里只有这一处。
**证据**：`_foreach_binary.py:580-591`；`/data/foreach-opt/work/probe_pow_host.py`
（host_only vs host+sync 几乎相等 ⇒ host 瓶颈）、`probe_pow_prof.py`（cProfile 只在
ScalarAndTensor 路径出现 `jit.py:__init__/compute_cache_key/__hash__`）、`probe_jit_cost.py`。
**已沉淀到**：PERF-2 第 1 类（host 固定开销）的排查清单。

### L-011 换一台验收机不改排序，但会改"哪些不用修"
**场景**：H800 验收（144 算子）与我方 H20-3e 复测（81 个重叠算子）对比，Spearman ρ=0.978。
**教训**：在同架构 GPU 之间，**家族级排序可以直接外推**，不必等验收机就能排期。但**绝对值有系统
偏移，且偏移按家族不同**：in-place unary 在 H800 约 0.96、H20 只有 0.59；函数式 unary 反之
（0.34 vs 0.51）。所以"H20 上看着很差"不能直接等同于"验收会不达标"——`erfc_` H20 0.75 /
H800 1.19，`abs_` 0.53 / 0.91。结论：用 H20 做 A/B 判断**改动是否有效**，用 H800 数据判断
**要不要改这个算子**。
**证据**：`/data/foreach-opt/analysis/h800_targets.json` 与
`/data/foreach-opt/analysis/rows_partial.json` 的逐算子 join（脚本输出 spearman=0.978）。

### L-012 自建对比 harness 会悄悄改掉被测语义
**场景**：为了提速迭代，另写了一个 `harness/bench_compare.py`（固定 shape/dtype/list 长度、
同样 `do_bench(median)`），结果与 pytest 基线逐行对比 153 行：`.Tensor` 家族偏差 **+1300%**
（工具 0.289 vs pytest 0.021），`lgamma` 家族 +25~65%，14 行超出 ±20%。根因是工具把
".Tensor 操作数"实现成了同形张量，而验收传的是 0-dim 张量——**同一个算子名，语义不同**。
**教训**：自建工具只能用来拆 host/GPU 分段或做同版本 A/B，**不能用来报加速比**。
上线前必须与 pytest `--record json` 逐行校准，偏差 >20% 的行全部作废。
**判据**：`harness/parse_baselines.py` 输出的 `tool_vs_pytest` 段（`max |delta|`）。
**证据**：`/data/foreach-opt/analysis/baseline_summary.md` 的 "Tool vs pytest calibration" 表。
**已沉淀到**：PERF-1 校准门禁。

### L-013 独立验证脚本自己先要过"我在验谁"这一关
**场景**：为本批 `_foreach_*` 改动写了 `verify_semantics.py`（L-009 要求的独立验证器），
第一轮报 25 个失败。两个根因**都不在被测代码里**：
1. 用 `python -I` 启动以"隔离环境"，而 `-I` 会同时去掉 `PYTHONPATH` 和用户 site-packages
   ⇒ 实际加载的是镜像里预装的 `dist-packages/flag_gems`，**验的是未改动的版本**。
   若当时结果恰好是"通过"，就会得到一次彻底的假阳性。
2. `case()` 里 `build()` 被调用了两次（一次给 ATen 参考、一次给候选），两次都是
   `torch.rand` ⇒ 两边比的是**两份不同的随机数据**，于是出现大量"数值不一致"。
**教训**：
- 任何"把 worktree 放 PYTHONPATH 最前面"的方案，**禁止**搭配 `-I` / `-E` / `-S`。
- 验证器开头必须打印 `flag_gems.__file__`，并用 `EXPECT_SRC` 环境变量断言它落在目标 worktree
  下，否则 `exit 2`。这是"我在验谁"的自证，成本一行，收益是整场结论有效。
- 参考侧与候选侧必须共享**同一份输入**：构造一次，`clone()` 给参考侧。
- 判定要保留三态：真失败 / 已知差异（在未改动 master 上同样存在）/ 证据不足。
  已知差异必须**两侧都跑一遍并要求 KNOWN 集合完全一致**才算"非本改动引入"。
**证据**：`/data/foreach-opt/work/verify/verify_semantics.py` 顶部守卫；
`/data/foreach-opt/logs/verify_master_v2.log` 与 `verify_reduction_v2.log` 均为
`passed=31 failed=0 known=1`，且 KNOWN 项（`add.Tensor[0dim-cpu]`）两条链完全一致。
**已沉淀到**：VERIFY-1 的"验证器自证"要求。

### L-014 `git` 的 TLS 报错先查 DNS，不要先怀疑令牌
**场景**：`git fetch` / `ls-remote` 全部超时并报 `GnuTLS recv error (-110): The TLS connection
was non-properly terminated`，第一反应是 GitHub 令牌过期。
**实情**：容器内 DNS 把 `github.com` 解析到 `20.205.243.166`，该 IP 的 443 从本机不可路由
（探测超时）；同一时刻 `api.github.com`(20.205.243.168)、`codeload.github.com`、
`140.82.112.0/24` 段全部可达。**令牌问题不会呈现为 TLS 中断**——失效令牌是服务器正常返回
401/403，连接本身是通的。
**教训**：
- 报 `recv error (-110)` / `Connection reset` / 握手超时 ⇒ 先分层探测：DNS 解析结果 →
  `curl -sS -o /dev/null -w '%{http_code} %{time_connect} %{time_appconnect}'` 打目标 IP →
  再谈凭据。
- 本镜像的 git 只编进了 **gnutls** 后端（`git -c http.sslBackend=openssl` 不可用），不能靠换
  SSL 后端绕过。
- 修复手段是把可用 IP 钉进 `/etc/hosts`，**改之前先备份**（`/etc/hosts.bak-<日期>`），
  并在文件里写明原因和日期，否则下一个人会当成脏数据删掉。
- 换 IP 后必须复验：`git ls-remote origin refs/heads/master` 用 `timeout` 包裹并显式断言
  returncode，不能只看输出为空（ENV-2：fetch 失败会伪装成"分支内容为空"）。
**证据**：`/etc/hosts:19-20`（`20.27.177.113 github.com`）与备份 `/etc/hosts.bak-*`；
修复后 `git ls-remote origin refs/heads/master` → `860538c69bfb...` rc=0，
`code=200 connect=0.061s tls=0.159s`。
**已沉淀到**：ENV-2 的开工三查。

**补充（2026-10-20 15:13）：这个链路是间歇性的，不要一失败就改 `/etc/hosts`。**
同一分钟内对同一批 IP 连打两轮，结论会翻转：`20.27.177.113` 首轮 `rc=28 / code=000`
（连接都没建起来），一分钟后 `rc=0 code=200 bytes=572526`；`20.205.243.166` 拿到
`code=200` 且已传 529024 字节，但整体仍是 `rc=28`（传输被截断）。
所以：
- `curl rc=28` 且 `size_download` 已有几百 KB ⇒ 是传输被打断，不是 IP 不可路由；
  `connect=0.000s` 才是真的连不上。看 `connect` 和 `size_download`，不要只看 `http_code`。
- 判定顺序改为：**先重试 2-3 次、间隔约 1 分钟**；连续失败且 `connect` 恒为 0 才换 IP。
- 同一时刻 `git ls-remote ... master` 用 `timeout 45` 包裹可以成功（rc=0，
  `b5d988e5 refs/heads/master`），说明 git 通路的容忍度与浏览器式 `curl` 不同，别用 curl 的
  结论直接判定"git 不能用"。上一轮记录的 `ls-remote rc=143`（timeout 杀掉）也确实只是抖动。
- 由此推论：**推送前的"网络不可用"必须写成"本次未成功"，不能写成"环境不支持"**；
  每隔一段时间复测，不要在还来得及的时候就把 Git Data API 兜底方案当成既成结论。

### L-015 基准直接调 aten overload 包，"Python 会路由到别的重载"的直觉不适用
**场景**：`analysis/baseline_summary.json` 显示 `foreach_add_tensor` 是 torch 20.8µs /
gems 1004.2µs（0.021），144 行里最差的一族。P1 的报告据"基准传的是 0 维张量、PyTorch 会把
0 维路由到 `.Scalar`"断言 `_apply_tensor` 从未执行，把这条记成**证据不足**，于是排期里没有它的
优化项。
**实情**：`benchmark/test_foreach_ops.py:105-109` 的 `_torch_op()` 是
`getattr(torch.ops.aten, base_name)` 再 `getattr(op, overload)`，基准**直接调用
`aten._foreach_add.Tensor` overload 包**，根本不经过 `torch._foreach_add(...)` 便捷函数，
所以没有"路由到 `.Scalar`"这回事；gems 侧 `__init__.py:210` 也是精确 overload 注册。
1004µs 是 `.Tensor` 路径的真实耗时。
**教训**：
- 判断"某个 case 走到哪个 kernel"只能看**基准怎么构造调用**（`getattr(op, overload)`、
  `torch.ops.aten.X.Y` 还是 `torch.X`），不能用 PyTorch 便捷函数的语义去推。
- 反过来，**gems 注册的粒度**（精确 overload vs 整算子）决定拦截是否命中，两侧都要看。
- 一条"证据不足"如果影响排期，必须先把调用链接通再记，否则会把真正的最大缺口排除在计划外；
  这类结论要写清"依据是源码的哪一行"，不能只写直觉。
**证据**：`benchmark/test_foreach_ops.py:105-109`、`src/flag_gems/__init__.py:208-210`、
`ops/_foreach_binary.py:489-493`；`/data/foreach-opt/proposals/kunlunxin-borrow.md` §D。
**已沉淀到**：PERF-1 的"先确认 case 落到哪个入口"。

### L-016 host 侧 A/B 的对照组必须是"你要交付的那棵树"，不是 master
**场景**：cProfile 给出"meta 构建 ~23µs"，据此向三个 lane 下达"再压 10µs"。
实际 master 用 `torch.tensor(...).to(device)`（19.1µs），而 lane 所在的 base（e12dc4e3）
`_device_meta` 已经是 `frombuffer → empty + copy_(non_blocking)`（9.7–11.7µs）。
**这 10µs 在 base 上根本不存在**，三条 lane 都会被派去做无用功。
更糟的是同一次探针里我用 master 的慢实现当对照，得出"把 meta 换成 16 个 kernel 指针实参
快 4.9µs"；换成 base 的真实实现后**反转为慢 1.7µs**（参数缓冲 1→33 个指针，Triton launcher
打包成本超过省下的 H2D）。
**教训**：
- 剖析数字（cProfile / 分段计时）**属于某一棵树**。写进 proposal 前先确认那棵树是
  lane 真正要改的那棵；base 已经改过的项要重新测，不能沿用 master 的画像。
- 任何"改法 X 比现状快 Δ"的结论，对照组必须是 **base 自己的实现**，不能是 master、
  不能是"理论上应该更慢的那种写法"。Δ 的符号会翻转。
- **负面结果要留档**：`proposals/host-floor.md` 记了指针实参方案的完整数据与否决理由，
  否则下一轮有人会重新提一次。
- 一条改法被否决后要立刻回收"它本来要省的那部分预算"，重算天花板。本次回收后
  非 in-place 家族的地板从 0.58–0.61 下调到 0.45–0.49，主因链也随之收敛到只剩
  "输出分配"一条。
- **还有第三层**：树对了、对照组对了，还要**上下文对**。我的探针跑在 `use_gems()` 之外，
  `out.copy_(host)` 落到 ATen；基准的候选侧在 `use_gems()` 之内，同一个调用落到 gems 的
  `copy_`，实测 12.5 vs 8.9µs。于是我在文档里写下"meta 已无空间"，而实际上还有 3.6µs，
  是 B1 在上下文内测才发现的（L-002 的同一件事换了个面貌）。给 lane 当预算用的探针，
  必须把**被测那一段**放进 `use_gems()`；两侧的绝对值不可混用，差值可以。
**证据**：`/data/foreach-opt/work/coord/ptrargs_probe.py`（22.93 vs 24.67µs、全部 16 输出
逐一校验通过、指针 phi 编译耗时 0.97s）；`/data/foreach-opt/proposals/host-floor.md`；
`src/flag_gems/utils/foreach.py:781-799`（base 的 `_device_meta` docstring 自己记了
21.5 vs 13.1µs）。

### L-017 一把全局计时锁的排队成本，远大于跨 GPU 并发带来的误差；而行级噪声比锁大一个量级
**场景**：为了让加速比可复现，`bench.sh` 用一把全局 `flock` 串行化所有并行 lane 的测量。
15:30 的现场是：一个 16 分钟的 full pytest 持有唯一锁、其后 7 个作业排队，
而 `uptime` 显示 load average **2.26 / 240 核**、GPU 0-4 全部 **0%**。
被测负载是 host 绑定的（L-003），串行化几乎没有换来任何精度。
**做法**：写 `work/coord/concurrency_calib.py`——同一进程内分三相测同一负载
（静默 / 另起两个 do_bench 负载进程 / 停掉负载），负载就是基准自身的测量路径
（`triton.testing.do_bench(warmup=100ms, rep=50ms)`，放在 `use_gems()` **之内**）。
**结果**（1024² / 256²，单位 µs）：

| shape | 第一批 | +2 负载进程 | 停掉负载后 | contended vs control |
|---|---|---|---|---|
| 1024² | 83.93 | 82.64 | 82.31 | +0.4% |
| 256² | 68.45 | 67.08 | 67.01 | +0.1% |

跨 GPU 并发**测不出影响**；第一批比之后每一批慢 1.9–2.1%，停掉负载后依旧如此，
是进程内预热漂移而不是干扰。⇒ 改成**每 GPU 一把锁**（`gpu-lane.sh` → `gpu<N>.lock`），
全局锁只留给要对外报告的那一次最终确认。
**更重要的副产品**：同代码、同协议、相隔 37 分钟的两份 `--record json`
（`b2_base_run1.json` 14:47 与 `b2_broad_before.json` 15:24，均是未改动的 `wt-executor3`）
逐行配对 729 行：**中位 +0.3%（无系统偏移），单行最大 6.7%**，超过 5% 的行有 8 个。
**教训**：
- 单轮、单行的 `<7%` delta 是噪声，不得据此下结论或改实现；判据用家族中位数或至少两轮。
  这直接解释了为什么 C 的 diff 里 3 行"降"落在 `foreach_max`/`foreach_norm_scalar`
  （不属于 C 的文件）、B2 的 diff 里 8 行"降"全是 `foreach_copy`（latency 反而降了）。
- **speedup 是比值，分母是 lane 不控制的 torch 侧数字**（与 L-016 同族）。判"是否退化"
  只看 `latency` 的升降；speedup 降而 latency 也降的，一律归为基线漂移。
- 串行化不产生行级重现性：即使全程持锁，同代码单行仍有 6.7% 抖动。要让某个结论可信，
  花在"重复测量"上的时间比花在"排队等锁"上的时间回报高得多。
**证据**：`/data/foreach-opt/lane-results/concurrency_calib_nolock.json`；
`/data/foreach-opt/gpu-lane.sh`（含 `case 6|7) exit 97`）；`lane-results/lanes-ledger.md` 的
"并发标定"一节；`work/coord/cmp_records.py` 的两份对比输出。

### L-018 三态门禁要先自证"控制相能不能过门禁"
**场景**：L-017 的标定按 L-013 写了三态门禁：contended 中位数落在 `[alone_min, alone_max]`
内判阴性，否则阳性或证据不足。实测里控制相对照（停掉负载后重测）**自己也落在带外**
（−1.9%），于是 `alone` vs `alone2` 被同一个门禁判成"阳性 (keep the lock)"——
但两相之间什么都没变。
**教训**：
- 门禁只要有对照组，就必须**用对照组自己跑一遍门禁**。对照相自身不过，说明门禁量的是
  漂移（预热、页面首次触碰、频率爬升），不是处理效应；此时结论只能是"门禁失效，
  换成以同条件对照相为基准"，不能按"证据不足"直接放行或否决。
- 漂移常单调（第一批最慢），所以"先测 baseline、后测候选"的 A/B 会系统性偏袒候选。
  跨进程比（L-017 的 37 分钟两份文件）中位无偏，可放心用；**同一进程内分先后两段测
  两侧则不行**，必须交替或各起新进程。
**证据**：`concurrency_calib_nolock.json` 的 `verdict_alone_vs_alone2`（−1.9% / −2.1%，
两项均被门禁判为阳性，而两相条件相同）。


### L-019 验收 `latency` 是 offset 变换，不是时长的比率；`do_bench` 在 host-bound 区间有 40 µs 盲区
**场景**：`alloc_gap.py` 用 `triton.testing.do_bench` 测 `alloc_like_list` 得 **3.55 µs**，
据此得出"分配只占 6%、gap 不在分配"；同一个调用用 `perf_counter` 批测是 **23.38 µs**。
两个数不可能都对，而 `3.55` 恰好等于 `do_bench(lambda: None)` 的读数——这是仪器的地板，不是测量值。
**根因**：`benchmark/conftest.py:89` 默认 `BenchMode.KERNEL`，`benchmark/base.py::_time_callable`
走 `triton.testing.do_bench(...)`。该函数每次 `fn()` 之前先 `cache.zero_()` 清 **256 MiB** L2
（实测 **61.9 µs** GPU 时间），**再** `record(start_event)`。被测调用是 host-bound 时，host 在
GPU 仍在 zeroing 时就把 `end_event` 排进队列，两个 event 背靠背执行，区间塌到地板。
用校准过的纯 Python 忙循环量出的传递函数（GPU 0 / `wt-executor2`）：

| 真实 host H (µs) | 7.7 | 18.3 | 36.7 | 72.2 | 118.6 | 200.1 | 408.1 |
|---|---|---|---|---|---|---|---|
| do_bench 报数 (µs) | 3.6 | 3.5 | 3.5 | 23.5 | 61.0 | 135.8 | 374.1 |

真实算子上（`use_gems()` 内，16 张量，fp32）`wall − bench` 跨 5 个算子近乎常数：
**256² ≈ 32–34 µs，1024² ≈ 13–18 µs**，与运算无关；而 wall 本身对 unary 形状不敏感
（`abs` 分配 81.55 / 81.50 µs，`abs_` 就地 54.95 / 55.63 µs）。
**教训**：
- **`do_bench` 对 `H ≲ 40 µs` 的 host 调用没有分辨力**（一律 3.5 µs）。任何"分配 / redispatch /
  元数据整理要多少钱"的微探针都不能用它打分，更不能据此宣布某个开销"已经解决"。
  本战役里"分配已解决"的结论就是这样来的，必须撤回。
- 越过地板后斜率 ≈ 1：host 省 Δ µs，记录 latency 基本也省 Δ µs（B1 省掉 ~7.5 µs 分配，
  512² 记录 latency 51.2 → 45.1 µs，吻合）。但 speedup 是 `(wall_t − F) / (wall_g − F)`，
  同一个 Δ 在比值上被放大——**判优劣看 latency，不看 speedup**（与 L-017 同向）。
- 记录 latency **既不是 host 时间也不是 GPU 时间**，是 `max(floor, wall − F)` 的 offset 变换。
  "latency 与 shape 无关 / 相关"这类推论必须先过这一层再下。
- 探针口径要和基线同源：纯 host 成本用 `perf_counter`（批测、批外只 sync 一次），
  端到端口径用 `BenchMode.OPERATOR` 的 wall，两者都不要和 `do_bench` 混着比。
- 这条是 L-012 的仪器版本：L-012 说的是自建 harness 会改语义，这里说的是**官方 harness 的计时器
  对被测算子有系统性偏置**，两者都要在引用任何数字前先问"这个数是哪个时钟量的"。
**证据**：`/data/foreach-opt/work/coord/do_bench_transfer.py`（传递函数表、floor、
flush 大小与 61.9 µs）、`timing_offset.py`（wall vs bench vs 差值的五行表）、
`alloc_gap3.py`（同一 `alloc` 的 perf_counter 值为 23.38 µs）、`alloc_gap.py`（3.55 µs 的出处）；
`benchmark/conftest.py:89`、`benchmark/base.py::_time_callable`。

### L-020 一次 foreach 调用的 host 成本要按"固定开销"拆，别按"每个张量多少钱"估
**场景**：功能型 `_foreach_*` 的重写器行长期停在 0.28–0.45，此前用"整体减地板"
（`full − (alloc+launch)`）归因，只能得出"还有 16–22 µs 可省"，不知道省在哪。
逐级单独计时后（GPU 3 / `wt-snap-b` e12dc4e3，256²、fp32、N=16、`use_gems()`、就地 `_foreach_abs_`），
整次调用 **56.5 µs host** 的构成是：

| 环节 | µs | 说明 |
|---|---|---|
| ATen 派发进我们的 kernel | 8.4 | `aten_in − driver_in`，torch 自己也要付 |
| `foreach_unary` 的遍历体 | 14.4 | `driver_in − launch_in`，0.90 µs/张量 |
| `_launch_group` 中除 launch 外 | 21.7 | 见下 |
| · `_device_meta` | 13.0 | frombuffer 1.9 + `empty` 1.9 + `copy_` **8.2** |
| · `_pick_block` | 0.36 | |
| · ptr/numel 列表 + 拼接 | ~4.6 | |
| triton kernel launch | 10.3 | 见 L-021 |

遍历体里真正"每张量"的部分全加起来只有 **5.8 µs**（`dev_list` 1.08、`ptr_list` 1.13、
`numel_list` 1.22、`flat_list` 1.46、`dtype_list` 0.89），剩下 **8.6 µs** 是循环体本身
（`out_dtype_fn` 每次重算、`(t.device, dtype)` 元组键、dict get、两次 append、`results[i]`）。
**教训**：
- 归因要**逐级单测**，不要靠"总时间减已测部分"：减法的残差会同时吸收没测到的层和口径误差，
  本战役之前就是靠减法把 30 µs 的错误记在了分配头上。
- N=16 时"每张量 0.9 µs"的遍历体，收益**不在消除那 5 个列表推导**，而在给
  「同 device、同 dtype、全 flat、非就地」这个体检场景开一条不建 bucket、不建元组键的直通路径。
- 小规模 H2D **不是带宽问题**：48 个 int64 的 `copy_` 换成 pinned 源也不快——
  pageable 全路径 13.4 µs、每次新分配 pinned 16.7、预分配 pinned 源 11.0（其中 empty 占 1.9，
  即 copy 本身 9.1）、8 深 pinned 环 12.1（且正是注释里记录会损坏数据的复用写法）。
  **pin 这条路对元数据表是死路，别开 lane**；`_device_meta` 的下限就是 ~11 µs。
**证据**：`/data/foreach-opt/work/coord/launch_split.py`（逐级 host/gpu 表）、
`meta_split.py`（`_device_meta` 内部三项与五个列表推导的单价）、`pin_probe.py`（pin 四种写法）。

### L-021 triton 的 JIT 派发层本身要 3.87 µs/次；复用 `CompiledKernel` 可以绕过它
**场景**：`_launch_group` 里的 `kernel[grid](...)` 实测 **10.14 µs host**，
而同一次调用换成本文下面的缓存 runner 只要 **6.05 µs**，差 **3.87 µs** 全部是
`JITFunction.__getitem__` 的按次特化键计算与内核缓存查找，不是 GPU 启动开销。
**做法**（triton 3.6.0，`triton/compiler/compiler.py:495`）：

```python
ck  = k.warmup(meta, fn, nt, tl_dtype(in_dt), tl_dtype(out_dt), block, grid=grid)
run = ck[(grid[0], grid[1], 1)]     # runner 要展开后的三元组
run(meta, fn, nt, tl_dtype(in_dt), tl_dtype(out_dt), block)
```

**教训**：
- 传 `grid`（二元组）给 runner 会在 `runner` 内部报 `IndexError: tuple index out of range`。
- 缓存键必须含 `fn`、输入 dtype、输出 dtype、block 和 grid（`ck[...]` 把 grid 闭包进去了）；
  `nt` 已在 grid 里。
- `warmup` 收真实张量只为推类型，**缓存项不能持有建它时那次的 `meta` 张量**——
  缓存的是 runner 不是元数据，因此不触碰"禁止跨调用共用 device 端 meta 缓冲"那条硬约束。
- 这是 triton 私有 API，必须带降级回 `k[grid](...)` 的保护，并且**降级路径要有测试走到**，
  不能只写在注释里。
- 天花板认识要跟着改：之前算出"功能型 256² 上限 0.66–0.72"是在 launch 恒为 28–29 µs 的假设下，
  launch 本身能省 3.9 µs，上限也随之抬高。
**证据**：`/data/foreach-opt/work/coord/launch_probe2.py`（jit_fn 10.14 / ck_fn 6.05）、
`launch_split.py`（launch 10.26）、`triton/compiler/compiler.py:400/495`。

### L-022 子步骤单独计时会反号：候选改动必须在计时区"就地开关"验，不能只看孤立微基准
**场景**：B1 的 `97f15c7d` 把一个"批量输出分配"（`empty((N,)+shape)` 一次 + `unbind`）
放进共享层 `alloc_like_list`，作者用 `pytest --record` 自测是净提升（256² 0.373→0.445 等）。
另一 lane 在同一进程、同一 do_bench 设置下只把这条分配路径 monkeypatch 回逐张量
`empty_like`，得到：

| 树/配置 | 256² | 512² | 1024² |
|---|---|---|---|
| 批量分配（B1 版） | 61.6 | 62.4 | 78.0 µs |
| 逐张量分配（同树，仅此项改回） | 50.4 | 50.9 | 66.1 µs |
| 基线 `e12dc4e3` | 53.7 | 55.0 | 72.2 µs |
| in-place 对照（不分配） | ~17–19 µs，不变 | | |

即**批量分配每次功能型 unary 调用多花 11–12 µs**，去掉它之后这个提交才比基线好约 3 µs；
而把两种分配**单独**计时却是批量 20.6 µs 对逐张量 23.5 µs，**符号相反**。

**教训**：
- 一个子步骤在孤立微基准里的符号，**不保证**插入计时区后不变。分配的真实成本取决于
  "GPU 上还有在飞的 kernel"这一状态：上一轮输出的 block 仍被流引用，大块连续请求拿不到
  可复用块，于是多分配段或等待；逐张量小块从预热好的池里拿，开销不同。
  凡是"分配/拷贝/同步"类候选，只能在**真实调用路径里**定价。
- 定价方法固定为：**同一进程、同一棵树、只切换该项的 ON/OFF/OFF/ON 交替**，
  并配一条**不经过该子步骤的对照行**（这里是 in-place）判漂移。只有隔进程或隔树比较，
  会把漂移算进收益（参见 L-019 与"跨会话比较不可计入"）。
- 复合提交的净值不能用来归因。`97f15c7d` 同时含 launcher 复用（≈−3~5 µs）与批量分配
  （+11–12 µs），净值仍可能被自测仪器读成正收益。**一个机制一条提交**，否则评审时无法
  只撤回坏的那一半。
- 顺带一条语义偏差：一次调用内 N 个输出共享同一 storage（`empty((N,)+shape).unbind(0)`），
  而 aten 的 `_foreach_*` 返回的是彼此独立的张量。`out[0].untyped_storage().size()` 由
  `numel` 变成 `N*numel`，这是评审会问、而性能收益又不成立的地方。
**证据**：`/data/foreach-opt/lane-results/d_alloc_finding.md`（复现细节与 monkeypatch 原文）、
`b2_unary_outer.log`（另一 lane 对共享层 134 行改动的 unary A/B：552 行 0.8391→0.8037，
345 行回退）、`p2_B1_97f15c7d_alias.log`（同调用内输出共享 storage）。

### L-023 pytest --record 的"两片一树各一次"只有 ±2–4% 分辨率，且第一片系统性更快
**场景**：同一 552 行 unary 矩阵，两条树（基线 `wt-snap-b`、候选 `wt-executor3`），
正向跑一遍、反向再跑一遍，每次每树一个 shard：

| 顺序 | 先跑的树 | 后跑的树 |
|---|---|---|
| 正向 | snap-b **0.8391** | executor3 **0.8037** |
| 反向 | executor3 **0.8184** | snap-b **0.8006** |

**先跑的那片在两次都更高**。合并后：位置效应 **+3.3%**（0.8288 vs 0.8022），
树效应 +1.1%，而交互项在两次之间**变号**（正向 +0.0354、反向 −0.0178）。
同一棵树在不同位置能差 **4.6%**（snap-b 0.8391 / 0.8006）。
若只看正向那次，会理直气壮地得出"候选回退 4.2%"，反向就把它推翻。

**教训**：
- 两片、每树一次的比较，分辨率就是 **±2–4%**，只能看见大于它的效应。
  本轮最初的"候选回退 4.2%、345 行回退"正是落在这个量级里的噪声，**不可作为判据**。
- 设计固定为 **ABBA**：base/cand/cand/base，**每格 ≥3 rep**，跨格交替；
  报告**逐行符号计数**（改善/回退行数）为主、中位变化为辅；再配一条不经过被测代码的
  对照行（in-place）判漂移。
- 符号计数比中位 Δ 稳健得多：lane C 的 +4.5% 可信，是因为 765 行里 **736 行升、29 行降**，
  是符号模式而不是两个中位数相减；单纯"中位差 3–4%"不算结果。
- 第一片更快的成因（时钟/功耗状态、allocator 与 L2 预热）与树无关，所以顺序必须平衡，
  不能"反正每边都跑一次"。
- 同一文件里已记过跨会话比较不可计入（`a1_smoke_before.json`）；这条是同会话内的顺序偏差，
  两者合起来意味着：**任何 A/B 结论都必须能说出顺序设计和 rep 数。**
**证据**：`/data/foreach-opt/lane-results/b2_unary_ab.log`、`b2_unary_outer.log`、
`b2_unary_rev.log`、`b2_unary_rev_outer.log`（四片的 rows/before/after/ratio/regressed 行）。

### L-024 短行的 do_bench 记录会漂 7–14%；"效应比漂移大多少倍"才是判据
**场景**：同一会话、同一 GPU、四轮独立进程（base, cand, base, cand），复测一个 reduction 改动。
长行（256²，约 89 µs）的 base-vs-base 漂移中位 4.58%、最大 5.88%；
而**未改代码的短行 in-place 对照**在两轮 base 之间漂了 **7.4–13.7%**。

被测效应 −43~−45%，是漂移的 8–10 倍 → 结论成立，且不依赖平均。
同一次实验里，未改路径（512²/1024²）与完全未触碰的对照都显示 +1.1~+3.5% 的同向偏移，
**这个偏移就是漂移本身**，不是改动的作用。

**教训**：
- 报收益时写"效应 / 漂移"的**倍数**，而不是只写百分比。低于约 3 倍的效应在这个仪器上
  基本不可分辨，尤其短行（<50 µs 记录值）。
- **对照行必须选"完全不经过改动"的那条**（这里是 in-place `zero_`），它能同时给出
  方向与量级；只看改动的行无法区分漂移和效应。
- 无关路径的 +1~+4% 一律先假定为漂移，除非对照行显示机器是安静的。
- 独立验证要换新 worktree 并从 upstream 建分支，不要复用他人的 checkout；
  每轮打印 `IMPORT` 路径与被改文件的 sha256，才能证明"测的是哪棵树"。
- 自测的 base 侧若来自更早的会话，会系统性偏悲观/乐观（本例 92.6 vs 同会话 87.6–89.2，
  使自称 −47%）、**结论幅度**都要以同会话数据重述。
**证据**：`/data/foreach-opt/lane-results/v1_report.md`（四轮表、sha256、漂移表）、
`v1_parsed.json`（逐行 per_round / drift_base_pct / drift_cand_pct）。

### L-025 "测试通过"与"latency 改善"来自两个不同文件，不能混为一谈
**场景**：`tests/test_foreach_ops.py` 只有精度用例；`tests/test_foreach_unary.py` 没有 max 行。
`--record json` 产出 latency 行的入口在 **`benchmark/test_foreach_ops.py`**
（及 `benchmark/test_foreach_unary.py`）。有 lane 在报告里把两者当成同一件事。
**教训**：报告里把三类证据分栏列出，各自附命令与退出码：
①精度/单测（`tests/…`）；②latency 记录（`benchmark/… --record json`）；③拦截/注册证明
（`use_gems()` 上下文内的 dump）。审阅者按栏抽查，缺一栏就是"证据不足"而不是"通过"。
**证据**：`/data/foreach-opt/lane-results/v1_report.md` 的 Limits 第 2 条。

### L-026 用"字节完全相同的算子行"做位置对照，把顺序偏差从同一次运行里扣掉
**场景**：L-023 记录同一会话里先跑的 shard 系统性快 2–4.6%，但当时只能比较"顺序 A vs 顺序 B"，
无法知道**本次运行**里第二进程究竟慢多少。lane D 的做法：在同一组 `-k` 里留一个
**代码在两棵树间逐字节相同**的算子（`tan`），它的 cand/base 比值就是本次运行的位置惩罚，
把每个被测行的 cand/base 比值再除以它，得到 `adj`。

本次该对照测得第二进程慢 **1.00–1.19×**，扣掉之后 `round_` fp16 的真实收益是 −27%（raw 0.723 、
adj 0.728），而不是 raw 数字暗示的更多或更少。

**教训**：
- 只跑一个 shard／一棵树时，**必须**在同一次调用里塞一个未改动的算子行做位置对照；
  否则"这次比上次快"永远是位置与效应的混合。
- 对照行要与被测行**同文件、同 marker、同 dtype 集合、同 shape**，只是代码不变；
  跨文件或跨 `-k` 的对照会把选择效应混进来。
- 报告写三列：raw ratio、控制行 ratio、adj = raw/ctrl。评审时 adj 才是可引用的数字。
- 顺序设计仍要做（ABBA），两者互补：ABBA 平衡位置，控制行量化位置。
**证据**：`/data/foreach-opt/lane-results/d_report.md`（`ctrl`/`adj` 两列与说明）、
`d_abba_c1/b1/b2/c2.json`（同树两pass 差 2–4 µs，而 base 两 pass 差 ≈0.4 µs）。

### L-027 `tl.rsqrt` 与 `torch.rsqrt` 逐位相同；但 fp32 次正规下 `tl.sqrt` 会 FTZ
**场景**：本以为是 libdevice `__nv_rsqrtf`（近似、几个 ULP），故建议把快路径限制在 fp16/bf16。
实测**逐位相同**：`max_abs = max_rel = 0.000e+00`，1M/4M/16M 元素 × fp32/fp16/bf16，
外加 4096 点定向网格（1e-6 与 1.0 附近及精确值）。**不需要按 dtype 限制。**

但同一次探测发现既存差异：**fp32 `x < 2^-126` 时 `tl.sqrt` 返回 0.0（Triton fp32 FTZ）**，
于是 `1.0/tl.sqrt(x)` 给 inf，而 ATen 给出有限值。base 与 cand 行为一致，
故不是本次改动引入；测试样本区间 [0.1,0.9] 也不覆盖它。

**教训**：
- "某库函数是近似的"是**先验**，不是结论；先测再据此收缩实现范围（这次差点为了一个不存在的
  精度问题放弃 fp32）。
- 改 kernel body 时，顺带探测**次正规/极值**输入：Triton 的 FTZ 行为与 ATen 不同，
  这类差异是既存的，但必须写进注释与报告，否则日后 review 会把它算成新引入的回归。
- 记录"既有差异"要说明 base 侧同样如此，否则无法区分新引入与祖传。
**证据**：`/data/foreach-opt/lane-results/d_probe_accuracy.py`、`d_report.md` 的 accuracy 段、
`73efd65e` 中两条 body 的精度注释。

### L-028 快路径的门若写成"第三方对象 `is None`"，很可能**永假**——先证明它可达，再归因收益
**场景**：`97f15c7d` 用 `runtime.launch_enter_hook is None and runtime.launch_exit_hook is None`
判断"没装 hook 才走重放"。triton 3.6.0 里这两个是 `HookChain` **实例，永不为 `None`**
（实测 `is None: False`、`bool(h): True`、`calls: []`；该类既无 `__len__` 也无 `__bool__`）。
于是重放分支一次都没执行，`_LAUNCH_CACHE` 只写不读，而多条 A/B 却把 +16% 记在了它头上。
正确判据是 `not runtime.launch_enter_hook.calls and not runtime.launch_exit_hook.calls`。

**教训**：
- 写"快速路径的准入条件"时，**不要**用 `x is None` 表达"这个机制未启用"；用该机制自己暴露的
  **计数/长度**（`calls`、`len(...)`、`is_active()`）。装不上 hook 的库不会把属性设成 `None`，
  它们会塞一个空容器。
- **可达性要在真实运行里数命中**，而不是在探针里绕过门证明实现正确。探针证明的是"代码能跑"，
  不是"代码被跑到"；两者在这一轮里恰好相反（实现正确、门永假）。
- 净收益不能归因给没执行的分支。拆分提交后逐条 A/B，每条只对自己那份 diff 负责；
  归不出来就写 **[证据不足]**，别让 PR 正文把机制写错——净收益为真、机制为假是完全可以同时成立的。
- 同一提交里的多个机制会互相遮蔽：本轮 `97f15c7d` 的净收益实际来自已被作者删掉的批量分配，
  删掉后整棵树**没有任何已测证据**。拆分后的新 HEAD 必须重新测，旧数字不可继承。
**证据**：`/data/foreach-opt/lane-results/p2_B1_97f15c7d_diag.log`（`enter_hook: <HookChain …>`、
`log: []`、`cache after 2nd call: 1`）、`p2_abB1_compare.md`（55.14→47.54 µs）、
`wt-executor2` 上 `a87d388a`/`19767e09` 的 diff。

### L-029 `do_bench` 的 256 MiB flush 会把主机成本**遮住**：同一行会在"暴露/被遮"两态间跳
**场景**：P2 在同一棵树、同一进程外做 alloc ON/OFF 对照，同一行 `foreach_abs` bf16 256²
（list=16）gems 延迟一侧 45.7 µs、另一侧 **10.2 µs**；bf16 512² 却是 45.9 vs 49.3。
10 µs 低于任何可信的主机地板，说明这一行这次量到的是**纯 GPU 时间**：
`do_bench` 每次迭代前先 `zero_` 一个 256 MiB 缓冲，这段 GPU 时间足够让 CPU 跑到前面，
一旦主机调用整个被 flush 窗口遮住，事件间隔就退化为 kernel 时间；没被遮住时才暴露 ~50 µs。

**教训**：
- 比较**主机侧**改动（分配、元数据、派发）时，"同一 shape 的两次测量"可能分处两态，
  差值可达 4–6×，而且**方向随机**——这正是本轮 ON/OFF 得出 0.33×~2.3× 乱跳的原因。
- 判据：先看**同状态内**多个 rep/shape 是否一致（单调、量级稳定）；只对**两侧都稳定**的行下结论，
  被遮住的行记"未测到"，不是"无差异"。跨 shape 取中位数会把两态混进一个数。
- 想量主机成本，选**足够大**的 shape/数据集让主机必然暴露（本轮 1024²、N=16 稳定），
  或直接用 `perf_counter` 批测（同步在批外）而不是 `do_bench`。
- 与 L-019（地板 3.58 µs）合看：`do_bench` 的 latency 在"主机被遮"时逼近地板，
  在"主机暴露"时约等于主机成本，两类读数**不可混用**。
**证据**：`/data/foreach-opt/lane-results/p2_alloc_{on,off}_r1.json`（逐行 `gems_us`）、
`p2_alloc_cmp_r1.md`（0.33×~2.30× 的 per-op 比值）。

### L-030 比值表的**方向**必须逐列写明；`torch.tensor(..., device=cuda)` 比 `.to(cuda, non_blocking=True)` 更贵
**场景（两件事，同一次事故）**：lane E 的变体扫描有五个变体 × 四个算子。我用
`ratio = variant_latency / base2_latency` 出表，却在发给 E 的裁断里把 `fvtor` 的 "1.44" 读成
"快 1.44×"、把 `v123r` 的 "1.45" 读成 "慢"。整份裁断方向颠倒：我让 E **保留最差的变体
(v123r)，放弃唯一解决 256² 的 fusion**。E 用 raw ms 反驳（`norm_scalar` fp32 256²：
base2 0.0801/0.0761、v123r **0.1137**、fvtor **0.0538**），并用**字节完全相同的
`foreach_max` 对照**（五个变体里都是 0.049–0.052 ms）证明本轮没有漂移。

第二件事是 v123r 与 vtor 的唯一差异：把共享层构建 int64 元数据张量的写法从
`torch.tensor(vals, dtype=int64).to(dev, non_blocking=True)` 换成
`torch.tensor(vals, dtype=int64, device=dev)`。直觉上"直接建在设备上"应该更省一次拷贝，
实测**更贵**，且 in-situ 代价是 +36 µs(norm) / +41 µs(zero) 每次调用。独立探测
（`perf_counter` 批测、非 `do_bench`，见 L-029）：

```
n=32  current_pageable 10.125 us  direct_device 14.839 us  +4.714
n=48  current_pageable 10.707 us  direct_device 15.559 us  +4.852
n=64  current_pageable 11.539 us  direct_device 16.419 us  +4.880
       frombuffer+copy_  9.230 / 9.378 / 9.950   预分配 copy_  8.468 / 9.252 / 9.968
```

**教训**：
- **出比值表时，每一列都写"<1 = 谁快"**，并且表头写清分子分母。中介量（ratio）不是结论，
  **绝对值（ms）才是**；给别人的裁断至少附一列绝对值，让方向可被独立复核。
- 读别人（或自己上一轮）的表之前，先确认 ratio 的方向与基数，再看数字；"1.44 是好是坏"
  这个歧义一旦被默认为真，后面的推理全部作废，而且**看起来完全自洽**。
- 在自己打印的表里，**把最大/最小值也带上**：本次两个方向都自洽，只有 raw ms 能一眼分胜负。
- `device=` 构造不是 `.to(non_blocking=True)` 的"优化版"。本 torch build 里后者走更便宜的
  staged 路径；改这类写法**必须实测**，而且要在调用点内测（孤立 4.7 µs，in-situ 36 µs，
  差 8 倍，因为 in-situ 还和流串行）。
- 跨语言的性能"常识"（pin 更快、直接上设备更快、预分配更快）在本仓库已三次失效
  （L-020 的 `_device_meta` 封死、L-022 的批量分配、本条）。一律按 in-situ ON/OFF 定价。
**证据**：`/data/foreach-opt/lane-results/e/e_o{4,5,6}_p{1..6}_*.json`（三轮 × 五变体）、
`/data/foreach-opt/work/coord/meta_h2d_form.py` 及其输出、E 的 raw ms 反驳、
`tree-base2` 第 195/390/518 行的原始写法。

### L-031 `/tmp` 下的 stdlib 同名文件会让 `import torch` 直接崩，探针脚本必须单独建目录
**场景**：Nvidia 批次探针脚本放在 `/tmp/`。容器里已有一个 `/tmp/platform.py`（他人早前写的平台探测脚本），
脚本以 `python /tmp/probe.py` 方式运行时，sys.path[0]=`/tmp` 优先于 stdlib，`platform` 被这个文件顶替，
torch 初始化时报出与 `torch` 毫无关系的错误（属性缺失/循环导入形态），排查方向会被完全带偏。

**教训**：
- 探针/临时脚本一律放进**独有目录**（本轮改用 `/tmp/nvprobe-20261020/`），不要把代码直接丢进 `/tmp`，
  也不要 `cd /tmp` 后执行；执行时用绝对路径调用脚本。
- 脚本不读外部数据时用 `python -I` 可隔离当前目录；但**验证 FlagGems 的脚本禁止 `-I`**（会丢 `PYTHONPATH`，见 VERIFY-1）。
  两者的取舍：探针脚本用 `-I`，注册验证脚本用独立目录 + 打印 `flag_gems.__file__` 断言。
- 报错信息与 torch 无关时，先打印 `sys.path[:3]` 和 `platform.__file__`，30 秒能排掉这类"环境顶替"。
**证据**：`/tmp/platform.py` 的 mtime 早于本轮任务；迁移 `/tmp/nvprobe-20261020/` 后同一命令 rc=0。

### L-032 `check_operators_yaml.py --operators` 传错引号会"通过 0 个算子"，是假绿
**场景**：`--operators` 接受 JSON 列表。写成 `--operators ["_version"]` 时 shell 会剥掉双引号、
Python 侧解析失败或得到空清单，脚本仍然 **returncode 0**，输出里没有
`Checking required fields for 1 changed operator(s)`。直接看 rc 会当成 yaml 校验通过。

**教训**：
- 必须写成 `--operators '["_version"]'`（**外层单引号保住内层双引号**），并**断言 stdout 里的算子条数等于本批数目**，
  不能只看 rc。
- 本轮把"输出必须含 `Checking required fields for N changed operator(s)`，N=1"作为固定断言写进静态链脚本，
  5 个分支逐条命中；改之前 30 项检查里有 5 项是空跑。
**证据**：`/tmp/nvstatic-20261020/run_static2.sh` 及其 `v2/*.log`，5 份 yaml 日志均含 `for 1 changed operator(s)`。

### L-033 2 元组 `_FULL_CONFIG` 条目注册到设备 key，CPU 输入走不到实现——是预期，不是缺陷
**场景**：`("_nested_compute_contiguous_strides_offsets", fn)` 只给两个元素，注册落到后端设备 key。
该算子只接受尺寸矩阵、返回元数据，正常调用方（`torch.nested`）传的是 **CPU** 张量，
于是从 CPU 调用时永远走原生 kernel，探针记到 `hits: 0`，看起来像"注册没生效"。

**教训**：
- 先读 `op_registrar.py` 的元组契约（`(key, fn, condition, extra_keys)`，索引 2/3 的用途），
  确认这条 entry 落在哪个 key，再决定探针输入该放 CPU 还是 CUDA。
- 探针必须用**该算子文档化的设备输入**（本例 CUDA sizes 张量）才能证明"被走到"；同时把
  "CPU 输入 hits=0 且原生结果与之相同"作为**已知差异**写进测试和 PR 正文，而不是隐藏。
- 反过来也要防：`hits=0` 有三态——注册到错 key / key 正确但输入走了别的 key / 探针没在上下文内，缺一不可判。
**证据**：PR #7341 正文 Registration 段与 `tests/test__nested_compute_contiguous_strides_offsets.py` 的 dispatch 用例。

### L-034 静态检查必须用对的解释器与仓库自己的参数，否则日志会"看起来全红"
**场景**：`/data/envs/hisa/bin/python`（torch 2.11.0+cu130）**没装** isort/black/flake8，
`python -m isort` 报 `No module named isort`，15 项检查被判 rc=1；同时用默认 flake8 参数会与本仓库
`.pre-commit-config.yaml` 的 `--ignore=F405,E731,W503,E203,E701,E704 --max-line-length=120` 冲突，
即使装了也会刷出大量既有告警。第一版日志因此呈现 15/30 rc=0、15/30 rc=1 的假象。

**教训**：
- 工具类检查用系统解释器下的 `/usr/local/bin/{isort,black,flake8}`，只有 import/pytest 才用 hisa 的 python；
  一旦出现 `No module named X`，先换解释器再谈代码问题。
- flake8 参数从 `.pre-commit-config.yaml` 读，不要用默认值；本轮固定后 30/30 rc=0。
- **旧日志不能继承**：换了命令就跑一遍新的，并在账本里引用新日志路径（`/tmp/nvstatic-20261020/v2`）。
**证据**：`/tmp/nvstatic-20261020/run_static2.sh`、`v2/` 下 30 份日志全 rc=0。

### L-035 benchmark 加速比要从 "Gems Speedup" 列取，列号错就只会得到 "no numbers parsed"
**场景**：解析 benchmark 输出表时先用了 `(\d+\.\d+)x` 正则，匹配不到；改用列索引又取到 `p[4]`（错误列），
得到 "no numbers parsed"。实际是空格分列后 `p[3]` 才是 Gems Speedup，且只应统计首列为
`SUCCESS/FAILED/ERROR` 的行。

**教训**：
- 解析前先 `print` 一行原始输出确认列序，再写索引；对"没解析到"要当**失败**处理，不要静默输出 0 或 "none"。
- 只在行首为状态词的行上取样，避免表头/汇总行污染 geomean。
- 解析结果要与一次独立复算（如手算几何平均）对上再写进 PR。
**证据**：本轮 5 个算子 geomean 1.0025/1.0005/1.0023/1.0011/1.0013，修正解析后与修正前的数字逐条一致。

### L-036 `gh pr create` 需要 cwd 在 git 仓库内；shell 被重置会让建 PR 直接失败
**场景**：批量建 5 个 PR 时，前几条命令执行后 shell 的 cwd 被重置到 `/root/.claude`（非 git 仓库），
`gh pr create` 立刻报 `fatal: not a git repository ...`。gh 仍需要仓库上下文来推断 head。

**教训**：
- 每次 `gh pr create` 前显式 `cd <该算子的 worktree>`（或用 `-R` 加 `--head`），不要依赖上一条命令的 cwd。
- 失败后先看错误类别：`not a git repository` 是环境问题，不要当权限/网络问题重试令牌。
**证据**：首批 2 条失败记录与 `cd /data/lida/flagGems-cws/worktrees/nv-<op>` 后 5/5 成功（#7337–#7341）。

### L-037 稀疏构造器（`to_sparse_csc` 等）不要在 `use_gems()` 上下文里调用
**场景**：为探针准备 CSC 输入时在 `with flag_gems.use_gems():` 内调用 `to_sparse_csc`，
得到的张量在后续 `.ccol_indices()` 上行为异常（内部 metadata 被篡改形态）。
该现象在**当前 master 上同样复现**，即不是本批次改动引入。

**教训**：
- 输入构造与"被测调用"分离：**在上下文外**构造/克隆输入，再进 `with flag_gems.use_gems():` 只调用被测算子；
  这也是 VERIFY-1 "参考侧与候选侧共享同一份输入"的延伸。
- 看到异常先按"是否 master 同样复现"二分（KNOWN 集合两侧各跑一遍），不能直接归因给新实现。
**证据**：`ccol_indices` 探针在 master 与分支上各跑一次，现象一致；PR #7340 的测试均在上下文外构造输入。

### L-038 树→变体的归属只能按内容哈希确认，别用文件名后缀推断
**场景**：裁决 lane E 的 round 7 时，我看到目录里有 `fv17.py`（含 `device=device`）和
`fv17tor.py`，又看到账本里"fv17tor 的 meta 构造用了 `device=`"，于是推断"门限 1<<17 的那次
测量被 `device=` 回归污染了、无混淆版本从没测过"，准备让 E 再造一版重跑。
实际用 sha256 一对：

    tree-fv17tor/src/flag_gems/ops/_foreach_reduction.py  = 2e7e1df1dbdf… = variants/fv17to.py   （.to(non_blocking=True)）
    tree-fv17r / tree-fv8r / tree-fv123r                  = fv17.py / fv8.py / fv123.py          （device=）

即 "…tor" 后缀本来就是 `.to()` 写法，"…r" 是另一组变体；被测的 fv131 列**本来就没有污染**。

**教训**：
- 一个"变体名"要用于归因之前，先 `sha256sum <tree>/src/.../<file>.py` 与 `variants/*.py` 做映射表，
  打印 `tree → sha256 → 变体文件` 三元组；文件大小相同不代表内容相同（`fv17.py` 24378B 与
  `fv17to.py` 24350B 只差几十字节）。
- 名字里的后缀（`tor` / `r` / `8` / `17`）是**人写的标签**，不是证据；标签与内容一旦对不上，
  整列数字的归因都要重做。
- 一旦据此得出"某个配置从没被无混淆地测过"这种强结论，先花 30 秒做哈希映射再发指令——
  否则会让子代理去重跑已经存在的配置，并且把真实结论说反。
**证据**：映射表 14 棵树全部命中（见上）；round 7 的 fv131（131072 门限）= 54.0/80.0/79.8 µs，
与 fv65 的 57.0/85.3/85.1 直接可比，门限结论不变。这与 L-030（方向读反）是同一类错误的前一步：
**证据链的第一环（这份数字到底是哪份代码跑出来的）没有核对，后面的判断就整体不可信。**

### L-039 两个计时作业一经重叠，±5 µs 量级的 A/B 结论就不成立——必须全局串行
**场景**：集成树（A/D/E 三笔）对基线做快速 A/B，`-k "max or norm or zero"` 144 行。第一对
（r1）报出 **32 改善 / 110 回归 / 2 持平**，回归几乎全部集中在 `clamp_max*` / `maximum*`，
每行约 **+5 µs**，看起来像集成引入了真实的 host 回归。判前查进程，发现同时有 **3 个计时作业**：
一个持全局 `bench.lock` 的 unary ABBA、一个 `--warmup 100 --iter 50` 的作业、以及另一条 integ 作业；
GPU1 71 % / 67 °C、GPU2 42 %。等安静窗口跑第二对（r2）后：
**68 改善 / 3 回归 / 73 持平**，`clamp_max*` / `maximum*` 全部回到 **0.996–1.052**（多数 >1），
`foreach_clamp_max_scalar_` fp32 256² 从 29.23→34.82 变成 29.60→29.60 µs。
**同一棵树、同一个 `-k`，110 行 "回归" 完全消失。**

**教训**：
- 每 GPU 一把锁（`gpu3.lock` / `gpu4.lock`）**不构成串行化**：它只防止同卡撞车，不防止两个
  进程分别在不同卡上同时争 CPU/内存带宽。真正要串行的是**计时作业**，用一把全局 `bench.lock`
  （`flock -x -w 5400 /data/foreach-opt/bench.lock <cmd>`）包住每一个计时命令。
- **但事后校准（2026-10-20 15:30，`work/coord/concurrency_calib.py`）显示跨卡争用只有 +0.4 %**：
  GPU3 父作业 + GPU0/GPU2 两个 do_bench worker + GPU5 一个 pytest，1024² 83.93→82.64→82.31 µs、
  256² 68.45→67.08→67.01 µs，加 worker 的批次反而更快，起落是 run 内 warm-up 漂移。
  所以 r1 那 110 行更可能是**同一张卡上被两个作业时间片**（GPU1 71 % / 67 °C 正是这个特征），
  而不是 CPU 争用。真正的错误是**混用锁制**：`bench.sh` 只拿 `bench.lock`、`lane.sh` 什么都不拿，
  于是一个不持全局锁的作业可以落到别人正持锁使用的设备上。
- 因此现行纪律是：**一把锁制贯穿到底**。要并行就用 `gpu-lane.sh`（只拿 `gpuN.lock`，一卡一作业）；
  要"已知条件"的对外数字就用 `bench.sh`（只拿全局锁）。两者不要交叉混跑；用 `bench.sh` 时，
  同卡上不得再有 `lane.sh`（无锁）作业。
- 这些 foreach 算子在 256²–1024² 上是 **host 绑定**的（宿主墙 ~37–56 µs，见 L-020），所以设备
  时间片比 kernel 争用更容易污染数字；"不同 GPU 所以互不影响"在**跨卡**时基本成立，在**同卡**时不成立。
- 裁决前必须做**争用快照**：计时前后各一次 `ps -eo pid,args | grep "[p]ytest"`，并记下当时的
  GPU 占用（`nvidia-smi --query-gpu=index,utilization.gpu,temperature.gpu`），确认没有第二个作业
  在同一张卡上。报告里要写明"该轮在无争用下取得"，否则数字不能进表。
- 已在大批量数据上得出"某批行回归"的结论后，只要发现争用，**整对比值作废、在安静窗口重测**，
  不要用"多数行一致所以那几十行大概也是真的"来自我说服。这里 110/144 曾看起来非常"显著"。
**证据**：`integ_base_r1/integ_integ_r1`（32/110/2，clamp +5 µs）vs `integ_base_r2/integ_integ_r2`
（68/3/73，clamp 0.996–1.052）；r2 的同轮 torch 对照逐行 p10 0.998 / p50 1.001 / p90 1.005。
另见 L-023（两分片单跑只有 ±2–4% 分辨率）、L-029（do_bench flush 会掩盖 host 成本）。

### L-040 四格两两"互为镜像"是排除顺序解释的最强证据，比值只是辅助
**场景**：B1 的 ABBA 四格（base → new → new → base）跑完后，我按四种配对方式各算一遍符号计数：

| 配对 | 改善 | 回归 | gems 比值中位 |
|---|---:|---:|---:|
| 邻 a1→b1 | 266 | 1 | 1.480 |
| 邻 b2→a2 | 2 | 265 | 0.664 |
| 括号 a1→b2 | 267 | 0 | 1.470 |
| 括号 b1→a2 | 2 | 264 | 0.659 |

换上候选就 266/270 行变快，换回基线就 264–265/270 行变慢，而且减速的正是同一批行。
这说明效应**跟着树走、不跟时间窗走**；"机器越跑越快/越热"这类单调漂移不可能产生镜像。

**教训**：
- 四格跑完不要只报"合并后的比值"。**先算换回基线那一对**：如果换回基线没有把增益还回去，
  说明测的不是树而是时间；如果还回去了（符号镜像），顺序解释才真正被排除。
- 镜像检验和同轮对照（L-026）是**互补的两件事**：同轮对照判"两个窗口是否同环境"，
  镜像检验判"效应是否随树切换"。两者都过，才可以把结论写成"已确认"。
- 报告里同时给出逐行 p10/p50/p90 比值；B1 的是 1.334/1.495/1.534，区间窄 + delta 近常数
  ⇒ 机制是固定 host 墙下降而不是逐 dtype 的 kernel 变化。
**证据**：`b1_abba_{a1_base,b1_new,b2_new,a2_base}.json`（270 行，四格各 30 passed）；
合并后 gems 中位 55.984 → 37.144 µs（1.507×）、delta 中位 −18.61 µs、同轮 torch 0.9917（方向不利）
⇒ L-026 校正 ≈1.52×。见 `lanes-ledger.md`「B1 ABBA 四格收口」。

### L-041 把两格"取平均"会凭空造出回归：先逐格看，任一格落进另一态就记未测
**场景**：B1 的 ABBA 四格收口时，`foreach_sign` bf16 512² 被算出"新树慢 2.19 µs"。
复查原始四格才看清，这一行的两个基线格是 **a1 = 53.57 µs、a2 = 14.66 µs**，而两个候选格是
36.48 / 36.13。取平均得基线 34.11，于是"36.30 对 34.11"看起来像回归。14.66 µs 低于任何可信的
主机地板，它就是 L-029 说的**被 do_bench flush 遮住**的那一态；把它和暴露态的 53.57 求平均，
等于把两种物理量混进一个数。同一算子的另外 8 行（fp16/fp32 各三档、bf16 另两档）逐格都一致，
新/旧 = 0.65–0.75，即新树快 1.33–1.54×。

**教训**：
- **先打印 a1/a2/b1/b2 四列，再谈比值。** 只要某一格与它的配对格差到 1.5× 以上，这一行就是
  "未测到"，按 L-029 处理（记未测、换安静窗口或换大 shape 重测），不许并入中位数或平均值。
- 均值尤其危险：它同时**降低方差表象**和**放大单格异常**——两个不同物理量的平均看起来像
  一个正常读数，比单格异常更难被察觉。配对格不一致时，先问"它们是不是两次都在同一态"。
- 这条同样适用于"取两次里更快的那个"（best-of-N）：那是选态，不是降噪。
- 报回归比报改进更需要证据：改进口径出错只会低估自己的收益，回归口径出错会**否决一个正确的改动**。
  凡是"某行回归"的结论，必须能指出那一行的四格原始数字。
**证据**：`b1_abba_{a1_base,a2_base,b1_new,b2_new}.json` 的 `foreach_sign` bf16 512²；
9 行逐格表见 `lanes-ledger.md`「sign 虚假回归」；L-029 的遮断机制与判据。

---

## 迁移与 CI（2026-10-20 起）

### L-042 下划线算子的 marker 名由 CI 派生为**去掉前导下划线**，`setattr` 写出的原名选不中
**场景**：四个下划线算子的测试原本用 `setattr(pytest.mark, "_<op>", pytest.mark.__getattr__("<op>"))`
注入同名 marker，文件里写 `@pytest.mark._<op>`。`tools/test-op.sh` 按 #6359 约定把算子名去掉前导
下划线后再 `pytest -m <stripped>`，于是 marker 阶段**选择 0 个用例**；`check_operator_markers.py`
同样报这些算子无覆盖。本地 `pytest tests/test__<op>.py` 全绿，所以纯跑文件看不出问题。
**教训**：给下划线算子写测试，marker 一律用**去掉前导下划线**的名字（`@pytest.mark.<stripped>`），
不要用 `setattr` 制造原名 marker。本地必须用**派生后的 marker** 复跑一次
（`pytest tests/ -m <stripped>`），节点集合要与全文件运行一致；"文件跑绿"不等于"CI 会选中"。
**证据**：`nv/_nested_tensor_storage_offsets`、`nv/_shape_as_tensor`、`nv/_version`、
`nv/_nested_compute_contiguous_strides_offsets` 四个分支各一个仅改测试的修复提交，改用
`@pytest.mark.<stripped>` 并删除 `setattr` 与私有 API 导入后，本地以真实派生 marker 复跑节点集合
20/20、14/14、23/23、36/36。`ccol_indices` 无前导下划线，不受影响。
已沉淀：SKILL.md 第 5 步验证链、`nv66-progress.md` Round 1 明细。

### L-043 marker 阶段"0 选中"在 `test-op.sh` 里是**非零退出**，脚本注释说的"deselect 仍退出 0"不适用于该路径
**场景**：`pytest -m <marker>` 全部 deselect 时 pytest 返回 5（no tests collected），
`coverage run -m pytest` 原样传播 5，`FAIL_FAST=true` 下 `test-op.sh` 直接 exit 1。
脚本里"deselect 仍然退出 0"的注释来自另一条（带 `--deselect`/`-k` 的）路径，不能套用。
**教训**：marker lane 报红时先分辨是"真的失败"还是"一个都没选中"。后者看 pytest 汇总行的
`N deselected` 与 `0 passed`，修 marker 而不是修断言。**不要改 `tools/test-op.sh`**——它是共享
CI 脚本，改动属于范围外。
**证据**：四个分支修复前本地复现 exit 1 + `0 deselected/no tests ran`；修复后同命令节点集合与非
marker 运行一致。

### L-044 `unittest-required` 用 `needs` + `if: always()` 聚合，可选 lane 一红 required 必红
**场景**：`unittest-required` 依赖全部子作业且 `if: always()`，用 jq 统计"任何非 `success`/非
`skipped` 结果"为失败。因此 `python-op`（可选作业）一旦真的 `failure`，即使四个 required 的
直接子步骤都绿，`unittest-required` 也**注定**红，不存在"还有机会"的解读。
**教训**：可选作业 `SKIPPED` 不影响放行，但 `failure` 会顺着 `needs` 传染成 required 红。
看到 `python-op`/`cpp-op` 等失败时，按内容红处理（修内容），不要因为"它们是可选的"而等待。
**证据**：`unittest-required` 的 workflow 定义（`needs` 列表 + `always()` + jq 判定）；Round 1
排查 `preprocess CANCELLED` 时的推导。

### L-045 benchmark 侧的 `setattr(pytest.mark, "_<op>", …)` 残留对选择无害，但是私有 API 债务
**场景**：修复测试文件时发现 benchmark 侧还有同类 `setattr` 注入（用 `pytest.mark.__getattr__`）。
它不影响 marker 选择（benchmark 不按该 marker 过滤），但依赖 pytest 未公开的属性注入路径。
**教训**：清理时**只改必要文件**。测试侧必须改（影响选择），benchmark 侧的同类残留记成技术债，
不在迁移 PR 里顺手改，避免扩大改动面。
**证据**：Round 1 四个修复提交的 `--stat` 只有 `tests/test__<op>.py`。

### L-046 管道取退出码：`cmd | tail` 后面 `$?` 是 `tail` 的 0，门禁必须用 `PIPESTATUS[0]`
**场景**：用 `bash scripts/pr_gate.sh <PR> | tail -5` 看门禁结果，随后 `rc=$?` 拿到 0，
差点把 `pending`/`unknown` 记成通过。
**教训**：先 `out=$(bash scripts/pr_gate.sh <PR>); rc=$?` 再打印，或者用 `${PIPESTATUS[0]}`。
门禁的**退出码**是唯一判据，被截断的文本不构成证据。
**证据**：Round 1 五个 PR 逐个复核时改正；#7337/#7341 当时实为 rc=2（`missing required check(s):
unittest-required`），改正前被误读成 rc=0。

### L-047 本机 git 2.34.1 不支持 `merge-tree --write-tree`，它返回 129 而不是 128
**场景**：按规则跑 `git merge-tree --write-tree --name-only 32e4a4cf 0c3a69c6` 判冲突，
git 打印 usage 并返回 **129**（`--write-tree` 是 git 2.38 才加入的）。规则只写了 `rc=128`/fatal
算证据不足，没覆盖"参数不被支持"的分支，容易把非 0 当作"有冲突"或把 usage 输出误读成"没冲突"。
**教训**：
- 先跑**版本无关的捷径**：`git merge-base <base> <head>` 若**等于 base**，合入 head 是无操作，
  冲突构造上不可能 → 直接 `clear`。
- 需要三方模拟时先探测支持：rc 0 干净 / 1 真冲突 / **129 = 工具不支持 = `unknown`**，
  回退到老式 `merge-tree <mb> <base> <head>` + grep `<<<<<<<|=======|>>>>>>>|changed in both`，
  或 `GIT_INDEX_FILE=$(mktemp) git read-tree -m <base> <head> <base>` 后看 `ls-files -u`。
- 老式 `merge-tree` 的 rc 不可靠，**必须以冲突标记为准**；只读 tick 用 `git ls-remote` 固定 ref，
  不用 `git fetch`（fetch 会改远端跟踪 ref）。
**证据**：`git --version` = 2.34.1；`--write-tree` 返回 129 + usage；#7341 的
`merge-base == base == 32e4a4cf`，老式 merge-tree 703 行输出无冲突标记，判 `clear`。
已沉淀：`pr-monitoring.md` §3、`current-rules.md` MERGE-3 诊断命令。

### L-048 `pr_gate.sh --sha` 是字符串精确比较，给短 SHA 会得到**假红**
**场景**：为了"绑定期望 head"传 `--sha 165e2db6`（8 位），门禁直接打印
`GATE=red PR head (165e2db6...) != expected (165e2db6)` 并 `exit 1`。这看起来像 CI 红，实际是
参数不匹配——`scripts/pr_gate.sh:77` 就是 `[ "$HEAD_SHA" != "$EXPECT_SHA" ]`。
**教训**：`--sha` 必须给**完整 40 位**；不需要绑定时干脆不给这个参数。看到 `GATE=red` 先看它
后面跟的是不是 `PR head (...) != expected (...)`，是的话属工具误用，不是 CI 失败。
**证据**：`scripts/pr_gate.sh:77-80`；S1 实测 rc=1 + 该行输出，改为完整 SHA 后同一 PR 得 rc=2。
已沉淀：`pr-monitoring.md` §1。

## 性能测量补充（2026-10-20 晚）

### L-049 同一棵树、同一小时内，选中集不同会把 in-place 行的读数从 54 µs 改成 20 µs——选择集是状态变量，不是无关细节

**现象**（四份 `--record json`，`latency` 已 ×1000 转 µs，256²/512² 行）：

| 运行 | 选择集 | `test_perf_foreach_unary_`（in-place） | `test_perf_foreach_unary`（functional） |
|---|---|---:|---:|
| `b1_sign_rep_b1..b3` | `-k foreach_unary_` 仅 in-place | **54.45 / 54.27 / 54.38** | — |
| `b1_sign_rep_n1..n3` | 同上，候选树 | **35.39 / 34.06 / 34.82** | — |
| `b2_unary_abba_base_r3_s1` | 整个文件（62 项） | **20.14**（max 55.33） | 54.98 |
| `b2_unary_abba_base_r3_s4` | 整个文件 | **20.77**（max 55.36） | 55.65 |
| `b2_unary_abba_cand_r3_s2/s3` | 整个文件 | 23.17 / 21.76 | 58.23 / 56.61 |

同一棵基线树：单独选 in-place 读 54 µs，放在整个文件里读 20 µs，**差 2.7 倍**；
而 functional 行两种选择都稳在 55 µs。基线树两种选择下的候选树数字同向：35 → 22。

**关键附加事实（别把它读成内核回归）**：`b2_unary_abba` 的"候选"树是
`wt-executor3` = `e12dc4e3` + 未提交的 B2 `utils/foreach.py`。B2 只改
binary/ternary 的 scalar 解析与 metadata 复用，**unary 路径上与基线逐字节相同**。
所以那一对在 unary 层是 **A/A 对照**，得到的差（in-place 20.14 → 23.17 / 21.76，
最高 **+15%**；functional 54.98 → 58.23 / 56.61，最高 **+6%**）是整文件被遮态下
**"零改动"能读出的最大偏差**，不是内核变慢的证据。判读数前先跑 A/A，这条与
L-023（两片一树 ±2–4%）不矛盾：那是 host 层，这是被遮层，噪声大一个量级。

**判据与纪律**：
1. **A/B 的选择集必须与验收 harness 一致**（整文件 `pytest benchmark/test_foreach_unary.py`，
   不是 `-k`）。`-k` 得到的 54→35 不能和整文件的 20→22 放在同一张表里比较；
   反过来，整文件里 20→22 也不构成"没收益"的证据，因为 A/A 本身就有 ±15%。
2. 被遮态下量到的是 **GPU 侧时间 + launch 间隙**，host 归因（replay/redispatch/walk）
   在整文件里根本看不见。所以要证明 host 收益，必须用孤立选择集 + 直接 host 计时
   （B1 的 `b1_attrib.log`），这是**另一种实验**，不是同一张表的一列。
3. 结论必须分层：host 层收益（孤立选择集、`perf_counter`）与验收层收益（整文件四格
   + A/A 控制）分别给证据，不可互相替代，也不可互相换算。
4. 推论：**只看 host 成本会误判收益**。host 快 40% 在整文件口径下可能读出 0 或负值，
   而在验收机（quiet、可能暴露态）上又可能是真的 0.43→0.66。要判"验收会不会变好"，
   只能在与验收机同构的条件下测：整文件选择集 + 安静机器（`WRAP=bench`）。

### L-050 `other_timed_jobs=` 探针只数 `^python .*benchmark`，自定义计时脚本完全隐形

`final_ab.sh` 的 `contention()` 用
`ps -eo args | grep -c "^python .*benchmark"`。2026-10-20 17:00 实测同时有四个计时作业在跑：

- `python -m pytest benchmark/test_foreach_unary.py ...`（计到）
- `python -m pytest tests/test_foreach_ops.py -k pow tests/test_foreach_unary.py ...`（**没计到**，路径是 `tests/`）
- `python /data/foreach-opt/work/p2/p2_norm_ab.py ...`（**没计到**，不在 benchmark 目录）
- `flock -x bench.lock gpu-lane.sh 3 ...`（**没计到**，是 wrapper 不是 python）

所以 `other_timed_jobs=0` 不构成"机器安静"的证据，只能证明"没有别的 benchmark pytest"。
要判安静，改成数所有可能跑 GPU 计时的进程（`pytest`、`work/`、`.py` 且持有 `gpuN.lock`），
或者干脆只认 `WRAP=bench` 拿全局锁。锁的持有者清单也能反查：
`docker exec kernels60cws sh -c 'ps -eo args | grep -E "flock .*(bench|gpu)[0-9]*.lock"'`。

## PR 监控（2026-10-20 起）

### L-051 "要回复的那条评论"可能根本不存在；0 条评论是合法终态，不是待办

**现象**：按给定的场景去处理 #7339 的 reviewer 意见，实时查询三个端点全为空
（`issues/7339/comments` = 0、`pulls/7339/comments` = 0、`pulls/7339/reviews` = 0），
自然也没有 `event_id` 与 `version`。若照场景继续，只能凭空编一个事件再"回复"它。

**教训**：评论监测的第一步是**召回并落盘事件 id**，不是"准备回复"。没有 id 就没有回复的
对象，本轮结论写 `comments=none`（或 `provenance=unknown`），然后结束——这既不是失败，
也不是"已完成回复"。同理，账本/提示里描述的失败 run 也可能已被新 run 替代：
tick 判定只认本 tick 的实时查询（快照 → 现状的误读见 `pr-monitoring.md` §0）。
**"没观察到"不是"不存在"**：三态要分清——查到了且为空（阴性）、查到了有内容（阳性）、
查询本身失败/没查（证据不足）。

**证据**：S2 对 #7339 三个端点的计数全部为 0；同批对 #7337 的 `robust-checkout` 失败
run 也在实时 CI 里找不到对应 run。已沉淀：`pr-monitoring.md` §2"0 条评论是合法状态"。

### L-052 一条 review 里可能真假混杂：逐个断言判真伪，**被自己实验证伪的部分不执行**

**现象**：#7339 的评论含四条可核实断言，实测判定为 **A 真 / B 假 / C 假 / D 部分真**：

- **A 真**：`_version` 的注册确实在 `src/flag_gems/__init__.py:602`
  （`("_version", _version, None, ["CompositeImplicitAutograd"]),`），运行期在 `:2154`
  注册 `CUDA:` 与 `CompositeImplicitAutograd[alias]`。
- **B 假（"只注册在 CPU 路径 / sparse 走不到"）**：在
  `with flag_gems.use_gems(include=["_version"]):` 内用 live 属性探针（live 属性优先于
  `_FULL_CONFIG`，见 `_resolve_live_override`）经 `torch.ops.aten._version` 调用，
  **16/16 次命中**，覆盖 `torch.strided`、`sparse_coo`（plain / hybrid / 0-nnz）、
  `sparse_csr`、`sparse_csc`、`sparse_bsr`、`sparse_bsc`。
- **C 假（"`_version.py:41` 是另一个注册点"）**：那一行是 docstring 正文，不是注册调用。
- **D 部分真（唯一有真实价值的部分）**：`tests/test__version.py:217` 直接调实现，
  `:320` 才走 dispatch，**CSC/BSR/BSC 的 dispatch 路径在测试中无断言**——这是 CI 盲区型
  覆盖缺口，值得补测试。

**教训**：reviewer 的结论不能整条采纳或整条反驳。把它拆成**可独立证伪的断言**，逐条给
判定（真 / 假 / 部分真 / 证据不足），只对被证据支持的部分动手。**如果按 B 去补
`SparseCUDA` / `SparseCsr` 注册，就是给 native 没有对应 kernel 的 key 加重复注册，反而
制造死注册**——照指令执行了被证伪的结论，会把"配合 review"变成引入缺陷。

**证据**：S2 的 dispatch dump 与 live-probe 输出；`src/flag_gems/__init__.py:602`、`:2154`；
`src/flag_gems/ops/_version.py:41`（docstring）。已沉淀：`pr-monitoring.md` §2"核实配方"
与"照改被证伪的结论会引入新缺陷"。

### L-053 同机同名 worktree 是两个不同分支：引用本地证据前先断言"我在验哪棵树"

**现象**：`/data/lida/flagGems-cws/worktrees/_version` 是 `op/_version-h20` @ `0824a5fa`，
测试里仍是 `@pytest.mark._version`；`/data/lida/flagGems-cws/worktrees/nv-_version` 才是
PR 分支 @ `8e292a53`。两者文件名相同、路径只差一个前缀，`grep` 出来的内容却互相矛盾——
拿错一棵树，"本地已修好"和"本地仍有缺陷"可以同时被"证明"。

**教训**：任何本地证据在引用前必须做两项断言：`flag_gems.__file__` 落在目标 worktree 下、
`git -C <worktree> rev-parse HEAD` 等于要引用的 head SHA（与 VERIFY-1 的 L-013 同源，
那条管的是 `PYTHONPATH`，这条管的是**同名目录**）。断言失败就 `exit 2`，不要降级成
"大概就是这棵"。读日志也一样：日志文件名里的算子名不构成它来自哪棵树的证明。

**证据**：S2 在同名两树上分别 `rev-parse` 与读 marker，得到不同分支/不同 head/不同测试
内容。已沉淀：`pr-monitoring.md` §2 核实配方第 1 条。


### L-054 ABBA 驱动脚本必须断言"这一格的产物存在"：杀掉一格后脚本照报 done，后面的格与它拼不成对

**现象**：`final_ab.sh` 在每格跑完后只打印 `=== <tag> done ===`，不检查 `--output` 的 json
是否真的写出来了（`--record json` 是**会话结束时**才落盘）。我在第 1 格 14 分 53 秒时按"这棵
树是候选树的真子集、测量冗余"把它 TERM 掉，脚本随即打印 `base_r1_s1 done 17:05:16` 并进入
`cand_r1_s2` —— 日志上四格齐整，磁盘上 `final_full/*.json` 一个都没有。**如果继续跑完，
得到的是"两格 cand + 两格 base 缺失"的 ABBA，而日志看起来完全正常。**

**教训**：
1. 计时驱动每格结束必须断言产物非空（`[ -s "$LR/final_${tag}.json" ]`），失败立即 `exit 3`。
   这与 ENV-2 的 "fetch 失败伪装成空结果" 是同一族错误：**没有产物 ≠ 跑完了**。
2. 想省时间而杀掉**已经跑了十来分钟**的格，代价是整对作废（ABBA 少一格就等于没有对照），
   不是"省下一格"。要停就停整个驱动，要在跑之前决定要不要跑。
3. 判断"这棵树的测量冗余"应在**启动前**做（`git merge-base --is-ancestor A B`），不要跑到一半才想。
4. 杀进程要按层来：容器内的 pytest（锁在容器内）、宿主机上的 `final_ab.sh`、以及 `setsid`
   拉起的 nohup 包装，三层都停掉才算停；只 kill 其中一层会让脚本进到下一格。
   注意 `pkill -f <日志路径>` 会匹配到**自己这条 shell**（命令行里就含该路径），退出码 144。

**证据**：`/data/foreach-opt/lane-results/final_full/final_ab_gpu3.log`（三个 `=== … ===` 行，
无 json）；修复见 `work/coord/final_ab.sh` 的 `FAILED no json` 分支。


### L-055 PR 的 `base.sha` 会落后于 base 分支真实 tip：`mergeable=true` 不是对"当前 master"的结论，compare 的**文件集合交集**才是

**现象**（2026-10-20 09:06Z，#7337–#7341）：`GET /pulls/<n>` 返回 `mergeable=true`、
`mergeable_state=blocked`，`base.sha` 一律是 `32e4a4cf`；而同一时刻
`GET /repos/flagos-ai/FlagGems/commits/master` 已是 `fddcd244`（committer date
`09:01:44Z`）。也就是说 PR 对象里的 `base.sha` 比真实 tip 落后一个提交，**"GitHub 说
mergeable"是针对它自己那次计算的 base，不能直接当成"对当前 master 不冲突"**。

**为什么这条重要**：另外两条判据在这台机器上同时失效——
- `git merge-base <base> <head>` 捷径算的是**旧** base（而且本地 refs 停在 `32e4a4cf`，
  没 fetch 就没法对 `fddcd244` 做任何三方模拟）；
- `git merge-tree --write-tree` 在本机 git 2.34.1 上返回 129（[L-047](lessons.md)），
  而"干净"和"不支持"在**同一个 rc 段**里，读错就是假 `clear`；
- `git fetch` 会改远端跟踪 ref，只读 tick 不该做。

**可用判据（只读、版本无关、只要 API）**：比较 master 增量的**文件集合**与本 PR 的
**文件集合**：

```bash
# master 自 PR base 以来改了哪些文件
GET /repos/<repo>/compare/<old_base>...<live_master_tip>     # → .files[].filename
# 本 PR 改了哪些文件
GET /repos/<repo>/pulls/<n>/files?per_page=100&page=k        # 分页到底
```

交集为空 ⇒ 两边改的文件互不相交 ⇒ 合入不可能冲突 ⇒ `clear`。实测这次 master 只前进
1 个提交、2 个文件（`src/flag_gems/ops/exponential.py`、`tests/test_exponential.py`），
五个 PR 各 6 个文件、交集全为 `NONE`。这与 [MERGE-4](current-rules.md) 第 5 条的
"分叉例外"是同一条事实，只是用在**监测**而不是推送前。

**注意三处口径陷阱**：
1. `compare` 的 `.files` **上限 300 条**，超了会被静默截断——必须先看
   `len(files) == 300` 或 `total_commits` 与文件数是否匹配，截断时交集为空**不能**当 `clear`。
2. 同名文件不等于同行冲突（交集非空只是"需要模拟"），交集为空才是"构造上不可能"。
   三态保持：`NONE`→`clear`；有交集但无法模拟→`unknown`；能模拟且报冲突→`confirmed`。
3. `mergeable_state=blocked` 全程都出现（缺 review），与冲突无关，别把它当信号。

**证据**：`/tmp/nvprobe-20261020/overlap.py` 的输出（`commits=1 files_listed=2  truncated=False`，
五个 PR 均 `overlap_with_master_delta=NONE`），以及 `master_tip.py` 的
`flagos-ai/FlagGems master=fddcd244 date=2026-10-20T09:01:44Z` 对照
`youseeyouonedayday/FlagGems master=32e4a4cf date=07:55:21Z`。已沉淀：`pr-monitoring.md` §3 第 1 步。

### L-056 `pr_gate.sh` 的 rc 会**掩盖**同时存在的 required 失败：缺一条 required 时先走 missing 分支返回 2，必须读打印表里的 `*` 行

**现象（2026-10-20 09:11Z / 09:15Z 实测）**：#7337 和 #7339 的 `code-style`、
`rule-check-required` 已经是 `completed/failure`，但 `scripts/pr_gate.sh` 返回 **rc=2**，
输出 `GATE=unknown missing required check(s): unittest-required`；同一批的 #7341 因为
`unittest-required` 至少 `queued`（在 by_name 里存在），才如实返回 rc=1
`GATE=red code-style=failure, rule-check-required=failure`。

**成因**（`scripts/pr_gate.sh` 判定顺序）：先收集 `blocking` / `pending` / `missing`，
但输出阶段 `if missing:` 排在 `if blocking:` **之前**并直接 `sys.exit(2)`。只要有一条
required 还没出现在 check-runs 里（新推送后 `unittest-required` 常晚几十分钟才创建），
已经可以确定的 failure 就不会体现在 rc 上。

**为什么危险**：rc=2 在 [PR 监控](pr-monitoring.md) §1 的动作列是"只记账本
`pending@<sha>`，不做任何写操作"——照着 rc 走，会把**已红**的 PR 记成 pending，
一路等到 `unittest-required` 出现才被发现；如果那条 required 一直不创建（例如被
`preprocess` 取消拖住），红会被无限期掩盖。

**做法**：**rc 只用于"是否放行"，不用于"是否红"**。每个 tick 必须同时看脚本打印的
检查表：带 `*` 前缀的非 `success`/非 `None` 行即 required 的真实结论。`rc=2` +
表里有 `* ... failure` ⇒ 按红处理（§1.1 定性）。当前 tick 就是这样把 #7337/#7339
从 `pending` 改判为 `red@<sha>` 的。

**证据**：09:15:42Z `pr_gate.sh` 输出（`#7337` `* code-style completed failure` +
`GATE=unknown missing required check(s): unittest-required`，rc=2）与
`#7341` 的 rc=1 对照；两例的失败 step 都是
`Run flagos-ai/FlagGems/.github/actions/robust-checkout@master`。

### L-057 正确性门不能在"别人的失败"上放行，也不能被它永久卡死：先让**未改动的基线**跑同一条用例

**现象（2026-10-20 17:15 / 17:23 实测）**：最终测量脚本第一版的门是"全量 pytest
非零就 ABORT"。`freeze_q` 在 `17:15:45` 停在 `1 failed, 972 passed`，唯一失败
`tests/test_foreach_ops.py::test_foreach_pow_list_rejects_bool`（`RuntimeError:
"pow" not implemented for 'Bool'`）。两个并行 lane 的报告都写着"这是基线既有失败"，
但按报告放行等于把别人的结论当验证——于是 ABBA 一次都没跑起来。

**改法**：门分两段，豁免必须由**一条已执行的基线证据**划定。
1. stage 0：在**未改动的基线树**（这里是 master `6fe7709e`）上单独跑那条用例。
2. 基线也失败 ⇒ stage 1 用 `--deselect <精确 node id>` 跑全量，全绿才进测量。
3. 基线**通过** ⇒ 说明失败是我们引入的，脚本 `exit 4` 直接中止。

实测 stage 0 `rc=1`、`1 failed in 0.47s`，豁免从此有据；stage 1 于 17:24 起跑。

**为什么不能写成"只对新增失败报警"**：那需要对基线做逐条比对，而基线跑在别的树、
别的锁状态、别的 GPU 占用下，两次的结果集合不能直接相减；差异会被噪声吃掉或被
噪声造出来。**`--deselect` 一个先被证明在基线上失败的 node id，是可审计的最小豁免**：
谁读日志都能看到"这条在 6fe7709e 上就挂"。

**通用规则**：任何"闸门"（正确性、加速比阈值、CI required）遇到红色，先问
**这条红在基线上是什么颜色**，并且用命令去问，不用记忆和别人的报告去问。
闸门的放宽边界必须写进日志，但**决定放宽的那一步必须是可重放的命令**。

### L-058 人类做了 `--failed` 重跑之后，`pr_gate.sh` 的 rc=1 是**上一 attempt 的遗骸**：判定要锚在 `run_attempt` 上

**现象**：09:38Z 人类对四个基建红的 run 做了 `--failed` 重跑。本 tick 跑
`out=$(bash scripts/pr_gate.sh 7337); rc=$?` 得到 `rc=1`，理由是
`code-style=failure, rule-check-required=failure`。但同一时刻
`GET /repos/<repo>/actions/runs?branch=nv/_nested_tensor_storage_offsets` 显示这两条 run 的
`run_attempt` 已从 1 升到 2、`updated_at` 是 09:38:08Z/09:38:11Z —— 即 **rc=1 引用的
check-run 属于 attempt 1，新 attempt 还没产出 check-run 去覆盖它们**。照 rc 报"又红了"，
就是把"排队中"误报成"失败"，人类可能因此再去重跑一次（而 `cancel-in-progress: true`
会让两次重跑互相取消）。

**教训**：`pr_gate.sh` 的 rc 回答"现在能不能放行"，不回答"这条 PR 现在是红是绿"。人类重跑
后必须加一步：查 `actions/runs?branch=<分支>`，看 required 对应 run 的 `run_attempt` 是否
已大于账本记录的那一 attempt；**变大了就记 `pending@<sha>`**，等新 attempt 出结论。
同理，"`failure` 的 check-run 存在"不等于"这次尝试失败了"——一个 head 上可以同时挂着
旧 attempt 的 failure 和新 attempt 的 queued。

**证据**：同 tick 内 rc=1 与 `run_attempt=2` 并存；`pr_gate.sh` 输出与 runs API 输出
逐条对照。已沉淀：`nv66-progress.md` 09:38Z 表下方的"rc=1 的假象"段。

### L-059 master 的 `conf/operators.yaml` 一开始churn，"文件集合交集为空"这条冲突捷径就永久失效，`git merge-file` 升级为主判据

**现象**：09:06Z 判冲突用的是"master 只动了 2 个文件，与 PR 的 6 个文件交集为空" ⇒ `clear`。
到 09:45Z，master 在 base `32e4a4cf` 之后又进了 5 个提交 12 个文件，其中
`conf/operators.yaml` **五个 PR 都在改**（每个 PR 追加自己的条目，master 端删了
`clone`/`fused_moe`/`random_`）。交集非空，捷径直接失效；若此时仍用旧快照的"交集为空"，
会给出一个**没有证据支撑的 clear**。

**教训**：注册表这类共享文件注定被双方同时改，"交集为空"只在 master 恰好没碰它时成立，
不能当常规判据。有交集且 `merge-tree --write-tree` 不可用（git 2.34.1 报 rc=129）时，
用**内容级三方模拟**：从 contents API 取 base / head / tip 三份文件，
`git merge-file -p --diff3 ours base theirs`，rc=0 即干净、rc>0 列出冲突 hunk。
它不需要本地对象、不需要 `git fetch`，适合只读 tick。**但 rc=0 只证明"这次三方合并干净"，
不证明后续 master 前进也干净**——每次 master 动过重叠文件都要重跑，不能沿用上次结论。

**证据**：`base_bytes=432722 tip_bytes=432137`，五个 PR 的 `conf/operators.yaml`
merge-file 全部 `rc=0 CLEAN`；同期 compare API 的 `files` 集合与 `pulls/<n>/files`
交集为 `['conf/operators.yaml']`。已沉淀：`nv66-progress.md` 冲突状态段（09:45Z）。

### L-060 "维护者已经修了"要用日志里的数字证明，不能用 commit diff 代替：15 秒阈值上线了，链接照样连不上

**现象**：master 09:42:20Z 合入 #7331，把 `robust-checkout` 的 `connect-seconds` 由 10 调到 15。
我据此在 09:45Z 写下"根因已被维护者修掉，再重跑一次就会好"。09:55Z 的新 attempt 重跑后，
日志里每轮耗时变成 `http: FAIL (connect) 15005ms`、30 轮后照样
`##[error]robust-checkout: all links failed after 30 rounds`，job 总时长 631 秒。
**阈值确实生效了（15005ms 就是证据），但修复无效**。原因在连通性：`ssh: skipped (no key)`
只剩 HTTP 经代理，加超时只让每轮更慢。

**教训**：
1. 读 diff 只能证明"改了参数"，不能证明"问题解决了"。判定共享 CI 是否恢复，必须看**新 attempt
   日志里那个参数的新数值**（这里是 `15005ms`）加上**最终结论**，两者都要。
2. 看到"改了一个像根因的参数"就对外宣布"已修复"，会把人类引向错误动作（再重跑一次而不是
   排查网络）。§1.1 的"不猜"同样适用于对别人的修复：修复是否有效，由我自己跑的 tick 判定。
3. 推论放在账本里没设过期时间，下一 tick 就会被当成事实复用。**任何"应该会好"的预测都要
   带上"用哪条证据判定"**，否则下一个人（或下一个我）会把预测当结论。

**证据**：job 118557873285 日志末 25 行（round 26–30 全 `15005ms` + `all links failed`）；
同签名出现在 #7337 的 job 118559127737、#7338 的 job 118557709067。已沉淀：
`nv66-progress.md` 09:56Z 门禁表与"维护者的阈值修复已被实测证明不够"段。

### L-061 do_bench 的 median = max(GPU 时间, 主机时间 − 约 50 µs)；阈值以上主机 µs 与验收延迟 1:1

**现象**：`_foreach_addcmul`/`_foreach_lerp`/`_foreach_addcdiv` 在 c4ed71ea 上，功能性
overload 73 µs 对 ATen 34 µs，in-place 40 µs 对 ATen 33。functional−in-place 的差值
34 µs 与 16×`empty_like` 的主机成本同量级，而 **ATen 自己的 functional 只比 in-place
慢 0.8 µs**，尽管它也要分配 16 个输出。

**根因（已实测标定，不是推断）**：验收基准 `do_bench(..., return_mode="median")` 在每
个 rep 前先入队一个 256 MB 的 L2 flush（`cache.zero_()`），该 flush 在 H20 上耗
**59.2 µs GPU 时间**。它是主机时间的**预算**：

* 主机时间 < 约 50 µs 时被 flush 完全掩盖，对 median 零贡献；
* 超过后**恰好 1:1** 进入 median。

计时器里注入纯主机忙等的实测（`work/coord/exposure_law.py`，GPU 3，idle）：

| spin µs | 20 | 40 | 60 | 80 | 100 | 150 | 200 | 300 |
|---|---|---|---|---|---|---|---|---|
| median 增量 µs | 0 | 0 | +7.1 | +27.4 | +47.7 | +97.8 | +147.8 | +247.7 |

即 `median = max(GPU 时间, 计时器内主机时间 − 约 50 µs)`。对照验证：`_foreach_add.List`
逐段分解的主机总时 94.6 µs，验收实测 73.3 µs，94.6−22 ≈ 72.6。

**教训**：
1. **阈值以上，主机 µs 就是验收指标**：省 1 µs 主机 = 少 1 µs 延迟 = 加速比直接上升。
   按绝对 µs 排序做优化，不要按"某个阶段占比"排序。
2. 只有当主机降到约 50 µs 以下、指标才落到 GPU 时间上；对本家族这是不可达的
   （16×分配 23 + Python aten 入口 14 已超过 50），所以不存在"优化白做"的平台期。
3. 判 host-bound 的方法：functional−in-place 差值 ≈ 分配成本、ATen 同一差值 ≈ 0 ⇒
   Gems 主机路径是瓶颈；再取一次 CPU median 交叉确认。**不要**据此把 16 次 launch 合回
   16 个（GPU 时间仍是越少越好，只是当前不是瓶颈）。
4. 单个多余的上传就等于整场胜负：`use_gems()` 下一次多余的 `.to(device)` 实测 19.9 µs，
   而 ATen 下 10.1 µs；`_device_meta` 的三次 dispatcher 往返（frombuffer 1.9 + empty 2.2
   + redispatch copy_ 4.5）合计约 10 µs，按值元组做单条 memo 即可在稳态清零。
5. **标定陷阱（本人犯过）**：只测了 50 µs spin、刚好处在 59 µs 预算之下，就得出"主机
   时间完全不进指标"的结论，并据此改写了本课——方向被推翻一次，四个 agent 的工作差点
   被误判为无效。**下沉结论前必须跨越阈值取点**，见
   `absence-of-evidence-pattern.md`（阴性/阳性/证据不足三态）。

**证据**：`work/coord/exposure_law.py`（flush 59.20 µs、spin 扫描表）；`host_in_span.py`
（50 µs 以下不可见）；`alloc_in_span.py`/`sync_amplification.py`（阻塞调用在计时器内约
13 µs 唤醒往返，16 次阻塞 copy_ 实测 281 µs 且与形状无关）；`redup_probe.py`；
`work/hostpath/` 的逐段主机分解；final_q2 两格的 per-op 均值。

## 主机路径的下限是可以证明的：先分解预算，再分配优化任务

2026-10-20 对 integrated 树（`opt/integrate` @ `1841222b`，`foreach_binary_list`
out-of-place，16×256² fp32）做了一次只读全量分解（`work/hostpath/`，GPU 5，idle）。
body 77.5 µs 恰好被四项吃满，没有第五项：

| 预算项 | µs | 可动性 |
|---|---|---|
| Python 入口 / check / 桶循环 | 13.3 | 可降约 7.4 |
| 16×`empty_like` | 22.9 | **不可动** |
| 启动桶 | 38.1 | 可降约 21 |
| 残差 | 2.4 | — |

**教训**：
1. **先算出"不可动"的部分，再派任务。** 否则 agent 会在不可动项上反复试探。这次的
   不可动项是 22.9（分配）+ 11.6（aten 入口），合计 34.5 µs，占公开 90.2 µs 的 38%。
2. **分配已经是下界，别再找"更便宜的分配方式"**：16×`empty_like` 22.4–22.9 µs
   （1.40–1.43/tensor，一次 dispatcher + caching-allocator 命中）。所有语义等价的替代
   都更慢：`new_empty` 28.3、`empty(dtype,device)` 34.6、`aten.empty_like.default` 36.5、
   `empty_strided` 36.7、`aten.empty.memory_format` 79.0。**slab+`unbind` 除了语义问题
   （共享 storage 改变 `torch.save` 体积与 storage 身份）外，速度也没有稳定优势**：
   idle 测 12.6–13.3，但真实调用点（输出存活、allocator 有压力）测 27.1。速度结论受
   计数方式影响，**不要**拿它当优化依据；语义理由是更硬的否决。
3. **aten 入口的 11.6–12.9 µs 不属于我们**：同 `Tensor[]` schema 的私域算子只要 4.9，
   返回新 16 元素 list 的 no-op 也要 4.94 ⇒ 差值不是 list boxing，而是 aten 的
   VariableType/autograd dispatch-key 工作。`torch_function` 已关、dispatch mode 为空、
   debug 关闭。**别再往入口里找**；能动的只有 flag_gems 自己的约 1.0 µs wrapper 帧。
4. **同一个加速配方在不同族上收益不同，必须先看该族启动桶的组成**。可迁移度最高的两条：
   - **replay cache 铺到 binary/scalar/ternary**（unary 已证明：1532/1533 命中、逐位一致），
     在调用点实测 **−12.7 µs**。扩 key 时把 `alpha`/`b_scalar`/`d_dtype` 全部纳入，
     并保留 launch-hook 空判据；**任何运行时 int/bool 参数都必须连同 Triton 的 int
     specialization 一起进 key**，否则静默返回错误的 launcher。
   - **`_device_meta` 的 8.5 µs**：`array.array`+`frombuffer` 1.67、`torch.empty(49)` 1.85、
     复合 `copy_` 重派发 5.0。持久化设备缓冲 + 值向量 memo 是最低风险的两级。
5. **低于阈值的主机时间不算数，高于阈值的必须逐项计价**——所以"某个阶段占比高"不等于
   "该阶段值得优化"。一律按绝对 µs 排序，并把 GPU 时间与主机时间分开记。
6. **对标验收表时注意口径**：同一棵树在不同 `--mode`（operator/kernel）下可差 2×；
   验收表每算子一个数，而 `--record json` 每 (算子, dtype, shape) 一行，可比量是行的
   中位数。任何报出的数字都要带 mode 与选择集。

## 判"主机瓶颈"之前先排除 GPU：三个同一主机路径的算子差 10 倍，就是 GPU

`foreach_lgamma_` 是唯一比用户验收表差的算子（1.609 vs 1.9322，0.83×），我最初按"主机路径"
去查，方向是错的。正确做法是先做一个**判别性对照**：选两三个主机路径**完全相同**、只是 kernel
函数不同的算子，同一棵树、同一 harness 各跑一次。实测（GPU 2，16×512²/1024²，do_bench median）：

| shape | `_foreach_lgamma_` | `_foreach_log_` |
|---|---|---|
| 1024² fp32 | 190.53 µs | 44.19 µs |
| 1024² fp16 | 161.09 | 46.08 |

主机路径一样而差 4 倍 ⇒ 差值只能来自 kernel。再用**裸 kernel**（同样的
`tl_extra_shim.lgamma(x.to(tl.float32))`，BLOCK=1024/warps=4）标定可达上界：1M 元素 11.1 µs，
而 16×1M 的 `_foreach_lgamma_` 是 190.5 µs = 11.4 µs/百万，**executor 已经贴着裸 kernel 的速度**。
这时 block 调优也没有空间（4096/8 是 12.9，8192/8 是 15.7，都更慢）。

结论与教训：
1. **一个算子族里"某个算子明显慢"时，先做同主机路径的跨算子对照**，别先做主机分解。
   主机分解再细也只解释 20 µs 量级，解释不了 4 倍差。
2. **用裸 kernel 标定 GPU 可达上界**，再判断"我们离上界还有多少"。离上界 3% 以内就不要动。
3. 这类行的加速比是硬件/库函数差异（H800 vs H20、`__nv_lgammaf` 吞吐），**不可回收**；
   想再快只能自己写近似，与容差测试和特殊函数极点风险对赌，不值得。
4. 反向的坑：读内部 API 时先看签名。`foreach_unary(tensors, fn, *, ...)` 第一个参数是张量列表，
   把算子名当第一个参数传会走到 `check_tensor_list` 的 `isinstance` 分支并抛
   `argument 'self' must be tuple of Tensors`——**看上去像 list/tuple 类型问题，其实是参数顺序错**。
   包装层入口是 `_foreach_unary.apply_unary(name, self, inplace)`。

## 逐张量属性扫描：ATen 自己的分组调用比 Python 循环快一倍以上

binary 族把逐张量的 `device`/`dtype`/`dim` 扫描换成一次
`torch._C._group_tensors_by_device_and_dtype([self, other], False)`：**2.8 µs vs 6.3 µs**，
且"只返回一个 group"本身就证明了 `dtype_a is dtype_b`，可以顺带跳过跨 dtype 的 `dim()` 检查。
实测调用点 −3.6…−4.0 µs，`foreach_add_list` 64.2 → 57.6 µs。异质列表和 `scalar_operand`
仍走原扫描，拒绝集合不变。

可迁移配方：
- **任何"整列表同 device/同 dtype"判定，优先用 ATen 的分组调用**，不要写 Python 属性循环。
  分组调用的返回值是 `dict`，`len(...) == 1` 即同质；`False` 表示不排序。
- 同质判定同时能替代"逐元素比较 dtype"的检查，**但要确认它真的蕴含你要的那条结论**
  （这里：同 group ⇒ 同 dtype，因为 dtype 是分组键），否则会在混合列表上静默放行。
- 把"两个扫描合成一次走"也算收益：scalar 族合并均匀性与连续性扫描得到 −3.7 µs。

## 热路径上的 `triton.cdiv` 值 1.7 µs

scalar 族把 grid 计算从 `triton.cdiv(...)` 换成纯整数 `(n + B - 1) // B`，交错 A/B 两轮
测得 **+1.74/+1.76 µs**。同一 harness 的对照：同码 0.0 µs，去掉整个 Triton launch 是
10.7–11.6 µs。也就是说 **一次 cdiv 约等于 1/6 次 kernel launch**。凡是在每次调用都走的
grid/block 计算里，别用框架函数，用整数算术即可。

## `empty_like` × N 是 out-of-place 路径的地板：合并成一次分配反而更慢

unary/binary 的 out-of-place 调用里，16 次 `empty_like` 占 22.9 µs（每次 1.40–1.43 µs），
是 48.6 µs 调用里最大的一块，看起来"一次分配 + 视图"应该能省下来。实测（16 张 256² fp32，
CPU 中位数，无同步）否定了这个方向：

| 方案 | µs |
|---|---|
| A `[torch.empty_like(t) for t in ts]` | 23.15 |
| B `list(map(torch.empty_like, ts))` | 22.25 |
| C `torch.empty((n,)+shape).unbind(0)` | 27.18 |
| D `torch.empty(total)` + `split` + 逐张 `view` | 77.30 |

C 在大列表上才转正（128×64: 180.9 → 167.8，−13 µs），但用 C 必须先证明"所有 shape 相同"，
而逐张量读 `.shape` 本身要 10.5 µs（128 张），净收益为负。D 的 `split` 单次就要 ~450 µs。

结论：
1. **ATen 的逐张量派发约 1.4 µs，视图创建约 1.3 µs，二者同量级**——"合并分配"省下的只是
   分配本身（~2 µs），付掉的是一次 `unbind`/`view` 派发加上"形状是否一致"的探测。
   凡是 N 小的 out-of-place list 算子，这一块**不可回收**，不要再去试合并分配。
2. 判定前先量"用这个方案需要额外知道什么"。C 的收益被它要求的前提（形状一致探测）吃干净了，
   这类"看上去净赚"的方案要先算上前提成本。
3. 顺带确认了另一块不可动的地板：`torch._foreach_*` 的 **ATen 入口本身 11.6–12.9 µs**
   （同 schema 的私有命名空间算子 4.9 µs，返回新 16 元素列表的空操作 4.9 µs），
   残差是 VariableType/autograd dispatch key 的工作，**不在我们的 kernel 里**。
   判断"还能不能更快"时，先把这两块（`empty_like` 地板 + ATen 入口）从总时间里扣掉，
   再看剩下的 Python 还有多少。

## 基准里的 `ScalarList` 全是同一个值：标量上传路径根本不会被执行

`_ternary_upload` / `_scalar_upload` 用 `array.array` + `torch.frombuffer` + 内部 copy
重派发，比 `torch.tensor(vals).to(device)` 快 10.8–14 µs（fp32/fp64），看起来是白捡的收益。
但 `_common_scalar`（`foreach.py`）的语义是：**列表里每个值相等就折叠成一个 by-value 标量参数**
（还专门处理了 ±0.0 的符号位），而 `benchmark/test_foreach_ops.py` 对 `ScalarList` 行
一律传 `[0.5] * n`（lerp 是 `[0.3] * n`）。于是**每一个被打分的 ScalarList 行都走 by-value 分支，
上传代码一次都不会跑**。

教训：
1. **优化一条支路之前，先确认基准真的走到它**。判据不是"代码里存在这条路径"，而是打印/断点
   确认这次调用命中了哪个分支。这里差的是一条 `common is None` 的判断。
2. 这类"被基准形状掩盖"的支路，即使优化了也只会体现在未打分的场景里；不要报成加速比收益。
3. 反过来：如果某行慢且带 `ScalarList`，先查 `_common_scalar` 的返回，再怀疑上传开销。

## 元数据取出的指针没有对齐信息：fp16/bf16 的分组 kernel 退化成 16 位标量访存

分组执行器把指针写进 device 上的 `int64` 元数据，kernel 里
`tl.load(meta_ptr + t).to(tl.pointer_type(tl.float16))` 取得的数据指针**不带任何对齐/可除性提示**，
Triton 因此把 fp16/bf16 的循环编译成每元素一条 `ld.global.b16` / `st.global.b16`；
而作为 kernel 参数传入的指针会拿到 `divisibility_16`，自动向量化成 `ld.global.v4.b32`。
两者带宽 2.3 TB/s vs 3.5 TB/s（同占用率下的 128-bit 访存上限）。

修法（`opt/opt-kernel16`）：把同一块内存按 `int64` 指针读，一次取 4 个 16-bit 元素，
用移位/`bitcast` 拆成 4 个 `DT` 值，算完再打包写回——**纯位操作，逐位等价**，
不引入任何精度差。前提高门槛才划算，用一次 `reduce(or_, values, 0) & 7` 就判完：

- 只对 `float16`/`bfloat16`；
- `max_numel >= 2**20`（更小的尺寸是主机瓶颈，多一次 1.2 µs 的判定就是净亏）；
- 所有指针 8 字节对齐、所有 numel 是 4 的倍数（否则尾部要用标量 kernel 收）。

实测（每组 16 张 1024²，配对 A/B）：abs 0.850、abs_ 0.798、add.List 0.883、mul.Scalar 0.895、
addcmul.Tensor 0.890、lerp.ScalarList 0.915 —— 所有 16-bit 1024² 单元快 8.5–20.2%，
fp32 不动（0.9953–1.0043），逐位相等 7056/7056。

教训：
1. **"指针从元数据来"和"指针从参数来"在 Triton 里的代码生成不一样**。凡是走
   `pointer + offset` 这类间接寻址的 kernel，16-bit dtype 都要先确认有没有被向量化；
   用 `cuobjdump`/`triton` 的 IR 或直接比带宽确认，别凭"元素访问应该一样快"推断。
2. 修法可以完全绕开对齐 API：**按更宽的整数类型读同一块内存再拆位**，精度上等价，不需要
   任何额外保证（只要对齐和长度能被 4 整除）。
3. 门槛条件本身要算进成本：判定用 `reduce(or_, ...)` 而不是逐项 `% 4`，并且要知道它在小尺寸上
   是净亏的——**同一个改动在大 shape 赢、在小 shape 输时，用尺寸做 gate，不要二选一**。
4. 仍然没追平 ATen 的两格（addcmul_tensor 0.825/0.841、lerp_scalar_list 0.858/0.871）
   说明向量化只补上了访存那一半，剩下的差距在主机侧（见下一条）。

## 探针里 `flag_gems.enable()` 之后，`torch.ops.aten.*` 不再是 ATen 基线

`ternary_probe.py` 在模块顶层调了 `flag_gems.enable()`，于是探针里当作"ATen 基线"的
`torch.ops.aten._foreach_addcmul.ScalarList(...)` **也走我们的 kernel**。结果是探针算出
ratio 1.004–1.127（"我们和 ATen 打平"），而真实 harness 同一行是 0.66–0.77。差异全部来自
这个自比较。

教训：
1. **基线必须在没有 `enable()` 的进程里量**，或者直接用 harness 的 `--record json` 输出。
   任何"我们自己 vs aten"的对照，先检查当前进程有没有装 dispatch 钩子。
2. 自比较的症状是"差异小得可疑且方向一致地偏乐观"。看到 ratio 在 1.00 附近徘徊时，
   第一嫌疑不是"我们已经追平"，而是"两边跑的是同一份代码"。
3. 这一条的通用形式：**基准的构造必须让你以为在比较的两个东西真的不同**。构造完先做一次
   已知有差异的对照（例如换 dtype 或换形状），确认探针能测出差异，再相信它的"无差异"。

## `latency` 是"我们"，`latency_base` 是 ATen：手算加速比方向反了，整张表会上下颠倒

`--record json` 的每条 `result` 同时带 `latency`（本次被测实现的耗时，毫秒）、
`latency_base`（基线 ATen 的耗时）和一个现成的 `speedup`。我为了按单元排序，
自己写了 `sp = latency / latency_base` 而没读 `speedup` 字段，方向反了，
于是 `foreach_sin_list_length` 的 `[65536]×1` 格（真实加速比 3.66，全表最好）
被排到"最差"，而 `[64]×128` 格（真实 0.435，全表最差）被排到"已经 2.15，不用管"。
这张反表还被写进了派给子代理的任务书里。

教训：
1. **记录里已经有 `speedup` 字段时，不要手算。** 要用 `latency` 两列时必须先在
   `benchmark/conftest.py` 里查到 `speedup` 到底由哪一列除以哪一列算出来，
   或者断言一个已知加速比 >1 的行满足 `latency_base > latency`。
2. 反表的**物理症状**很好认：`[64]`(8K 元素) 和 `[65536]`(8M 元素) 的同一个算子耗时几乎相同
   （263 µs vs 272 µs），也就是"成本 ∝ 张量个数、与尺寸无关"。看到"耗时对尺寸完全免疫"
   就该怀疑是主机侧每张量成本，还是自己把两列读反了——两者都会给出这种曲线，
   先用 n=1/2/4/16/32/64/128 的斜率区分。
3. 派活前把结论反向验算一遍：**如果照这张表去优化，哪一格会被牺牲？** 本例里
   最贵的优化力气本会花在已经 3.6× 的格子上。任务书写错方向比不派活更贵。

## 非原地 `_foreach_*` 在 256² 上的差距就是 16 次 `empty_like`，没有第二个成本中心

对 16 张 256² 的单目算子做完整拆解（`do_bench` 同窗口径）：

| dtype | 整次调用 | 只重放 kernel | 裸 kernel | 主机差 |
|---|---|---|---|---|
| fp16 | 13.73 | 7.74 | 7.58 | 5.98 |
| fp32 | 13.70 | 8.48 | 8.00 | 5.22 |
| bf16 | 13.38 | 7.33 | 7.49 | 6.05 |

原地孪生 `foreach_abs_` 跑**同一个 kernel、不分配输出**只要 7.01–7.87 µs（2.5×）。
所以"非原地 − 原地 = 6.0–6.4 µs"就是那 16 次分配，而它属于非原地的语义。
逐项 ablations 全部不划算（16×256² fp32）：

- 复用缓冲池：−4.74 µs，**但输出跨调用共享 storage，直接违反"两个输出不共享 storage"
  的契约和原地 storage-offset 测试 → 只能否决**。这是唯一能过 1 µs 的杠杆，也正是不能用的那个。
- `torch.empty(shape, dtype, device)` +14.69 µs；`t.new_empty(t.shape)` +7.84 µs；
  直接调 `aten.empty_like.default` +23.07 µs —— **都更慢**。`torch.empty_like` 已是这批里最快的。
- 五处安全的主机裁剪合并起来 +0.19 µs（净亏）：`_pick_block` −0.29、`_device_meta` 命中 −0.45、
  捕获 launch 参数 −0.72、去掉 `is_flat_addressable` +0.02、去掉 `_GROUP_TENSORS` 一致性探测 +0.08。
- BLOCK 与 num_warps 扫描：BLOCK=1024 / warps=4 在 256²/512²/1024² 上都已经是最优。

教训：
1. **"主机侧太慢"要先用"原地孪生"证伪**。同一个 kernel 换成原地只要一半时间，那差距就不在
   主机框架代码里，而在非原地必须付的那份分配上，继续抠 `check_tensor_list`/缓存只会白干。
2. **最快的"省分配"办法通常是非法的**（共享 storage）。这类想法在测量里总是最漂亮，
   所以要先用正确性契约把它划掉，再看剩下的小杠杆值不值。
3. `torch.empty_like` 已经比 `torch.empty`、`new_empty`、`aten.empty_like.default` 都快——
   **不要凭"Aten 直调应该更轻"去换 API**，Python 绑定层的参数解析在这里不是瓶颈。

## 本机的运行间噪声是 0.8–2.1 µs（0.06–0.17 加速比），比大多数单点优化的收益还大

同一份代码、同一张卡、三次独立测量 `foreach_abs` 256² 的加速比：fp16 1.513/1.348/1.362，
fp32 1.572/1.580/1.499，bf16 1.406/1.406/1.346。折算成耗时的离散度 0.8–2.1 µs。

教训：
1. **小于 2 µs 的收益不能靠单次 A/B 下结论**，至少三次独立测量，或者用 ABBA 交错取中位数
   （`final_ab.sh` 就是这么做的）。本仓里大量"±3~6%"的差异其实是噪声。
2. 判读整批 `--record json` 时，**算子级中位数的 ±0.02 以内不要当成变化**；
   要看方向一致的一整组才算信号（例如"所有 16-bit 1024² 单元一起变快"）。
3. 并行跑多个 lane 会污染主机侧测量（本次 4 条 lane 与整批跑同机并行）。**最终交付的数字
   必须在没有其他 lane 运行时单跑一次**，其余时候的整批结果只能当趋势看。

## 排行榜的中位数只由 512² 单元决定——先算出"哪一格会被改变"，再决定优化谁

144 个算子 × 9 格（3 shape × 3 dtype），算子级中位数再取中位数。用 m7 全量记录反解后发现
一个极强的结构：

- 每个算子的 256² 三格几乎总在它的上半区，1024² 三格几乎总在下半区，所以**算子级中位数
  永远是三个 512² 单元中的一个**（通常是 16-bit 里较好的那个）。
- 模拟：只把 512² 单元乘 1.03 → 全局 1.496→1.540；只把 256² 加 3% → 纹丝不动；只把 1024²
  加 3% → 纹丝不动。把全部单元一起加 3% 也只有 1.541 —— **和只改 512² 完全一样**。
- 按"算子 512² 中位数"分桶，只有落在 **[1.35, 1.50)** 的 30 个算子能推动全局中位数；
  其余 113 个算子无论各自涨多少都对中位数零贡献（低于 1.35 的涨 10% 也过不了线）。
- 换算成耗时：512² 的 16-bit 单元**整体每减 1 µs，中位数 +0.09**（−1/+1.589，−2/1.639，
  −3/1.703，−8/2.149）。只减那 30 个则封顶 1.62。

教训：
1. **"哪个算子最差"是错的问题，"哪一格被中位数读到"才对。** 我之前按"最差的 14 个二元/9 个
   三元算子"排期，它们全在 1.0 以下，无论怎么优化都不改变中位数（模拟确认：把三元全推到 1.20
   中位数不变）。真正的靶子是紧贴中位数上沿的那 30 个。
2. **先做敏感性模拟再派活。** 把每个算子单独改善 10% 重算中位数，能直接得到"改它到底值不值"。
   本次 143 个算子里 123 个的 +10% 换来 +0.0001。派活前跑一次这种模拟，能省掉整批无效工作。
3. **同一算子的不同 shape 重要度天差地别**，因为中位数取的是"第 5 小"而不是平均。不要用
   "整体加速比"或"平均"来排期。

## 512² 只有两项成本：主机链 ~13 µs 和 kernel；16-bit kernel 的天花板是 1.4 TB/s

对 `neg`（16 张量）做四路分解（`launch-only` = 预算好 dst 后只调 `_launch_group`）：

| shape | dtype | aten | full | inplace | launch | full−inplace |
|---|---|---|---|---|---|---|
| 256² | fp16 | 19.23 | 13.49 | 7.36 | 7.55 | +6.13 |
| 256² | fp32 | 20.58 | 13.66 | 7.84 | 8.13 | +5.82 |
| 512² | fp16 | 20.99 | 14.72 | 12.19 | 12.03 | +2.53 |
| 512² | fp32 | 24.45 | 15.84 | 14.50 | 14.91 | +1.34 |
| 1024² | fp16 | 29.09 | 24.64 | 23.71 | 24.35 | +0.93 |
| 1024² | fp32 | 43.17 | 40.99 | 40.32 | 40.80 | +0.67 |

三点定量结论：

1. **16-bit kernel 被卡在 ~1.4 TB/s。** 每 MB 耗时：fp32 0.968 / 0.445 / 0.304 µs/MB（256²/512²/1024²），
   fp16 1.798 / 0.716 / 0.727。fp32 在 1024² 达到 ~3.3 TB/s（接近 HBM 峰值），而 16-bit 在
   0.72 µs/MB 处**平坦化**。已合入的四宽打包 kernel（`*_p4`，`numel ≥ 1<<20` 才启用）并没有突破
   这个天花板，它自己的注释声称 2.3 TB/s 标量 / 3.5 TB/s 128-bit，实测都达不到。
   所以"改成 128-bit 访问"这个方向在数据上还不成立，必须先单独测纯拷贝 roofline 把
   "访问宽度" 和 "int64 拆包 ALU" 分开——这两者的修法完全不同。
2. **分配成本随 shape 收敛，不是常数。** full−inplace 从 256² 的 6.1 µs 降到 512² 的 2.5、
   1024² 的 0.9。分配本身的 CPU 时间是形状无关的 ~6 µs，在大 shape 上被更长的 kernel 掩盖。
   所以"省掉 16 次 empty_like"只在 256² 值得，而 256² 不参与中位数。
3. **512² 是主机链和 kernel 的交叉点。** 主机链（校验 + 16 次 empty_like + 元数据上传 +
   启动）约 13 µs，512² 16-bit kernel 约 12 µs，两者同量级。这意味着：
   - kernel 砍到 13 µs 以下，收益会被主机链部分吃掉；512² 的现实上限约
     `aten / 13 µs`（fp16 约 1.6–1.85），不是 `aten / kernel`。
   - 反过来，一旦 kernel 降到 8 µs，主机链就必须同时砍，否则白干。**这两件事要一起做才有意义。**

排期含义：先测 512² 的纯 kernel roofline，再决定是修访问宽度、修拆包 ALU，还是两者都不行
转而攻主机链；在拿到 roofline 之前不要动手改 kernel 结构。

## 天花板是"访问宽度"，不是 int64 拆包 ALU——修法是在 kernel 内部自检，而不是改共享门限

上一节把 16-bit kernel 卡在 ~1.4 TB/s 的问题留成了"先测 roofline"。测完的结论很干净：

八个纯拷贝 kernel（16 张量，do_bench median，µs）：

| case | 字节 | 空 kernel | 逐元素(窄) | 逐元素+`multiple_of` | int64 宽读 | int64 宽读+拆包重打包 | int32 两宽 |
|---|---|---|---|---|---|---|---|
| 256² fp16 | 6.29 MB | 5.09 | 8.48 | 8.45 | 7.58 | 7.74 | 7.78 |
| 512² fp16 | 25.17 MB | 6.78 | 15.87 | 15.78 | **12.80** | 12.93 | 12.96 |
| 1024² fp16 | 100.66 MB | 14.34 | 43.49 | 43.42 | **31.97** | 32.00 | 32.48 |

1. **`tl.multiple_of` / `tl.max_contiguous` 完全无效**：15.78 vs 15.87 µs，PTX 不变。Triton 不会因为索引带
   对齐提示就放宽一个**从元数据缓冲区里读出来的指针**的访问宽度。
2. **拆包/重打包的整数 ALU 是免费的**：只做 unpack+repack 不做运算 12.93 vs 12.80（512²）、
   32.00 vs 31.97（1024²）。所以"int64 移位太贵"这个怀疑是错的，别再花时间优化它。
3. **两宽 int32 比四宽 int64 差**（12.96 vs 12.80），且 512² 宽体在 25.17 MB 上耗时
   12.77−6.78 ≈ 6.0 µs ≈ **4.2 TB/s，已经是 H20 的 HBM 峰值**。16-bit kernel 到此为止，没有剩余空间。

修法：**不要解引用元数据指针后逐元素访问，而是先按 int64 指针读**，并在 kernel 内部用**已经加载的**
元数据值自检（三个指针 8 字节对齐 + 计数是 4 的倍数），成立就走四宽体，否则退回逐元素体。这样：

- 不需要改 `_PACK_MIN_ELEMS` / `_pack_ok` 这个共享门限（改它要跨 lane 协调，而且它用 `max_numel`
  判断整组，对混合列表本来就过粗）；
- 逐张量判定，不等长、参差尾部、未对齐视图（`t[1:]`）自动走窄体，语义完全保持；
- fp32 上宽体被编译器折叠掉，PTX 显示 `ld.b64×4 + ld.b32×16`，零代价。

实测收益（二元 `.List` 六行，e2e）：512² fp16/bf16 15.6–15.9 → 12.8–13.2 µs（−2.6）；
256² −0.7~−0.9；512² fp32、1024² 全部不变；未对齐视图 +0.16（噪声内）。

ternary 同样适用，已实测强制走 p4 的效果：`lerp_.Scalar` −2.46、`lerp_.ScalarList` −2.69、
`addcdiv_.Scalar` −3.97、`addcdiv_.ScalarList` −4.39、`addcdiv_.Tensor` −4.44 µs。

附带两条坑：
- `--level core` 是 `benchmark/conftest.py` 的选项，**`tests/` 下传它会直接报 unrecognized arguments**；
  跑单测时不要带。
- `addcdiv_.Tensor` 传**0 维 CUDA tensor** 当 scalars 会在 base 和新代码上都吃 ~60 µs（预存的 host
  同步），只有 CPU 标量 tensor 形式落在 15–20 µs 的正常区间；做 A/B 时别拿这两种形式互相比较。

## 判一个 lane 的产出前，diff 必须相对**它自己的 base**，不是 integrate 的当前 tip

`opt/opt-ternary4` 从 `c20cba0f` 起的分支，`git diff 当前integrate..lane` 显示
`_foreach_reduction.py | 72 +++----`、`foreach.py | 291 ++---------`（+65/−298），
像是把别人的工作全删了。真相相反：这些是 integrate 上**已经合入**的 redex2 / vec16b
改动，在 lane 的旧 base 上根本不存在，所以反向 diff 把它们显示成"删除"。

判定流程固定为：

```
git -C <lane> log --oneline -1                      # 先看它到底站在哪个 SHA
git -C <lane> merge-base HEAD origin/<integrate>    # base 是不是当前 tip
git -C <lane> diff <它的base>..HEAD --stat          # 只有这一步的统计才是它自己的产出
```

ternary4 的真实产出只有两条主机侧编辑（`_IS_TENSOR` 快路、`scalars.tolist()`），
其余 298 行全是"合入即回退"。**分支过旧时不要整支合并，只回收认得出出处的 hunk。**

## 一个优化值多少分，看**边际**，不看它让哪些算子变快

`opt/opt-scalarp4` 实测很扎实：8 个就地 `.Scalar` 行 512² 16-bit 快 1.2~2.2 µs，
PTX 里有 `ld.global.b64`/`st.global.b64`，497/497 字节一致。但全局 median 增量是
**0.0000**——因为这些算子的 op-median 在 1.62~1.80，全部**高于**当前 median 1.4955，
抬它们不改变第 73 名是谁。

把 unary/binlist 一起叠上去、median 抬到 1.6971 之后重算，scalar 组的边际**仍然是
0.0000**（按 −1.0/−1.5/−2.0/−2.6 四种口径算出来一模一样）。所以"median 涨上来之后
它就有用了"这个直觉也要**用投影验一遍再决定**，不能拿来当保留理由。

而同一个 lane 把 `pow_scalar`/`pow_scalar_list` 拖慢 1.66~2.10 µs（`_pow_fn` 的
block 级 `tl.min` 守卫让 packed BLK/4 体每 program 做 4 次函数调用）。零收益 + 真实回退
= 不合并。**先算边际，再决定要不要为了 1.2~2.2 µs 承担一个回退。**

## 剩余的分只在一元族：先找到这一档的地板，再谈优化

把所有已知改动叠上后 median 落在 rank 73 = `foreach_copy_` 1.6925，而 rank 67~78
这一密集带几乎全是一元（`log2_` 1.6564、`log_` 1.6745、`tan` 1.6767、`log10_` 1.6803、
`lgamma_` 1.7018、`cos` 1.7101、`expm1` 1.7460、`sigmoid` 1.7468、`acos_` 1.7488）。
**median 在这条带里，一元每抬一点 median 跟着抬**，二元/ternary/scalar/reduction
都已经不在带内。

同一档 512² fp16 的实测 latency 给出地板：`copy_` **12.38 µs**（16 张量、8 MB 读 +
8 MB 写，纯搬运），而 `log2_` 17.38、`log_` 16.99、`log10_` 17.09、`tan` 16.61、
`cos` 16.32、`erfc_` 21.31、`lgamma` 43.30。所以一元就地的 ~12.4 µs 是**主机+启动**
地板，log 族在上面多付 4.6 µs 是数学本身。

推论：一元的优化分两段，**先把多余的启动/访存开销压到 12.4 µs 地板（vec16u 方向），
再决定要不要动数学**。动数学要跨到 `_foreach_unary` 借用的 `pointwise_dynamic` 标量函数
（和单张量算子同一份），那是语义变更、要按精度用例单独论证，不能顺手改。

## 基准文件与行类型的映射：`test_foreach_ops.py` 里一个一元算子都没有

| 行类型 | 文件 | 条目数 | `-k` |
|---|---|---|---|
| 一元（abs/cos/erf/log/neg/…） | `benchmark/test_foreach_unary.py` | 62（30 非就位 + 30 就位 + 2 个 list_length） | `-k 'neg or log or erf'`（匹配 param id `test_perf_foreach_unary[neg]`） |
| 二元/三元/scalar/copy/norm/max/zero | `benchmark/test_foreach_ops.py` | 85 | `-k 'add.List'` 或 `-k List` |

拿一元 `-k` 去跑 `test_foreach_ops.py` 只会 "85 deselected" 然后**空跑四腿**，
四份 JSON 都空、脚本照样打 `DONE`。ABBA 脚本跑完必须断言每格 JSON 里**有该算子的条目**，
否则会把"没测"当成"没差异"。

## 投影脚本的临时实现会造出不可能的数：加一条不变量断言

同一份 `m7_merged.json`、同一组负增量，`whatif.py` 给 merged = 1.5821，我临时写在
inline 脚本里的版本给 1.4758——**加速比提升却让 median 下降**，这在数学上不可能，
说明临时实现里符号或索引错了。

规则：投影只允许用参考实现（`whatif.py`）跑；临时脚本必须带不变量断言
`project(delta_negative) >= project({})`，不满足直接报错停下，别拿它去排期。
另外每条投影都要重新打印 `project({})` 应等于实测基线（本机 1.4955），对不上就是数据口径变了。

## 预存的 fp32 `div` 2-ulp 差异不是 foreach 引入的

逐元素 `torch.div`（根本不进 `foreach.py`）与 ATen 在 1048576 个单元里有 288949 个不等，
最大差 2.4e-7 ≈ 2 ulp。这是 Triton 与 ATen 的除法舍入差异，属于单张量 kernel 层，
**不要为它改 foreach 的主机路径，也不要把它当成本次改动的回归**；做 bit-exact 比较时
把 `div` fp32 单独排除并写明理由。

## 把 "ALU 成本" 当成数学本身之前，先问硬件有没有近似指令

roofline 分解剩下 `latency = 启动 + 访存 + ALU` 之后很容易把 ALU 划成"不可动，动了要改语义"。
2026-10-21 实测推翻了这个默认：一元 `log` 在 512² fp16×16 上比 copy 地板贵 3.5~4.0 µs，
而这部分几乎全是 **libdevice 精确实现的 ~20-25 条 fp32 指令**，不是数学本身的必要成本。
libdevice 里同一族都有 SFU 版本（`lg2.approx` / `ex2.approx` 等），一条指令：

| body | 精确 | `fast_*` | 差 |
|---|---|---|---|
| log | 13.70 | `fast_logf` 10.18 | −3.5 |
| log2 | 14.18 | `fast_log2f` 10.14 | −4.0 |
| cos | 14.18 | `fast_cosf` 10.24 | −3.9 |
| sin | 13.66 | `fast_sinf` 10.30 | −3.4 |
| tan | 13.25 | `fast_tanf` 10.91 | −2.3 |
| exp | 10.30 | `fast_expf` 10.30 | 0 |

**测量方法**：同一块张量、同一 BLOCK、同一访存，只换 body，用一个无 body 的 copy 行做地板，
差值就是 ALU。不要按 flops 估、也不要按 dtype 猜。

**符号清单**（triton 3.6，`triton/backends/nvidia/lib/libdevice.10.bc` 里 `strings` 可见）：
`fast_{sin,cos,tan,tanh,exp,exp10,log,log2,log10,pow,divide}f`。
**没有 erf/erfc、没有 acos/asin/atan** —— 这些要自己写多项式，另立任务。

**两条硬约束**，缺一条就会被审阅打回或引入回归：
1. **必须按输出 dtype 门控**。SFU 近似 ~2^-21 相对误差，fp16（11 位尾数）下 max_abs 7.6e-6、
   99.88% 逐位一致；fp32 下就是错误答案。只有 fp16/bf16 走快路。
   代价要写进 PR：16-bit 输出**不再与 ATen 逐位一致**（≤2 ulp），靠测试口径兜底
   （fp16 `rtol=1e-3/atol=1e-4`，bf16 `rtol=0.016`，误差低两个数量级）。
2. **只改命名的那些算子**。通用 pointwise（`src/flag_gems/ops/log.py` 等）是 `torch.log`
   全库共用，改它等于改整库语义；foreach 专用 `ops/_foreach_*.py` 里加按 dtype 选的 `fn16` 才是外科手术式改动。
   选择点放在 `apply_unary`（它拿得到 `self` 的 dtype），不要动共享 executor。

## 先证明瓶颈在设备上，再动手改 kernel（2026-10-21）

看到"某算子比访存地板贵 5 µs"，第一反应是 kernel 写得不够好。这一次是错的。
512² fp16、N=16 的就地 ternary 族（`addcmul_*`/`addcdiv_*`/`lerp_list_`）harness 报 20.1 µs，
而 4 个张量的访存 + 6.78 µs 启动地板只有 14.8 — 看起来有 5.3 µs 的 kernel 浪费。
用三口径测同一批算子（`probe_tern_host.py`）就散了：

| op | do_bench | event-pair | pipelined | 张量字节 |
|---|---|---|---|---|
| `copy_` | 20.80 | 15.66 | 8.75 | 16 MiB |
| `add_` | 23.78 | 17.76 | 10.19 | 24 MiB |
| `addcmul_tensor_` | 26.02 | 19.65 | 10.61 | 32 MiB |
| `lerp_list_` | 26.11 | 19.18 | 11.34 | 32 MiB |

**event-pair 的差值**严格等于每多一个 8 MiB 张量 +2 µs（4.18 TB/s），
说明 ternary kernel 本体**正好在它的访存地板上**，一分钱浪费都没有。
那 5.3 µs 全在主机侧（4 个指针表的组装），属于另一个方向（host 链），改 kernel 一定徒劳。

三条可复用的方法：
1. **三口径缺一不可**：`do_bench`（harness 口径，含 L2 flush，主机尾巴会漏进来）、
   event-pair（半连续发射，只看**差值**，绝对值被事件记录抬高约 9 µs）、
   pipelined 循环（工作集进 L2，暴露纯 ALU）。同一 op 三者差多少，就说明各自掺了什么。
2. **pipelined 是 ALU 的放大镜**：工作集 < L2 时访存被消掉，`log_` 16.30 vs `copy_` 8.75
   直接给出 7.5 µs ALU；而 `neg_` 9.70 ≈ `copy_` 证明它没有 ALU。这比 roofline 减法更干净。
3. **不要用一个"看起来该有的地板"下结论**：先用同一台机器、同一 list 长度、同一 dtype 的
   `add_`/`copy_` 建立地板，再谈差值。按 flops 或者按"三元应该 = 二元 + 一个张量"估出来的地板，
   方向和量级都可能对，但不构成证据。

## 块级守卫要在 benchmark 的输入分布上验证（2026-10-21）

`_foreach_pow` 的 `_pow_fn` 已经有一条正基快路（`tl.exp2(tl.log2(af) * bf)`，跳过 `__nv_powf`
的负底修正），守卫写成块级 `tl.min(af) >= 1.175e-38`。代码看起来是"已优化"的，
benchmark 里 pow 族却比二元地板 12.80 高 7~16 µs —— 因为 benchmark 用 `torch.randn`
造输入，**512² 的块里必然有负底，守卫每一次迭代都失败**，精确版 `__nv_powf` 一直在跑。

教训：读到一个 fast path 时，先问"它的守卫在 benchmark 的真实输入上能不能通过"，
再问"通过之后是否还留着精确 log/exp"。这里两层都有问题（守卫恒失败；即使通过，
`tl.log2` 仍是精确版，探针 14.18 vs `fast_log2f` 10.14）。
**"代码里有快路" ≠ "benchmark 跑的是快路"** —— 与 [[absence-of-evidence-pattern]] 同源：
要么实测"快路被走到"，要么按未优化估算收益。

## 收益排序要按"中位数带"重算，不要按微秒大小排（2026-10-21）

一次真实的排序翻转。512² 16-bit 单元上，35 个"已经贴在访存地板"的算子（`copy_` 12.38、
`add_scalar_` 12.80、`neg_` 12.67 …）看起来毫无优化空间——它们的 kernel 确实在 HBM 峰值上，
唯一的杠杆是那 6.78 µs 启动地板（主机时间）。我原本把这些判为"没有可做的事情"。

把它们各减同一个 µs 量重算 median，结果：

| 改动 | median | 增量 |
|---|---|---|
| 7 个 `fast_*` 三角函数/对数（实测 ALU −2.3~−4.0 µs，工作量最大） | 1.6107 | +0.0286 |
| 35 个地板算子统一 −0.5 µs（主机链少干 0.5 µs 的活） | 1.6774 | **+0.0347** |
| 再加三元族 7 个（同为主机时间），共 42 个 −1.0 µs | 1.7243 | **+0.0815** |

也就是说"把主机链减 0.5 µs"比"给 7 个超越函数写 SFU 快路"更值钱，而前者在原始排序里根本看不见。

**规则：**
- 排序单位不是 µs，是**"这个改动会让多少条 op-median 越过中位数带"**。一个 30 µs 的
  `lgamma` 改到 20 µs 可能值 0.0000（它本来就在带上方），而一个 13 µs 的 `copy_` 改 0.5 µs
  可能值 +0.03（带就压在它身上）。用 `scen_marg.py` 逐算子算边际，别凭 µs 大小直觉派活。
- **饱和点要算出来**，不要外推。地板每 0.5 µs 分别是 +0.0347 / +0.0597 / +0.0597 / +0.0597：
  1.0 µs 之后就平了，因为 band 已经搬离这一族。**做 2 µs 等于白做 1 µs 的工。**
- 也解释了为什么"同时做 A 和 B 的收益 ≠ 各自收益相加"：两族在抢同一个 band 位置。

## 被否定过的方向要带"世界坐标"，换世界之后必须重算（2026-10-21）

同一个方向在一天内被判死又复活。out-of-place 算子的 16×`empty_like` 分配开销，
在基线世界里投影收益是**精确的 0.0000**（op-median 9 单元取第 5 名，第 5 名落在不改动的
fp32 单元上，整条算子最多从 0.89 升到 1.03，永远够不到中位数）。于是写进了"不要再往这个方向投入"。

等 in-place 地板和一元的快路都落地之后，band 搬上去了，同一个方向重新变成 +0.0114/算子。

**规则：**
- 写"这个方向没有收益"的结论时，**必须同时写下它在哪个世界算的**（哪批改动已落地、
  band 当时压在哪几个算子上）。否则后来的人（包括未来的自己）会把一个过期结论当永久结论。
- 反过来，**"已经做过的事"也要查**：我准备提议给 `_launch_group` 的元数据张量加缓存，
  读了代码才发现 `_META_CACHE`（按 `(device, stream, tuple(values))` 缓存、32 条上限）
  已经在基线提交 `22920e87` 里了 —— 而基线 m7 的 6.78 µs 地板**已经含着这个收益**。
  差点把"已经拿到的收益"当成"还能拿的收益"再派一条 lane。提议优化前先 grep 优化是否已存在。

## 读到 kernel 体之前，先确认这条 kernel 在目标尺寸上会被派发（2026-10-21）

我在 `utils/foreach.py` 里发现四个 `_p4` packed kernel（unary/binary/binary_scalar/ternary）
**每一条 load/store 都带 mask**，而同文件里标量版 `foreach_unary_kernel` 有"整块无 mask"的快分支，
并且它的 docstring 明确写着"hint 与无 mask 块**只有一起用**才有用，单给 hint 反而慢 2.2 倍"。
看起来是个白捡的大收益：给四个 p4 体各加 5 行分支，一次覆盖 30+ 个就地算子。

派活前多查了一行：`_pack_ok` 的第一个判断是 `if max_numel < _PACK_MIN_ELEMS: return False`，
而 `_PACK_MIN_ELEMS = 1 << 20`。计分的 512² = 262144 **小于** 它 ⇒ p4 在计分单元上根本不派发，
只在 1024² 生效，而 op-median 取 9 个单元的第 5 名，1024² 的改进对分数是 0。
差一点让一条 lane 花一个 GPU 周期去优化一条不会被调用的 kernel。

**规则：**
- **"这条代码看起来慢" ≠ "它在计分输入上被执行"。** 读 kernel 体之后必须再确认三件事：
  派发条件（`_PACK_MIN_ELEMS`、dtype 门控、`numel % 4`、指针对齐）、目标 shape 是否满足它、
  以及这个 shape 是否真的进入计分口径（本任务只有 512² 16-bit 进入）。
- 这类门控常常写成注释里的"低于这个规模是主机受限"——**注释解释了为什么，也顺便说明了它不适用于小尺寸**。
  读注释要读到"所以小尺寸走另一条"。
- 我已经发出的错误线索要**立刻更正并说明代价**，而不是等 lane 自己撞墙；一条错误的 GPU 周期
  比一条迟到的更正贵得多。

## 边际收益是阶跃、且单算子边际不能相加（2026-10-21）

"某算子再快 X µs 值 +0.0114" 这种数字很容易被读成斜率，于是自然会想"再压 2X 就值 +0.0228"，
以及"9 个算子各 +0.0114，一共 +0.10"。两个推论都是错的，实测打脸：

1. **阶跃。** 把 shave 从 −2.0 µs 改成 −1.0 µs，前 5 个算子的边际**仍然是 +0.0114**；
   另外 4 个（`erf_`、`clamp_max_list_`、`clamp_min_list_`、`add_list_`）从 +0.0114/+0.0080/+0.0063
   **直接掉到 0.0000**——它们要凑满 2 µs 才跨得过 band。跨过去就值那么多，再多压一分不多。
   所以**每个算子的投入只要做到"刚好跨过 band"**，做 2 µs 等于白做 1 µs 的工。
2. **不可相加。** 9 个一起压 −2.0 实测只到 1.7414（+0.0390），而 9 × 0.0114 = 0.10。
   原因是每压一个都把 band 往上推，后面的算子面对的 band 已经变了。
   5 个"1 µs 即跨"的一起压 −1.0 → 1.7349（+0.0324）；把它们压到 −2.0 → 1.7370，**多一倍工作只多 +0.0021**。

**规则：**
- 单算子边际表只能用来**排序**，不能用来**求总和**，也不能用来证明"多做一点多赚一点"。
  要报总额就必须跑一次联合场景（`scen_marg.py` 的循环外面再套一层）。
- 每个算子先问"它需要跨过多少才进 band"（用 op-median 和世界 median 比），
  再问"它物理上还有多少 µs 可压"（拿它的就地孪生当上界：`foreach_expm1` 14.78 vs `expm1_` 13.31
  说明最多 1.5 µs，按 −2 µs 算出来的 +0.0114 是拿不到的）。
- 报"上限 1.70~1.75"这种区间之前，把区间收紧成一个数：这里收紧后是 **1.735**。

## 用未验证的机制假设排期，等于给自己造一个 +0.06 的幻觉（2026-10-21）

我根据一个**成本模型的余项**推断"就地算子的 6.78 µs 启动地板整个是主机时间"，并据此把 hosttrim 排成最大单点，
在投影表里写上"地板每减 1 µs ⇒ 全局 median +0.0597"，然后派了一个 lane 去做主机链裁剪。
lane 把机制直接量了，结论相反，而且是三路互证：

- 在调用前注入纯 CPU 空转：+0~+20 µs 延迟**完全不动**（12.96→13.34），+25 之后才 1:1 泄漏 ⇒ 有 ~19 µs 免费余量；
- 只跑 launch replay，删掉 22 µs Python：延迟只动 0.10 µs；
- 空 kernel（CPU 9.50 µs）do_bench 只有 4.96 µs ⇒ 地板是 **GPU 侧启动延迟**，不是 Python。

于是这条 lane 的一切工作（包括一个已经写好的、干净的 `require_flat` 编辑）价值都是 0.0000。
连带作废的还有依赖那个 shave 的两张边际表：撤掉地板后，后 lane 天花板从 1.735 掉到 **1.658**。

**规则：**

1. **机制类假设，先做能证伪它的最便宜实验，再排期。** 这里最便宜的实验就是几十行 CPU 空转注入，
   半小时能做完；而我是在派完 lane、写好投影表之后才拿到它。凡是"减 X µs ⇒ +Y 分"的结论，
   必须先有一个直接测量证明那 X µs 真的**在测量口径里**。
2. **成本模型只能分解已测量到的量，不能给余项命名。** `12.80 = 6.78 + 6.02` 是对的；
   把 6.78 叫"主机时间"是猜测。余项要么测出来，要么标 unknown。
3. **模型改动要连带重算所有下游表。** `scen_marg` 的 +0.0114 有一半是地板抬起来的；
   世界一换，数字就从 +0.0114 掉到 +0.0029。参数化世界，别把某一版世界的结论抄进文档当事实。

## 非就位行在主机时间悬崖的另一侧：加 Python 必亏，省 ALU 必零（2026-10-21）

fastmath lane 的 ABBA 给出一个很干净的对偶结果：同一份改动（16-bit 走 `fast_*` 快路 + 一个 `_all_16bit` 门），
就地行 **−3.5~−4.3 µs**，非就位行 **+1.3~+3.7 µs**，全局投影 **−0.0164（净亏）**。

根因是 do_bench 的口径：非就位一次调用 CPU ≈57 µs，已过 ~46 µs 的 flush 窗口，所以
**多出来的 Python 1:1 计入延迟，删掉的 ALU 完全看不见**（kernel 时间被主机时间盖住）。
就地行 CPU ≈27 µs，还有 19 µs 余量，同一段 Python 免费。

**规则：**

1. **改一行之前先判断这一行在窗口的哪一侧。** 判据是"该调用的 CPU 时间 vs flush 窗口"，不是"是不是同一个 kernel"。
   非就位 `foreach_*` 普遍在悬崖外（`empty_like` ×16 就是 ~23 µs），对它们做任何 Python 侧优化都是负收益；
2. **同一个优化必须按路径门控，而不是按算子门控。** 非就位行保留精确实现即可 —— 它省下的 ALU 本来就看不见，
   拿它换任何一个 Python 判断都是亏；
3. **顺手把判定塞进已有的循环。** 就地路径本来就要逐张量查 complex dtype，16-bit 判定加在同一次遍历里是 0 成本；
   单独写一个 `all(...)` 再走一遍列表，在就位行免费、在非就位行就是那 −0.06。

## 借别人的特化方案前，先逐条比对"我们是否已经有"（昆仑芯 4 个 `_foreach_*` 覆盖，2026-10-21）

用户给了昆仑芯后端（`_kunlunxin/ops/`）的四个覆盖实现（`_foreach_copy` / `_foreach_pow_list` /
`_foreach_neg` / `_foreach_tan`），要求"提取主要思路进 skill，并拿来优化当前算子"。逐条读完之后
最重要的结论是：**这四条思路在共享执行器里已经全部存在，而且多数更完整**。先把对照表记下来，
免得下一个 agent 重做一遍。

| 昆仑芯的做法 | NV 共享执行器里的对应物 | 结论 |
|---|---|---|
| 覆盖模块先跑主机侧谓词，不匹配就 `return None` 落回通用实现，校验/报错语义不变 | `_binary_homogeneous` / `_binary_scalar_homogeneous` / `_launch_ternary_group` 的 homogeneous 快路，`None` 即落回逐张量 bucket 循环 | **已有**，且是同一形态 |
| 单个扁平 int64 元数据张量，一次 H2D（"拆成三个 pointer 张量会把 pageable H2D 固定成本翻三倍"） | `_device_meta` = `array.array("q")` + `frombuffer` + `empty` + 定向 `copy_`，13.1 µs；`torch.tensor(list).to(device)` 是 21.5 µs。**比昆仑芯的写法更便宜** | **已有且更优** |
| 无 mask kernel，`grid=(NT, n//BLOCK)`，要求 numel 为 2 的幂且可整除 | `foreach_unary_kernel` 的 `if offset + BLOCK <= n_elements:` 无 mask 分支 + `tl.multiple_of(ptr, 16)`；`_p4` 变体每 lane 4 个 16-bit 元素 | **已有** |
| `_FAST_MIN_ELEMENTS = 16384`：小于它就退回通用实现，因为主机工作占主导 | `_PACK_MIN_ELEMS = 1 << 20`：打包路径的最小元素数 | **已有**（门限值不同，见下） |
| `_POINTWISE_MIN_BYTES = 64 MB`：小/中走 meta 指针单次发射，大走逐张量 pointwise 直指针 | 无 | **不可移植**：NV 上逐张量 = 16 次发射，串行化后 ≥16×~4.6 µs 设备地板，只有 >1 GB 工作集才摊得平；本任务最大 1024²fx32 = 64 MB，正好在门槛下 |
| `exp2(log2(a)*b)` 替代 soft `pow` extern（昆仑芯上占端到端 95%） | `_pow_fn`：16-bit 走 `|a|**b = exp2(fast_log2f(|a|)*b)` + 符号/子正规/`b==0`/`a==±1` 修正；fp32 走 `tl.min(af) >= 最小正规数` 的**块级**守卫 + `exp2(log2(af)*bf)`，不满足退回 `powf` | **已有，且更完整**（昆仑芯没有负底数/子正规/守卫） |
| `tan(x)=sin(x)/cos(x)`，避开 `tl_extra_shim.tan` 的 soft extern | `UNARY_OPS["tan"]` 带 `fn16`，就地入口在 16-bit 上用 fast 变体 | **已有**（仅就地：非就地位于主机窗口之外，换任何 Python 判断都是净亏，见本文档前一节） |
| `is_flat_addressable(t)` 而不是 `is_contiguous()` | `utils/foreach.py:127` 同名同义（`is_contiguous` 优先，再走 stride walk） | **已有** |
| 把一个 batch 的清零合成一个 kernel | `_zero_list_kernel` + `_launch_zero_kernel` 单次发射 | **已有** |
| logger 借用通用模块的名字，否则注册存活测试看不到 `GEMS _FOREACH_*` | 同上（测试按通用 logger 断言） | **已有**，继续遵守 |
| `.Tensor` 标量路径不要展开成满尺寸 staging 再 `.contiguous()` | 二元 `.Tensor`：benchmark 传的是 0-dim 张量 ⇒ `numel()==1` ⇒ `operands=[other]*n` + kernel 内 uniform load，**无 staging**；三元 `.Tensor` 传的是 CPU 上长度 n 的 1-D 张量 ⇒ `.tolist()` 16 个数 + `common` by-value，**也无 staging**；`values` 走 `by_value` 直接当 kernel 实参，连设备标量缓冲都不建 | **已有；且经 benchmark 输入核实，`.Tensor` 行不存在大规模 staging copy**——不要再派 lane 去"删"它 |

### 真正可迁移的不是那四份代码，而是三条判断纪律

1. **快路必须有"永远不会输给通用路"的门限，且门限要在目标尺寸上量出来。**
   昆仑芯 `_foreach_tan` 的 `_FAST_MIN_ELEMENTS=16384` 背后是一张实测表：16384 以下快路慢
   1.6–2.1×，16384 处 1.25×，262144 处 ~10×，16.7M 处 ~25×。我们自己吃过反例（unary2 的
   BLOCK-2048 门：中位只赢 −0.26 µs，在 0.42–0.45 µs 噪声地板以下，却把 `lgamma_` 推高
   +5.99/+6.74 µs），所以门限不仅要量，还要**跨过噪声地板**才算数。
2. **特化不要另起一套校验。** 四个文件全都是"谓词不成立就原样交回通用实现"，报错文本和
   校验顺序完全不变。这既是兼容性要求，也让特化代码可以只覆盖热路径、不复制边界条件。
3. **优化要落在测量口径真正看得见的那一部分。** 这四条里绝大多数是**设备侧**改进
   （访问宽度、SFU 代替 soft extern、无 mask）。在 NV 的评分口径下：就地行 512² 是设备受限，
   能看到；非就位行 512² 的主机链 ~50 µs 已在 flush 窗口之外，设备侧改进**一个 µs 也看不见**。
   所以"借用"之前先问：这条改动落在窗口的哪一侧。

### 顺带核实掉的两个"待办"

- **`.Tensor` / `.ScalarList` staging copy**：经 benchmark 输入核实（`test_foreach_ops.py:71/92`）
  不存在，已从待办里删除。
- **`.Scalar` / `.ScalarList` 的 32 个算子没有落地改动**：`_binary_scalar_homogeneous` 与
  `_launch_scalar_group` 已经是"一次遍历同时判 uniform+contiguity / `ptrs+(ptrs|dsts)+numels`
  扁平列表 / grid memo / by-value 标量"的形态，和二元 list 路径被 oop-ab 削过之后的形态等价。
  剩余成本 = 16 次 `empty_like`（21.4 µs，输出不得共享 storage ⇒ 合法且不可压缩）+ torch 派发。

### 补读 PR 全文（#7214 / #7202 / #7051 / #7023）后的新增结论

只读代码会漏掉一半信息。四个 PR 的 body、commit list、files、reviews、inline comments 全部落在
`work/coord/kl_prs/pr{7214,7202,7051,7023}_{,commits_,files_,comments_,reviews_}.json`，
以后要复用先看这里，不要再重新抓。

**#7051 是唯一一个新机制，且在 NV 上实测否决 —— 这是后端特化结论，不要当通用优化沿用。**
它的诊断很具体：通用执行器从设备端元数据数组 `tl.load(meta_ptr + t)` 拿到指针再做
`loaded_ptr + idx`，XPU 的 block-DMA 分析无法证明 stride=1，退化成逐元素 gather
（`tensor<1024x!tt.ptr>`，`fixedStride=INT32_MIN`），实测 ~0.6 ns/elem：
16.7M 元素列表 163.7 ms vs 厂商逐张量 0.63–1.19 ms，加速比 0.0997。
修法是把每个 data pointer 留成 **kernel 实参**（`_foreach16_kernel` 一次处理最多 16 个等长张量，
`_foreach1_kernel` 大张量 12-CTA big-tile），XPU 上 0.0997 → 0.95。
在 NV 上的代价（`work/coord/ptr_args_cost.py`，H20-3e）：**每个指针实参 ~0.65 µs**
（1→9.75、17→17.51、33→25.28、48→32.12 µs），而整个 `_device_meta(48 values)` 只要 0.56 µs，
`kern[grid](*tensor_list)` 传 16 个 tensor 对象要 2340 µs。
⇒ 三元就地 48 个指针全进实参要 ~31 µs，是元数据路径的 50 倍。**NV 上元数据间接是对的，别换。**

同一 PR 里还有两条独立信息：
- **避免 `tl.load(..., other=)`**（XPU 上约 2× 惩罚）。我们的 `foreach_unary_kernel` 尾块和
  非对齐分支仍在用 `other=0`；它们只覆盖尾块/切片路径，512² 上占比 <1%，暂不改，但大 BLOCK
  配小张量（`*_list_length` 的 e=64）时整块都走 masked 分支，将来动那块时要连同 `other=` 一起看。
- `tools/ci_checks/derive_changed_operators.py` 也在这个 PR 里被改：覆盖模块新增算子要同步到
  CI 的变更算子推导，**落地时要一起改，否则 CI 会把新算子当成未测试**。

**#7214（lvxu2020，+950）** 提出 `_META_BYTES_LIMIT = 4 MiB`：源字节总量低于它就一次 meta
launch，高于它改逐张量 `flat_copy`。这与我们 `_POINTWISE_MIN_BYTES` 的判断方向相反（我们是
大才合并），因为 NV 上逐张量发射 ~4.6 µs 地板而 XPU 上相对便宜；**两边门限不能互抄**。
它的 `_pick_block` 同时给 `num_warps` 分档（≥262144→(131072,32)、≥65536→(32768,16)…），
我们只给 block —— 但 unary2 已量到 512² 改 BLOCK 的收益 −0.26 µs 低于噪声地板且 `lgamma_`
真回退 6 µs，**不要为分档再开 lane**。

**#7202（rainlyxp，+288/−0）** 覆盖 `_foreach_neg` / `_foreach_copy_` / `_foreach_neg_` / `max`。
它带出的是**评审纪律**而不是算法：inline review 直接问 "Why use normal version logger?"，
因为注册存活测试按通用模块的 logger 名抓记录，覆盖模块用自己的 `logging.getLogger(__name__)`
会让测试看不到 `GEMS _FOREACH_*`。**每个覆盖模块的第一行 logger 都要借通用模块名。**

**#7023（rainlyxp，+523）** 的 `_foreach_sigmoid` 用 `1/(1+tl.exp(-x))` 的核心 `tl.exp`
（LLVM Exp2Op 原生 fast path）替代通用执行器里的 soft libdevice extern，并注明 15–40× per lane。
我们 `_foreach_unary.py` 的表里 `sigmoid` 仍走 `sigmoid_forward`，同时文档明确写了
"`exp`/`expm1`/`sigmoid` 不因 fast 变体获益"（`tl.exp` 本身就是硬件路径）——**与昆仑芯结论一致**，
所以这条不是新信息，不要再翻。

### 读 PR 的方法论（写进流程）

1. **先读 body 再读 diff。** #7051 的全部价值在 body 的那段性能归因（0.6 ns/elem、163.7 ms、
   0.0997），代码本身只是它的实现；只看代码会得出"多写一个 kernel"的错误结论。
2. **inline comments 是唯一能拿到"评审者要什么"的地方。** logger 名、`other=` 的惩罚、
   门限来源表，都是 comment 里写的，files/diff 里没有。
3. **撞到"看起来能借"的机制，先量它在目标后端的**单位成本**，再决定是否照搬。**
   #7051 的单位成本是"每个指针实参 0.65 µs"，量完 30 秒就知道该否决，避免改造执行器后才发现。

## 合并分配不是"更慢"而是"别名"：`buf[i]` 路线在 do_bench 里真的更快（2026-10-21）

更早的「`empty_like` × N 是地板」一节用 wall 否定了 `torch.empty((n,)+shape).unbind(0)`
（27.18 vs 22.25）。这个结论对 **unbind** 成立，但它把两个变量混在了一起：视图路线选错了，
以及 wall 与打分协议不是一回事。今天用端到端 A/B 重做了这件事（同一份代码只改分配点，
`/data/foreach-opt/variant-alloc` 对比 `wt-opt-binhost`，256² fp16 N=16，do_bench 中位数 µs）：

| 单元 | 逐张 `empty_like` | 一次 `empty` + 16 次 `buf[i]` | ATen |
|---|---|---|---|
| addcmul.Scalar | 26.05 | **21.41** | 22.59 |
| addcmul.ScalarList | 29.79 | **24.42** | 22.50 |
| addcmul.Tensor | 26.66 | **22.14** | 22.53 |
| lerp.List | 25.89 | **21.22** | 22.98 |
| add.List | 23.97 | **18.37** | 21.31 |
| abs | 14.14 | **8.86** | 19.14 |
| 512² fp32 addcmul.Scalar | 31.39 | **28.61** | 34.02 |
| 1024² fp16 addcmul.Scalar | 46.82 | **43.74** | 44.74 |

数值全部 `ok=1`（逐元素等于 ATen），但 `storages 1/16`。

**四条要记住的**：

1. **路线差异在视图那一步，不在分配。** `unbind(0)` 在 `use_gems()` 里被注册，24.6 µs
   （外面 9.9 µs）；`[buf[i] for i in range(16)]` 只要 16.4 µs，加 `empty` 2.07 µs = 18.5 µs
   wall，比 `map(empty_like)` 的 21.9 µs 便宜。上一条"合并分配反而更慢"由此被推翻——
   但只推翻到"别名版更快"，没有推翻"不别名版没有更便宜的路"。
2. **打分单元 ≈ 主机前导 + 2~4 µs。** 18.5 µs 前导 → 21.4 分；21.9 µs 前导 → 26.0 分。
   所以主机 Python 省下的 µs 几乎 1:1 进分数，反之亦然。这条把"主机优化值多少分"
   从定性变成可预测，排期时不用再猜。
3. **别名版不可发布。** 16 个输出共享一个 storage 与 ATen 不一致（`foreach.py:1554-1563`
   记的正是相反的契约），验收测试和单测都查不到（两处 grep `data_ptr|untyped_storage|_base`
   都是空），所以它只能当**天花板/诊断**，不能当改动。要发布必须另找不掉别名的路。
4. **不别名的地板就是 21.9 µs**（`list(map(empty_like, ts))`；`new_empty` 25.6、
   TorchScript 循环 23.3、`as_strided` 21.0、`select` 20.3 全部更贵）。这意味着 256² 三元族
   在**不别名**的前提下最多到 ATen 平价，不可能显著超前；剩下的分只能从我们自己的
   wrapper Python（`_LAST_META` 比较、分组、标量解析，约 2.8–3.1 µs）里挤。

**证据**：`/data/foreach-opt/work/coord/hostfloor/ab_packed.py`（两棵树同脚本各跑一遍）、
`protocol_probe.py`（`alloc` 单跑 3.42 µs，夹在 kernel 前后变 21.4 µs——只读流时间，
主机工作只有在超出 GPU 块长度时才可见）。

## CI 的变更算子推导：改共享 `utils/` 或改多算子模块，必须同时改推导器（2026-10-21 落地）

#7051 的 body 里那句"`derive_changed_operators.py` 也要一起改，否则 CI 会把新算子当成未测试"
在本任务里真的踩到了，而且方向比 #7051 描述的更宽：**不是"新增算子"，而是"共享执行器"。**
我们的 PR 只改两个文件——`src/flag_gems/ops/_foreach_unary.py`（一元族）和
`src/flag_gems/utils/foreach.py`（全部 `_foreach_*` 的执行器）。用未改的推导器跑：

```
python3 tools/ci_checks/derive_changed_operators.py \
  --changed-files "src/flag_gems/ops/_foreach_unary.py src/flag_gems/utils/foreach.py" --ops-only
# -> 旧：只有一行 foreach_unary（既不是算子 id，也没有对应测试）
```

`tools/test-op.sh:64-200` 把 `src/flag_gems/ops/*.py` 送进这个脚本，再用输出的 marker 构造
`-m` 表达式；`rule-check.yaml` 的五个静态检查也用同一份 `changed_operators`。所以这个错误
的代价是**整批 foreach 测试一个都不跑，而 CI 仍然显示绿色**。

两个根因，都属于"看着成功、其实没覆盖"：

1. `resolve_multi_op_impl` 只匹配**相对**再导出 `from \._module import (...)`（后端包的写法），
   而通用 `flag_gems/ops/__init__.py` 用的是**绝对**写法 `from flag_gems.ops._module import (...)`。
   于是通用多算子模块（`_foreach_unary` / `_foreach_binary` / `_foreach_reduction`）全部退化成
   原始文件名 `foreach_unary`。
2. `src/flag_gems/utils/*.py` 不匹配任何 `*_FILE_RE`，直接掉出循环——共享执行器的改动等于"无变更"。

修法（只动推导器，不动行为）：

| 改动 | 代码 |
|---|---|
| 接受两种再导出写法 | `import_re = rf"from\s+[\w.]*\.{re.escape(stem)}\s+import\s+"` |
| 新增 `UTILS_FILE_RE` + `utils_dependents()` | 扫 `src/flag_gems/**/ops/*.py` 里 `from flag_gems.utils.<stem> import`，返回 `(stem, relpath)` |
| `derive_operators` 新增 Case 5 | utils 改动 → 每个依赖模块再过一遍 `resolve_impl_operators` |
| 再导出名字的**基名回退** | yaml 里 `_foreach_norm.Scalar` 却按 `_foreach_norm` 再导出；基名在全表唯一时才用 |

结果：**145 个 marker，全部 `foreach_*`**，与 `conf/operators.yaml` 的 146 个 foreach 算子只差
`amp_foreach_non_finite_check_and_unscale_`——它的模块只 import `tl_extra_shim`，确实不受本次
改动影响（这不是漏，是范围正确）。

### 怎么证明这类改动是对的（三条控制，缺一不可）

1. **闭合性对照 yaml**：`set(yaml 里含 foreach 的 id) - set(推导出的 marker)`，差值必须能逐条解释。
   只数"比之前多了"不够——静默漏掉一个和静默多出一个都不报错。
2. **全量前后 diff**：把仓库里**每一个** ops 文件都过一遍旧/新解析，比对输出
   （本次 3160 个文件，**16 个变化，全部是新增解析，无回退**）。只看自己那两个文件会漏掉
   `div.py`、`__ilshift__.py` 这类顺带修好的老漏洞。
3. **反向控制**：`utils/__init__.py` 必须解析为空（守卫有效），`utils/triton_lang_extension.py`
   必须解析出多个依赖算子（机制通用，不是给 foreach 打的补丁）。

顺带修好的老问题：`__ilshift__.py` 以前解析成原始 stem，`expected_marker("__ilshift__")` 走
"去下划线后与已有 id 冲突"分支得到 `underscore_ilshift`（不存在的 marker）→ 现在正确解析到
yaml id `ilshift`；`_add_relu.py` 同理；`div.py` 现在能解析出 `floor_divide_tensor_`
（yaml 写 `floor_divide_.Tensor`，再导出名是 `floor_divide_`）。

## 单缓冲输出（`empty` + `split`/`unbind`）在 `use_gems()` 里是负优化，且破坏可观察语义（2026-10-21 否决）

out-of-place 一元行的地板是 N 次 `empty_like`（N=128、e=64 时 181.6 µs / 总 256.2 µs）。
自然的想法是"一次 `empty(N*E)` 再切成 N 个视图"。实测（GPU 4，300 次中位，主机 µs）：

| N | `map(empty_like)` | `empty+split` | `empty.view().unbind` | 纯 `empty` |
|---|---|---|---|---|
| 1 | 1.71 | 5.58 | 4.59 | 2.05 |
| 16 | 21.58 | 16.18 | 14.27 | 2.19 |
| 64 | 84.12 | 46.04 | 40.56 | 2.12 |
| 128 | 170.63 | 89.41 | 79.38 | 2.20 |

**在裸 Python 里** N≥16 才赢（N=128 省 81 µs，1.91×），**但算子实际是在 `use_gems()` 里跑的**，
而 flag_gems 把 `split_with_sizes`、`unbind.int` 都注册进了 dispatcher：

| 调用（N=128） | 外部 | `use_gems()` 内 |
|---|---|---|
| `torch.split` / `aten.split.Tensor` / `_TensorBase.split` | 84.7–87.2 | **419.9–425.1** |
| `unbind`（所有写法） | 72.8–77.5 | 164.9–168.7 |
| `split_with_sizes` | 70.7 | 543.6 |
| `chunk` | 84.7 | 1447.7 |
| `empty` / `empty_like` | 2.1 / 1.5 | 2.1 / 1.5 |

⇒ 在真实上下文里 `split` 比现状**慢 2.4–2.6×**，`unbind` 是 2% 的平手，N=1/N=16 两种写法都是净回退。
唯一不被拦截的 `as_strided` 循环 158 µs，仍是平手。**"主机上某 API 更便宜"必须在 `use_gems()` 里量。**

语义上也无条件否决（与快慢无关）：128 个输出共享 `_version`（对兄弟张量做合法
`vv[1].add_(1.0)` 后，对 `vv[0]` 求导直接 `RuntimeError: ... is at version 1; expected version 0`）、
`detach_()` 抛异常、单个输出 `torch.save` 从 3391 B 涨到 263487 B（78×）、留下一个输出就钉住整块
buffer、非连续输入的输出 stride 被改成连续、numel 不是 16 字节整数倍时 `data_ptr()%16` 不再为 0。
即使内存便宜到这个程度，代价也不接受——所以这条从待办里彻底删除。

### 可迁移的判据

- **主机侧"更省的写法"要在执行上下文里验，不是在裸解释器里验。** flag_gems 自己会拦截
  aten 的 view/decompose 算子，`use_gems()` 内外可以差 5×。
- **省的是"每张量 0.6 µs 的对象构造"，不是"分配"。** `empty` 本身 2.2 µs；`unbind` 的 0.62 µs/张量
  是 `TensorImpl` + view 元数据的成本，ATen 自己的 foreach 也要付（它整个 op 才 150 µs）。
  凡是"把 N 个张量合成 1 个"的想法，都要先减掉这 N×0.6 µs。

## 函数级 marker 不能做逐算子筛选：`-m` 选到 1/489 却仍显示通过（2026-10-21 修复 #5730）

`derive_changed_operators.py --ops-only` 修好后输出 145 个 `foreach_*` marker，但把它喂给
`pytest -m "$(cat derived_expr.txt)" tests/test_foreach_unary.py` 只收集到 **1/489**（488 deselected）。
那 1 条是 `test_operator_markers_are_declared`（静态发现占位），也就是说：**改共享执行器 `utils/foreach.py`
时，这个文件里 488 个真实精度用例一个都不会跑，CI 照样绿。**

根因是 marker 的粒度语义：`@pytest.mark.foreach_abs` 打在测试函数上，等于给该函数生成的全部用例
（每 dtype、每条 list length、每个 shape）×全部算子都打上同一个标签。占位函数上叠了 58 个 `foreach_*`，
看起来"文件有 marker"，实际函数级叠 marker 只能让每个算子选到**同一个集合**，无法区分算子。
`tests/test_foreach_ops.py` 早就用了正确写法：marker 落在 `pytest.param` 上（`PARAMS = [pytest.param(k,
marks=getattr(pytest.mark, _marks_for(k))) ...]`，第 128 行），本文件从来没这么写过。

修法（纯增量，追加 54 行/改 19 行）：

```python
def _op_params(names, suffixes=("",)):
    return [
        pytest.param(name, marks=[getattr(pytest.mark, f"foreach_{name}{s}") for s in suffixes])
        for name in names
    ]
```

- 17 处 `parametrize("name", ...)` 改成 `_op_params(...)`；in-place 测试传 `suffixes=("_",)`，
  同时参数化 in-place/oop 的注册测试传 `("", "_")`。
- 不带 `name` 参数、但改共享执行器也必须跑的家族级不变式（三条 launch-count），改用
  `_mark_all_unary` 在函数上叠全套 marker——**marker 是标签不是过滤器**，匹配多个也只跑一次。
- 占位函数上那 58 个叠 marker **必须保留**：`check_operator_markers.py` 用 ast 走
  `FunctionDef.decorator_list`，看不见 `pytest.param` 的 marks。

验证（四条，缺一不可）：

| 检查 | 结果 |
|---|---|
| 收集 node id 前后对拍 | 489 / 489，`diff` 为空（证明只加标签、没增删用例） |
| `-m "<145 derived>"` | 1/489 → **488/489**（剩的 1 条就是占位） |
| 单 marker 抽样 | `foreach_abs` 26、`foreach_sin_` 8、`foreach_abs_` 7 |
| 全选中集跑一遍 | `488 passed, 1 deselected in 2.68s` rc=0 |

全 `tests/` 口径：`-m "<derived>"` 从原来的 452 条（几乎都是 `test_foreach_ops.py`）变成 **939/110385**，
即本次 unary 改造补上了 487 条原本静默漏跑的用例。

### 可迁移的判据

- **"CI 会选到我的改动"必须用真实 `-m` 表达式数一遍收集结果，不能看到 marker 就假定选到了。**
  marker 打在函数上和打在参数上，在 `--collect-only` 的 id 列表里看起来一样，选择结果可以差 488 倍。
- **改造 marker 粒度的验收标准是"收集 id 集合不变"**，而不是"测试通过"。先 `--collect-only -q` 存
  before/after 再 `diff`，能一次性排除"顺手漏改/多加了用例"。
- 这条同时是一次 **CI 静默漏跑**缺陷的实例：绿着的 CI 不代表测试跑过，`deselected` 数要看。

## `*_list_length` 行的主机路径已无油水：可移除的 Python 项全在曝光窗以下（2026-10-21 负结论）

`ForeachUnaryListLengthBenchmark` 的 18 格（3 shape × 3 length × 2 dtype）逐格审计
（`work/coord/listlen/`，BASE `0374fb91` vs CAND `20cfffe0`）：

| 行 | BASE 中位 | CAND 中位 |
|---|---|---|
| `foreach_abs_list_length` | 0.4668 | 0.5737 |
| `foreach_sin_list_length` | 0.4703 | 0.5268 |

决定中位数的是 shape∈{64, 1024}、len=16 的 4 格（它们正好占中位排名的 7–10 位）。而这 4 格里整个
Python 函数体只有 35–37 µs 主机时间（`empty_like` 22.6、谓词 2.8、元数据 4.6），**在
`use_gems()`+dispatcher 之下测出来只贡献 5.8 µs**——因为隐藏主机窗口是 42.7 µs，窗以下的主机工作
不进入计时。真正曝光的只有 `use_gems`+torch dispatcher 那一层（约 5.5–6.5 µs：带 dispatch 45–48 µs
主机 / 9.5–13.5 µs 计分，直调 42 µs / 6.4–6.8 µs）。

`_pack_ok` 在所有格里都是 false（`max_numel ≤ 65536 < _PACK_MIN_ELEMS = 1<<20`），p4 kernel 根本没启用。
len=128 的 6 格占 33% 的格子、**0% 的中位权重**；要进前 10 得从 240–258 µs 压到 ≤115–136 µs，
而其中 173–184 µs 就是 128 次 `empty_like`，同时 ATen 自己处理 128 个张量只要 99–115 µs。
中位数的物理上限约 **0.93（abs）/ 0.90（sin）**。

### 可迁移的判据

- **先算"这一项暴露了多少"，再决定要不要优化它。** 主机 µs 不等于计分 µs：42.7 µs 窗以下的
  Python 工作叠加到什么程度都看不出来，此时"再省 20 µs 主机时间"是零收益。
- **审计要按"对中位数有权的格子"排序，不是按格子总量。** 18 格中 6 格（len=128）有权重 0，
  4 格（len=16，小 shape）就是整个中位数。
- 两个真实杠杆（都不在 `foreach.py` 范围内）：dispatcher/拦截开销（约 5 µs × 4 格）与 128 张量
  列表的整体分配策略（约 120 µs，需另立工作项，且见上文单缓冲否决）。

## 优化幅度要对着"用户那张表来源的树"报，不是对着最近的基线（2026-10-21）

同一个合并结果，换个基准报出来的数会差 100 倍。三种口径，同一台 H20、同一套
`do_bench`/`BenchMode.KERNEL` 口径：

| 基准腿 | 含义 | ops | median | <1.0 | 结论 |
|---|---|---|---|---|---|
| `b2_base_run1.json` / `c_base_1.json` | 用户 144 行表来源的那棵原始树 | 85 | **0.4913** | 76 | 优化前 |
| `merge1/final_base_r1_s1.json` | `0374fb91`（已含早期若干优化） | 147 | 1.6624 | 13 | "最近基线" |
| `merge1/final_cand_r1_s3.json` | 合并态 | 147 | **1.6777** | 8 | 优化后 |

- 对原始树：common 85 个算子 **85 提升 / 0 回退**，median **0.4913 → 1.6649（3.39×）**，
  <1.0 从 76 降到 6。
- 对 `0374fb91`：median 只从 1.6624 到 1.6777（+0.015），看上去"几乎没干活"。

**判断**：`0374fb91` 已经吃进了大半优化，它只能回答"这一轮新提交有没有回退"；
回答"加速比到底提升了多少"必须用同机器、同口径、来自用户表格那棵树的腿。
`c_base_1` 与 `b2_base_run1` 两条独立腿给出 0.4873 / 0.4913，互证可信。
换口径时报数要同时给基准腿的文件名和它的 median，否则这个数字没有意义。

**更一般的规则**：任何"提升了多少"的结论，先问"基准腿是哪棵树、哪台机器、哪套口径录的"。
基线选得新，收益会被自己之前的成果吃掉；基线换机器/换口径，数字直接不可比。

## 逐算子分数是 cell 中位数：先算清"中位是哪两格"，再决定优化谁（2026-10-21）

一个算子的分数 = 它所有 cell 的 `speedup` 中位数。cell 数为偶数时中位是升序第 `n/2`
和第 `n/2+1` 格的平均，于是**只有中间那两格决定分数**，优化底部或顶部都白干。实测两个反例：

- `foreach_abs_list_length`（18 格，median 0.602 = 第 9、10 格 `(0.599, 0.605)`）：
  N=128 的 6 格是 0.42~0.43（我们 243~253 µs，ATen 104~113 µs），把它们全部修到 7×
  也只是把底部六格挪走，中位仍由 N=16 的两格决定 → **median 一格不动**。
  真正能动 median 的是 N=16 的 (64,)/(1024,) 四格（0.558~0.605），以及 N=1 的四格（0.946~0.994）。
- `foreach_add_list`（9 格，median 0.980 = 第 5 格）：256² 三格 0.833/0.882/0.947 是唯一短板，
  512²/1024² 的 fp32 已经是 1.155/1.010。省 2~4 µs 把 256² 抬到 1.0，median 才过 1.0。

**做法**：拿到一个 <1.0 的算子，先把它的 cell 按 speedup 升序排开，标出中位那两格，
再判断"要动的是哪几条 cell、需要省多少 µs"。否则会把力气花在影响不到分数的大赢/大输格上。
配套：底部格子若是被 ADR 已否决的地板（如 out-of-place 的 N×`empty_like`），
直接换目标，不必再试。

## 打分口径先对齐"用户那张表的行集合"，再谈谁低（2026-10-21）

board 有 147 个算子，用户表只有 144 行。差集是三个**表里根本没有**的算子：

- `foreach_abs_list_length`（0.602）、`foreach_sin_list_length`（0.640）——`*_list_length` 轴，
  18 格 = 3 形状 × 3 长度 × 2 dtype；表里一个 `_list_length` 行都没有。
- `foreach_zero`（6.595，out-of-place）；表里记的是 `foreach_zero_`。

不筛掉这三个，报出来的数两头都错：`<1.0` 从 6 虚增到 8（两个 0.60 的假短板），
median 从 1.6829 压到 1.6777，同时 min/max 又被 `foreach_zero` 的 6.60 拉开。
`board.py` 已加 `--in-scope`（按 `targets.json` 过滤），报数一律带这个开关：

| 腿 | in-scope 144 | median | <1.0 | min |
|---|---|---|---|---|
| `merge1/final_base_r1_s1`（`0374fb91`） | 144 | 1.6642 | 11 | 0.837 |
| `merge1/final_cand_r1_s3`（合并态） | 144 | **1.6829** | **6** | 0.937 |

**教训不是"多看了两个算子"，是把旁支指标当成了目标。** 我据此派了一条专攻 N=128 每张量成本的 lane；
而按 cell 中位数（见上一节）那条 lane 本来就不可能改变 abs/sin 的分数，现在连"能不能被算进去"
都不成立——两重无效。派 lane 前的固定动作：**先确认目标算子在用户的表里**，再确认它的哪个 cell 构成分数。

顺带一个口径事实：`benchmark/summary_for_plot.py` 只输出**分 dtype 的平均**（`calculate_avg_speedup_over_dtype`），
仓库里没有任何"每算子一个数"的归约实现。所以那张一行一个数的表是外部脚本做的，
median 还是 mean 无法从代码确证。稳妥做法是**两边都抬**：抬 256²/512² 也抬 1024²，
不要押注只有一种归约会成立。

## 先证明计时器测的是算子，再谈优化（2026-10-21，foreach 板）

一个 lane 花了两小时测出来的"2.52 µs/张量、16 µs 截距、强制打包更慢"整条故事都是假的。
原因不是分析错，是**计时器测的是机器争用而不是算子**。

### 1. 用 `torch.testing.do_bench` 探针证实"打分器看得见主机时间"

在 `_foreach_add` 前后注入已知量的主机忙等，看回报延迟动不动：

```python
def burn(us):
    end = time.perf_counter_ns() + us * 1000
    while time.perf_counter_ns() < end:
        pass
fn = lambda e=n: (burn(e), torch._foreach_add(a, b))
```

注入 0/20/60 µs → 报出 20.45/41.70/80.74 µs（256²）、20.16/41.17/81.22（512²）、
34.14/54.75/94.34（1024²）。**1:1。** 打分用 `triton.testing.do_bench(return_mode="median")`，
所以主机侧省下的 µs 会等量反映到分数上——主机侧确实是可优化面。

（注意：不能推断"所有尺寸都有 1:1"。这个结论是**对 foreach 板的这些尺寸**测出来的；
旧板子上的 ≈42.7 µs 隐藏窗口模型可能仍然成立，别跨板套用。）

### 2. `time.perf_counter` 循环可以用——但要先证明它没被污染（本节 2026-10-21 晚间更正）

早前版本这里写的是"wall 循环在这台机器上不可用"，依据是同一进程内 ATen 的 wall 也是 53.60 µs。
**那个依据是错的**，而且它自己就露了马脚：ATen 53.60 与 ours 53.63 只差 0.03 µs。
一个 C++ 实现和我们 Python 实现的主机成本差 0.03 µs，不可能是真的——那种"两个臂被同等拉长"
的自洽，最可能是 ATen 臂其实落在了 `with flag_gems.use_gems()` 里（打到了我们的 kernel），
或者两侧都被同一份争用罩住。

正确做法是**同时打三个表**，让它们互相作证：

```python
w0, t0, c0 = time.perf_counter(), time.thread_time(), time.process_time()
for _ in range(ITERS): fn()
wall  = (time.perf_counter() - w0) / ITERS * 1e6   # 墙钟
thr   = (time.thread_time() - t0) / ITERS * 1e6    # 本线程 CPU
proc  = (time.process_time() - c0) / ITERS * 1e6   # 全进程 CPU（含驱动线程）
```

重测（`_foreach_add.List`，fp16 256²，N=16，ATen 臂在 `use_gems` 之外）：

| | wall | thread | process | do_bench |
|---|---|---|---|---|
| ours | **55.63** | 55.63 | 55.63 | 22.14 |
| ATen | **28.70** | 28.70 | 28.70 | 21.15 |

三表完全相等 ⇒ 整个循环期间进程 100% 占着 CPU、没有被调度出去 ⇒ **这个 wall 是可信的**。
ours 的主机成本确实是 ATen 的两倍（55.6 vs 28.7），这是真事实，不是伪影。

**教训**：判"计时器坏了"要有独立证据（三个表是否一致、ATen 臂是否真的走 ATen），
不能只看"两个臂一样慢"。看到两臂数值近到 0.03 µs 时，先查臂是否真的分开。

### 3. 用真实 harness 的 cell 表复盘"分数为什么低"（本节 2026-10-21 晚间更正）

`pytest benchmark/test_foreach_ops.py -m foreach_add_list --record json --output …` 的
cell 表是 `speedup(our_us/aten_us)`。

早前版本说 `foreach_add_list` 0.991 是 `set_more_shapes()` 加的三个 **1024 元素**形状造成的
（ATen 5.7~10.0 µs，我们恒 ~22 µs → 0.25~0.46）。**那三格不在被打分的九格里**——它们来自
另一种 harness 配置。直接读打分记录（`median_cells.py`）得到的真相是：

```
0.980 foreach_add_list float16 (512, 512) n=16  cell 0.980  ours 24.61  aten 24.13  gap +0.48
```

中位那一格是 **fp16 512²、gap +0.48 µs**；256² 三格才是最差的（0.833 / 0.882 / 0.947，
gap +1.28~+4.22）；1024² 三格已全部 >1.0。其余 sub-1.05 的算子同理：16 个"决定中位数的格"里
**10 格是 fp16 512²**，gap 全在 +0.37~+1.79 µs。

**教训**：一个算子的分数是它各格 speedup 的**中位数**，所以只有中间那一两格能推动它。
拿"最差的那几格"当原因是常见错误——先跑一个脚本把**中位格**点名，再谈优化。
另外，跨 harness 的两份记录（`one_op.json` 和完整 leg）不能混着归因，形状集合都不一样。

### 4. 先测噪声地板，再决定"低分"值不值得修

同一份代码跑两条腿（同 GPU、间隔约 70 分钟）比分数：

| 对 | ops | |Δscore| median | p90 | max |
|---|---|---|---|---|---|
| base 腿 a1 vs a2 | 143 | **0.022** | 0.071 | 0.242 |
| cand 腿 b1 vs b2 | 143 | **0.039** | 0.164 | 0.641 |

base 的 cell 级 |Δspeedup|：median 0.016 / p90 0.093 / p99 0.224 / max 0.574。

所以 0.937、0.939、0.980 这种"<1.0"和 1.02~1.15 的差异，**在同代码 p90 噪声带内**。
按"有几个算子 <1.0"派 lane，是在追噪声。能量化、能验收的只有 cell 级 µs 差
（例如 ABBA 读出的最好 −20.64 µs、最差 +3.49 µs），而不是算子分的小数点后两位。

**固定动作**：任何"这版比那版好/差"的结论，先跑一次同代码双跑拿到本机当日噪声带，
再看差异是否落在带外。落在带内就写"无法区分"，不要写"提升 0.01"。

### 5. `do_bench` 对主机受限的调用是**双峰**的（2026-10-21，本轮最关键的一条）

`do_bench` 每一轮在计时前先跑一个 `clear_cache` 大 kernel，于是主机有时间跑到设备前面，
[start_event, end_event] 区间里常常**只剩设备时间**；可一旦主机没跑赢，整个主机成本又会
全部落进区间。同一进程、同一份张量、同一个 `.List` 调用，前后两次读到的数：

```
ours  torch._foreach_add   wall 54.76  bench 20.38  +20us 40.67  +60us 80.86
ours  aten .List           wall 56.25  bench 69.18  +20us 118.83 +60us 169.65
aten  torch._foreach_add   wall 25.86  bench 21.41  +20us 21.34  +60us 38.08
aten  aten .List           wall 27.67  bench 21.28  +20us 21.38  +60us 40.48
```

读法：
- **ours 的 bench 在 20.4 和 69.2 之间跳**，两个数对应同一件事的两种状态（隐藏 / 暴露）。
  这就是 394 条历史腿里同一格 10.72~91.98 µs 的机制。
- **ATen 吸收得掉 +20 µs 的注入**（21.41 → 21.34），要到 +60 才漏出 17 µs；
  我们的 56 µs 主机成本已经贴着吸收上限，注入多少漏多少。
- 所以主机成本**不是"看不见"，也不是"1:1"**，而是有个隐藏容量：低于它就完全免费，
  高于它就从双峰的坏那一侧算分。

**可操作的目标不是"主机越快越好"，而是"主机成本压到隐藏容量以下"**：本机上 ATen 在
27 µs 时稳在吸收区内、我们在 56 µs 时贴着上限。把 ours 压到 ~40–45 µs 以内，就能像 ATen
一样稳定落到好的那一侧。这条比"再削 1 µs"有量级差别。

**验收要求**：`do_bench` 单次读数不能作为结论（双峰）。至少连测 5 次并**同时报告两个峰**，
或者用 wall/thread/process 三表做主机侧验收，再用 5 次 `do_bench` 看是否离开坏的那一侧。

### 6. `python3 -I` 会让 gpu-lane 静默换掉被测的树（2026-10-21，差点写成结论）

`gpu-lane.sh` 用 `PYTHONPATH=<tree>/src` 把被测代码送进容器，而 **`python3 -I` 蕴含 `-E`，
会把 `PYTHONPATH` 丢掉**。于是在 `-I` 下 `import flag_gems` 静默命中
`/usr/local/lib/python3.12/dist-packages/flag_gems`（5.4.0.dev625，比共享执行器还早，
根本没有 `utils/foreach.py`，也就**没有 override** `_foreach_add.List`）。量到的是 **ATen 本身**：

```
                  -I 实测（其实是 ATen）   正确树（ours）   ATen 拟合
binary  N=1              9.06                19.26           8.67
binary  N=16            27.74                55.91          27.2
```

`-I` 那一列和 ATen 拟合几乎重合，但当时它看起来像"我们的路径其实只要 27.7 µs"，
我差点把"融合扫描没意义"当成结论发出去。**判据是 2× 的好消息**：任何比预期快一倍的读数，
先证明它跑的是哪份代码。

**固定动作**：所有探针脚本第一行打印并断言 `flag_gems.__file__` 指向目标 worktree；
gpu-lane 下**不要加 `-I`**（需要隔离时用 `-E -s` 之外的手段，或直接不隔离）。
`python3 -I` 原本只为解决"脚本目录不在 sys.path"，而 gpu-lane 的 `-w <tree> + PYTHONPATH`
已经解决了导入问题，两者叠加反而互相拆台。

### 7. 主机成本按**位置**线性，不按张量数（2026-10-21）

同一进程、同一棵树，N ∈ {1,2,4,8,16,32}，256² fp16：

```
binary  _foreach_add.List   17.21 + 2.39*N us   (N=16 -> 55.91)
ternary _foreach_lerp.List  17.03 + 2.70*N us   (N=16 -> 60.55)
ATen 参照                    6.40 + 1.30*N us   (N=16 -> 27.2)
```

三元路径扫 **3N** 个张量，只比二元路径（2N）贵 **+0.31 µs/位置**。所以成本不是
"每扫一个张量多少"决定的，而是每 N 位置有一份固定开销，扫描只占其中一小块。
`_launch_ternary_group` 早就是"融合"形态（复用 `_ternary_homogeneous` 已经拼好的
`operands` 做一次星号解包的指针 run，连续性检查用 `all(map(...))` 不落 list），
它和没融合的二元路径一样贵——**融合扫描的收益因此远小于直觉**。

可回收上限：ATen 的 1.30 µs/位置里包含它自己每个张量的 `empty_like`，这部分我们同样要付、
拿不掉；我们的超额是 1.09 µs/位置 ≈ N=16 时的 17 µs，这是任何主机侧改动能拿回的**全部**。
另一半是**常数项**：拦截 17.2 vs 6.4，差 10.8 µs，完全不随 N 变化，属于 Triton 提交框架
（meta 上传、cache 查找、launcher 入口）——N=1 时我们 19.3 对 ATen 8.7，扫多少张量都无关。

**教训**：量出斜率之后一定要同时读拦截项；只盯斜率会把"每位置贵一倍"误当成全部问题。

### 8. monkeypatch 替身会**反转**结论：view 当输出目标其实是免费的（2026-10-21，自我更正）

上一节之后我把 out-of-place 的差额算成"ATen 只付 0.83 µs、我们付 13.1 µs"，并据此
去查一条"一缓冲区 + `unbind`"的路。`alloc_gain.py` 的 D 臂（view 预先造好、零分配）比
照常发货慢 9 µs，看起来证明"view 当 kernel 目标有代价"。**这个结论是错的**，它来自
替身本身的成本：D 臂把 `torch.empty_like` 换成了 Python 闭包（拼 `(shape, dtype, device)`
做 key + 查表 + 取模），每张量多花约 0.5 µs，16 张就是 8 µs。

免 monkeypatch 的干净做法：**跑 in-place**——两个方向都不分配，唯一的区别就是
目标是叶子还是 view。512²/1024²，冻结 5 次 `do_bench` 取最小值：

```
                    leaves    views(预造)   unbind(每次)
512^2  fp16  aten   15.26      15.20          27.90
             gems   15.10      15.23          28.26
512^2  fp32  aten   24.51      24.38          35.94
             gems   24.51      24.42          35.55
1024^2 fp16  aten   39.20      38.98          48.78
             gems   39.23      39.01          48.96
1024^2 fp32  aten   74.37      75.30          74.37
             gems   74.46      75.39          74.56
```

**view 当目标是免费的**（差值全在噪声内），所以"一缓冲区"路线的唯一成本就是造 view 的时间：
wall 表 `16×empty_like 22.25`、`1×empty 2.28`、`unbind(held) 10.02`、`1×empty+unbind 13.00`、
`1×empty(total)+split 15.74`。即 **13 µs 是"造 16 个输出"的下限，两条路线撞同一个数**，
一缓冲区不省也不亏（arm C 实测 38.27 vs 29.44 的"更慢"同样是替身开销）。

**同时更正的第二个数**：`entry_ab.py` 报的 ATen in-place 512² fp16 = 25.63 是偏高的，
干净测量是 **15.26**。于是差额不是 13.1 µs 而是 **2.2 µs**：

```
out-of-place = in-place(GPU 约 15 µs) + 16 次分配
ATen  26.46 = 15.26 + 11.2     我们 28.51 = 15.10 + 13.4
```

ATen 每个分配约 0.70 µs，我们约 0.84 µs——**我们和 ATen 付的是同一种钱**，超额只有
0.14 µs/张。而 in-place 家族（`*_` 变体）四格全部与 ATen 持平（15.10 vs 15.26 等），
说明 in-place 已经没有余量，余量全在 out-of-place 的 Python 前导段里。

**固定动作**：
1. 结论依赖 monkeypatch 替身时，必须再用**结构性免替身**的构造复验一次（这里是
   "in-place + 预造 view"），否则替身开销会被误读成被测路径的开销。
2. 派生数值（"ATen 只付 0.83"）在写进排期前，用第二种互不相干的测量交叉验证。
3. 判"这一格到顶了"要给出**分解式**（GPU 底 + 分配 + 前导），而不是只给差额。

**分配构造器也已到底**（同一 wall 表，600 次中位数，512² N=16）：`list(map(torch.empty_like, a))`
22.46 µs 是最便宜的一种；`[empty_like(t) for t in a]` 22.99、`map` 不加 `list()` 23.01、
`torch.empty(t.shape, dtype=dt, device=dev)` **33.97**、形状预取表 30.50，
`torch.empty(同一 shape)` 也要 30.07。**`torch.empty` 的关键字参数要过 `TensorOptions` 解析，
比 `empty_like` 贵约 7 µs/16 次**；而 `empty_like` 的 `preserve_format` 分支并不贵。
所以 out-of-place 那 2.1 µs 只能从**前导段与启动路径**里出，不在分配上。

### L-062 算子 id 去下划线时，`ops/<op>.py` 的文件名也必须去掉：否则派生器凭空造出一个 `underscore_<op>` 算子

**场景**：按审阅要求把 `conf/operators.yaml` 的 `id: _foo` 改成 `id: foo`，`tests/test__foo.py`、
`benchmark/test__foo.py` 一并改名，但漏了 `src/flag_gems/ops/_foo.py`。

**现象**：`tools/ci_checks/derive_changed_operators.py --ops-only` 把 **ops 模块的文件名 stem**
当成一个算子 id 输出，于是一次改动派生出两个算子：`foo` 和 `underscore_foo`。后者在
`conf/operators.yaml` 里不存在，`check_operators_yaml` / `check_operator_markers` /
`check_aten_operators` 会把它当"不在注册表里的 id"过滤掉（打印 "1 changed operator(s)" 而不是报错），
**所以 CI 可能是绿的，而派生器已经错了**。#7337/#7338/#7339 三个分支都复现了同一条：
改名前的 `derive_changed_operators --ops-only` 多输出 `underscore_shape_as_tensor` /
`underscore_version`，改完 ops 文件名后只剩 `shape_as_tensor` / `version`。

**教训**：一次"去下划线"是**四处**不是三处——`conf/operators.yaml` 的 `id:`、`tests/test_<id>.py`、
`benchmark/test_<id>.py`、`src/flag_gems/ops/<id>.py`（外加 `ops/__init__.py` 的 import 路径）。
`for:` 与 `_FULL_CONFIG` 的**键**始终保留 ATen 下划线，那是 dispatch 名不是算子 id
（见 #7341 的 `52e0505b9`，键改错会让注册静默失效、CI 仍绿、调用 segfault）。

**证据**：`/data/lida/flagGems-cws/worktrees/nv-_shape_as_tensor` 改名前派生输出含
`underscore_shape_as_tensor`，`git mv src/flag_gems/ops/_shape_as_tensor.py src/flag_gems/ops/shape_as_tensor.py`
后输出只有 `shape_as_tensor`；`nv-_version` 同型。

**已沉淀**：本条连同 L-063 写入 [nv66-progress](nv66-progress.md) 的 #7337/#7338/#7339 修复节。

### L-063 去下划线的 id 可能撞上包内已有标识符：`version` 会遮蔽 `from packaging import version`

**场景**：#7339 把 `_version` 的实施函数改名为 `version` 并加进 `src/flag_gems/ops/__init__.py`
的 `__all__`，而 `src/flag_gems/__init__.py` 顶部有 `from packaging import version`，后面三处调用
`version.parse(...)` 做版本比较。

**现象**：`src/flag_gems/__init__.py` 里的 `from flag_gems.ops import *` 会把包级名字绑定成那个
**算子函数** `version`，`version.parse` 随即 `AttributeError`；更糟的是这属于 import 期/条件期代码，
不一定被单个算子的 pytest 覆盖到。

**教训**：去下划线前先 grep 整个包有没有同名绑定（`grep -rn "^from .* import <name>\|^import <name>\|<name> = " src/flag_gems/`）。
撞名时改**我方那一侧**的引用（这里是 `from packaging.version import parse as _parse_version`），
不要为了绕开而把算子改名回带下划线——id 的形态由仓库约定决定，不由 import 方便决定。

**证据**：`/data/lida/flagGems-cws/worktrees/nv-_version` 的修复；`check_init_exports.py` rc=0、
23 tests passed、live 探针 `all_registered_ops()==['version']`。

**已沉淀**：写入 [nv66-progress](nv66-progress.md) #7339 条；无独立机检（重名是语义问题，靠 grep 清单）。

## L-064：`sort_exports --check` 不是 isort——模块名去下划线后，`ops/__init__.py` 的 import 行必须重新排序

**证据（2026-10-21，#7341 head `52e0505b9`）**：本分支把 `src/flag_gems/ops/_nested_compute_contiguous_strides_offsets.py` 改名为去下划线形式（L-062），只更新了 `ops/__init__.py` 里的模块路径，没把这一行从 `_` 前缀区搬到字母序槽位。本地链全绿（AST、`check_init_exports`、`sort_exports --check`、`check_operators_yaml`、pytest、benchmark、dispatch 探针），推上去后 CI `code-style` 红：

```
isort................................................Failed
- files were modified by this hook
Fixing .../src/flag_gems/ops/__init__.py
```

失败 step 是 `Run pre-commit`（不是 setup/checkout），所以是内容红，不是基建红。**同一缺陷在 #7338 的本地树里同样存在**（`from flag_gems.ops.shape_as_tensor import shape_as_tensor` 停在 `_scaled_mm_v2` 后面），说明这是"模块改名"的固定副作用，不是偶发。

**为什么本地没抓到**：`tools/ci_checks/sort_exports.py` 只校验 `__all__` 的顺序与完整性，**完全不看 import 语句**。pre-commit 里 isort 是另一个 hook，参数是 `--profile black -o packaging`（`-o` 是 `--force-single-line` 之外的老式写法，含义是"packaging 视为第三方"）。只跑 `sort_exports --check` 会给人"排序已查"的错觉。

**检查**（任何 `git mv` 改变了 `ops/<module>.py` 名字的 PR，提交前必跑）：

```bash
/usr/local/bin/isort --profile black -o packaging --check-only \
  src/flag_gems/ops/__init__.py src/flag_gems/__init__.py; echo $?
```

rc≠0 就直接 `isort --profile black -o packaging <file>` 让它改，然后重跑 `sort_exports --check` 确认两者不打架（isort 只管 import 块，`sort_exports` 只管 `__all__`，实测可以同时满足）。同批还要跑 `black --check` 和 `flake8 --ignore=F405,E731,W503,E203,E701,E704 --max-line-length=120`（参数取自 `.pre-commit-config.yaml`，见 [ENV-3](current-rules.md)）。

**定位基建红 vs 内容红的现成手法**：`GET /actions/jobs/<job_id>` 的 `steps[]` 里找 `conclusion=failure` 的那一步名字——`Set up job`/`robust-checkout`/`actions/checkout` 是基建；`Run pre-commit`、`derive`、`check_*` 是内容。job 日志（`/actions/jobs/<id>/logs`，需 `curl -L` 跟 302）直接给出 isort 改了哪一行。

## L-065：`do_bench` 把纯 host 耗时钳在 ~3.4 µs 地板——host 归因必须用 wall-clock 入队循环

**场景**：要拆 `_foreach_*` 共享执行器每调用一次花掉的 60 µs 主机时间。`triton.testing.do_bench`
读自 `site-packages/triton/testing.py:100-200`（非 graph 分支）：先 `fn()` 一次 + sync，再用 5 次
带 `clear_cache` 的调用估 `estimate_ms`，然后每个 rep 依次 `clear_cache(cache)` →
`start_event[i].record()` → `fn()` → `end_event[i].record()`，循环结束才 `synchronize()` 一次。

**为什么不够**：两个事件之间既包括 GPU 执行也包括夹在中间的 host 时间，**且每 rep 都刷 L2**。
对几乎不干 GPU 活的改动（少一次 Python 拷贝、少一次 dict 哈希），host 时间被异步掩盖，读数停在
~3.4 µs 的地板，看起来"没变化"。用 `do_bench` 做单点消融会系统性低估 host 改动。

**做法**：`work/coord/hostfloor/tern_wall.py` 的 `wall()`——先 `sync`，再 `perf_counter` 计时
N 次纯入队调用，最后 `sync`。N=300~20000 视单价而定。两种探针分工：
`do_bench` 给**评分口径**（host µs 在这里约 1:1 计入），`wall` 给**归因**。

**同一个坑的第二种形态**：stub 掉一整块（例如整个 `_launch_ternary_group`）得到的差值是
"这块 + stub 自身开销"之和。早先把同质门算成 9.26 µs，单独定价只有 6.8 µs——多出来的是 stub
调用本身。**先给每个零件单独定价，再拿整块差值交叉核对**，两者对不上就说明差值被污染。

**证据**：512² fp16 16 张量一次三元调用的 wall 阶梯：`61.25 µs` 全量 → `47.15 µs`
（换掉 launch）→ `32.24 µs`（整条 body 全 stub，等于 ATen 派发地板）。

## L-066：共享执行器的几个常量因子已经到底——先看这组实测，别重复"优化"

2026-10-21 在 `work/coord/hostfloor/` 用同一批张量、同一入队循环逐项定价（fp16 256²/512²，16 张量）：

| 项 | 实测 | 结论 |
|---|---|---|
| 同质门 `_ternary_homogeneous` | `6.89 µs` | 已在底 |
| 同质门·一次拼接 | `6.85` | 更慢 |
| 同质门·先去重再查连续 | `6.78` | 更慢 |
| 同质门·单趟 trip count | `9.25` | 更慢 |
| 同质门·dtype/device set + contig | `10.85` | 更慢 |
| 输出分配 `list(map(torch.empty_like, a))` | `22.98 µs` | 已在底，且是非别名写法里最快的 |
| 同一件事写成列表推导 | `23.49` | 更慢 |
| `t.new_empty(t.shape)` | `27.65` | 更慢 |
| `torch.ops.aten.empty_like.default` | `41.83` | 大幅更慢 |
| `torch.empty_strided` | `38.62` | 更慢 |
| 三元 launch 合计 | `13.81 µs` | = 前导 `7.83` + 派发命中 `5.65` |
| ├ `_pack_ok`（自身） | `0.09` | — |
| ├ grid 二维 memo 命中 | `0.09` | — |
| ├ `_device_meta` 命中 | `0.85` | — |
| ├ `_common_scalar` | `0.14` | — |
| ├ `numels` + `max` | `1.35` | 部分不可免 |
| ├ 指针 run（48 个） | `2.78` | 部分不可免 |
| └ 取当前 stream | `0.11`（triton accessor）| 树里已经用的是快的那个；`torch.cuda.current_stream(...).cuda_stream` 是 `2.22` |

**反面结论同样要留档**：把 16 个输出塞进一块 `torch.empty((16,)+shape)` 再切 16 个 view
能把分配从 22.98 µs 压到个位数、评分也能涨，但它违反执行器文档里的 no-aliasing 契约——
**不可交付，不要因为"能涨分"就重新考虑它**。

**证据**：`homog_bench.py`（含五种写法在 homog / 混合 dtype / 非连续 / 长度 1 四种输入上的
谓词一致性检查）、`launch_bench.py`、`launch_decomp.py`、`ab_packed.py` 的 `storages 16/16`。

## L-067：memo 的键类型必须钉死成热调用方实际传进来的类型，否则整条快路是死代码

**现象**：`_device_meta` 的一击缓存 `_LAST_META` 用 `last[0] == values` 比对，命中即省掉一次
dict 查找和一次 `torch.empty`。它每命中/未命中都会写回 `last[0] = list(values)`；而三元
launcher 每次都现拼一个 **tuple** 交进来。`[...] == (...)` 在 Python 里恒为 `False`，
于是**三元路径上这个 memo 从来没命中过一次**，代码看起来一切正常，没有报错、没有慢路径日志。

**教训**：
1. 写缓存时把 `last[0]` 存成 `values if isinstance(values, tuple) else list(values)`——
   tuple 不可变可直接持有，list 仍要拷贝（调用方可能复用同一个 list 再 `extend`）。
2. 任何"按身份/相等命中"的 memo，必须有测试或计数器证明它**真的命中过**（例如
   `_BINARY_LAUNCH_STATS["replay"]`）。只读代码看不出恒 False 的比较。
3. 副作用：tuple 与 list 交替调用时，`_LAST_META[0]` 会在两种类型间抖动，慢一次；
   单算子基准下无影响，混跑负载下要知道这一点存在。

**收益**：修好后三元 6 个 marker × 36 个 cell 组合在两轮 ABBA 里**全部**改善；
冷重置交错测量下每 cell 最小值 +0.70/+1.15/+1.50/+1.22 µs；512² fp16 的 wall 从 `60.49` 降到
`47.15` µs。`pytest tests/test_foreach_ops.py -k "addcmul or lerp"` 62 passed。

**同批可复用的两个手法**：`_resolve_scalars` 对"整表都是同一个精确 float"的 `list` 直接返回
入参本身（省掉拷贝 + `_common_scalar` 的相等扫描，`list.count` 在 C 里做同一件事），前提是
下游只读——要用 grep 逐个消费点证明"只读"，不能靠推测；`_launch_binary_group` 的
`values` 用 `extend` 分段追加代替四次拼接（拼接会把每个整数多走一遍并多分配三个中间 list）。

## L-068：head 可能被别人改（维护者点 Update branch），本地 worktree 会静默落后

**现象**（2026-10-21）：#7337 / #7338 的 head 在 09:26:38–42Z 各自多出一个
`Merge branch 'master' into nv/<op>`。我方本地 worktree 仍停在 `5464eef65` / `3bf5469c3`，
**这两条不是我们推的**。取该提交的元数据：`author=Dongxu-H`（维护者）、`committer=GitHub`
（网页按钮产物）、`parents=[我方最后一个提交, master tip d9292ad1]`、`verification=valid`。

**代价**：GitHub 上 head 变了，而本地 `git log` 还停在旧提交——只看本地会以为"没变化"，
只看账本会继续拿旧 head 的 `pending` 当现状。这次旧 head 上还有一次 `robust-checkout` 全链路
失败（`all links failed after 30 rounds`），若不复核 head 就直接按 §1.1 报"基建红、请人类
Re-run"，等于报了一个已经不存在的状态。

**该 merge 带来的内容**（`compare 旧head...新head`）：36 个 master 提交、138 个文件，
其中 `.github/actions/robust-checkout/action.yml`（connect 超时 10→15s，来自 `b0b454972`）、
`linter.yml`、`unittest.yaml`、`command.yaml`（+252/-63）以及 `ab46c33a1 ci: migrate local
actions to FlagOps shared actions` 都在内。**这是"维护者想让分支跑上新 CI 基础设施"的合理
推断，但推断不是证据**，账本里只写身份与时序。

**教训**：

1. **每个 tick 的第一件事是比对 `pr_gate.sh` 打印的 `head=` 与账本记录的 head**，不一致就是
   head-move，旧结论全部作废。已落成规则 [HEAD-MOVE-1](current-rules.md)。
2. 本地 worktree 用 `git fetch origin <branch>` + `merge --ff-only` 跟上；**不要 `reset --hard`、
   不要 `stash` 往返**——往返会静默丢改动（已记过）。
3. 别人带来的 merge commit 不 revert、不 `--force`：那会把维护者刚合进来的 CI 修复一起丢掉。
4. `committer=GitHub` 是"网页按钮干的"的可靠特征，比自己猜"是谁推的"更省事。
5. 预写的回复/推送计划里凡是钉了 `expected_head` 的，head-move 后一律重新取数；工具自阻断
   是特性不是故障。

## L-069：两腿 ABBA 会把机器漂移读成回归；腿内离散度必须一并记录

**现象**（2026-10-21，二元备忘补丁验收）：4 腿 ABBA（每边 2 腿）报 `foreach_add_scalar`
256²/512² **6 个 cell 变差 0.921–0.965**，看起来是一次真回归。改成 6 腿漂移对称序
`b c b c b c` 重跑后：几何均值 **1.0264**、**0/9 joint-slower**、3/9 joint-faster。
拆开腿看原因——**基线腿自身的离散度 5.17%，候选腿只有 1.34%**；4 腿那轮是会话/顺序污染。

**判据**：

1. 差异 **< 5%** 的 cell 不能只靠 2 腿 ABBA 下结论；要漂移对称交替（`b c b c b c`），
   并按"每边取腿内最小值"算 joint-faster/joint-slower，这个统计量比几何均值抗漂移。
2. **输出每边的腿间离散度**。基线腿离散度远大于候选腿时，那一轮的结果只能当作顺序证据，
   不能当作算子证据。
3. **单腿离群直接废弃该 cell**：`add_list_` bf16 256² 的基线腿 `b1=0.03285ms` 比同边
   `b2=0.00819ms` 大 4 倍（其 harness speedup 0.64 vs 2.57），据此算出的 2.596× 是伪值，
   **不要引用**；对 `b2` 算是 1.036。
4. 报告里"哪些 cell 变差"必须附带该 cell 的腿间数据，否则下一个人会像本轮一样先怀疑代码。

**顺带**：`_foreach_*.List` 对 0-dim 元素在**基线上**就是不稳定的（`probe_zerodim_list.py`
基线 maxdiff 2.8e32–4.1e32 且每次调用都变），候选版错但有界（10.75–17.0）。这是既有缺陷，
不要记到本批补丁账上；但也说明"混合 dtype/0-dim"探针只能看有界性，不能当 bit 正确性判据。

**身份备忘**：备忘化的 launcher（把 `compiled.run` 捕获进闭包）**必须包在 try/except 里**，
失败时清备忘并落到下一层（启动缓存 → 新 dispatch），而不是让异常穿透到算子调用方。
本轮 `_LAST_BINARY_REPLAY` 的命中分支最初没有保护，验收把它列为残余风险 1，已补为
`7cddf643`（两层降级：备忘抛错 → 清备忘 → 缓存条目再抛错 → pop key → 真 dispatch）。

## L-070：head-move 后只改 `expected_head` 不够——正文里的"现场断言"会一起过期

**现象**（2026-10-21，#7338）：维护者把 master 合进分支后，#7338 在新 head
`a1e6b4c275cd` 上达到 required 4/4。预写的回复正文仍在 `3bf5469c3fbe` 上，且带着一句
`**Not verified:** CI on this head was still running when I posted this`。当时若只把 plan 的
`expected_head` 换成新 head 就发，`reply_once.py` 的五道前置**全部会通过**——它查的是 head、
评论哈希、required 绿、去重标记，**不会查正文里写的现场是否还成立**。那就会在"CI 已 4/4 全绿"
的 head 上发出一句"CI 当时还在跑"。

**同一段正文里还有第二处会过期的东西**：改动量。我们那条提交自身是 `6 files +55 −71`
（`git show --stat 3bf5469c3`），而分叉点之后的整条分支是 `65 files +3893 −335`
（`git diff --stat 3bf5469c3~1 a1e6b4c2`，含维护者的 merge）。**两个数字都对，但含义完全不同**：
一个属于"我们的提交"，一个属于"这条分支自基点以来的全部变化"。正文若只写"6 files"而不说是
哪条提交的，head-move 之后读 PR 页面的 reviewer 用 GitHub 的 "since your last review" 或
base...head 复核，会得到完全不同的数字，于是整段可信度被质疑。

**教训**：

1. head-move 后**逐句复核正文**，不是只换 SHA。按三类筛：① 钉了 head 的（标题、marker 尾部）；
   ② 带时态/进行时的（"still running"、"pending"、"尚未合并"）；③ 可被重算的数字（diffstat、
   测试通过数、required 计数）。三类都要在新 head 上重新取数。
2. **diffstat 必须绑定到具体提交**，写成"`<sha>` 自身：N files +X −Y"，不要写"本 PR 改了 N 个文件"。
   维护者一旦往分支里合 master，后者立刻失真而前者仍然成立。
3. 发送前再做一次"这句话现在还是真的吗"的通读；`reply_once.py` 的前置不含这一项，
   **机器不会替你发现，这是人的（代理的）责任**。
4. 旧 plan / 旧正文**保留不删**，作为 head-move 的取证；新一套另存 `-h2` 后缀的 plan 与正文，
   回执里注明 `note: plan re-pinned after maintainer Update branch`。

**残余风险（已记录，不修）**：降级路径假设"抛错的 launcher 什么都没入队"。注入一个
"先入队再抛错"的假 launcher，原地算子会**重复应用一次**（外置算子幂等所以看不出来）。
真实的 Triton 陈旧 launcher 是在入队前抛错，所以这个前提成立；且原行为是把异常抛给调用方，
降级仍然更好。任何"重试 launcher"的实现都要先问：失败前是否已入队。

## L-070：验收分是"每个算子的 9 格中位数"，所以只要优化那个中位格

**结构**（`benchmark/test_foreach_ops.py`）：每个二元/三元算子 3 个 shape × 3 个 dtype = **9 格**，
算子得分取这 9 格 speedup 的**中位数**（不是均值、不是最小值）。`DEFAULT_SHAPES` 从
`(256,256)` 到 `(1024,1024)`，GPU 工作量差 16 倍，而**主机开销与 shape 无关**（永远是 16 个张量）。
于是 9 格必然按 shape 单调排序：`256² < 512² < 1024²`，**中位数就是三个 512² 格的中位数**。

**实测**（`merge1_abba/a2.json`，12 个低于 1.0 的算子）：每个算子的 `256²` 三格最差
（0.68–0.95），`512²` 三格居中，`1024²` 三格最好——其中 **fp32 全部 ≥ 1.0**（1.09–1.16），
因为 fp32 的 GPU 工作量最大、主机时间被完全掩盖。所以"低于 1.0"不是因为算法差，
而是因为**在 GPU 工作量小的格子里，Python 主机路径比 ATen 的 C++ 路径慢**。

**由此得到的判据**：

1. **先算"要达到 0.95 还差几微秒"**，再决定要不要动手：512² fp16/bf16 差
   1.0–4.8 µs（`lerp_scalar` 只差 0.05，`lerp_list` 只差 0.2，基本已到手）——
   在 47 µs 的主机路径上这是 2–10%。
2. **A/A 噪声中位数 3.82%、p90 7.9% 的延迟抖动**（见 L-069）意味着 4–9% 的差
   **单腿测不出来**。同一格两次不同腿的读数可能差 14%（`addcmul_scalar_list` bf16 512²
   在 a2.json 是 0.812、在 07f406f8 的 A/A 里是 0.930）——**必须用当前 head 重测，
   不能拿旧面板当现状**。
3. 不要为 256² 优化：那三格要追的是 7–10 µs，而同样的主机削减会同时改善 512²，
   所以**主机时间是唯一杠杆，512² 是唯一计分的落点**。
4. 若某格已 ≥1.0（所有 1024² fp32），不要再碰——它已经在拉高中位数。

**这条对"要不要继续深挖"是决定性的**：在允许改的文件里把主机路径削 1–3 µs 就能让
`lerp_*` 和部分 `add_*` 跨过 1.0；而要把 12 个算子全部推过 1.0 需要削到 5 µs 档，
那已经接近 `empty_like ×16 = 23.85µs` + 同质门 7.85 + 启动 13.98 的算术下限。

## L-071：想绕开 Python 派发层时，C++ 注册这条路在本仓是"有框架但没实现"

"`torch.library` IMPL 派发层太慢，改成 C++ 注册"这个想法，**查一遍就能否掉，不必试**：

1. **唯一的原生入口是 `cpp_patched_ops`**。`runtime/op_registrar.py` 的
   `config_filter()` / `extract_include_config()` / `register_impl()` 都有一条
   `if op_name in self.cpp_patched_ops: continue`——即"这个算子已经由 C++ 侧注册，
   Python 侧别重复注册"。值来自 `config.py` 的 `aten_patch_list`。
2. **`aten_patch_list` 只在 `USE_C_EXTENSION=1` 且存在已编译的 `c_operators*.so` 时非空**
   （`config.py:43-60`）；默认关闭，所以默认路径就是纯 Python IMPL。
3. **`cpp/csrc/aten_patch.cpp` 里每一条 `REGISTER_AND_LOG(...)` 都是注释掉的**
   （add/addmm/bmm/mm/fill/max/sum/zeros/copy_/nonzero 全部注释），文件自己的注释也写明
   "today every registration above is commented out, so nothing is taken over"。
4. **`cpp/lib/` 里没有任何 foreach 内核**（只有 matmul/norm/copy/div/sum/topk 等），
   `cpp/triton_src/` 的 AOT 内核只有 binary_add/cat_copy/contiguous/copy/div/fill/zeros。
   `CMakeLists.txt` 里出现的 `foreach` 全是 cmake 循环语法，不是算子。

**结论**：给 `_foreach_*` 做原生注册 = 另写一套 CUDA/AOT-Triton 内核 + 让 CI 用非默认的
`USE_C_EXTENSION=1` 构建。验收基准不构建该扩展，所以即便写了也不会被走到。
**剩余的主机开销只能在 Python 层削**（少一次派发、少一次属性查找、少一次 `empty_like`），
不要把它当成"换语言就能清零"的问题。

## L-072：`_foreach_*` 的主机开销里已经没有"shim"可削，最大的那块由契约固定

把"派发层 shim 太慢"当假设去拆，实测结论是**否**（fp16 512²、list of 16、每腿 400 次调用、
5 腿取单侧最小值，单位 µs）：

| 量 | 值 |
|---|---|
| `torch._foreach_add(a, b)` 全程 | 53.66 |
| `torch.ops.aten._foreach_add.List(a, b)` | 55.25 |
| 直调已注册的 Python wrapper | 45.73 |
| 只做 launch | 4.70 |
| 空实现（同 op/同 key/同 schema，返回 `[]`）经 `torch.<op>` | **4.94** |
| 空实现返回 16 元素 `list(self)` | **5.86** |
| 我们的函数体 | 46.33 |

拆解：**torch 自身的派发 4.94 µs + 16 元素 `Tensor[]` 装箱 0.92 µs = 5.86 µs**，
不是 ~11 µs；`A−B=−1.6`（`torch.<op>` 绑定比 `torch.ops.aten` 更便宜，无可削），
`B−C=+9.5` 才是真正的 shim 段，而它下面 5.86 是 torch 的地板、其余是**我们自己的函数体**。

函数体里 51% 是一次 `list(map(torch.empty_like, a))`：**22.73 µs**（5 腿 24.59/22.95/22.73/22.83/22.98，
离散 8.2%），另一个 2.81 µs 是同质门 `_GROUP_TENSORS`（离散 0.8%，已在地板）。
out-of-place 语义要求 16 个独立新张量，所以这块**不可削**；批次化分配在本 build 的 88 个
`_foreach_*` 名里不存在（已在 L-071 同轮确认）。

两个被否掉的候选，别再试：

- **排除 `AutogradCUDA` key**：B 55.25→51.96（−3.3 µs），真实存在且最大，但违反 autograd 边界。
- **去掉 wrapper / `_apply_list` / `_log` / alpha 检查**：全部加起来 0.92 µs。
- **in-place 注册"更贵"**是 torch 对 `Tensor(a!)[]` 的 autograd 包装（+2.2–2.5 µs），
  我们的函数体在 in-place 上反而更便宜（17.42 vs 48.51），不是我们的注册问题。

**附带修正了仪器模型**（这一条比上面的数字更重要）：同一调用在 fp16 n=16 下
wall 52.66/52.94/52.64 µs（256²/512²/1024²，host 与 shape 无关，正确），
而 `do_bench` 中位数是 17.30/17.50/32.45 µs。即 `do_bench` 读到的是
**`max(GPU, host − 本次 L2 flush 覆盖掉的窗口)`**，不是 host 的 1:1。
所以：**host 成本用 wall 循环量，分数用 `do_bench`，两者不是同一个量**；
同时把"小格的腿间抖动"定量化——**sub-25 µs 的格子有 ±2.5 µs 的跑间噪声**，
验收板上小于这个幅度的差异不能当结论。

## L-073：out-of-place 三目族的加速比上限就是 ATen 平价，差额恰好是 N×`empty_like`

全 144 行验收板（单腿，每格自带 ATen `latency_base`）暴露一个**系统性**而不是随机的分层：

| out-of-place | cand | in-place 孪生 | cand |
|---|---|---|---|
| `addcmul_scalar_list` | 0.830 | `addcmul_scalar_list_` | 1.658 |
| `lerp_list` | 0.939 | `lerp_list_` | 1.678 |
| `lerp_scalar` | 1.017 | `lerp_scalar_` | 1.830 |
| `addcdiv_scalar` | 1.006 | `addcdiv_scalar_` | 1.839 |

孪生兄弟之间唯一的差别就是 out-of-place 必须付的 N 次 `torch.empty_like`
（L-072 实测 22.73 µs / 16 个张量，且批次化分配在本 build 不存在）。
所以这族的天花板 = **ATen 平价（≈1.0）**，不是 1.8。

**判据**：某族 out-of-place 落在 0.85–1.05、in-place 落在 1.6–1.85 时，
不要再找"算法"问题——先看是否每一格都贴着 ATen 平价。贴住了就是契约地板。
只有 in-place 也低，才说明 kernel 还有空间。

同一张板上还有 8 行 cand<1.0，全部是 0.02–0.08 ms 的小格、单格散在 0.73–1.15，
属于 L-072 的噪声带；但它们仍分别是原目标的 3.3–4.7 倍。**判"回归"要用
同一口径的 base 腿，不能拿 ATen 平价当回归证据**。

**"平价"是族内结论，不可外推**（19:28 复盘的修正）：out-of-place `pow` 族
是 1.67–2.26，`div/mul/add` 的最大元胞 3.8–4.0，都带着 16 次 `empty_like` 仍然赢。
因为平价等于"我们的 kernel 和 ATen 的 kernel 一样快"，
ATen 自己慢（`pow`、大 shape 的 `div`）的地方，out-of-place 照样能赢。
所以正确用法是：**in-place 与 out-of-place 双胞胎成对比**，差额≈分配成本 ⇒ 契约地板；
只看 out-of-place 绝对分数低就下结论会误判。

## L-074：提交前闸门要跑**仓库自己的** pre-commit 参数，纯格式改动用 `ast.dump` 证明

在 lane 头验过测试不等于集成头可提交。集成后补跑闸门才发现两类真实缺口：

1. `black --check` 要重排 4 个文件（152 行），`isort` 要修 1 个文件。原因是本仓
   **没有 `[tool.black]` 配置**（默认 88 列），而新代码按 120 列写的；
   `isort` 必须带仓库参数 `--profile black -o packaging`，
   用默认 profile 会在 master 上都误报（master 干净、cand 报错才是真问题）。
2. `flake8` 报 **E741 ambiguous variable name `l`**——本仓 pre-commit 的 ignore 是
   `F405,E731,W503,E203,E701,E704`，**不含 E741**，所以短名 `l` 会被拦。

**做法**：先 `black --diff` / `isort --check` 对**同命令的 master** 比一遍（确认差异是
本分支引入的，不是工具口径不同），再格式化，再用
`ast.dump(ast.parse(f))` 逐文件前后 `cmp`——六个文件全部 identical 才能说"纯格式"。
格式化后必须重跑测试：本次 `978 passed`，唯一失败
`test_foreach_pow_list_rejects_bool` 在未改动的 master 上单跑同样失败
（断言 `NotImplementedError`，本机 torch 抛 `RuntimeError`），属上游测试过期。

**判据**：任何"可以提交了"的结论，至少要过
`black --check` + `isort --profile black -o packaging --check` + `flake8 <仓库 ignore>` +
`sort_exports.py --check` + `check_init_exports.py` + `derive` 五步 + `enable()` + 测试。

## L-075：`ci_checks` 的 `--operators` 必须是 JSON 列表，空格分隔会静默变成"0 个算子全过"

本地复现 `rule-check.yaml` 时，我把 derive 出来的算子表用空格连起来传：

```
python -I tools/ci_checks/check_operator_markers.py --operators "foreach_abs foreach_abs_ foreach_acos ..."
```

五个检查全部 `rc=0`，但输出是

```
Checking required fields for 0 changed operator(s)...
✅ All checks passed.            # check_operators_yaml
None of the specified operators found in registry.   # markers / aten
```

这是**假绿**。脚本的解析顺序是（`check_operator_markers.py:206`）：

```python
try:    op_ids = json.loads(args.operators)          # '["a", "b"]'
except: op_ids = [op.strip() for op in args.operators.split(",")]
```

空格串进到逗号分支，变成**一个**不存在的算子 id，于是"不在 registry 里"被
当成"无需检查"放行。CI 本身没问题——workflow 传的是 derive 的
`changed_operators` output，即 Python 列表 repr，正好是 `json.loads` 能吃的形式。

**做法**：本地复现时直接 `grep -o 'changed_operators=\[.*\]'` 取 derive 原文，
原样传；并且**看解析出的算子个数**（应为 145），不要只看 rc。零个算子的
"✅ 全过"和阴性结果同形，属于同一个"把没观察到当成不存在"的坑。

**另一个已知噪声**：`check_performance_reference.py` 会给本批 145 个算子各发一条
`no benchmark file found (expected benchmark/test_foreach_<op>.py)` 警告。这是
warning-only（永远 rc=0），且 `_foreach_*` 的基准是共享的
`benchmark/test_foreach_ops.py`，不按 per-op 文件名组织，所以这条警告对本批是
预期内的，不是缺口——写进 PR 说明即可，不需要造 145 个 bench 文件。

## L-076：给 PR 用的性能/CI 证据要对齐**真正要推的那个 SHA**，而 base 要用当前 upstream 的 merge-base

一段典型的时间线：性能腿跑在 `dd4078d1`，之后补了格式提交 `fb53b120`，又把
upstream 并进来得到 `61d89247`。此时"代码没动，所以结果不变"是**推理**，不是证据。
仓库的规则检查里也有同样的问题：base 若还写开工时记下的旧 `master`（`6fe7709e`），
derive 会把之后已合入的上游提交算成"本 PR 的改动"。

**做法**：

1. 在**最终 head** 上重跑性能腿与测试。本例重跑 144 行只花 22 min，两次中位数
   1.8363 / 1.8381，差值本身就成了"格式提交无影响"的证据。
2. 规则检查的 base 用 `git merge-base HEAD origin/master`（本例 `860538c6`），
   不用开工快照。用旧 base 得到 15 个改动文件，用 merge-base 得到 6 个——
   后者才是 GitHub 上 PR diff 的口径。
3. PR 正文里写清"这些数字是在 `<head sha>` 上测的"，别让评审去猜对应哪个提交。

**顺带一个判读口径**：同一配置两次跑，`<1.0` 的**行数**会变（本例 8→13），
因为那些行就卡在 0.84–1.00 的 ATen 平价格上，±2.5 µs 噪声足以翻边；但
`cand/target` 的最小值 1.229x 两次完全一致。报告"多少个算子低于 1.0"时，
同时给出"相对原始目标的最小倍数"，否则一个噪声引起的行数变化会被读成性能回归。

## L-077：REST `PATCH /pulls/N {"draft": true}` 静默无效，draft 切换只能走 GraphQL

**场景**：2026-11-01，需把 PR #8098 从 ready 转 draft。按早期笔记直接 REST：

```bash
PATCH https://api.github.com/repos/flagos-ai/FlagGems/pulls/8098  {"draft": true}
# -> 200, 返回体里 draft: false
```

返回 200、无报错、`draft` 仍是 `false`。REST 的 PR update 端点**不接受** `draft` 字段
（它只在 create 时有效），多余字段被忽略。

**正确做法**（两个方向都要用 GraphQL，且要先拿到 PR 的 node id）：

```python
q  = '{repository(owner:"flagos-ai",name:"FlagGems"){pullRequest(number:N){id isDraft}}}'
# convertPullRequestToDraft(input:{pullRequestId:"PR_xxx"}){pullRequest{isDraft}}
# markPullRequestReadyForReview(input:{pullRequestId:"PR_xxx"}){pullRequest{isDraft}}
```

**教训**：任何"切换状态"的 REST 调用返回 200 之后，**必须回读该字段**确认。
只看 HTTP 状态码会把一次 no-op 记成成功。转 draft 后回读 `{"isDraft": true}` 才算数。

## L-078：`code-style` / `rule-check-required` 同时红，先看 annotation 是不是 `robust-checkout`

**场景**：同一个 PR 的两个 job 同时失败，直觉是"我格式没排好"。实际两条 annotation 都是：

```
.github:169 robust-checkout: all links failed after 5 rounds
.github:170 Process completed with exit code 1.
```

作业在 check-out 阶段就挂了，**black 和规则检查一行都没跑**，红/绿不含任何代码信息。
同一轮里 `unittest-required` 反而是 success。

**做法**：

1. 先拉 annotations 再下结论：`GET /check-runs/<id>/annotations`。看到
   `robust-checkout` 就判 infra，不要动代码、不要重排格式。
2. 本地确认网络是单向坏：`curl -m 10 https://api.github.com` 可能 200，
   而 `git fetch` 稳定报 `Failed to connect to github.com port 443 after 132951 ms`。
3. 重跑手段：token 无 admin 时 `POST /actions/runs/<id>/rerun-failed-jobs` 返回 403，
   只能推一个**空提交**（`git commit --allow-empty`）触发新 run。本例空提交后
   `code-style` / `rule-check-required` 双双 success，反证前一轮是 infra。

## L-079：同一个"写法"只在一种 dtype 上炸——修完一个算子不要顺手推广到同族

**场景**：#8098 修的是 `upsample_nearest3d_backward` 里对 **int32** 下标向量做
`tl.maximum(x, 0)`，导致 `arith.maxsi` 让 GCU 指针分析 pass 直接 UNREACHABLE。
同族还有现成的可疑写法：

```python
upsample_nearest1d_backward.py:67  start = tl.minimum(tl.maximum(start, 0), output_w)   # int64
upsample_nearest2d_backward.py:139 local = tl.minimum(tl.maximum(local, 0), PATCH - 1)  # int32
```

按"同一个 bug 类"推下去会顺手改三处。实测三个算子在本机全部
`allclose True maxdiff 0.0`、rc=0，**一个都没 abort**——1d 走 int64，不落进 int32 的
`arith.maxsi` 路径；2d 的 maxsi 不在地址计算里，指针分析不炸。

**教训**：后端编译器的怪癖是按 **IR op + dtype + 该值是否参与地址计算**触发的，
不是按"源码里出现 `tl.maximum`"。把一处修复推广到同族之前，先给每个兄弟写
一个 10 行的直调 probe 并记录 rc 与 maxdiff；推广的依据是 probe，不是代码相似度。

## L-080：写 "0 failed" 之前，先在下界上跑一遍——守卫本身可能在掩护一个编译器崩溃

**场景**：`_fake_quantize_learnable_per_tensor_affine_backward` 主树硬编码
`"cuda"` 守卫，Enflame 上 60 failed，全是 `Inputs must be on a CUDA device.`
看起来和 `kl_div` / `arctanh` 完全同类，想一起提。放松守卫后测试确实进入 kernel，
然后 **abort**：`make_gcuir` SIGSEGV（rc=134）。

**教训**："守卫拒绝"和"守卫后面能跑"是两件事。一个 op 的失败**全部**发生在
守卫处时，改完守卫必须重跑整套测试才能知道守卫后面是什么；那里可能藏着
编译器崩溃，此时该算子只能排除，不能因为"我们只改了守卫"就假定它会变绿。
反过来也一样：`special_bessel_j0` 主树 rc=134 直接崩在 `make_gcuir`，
这是编译器 bug，不是可提的 flag_gems 代码缺陷，不要写进 PR。

## L-081：设备守卫"修好"之后暴露的阻塞，要在**同一份改动**上量出来，而不是逐个猜测

**场景**：`binary_cross_entropy.py` 与 `im2col.py` / `kl_div.py` 一样硬编码
`input.is_cuda`。im2col 改完守卫 48 failed → 48 passed，干净。bce 改完后是
**102 failed / 24 passed**，两类完全不同的原因：

```
59 例  RuntimeError: all elements of target should be between 0 and 1      # 校验/语义差异
43 例  RuntimeError: Pipeline run failed: PassManager execution failed
        failed to legalize operation tt.atomic_rmw ... (binary_cross_entropy.py:118)
```

第一类是上游自己的输入校验在拒绝测试造的 target（语义问题，得单独查是谁在抛）；
第二类是后端编译器不支持 `tt.atomic_rmw`，**在 flag_gems 里改不出来**。

**教训**：守卫类修复的支持面由"守卫后面能不能跑通"决定，不由守卫长得像不像决定。
同一批里必须逐算子给出 fail→pass 的数字；出现 fail→fail 或 fail→部分 pass，
就把它从这批里摘出去，把两类错误分门别类写进 PR 的 scope note（本例在 #8100 正文里
明确写了 bce 被剔掉及其两个原因）。**不要**为了凑"3 个算子"而把一个 102 failed 的
算子塞进守卫 PR，也不要在同一 PR 里顺手修第二类问题。

## L-082：改一个 op 的全部守卫要 grep 到底，`_out` 变体往往另有独立守卫

**场景**：`binary_cross_entropy.py` 不只有 `_check_tensors` 里的
`if not (input.is_cuda and target.is_cuda)`，第 307 行的
`binary_cross_entropy_out` 里还另有一个 `if not out.is_cuda`。`.out` 变体有注册、
有测试，只改前一处的话守卫仍会拦住它。

**做法**：改守卫前先

```bash
grep -n "is_cuda\|device\.type *[!=]= *[\"']cuda[\"']" src/flag_gems/ops/<op>.py
```

把**所有**命中列出来，逐个判断是否属于本次改动；然后在 PR 正文里说明该文件
的守卫是否已被全部覆盖。`kl_div`/`arctanh`/`im2col` 各自只有一处，所以是完整的；
bce 有两处，这也是它本次不该进 PR 的理由之一。

## L-083：`code-style` 跑的是 `pre-commit --all-files`——只跑 black 会漏掉 isort

**证据**：`linter.yml` 的 `code-style` job 唯一一步是
`python3 -m pre_commit run --show-diff-on-failure --color=always --all-files`。
`.pre-commit-config.yaml` 里命中 Python/YAML 的钩子有 `check-yaml`、
`end-of-file-fixer`、`trailing-whitespace`、
`flake8 --ignore=F405,E731,W503,E203,E701,E704 --max-line-length=120`、
`isort --profile black -o packaging`、`black`（rev 26.5.1）、`sort-exports`。

**已发生的红**：#7337/#7339/#7341/#8030/#8108 都是内容红。昆仑芯自己的日志写着：
「`code-style` 也红了……我之前只跑了 `black`，**没跑 isort / flake8**。这是流程漏洞，
不是环境问题。」#7341 的红是模块改名后 `ops/__init__.py` 的 import 没重排——
`sort_exports --check` 只排 `__all__`，**完全不看 import 语句**，所以本地全绿。

**做法**（对每个改动文件，参数与 CI 逐字一致）：

```bash
CHANGED=$(git diff --name-only --diff-filter=ACMR "$BASE_COMMIT" -- '*.py')
"$PYTHON" -m black --version    # 必须是 "black, 26.5.1"
"$PYTHON" -m black --check --diff $CHANGED
"$PYTHON" -m isort --profile black -o packaging --check-only --diff $CHANGED
"$PYTHON" -m flake8 --ignore=F405,E731,W503,E203,E701,E704 --max-line-length=120 $CHANGED
```

`-o` 是 `--known-third-party`（不是 force-single-line）。容器里 `/flagos/bin/black`
已是 26.5.1；`isort`/`flake8` 常常没装，装到私有目录再跑，**不要跳过**：

```bash
"$PYTHON" -m pip install --quiet --target /data/runs/pyfmt isort==5.12.0 flake8==7.4.1
PYTHONPATH=/data/runs/pyfmt "$PYTHON" -m isort --version-number   # 5.12.0
```

实测（2026-11-02，Kunlunxin `fgopt-kunlunxin-cws-v2` / Enflame `fgopt-enflame-cws-v2`）
两条命令在三件套上 rc 全为 0。

## L-084：`--override` 名字不匹配是**静默**的，`✓ Overridden` 不是证据

**机制**（`src/flag_gems/dynamic_registry.py:61`）：`override()` 就是
`setattr(module, op_name, impl_func)`，**属性存不存在都一样成功**，所以
`✓ Overridden <op> from <file>` 只证明"文件被 import 且被 setattr"，不证明被测到。
候选是按 `get_override("flag_gems." + self.op_name)` 取的，而 `self.op_name` 是
**benchmark/test 类自己的名字**——它可能与文件名、目录名、aten 名（带前导下划线）
都不同。一旦不同，`benchmark/base.py::_candidate_call` 回落到
`self.gems_op or self.torch_op`，照样打印 SUCCESS；`RuntimeError("Benchmark did not
invoke the injected candidate")` 的守卫因为 `overridden` 为 False 而整段跳过。
唯一的抱怨是 `restore_all()` 在 session teardown 抛 `AssertionError`——那时数字
已经写进日志和 JSON 了。

**代价**：`nested_view_from_jagged_copy` 曾记录 geomean 0.1181，实际两侧都在测
stock 实现；用正确名字重测 baseline 是 0.3504。

**正面证据**（harness 自己就会产出，不用自己造 spy）：

- accuracy JSON（`--record=json`）：每个 node 的
  `candidate_calls["flag_gems.<op>"]`，`0` 或缺失 = 该 node 跑的是 stock。
- benchmark JSON（`--record=json`）：每个 metric 的 `candidate_source`，
  不等于 `"override"` = 加速比是 stock-vs-torch。

## L-085：整文件 PASS/FAIL 不是单算子结论——兄弟算子会被连坐

`tests/test_<x>.py` 常常覆盖多个兄弟算子（`test_float_power.py` 覆盖
`float_power_tensor_tensor` / `_tensor_scalar` / `_scalar_tensor`），只有被
`--override` 的那个跑我们的代码，其余跑库存实现。所以 `113 failed, 50 passed`
这种汇总是把别人的失败算到自己头上，`--tb=line` 里的 traceback 指向的也是兄弟算子。

按 `candidate_calls["flag_gems.<op>"] > 0` 逐算子聚合后，燧原 142 个算子里有
**132 个从"不通过"改判为"通过"**。判据只能是命中节点里的 `result`；
命中数为 0 ⇒ `blocked-acceptance`，既不能判 pass 也不能判 fail。

## L-086：基建红不能靠 rerun API——token 没有 admin，只能空提交

`GET /repos/flagos-ai/FlagGems` 的 `permissions` 实测为
`pull: true`，`admin/maintain/push/triage: false`（2026-11-02）。因此
`POST /actions/runs/<id>/rerun-failed-jobs` 返回
`403 Resource not accessible by integration`。

`robust-checkout: all links failed after 5 rounds` 这类基建红，重跑的唯一手段是
在同分支上 `git commit --allow-empty -m "ci: retrigger after infrastructure failure"`
再 push。每次只做一次，代码一行都不动——基建红对 diff 没有信息量。

## L-087：昆仑芯/燧原容器里没有 `gh`，Phase 5 必须走 REST

两台芯片容器的 `command -v gh` 都是 `NO_GH`。之前每提一个 PR 就在 `/tmp` 手搓
一个 `create_pr.sh`（标题和分支写死在脚本里，下一个 PR 还得改）。固定成一段：

```bash
TOKEN=$(sed -E 's#.*://[^:]+:([^@]+)@.*#\1#' /root/.git-credentials-flaggems | head -1)
"$PYTHON" -c "import json,sys; print(json.dumps({'title': sys.argv[1], 'head': sys.argv[2] + ':' + sys.argv[3], 'base': 'master', 'body': open(sys.argv[4]).read()}))" \
  "$PR_TITLE" "$FORK_OWNER" "$BRANCH" "$PR_BODY_FILE" > /tmp/pr.json
curl -sS -o /tmp/pr_resp.json -w 'http=%{http_code}\n' -X POST \
  -H "Authorization: Bearer $TOKEN" -H 'Accept: application/vnd.github+json' \
  -H 'Content-Type: application/json' \
  https://api.github.com/repos/flagos-ai/FlagGems/pulls -d @/tmp/pr.json
```

2026-11-02 在 Kunlunxin 容器做过 dry run（只生成 JSON 不发请求），
token 长度 40、JSON 字段正确。

## L-088：`user.email` 必须在 Phase 1 查，不能拖到 Phase 5

错误邮箱让 CLA 永久 `pending`，解法是把**已经产生的每一个 commit** 的 author
改掉再 `--force-with-lease`。#8030 就是这么救回来的：先 `git filter-branch
--env-filter` 重写 3 个 commit 的邮箱，再强推，并留 `refs/backup/pre-cla-rewrite`。
一旦分支公开，这个重写就撤不回。所以校验放在 Phase 1 的初始环境检查里，
和 `user.name`、`remote -v` 并列，形状 `<id>+<login>@users.noreply.github.com`。

## L-089：容器是证据的一部分——没钉镜像就没有可复现的结论

**现象**：主版本 skill 里 `IMAGE=`/`harbor` 命中 0 次。基线 agent 在被问
「H20 上的结果能不能支撑一个 `[Enflame]` PR」时，答对了"不能"，但补测方案写的是
「需要一台燧原（TopsRider/SIP）机器」——**没有镜像、没有 digest**。同一芯片的两台
机器只要驱动/CANN/TopsRider 不同，同一个 speedup 就不可比、不可复现，评审也没法复跑。

**做法**：`[KernelGen][<Vendor>]` 声明的厂商，必须在**该厂商的官方镜像**里复测，
记录 `docker image inspect --format '{{index .RepoDigests 0}}'` 的 digest；
tag 几乎全是 `2.2.0-0.3.0`，**仓库路径才是唯一区分**，复制命令时抄错路径会静默拉到
别的芯片的栈。设备名与镜像不一致 ⇒ 容器不是该厂商的 ⇒ `blocked-environment`。

## L-090：Ascend 的镜像名曾被写成昆仑芯——registry 一查就露

旧表里 `Ascend 910B` 一行写的是 `vllm0.24.0-kunlunxin-xre5.37.1`，还标了
"confirmed 2026-10-29"。昆仑芯镜像是 XPU，根本跑不出 910B。

用 Harbor 匿名 token 可查（2026-11-02 实测）：

```bash
H=https://harbor.baai.ac.cn; R=flagos-app/vllm0.24.0-ascend-cann9.0.0
TOK=$(curl -sS "$H/service/token?service=harbor-registry&scope=repository:$R:pull" \
      | sed -E 's/.*"token":"([^"]+)".*/\1/')
curl -sS -H "Authorization: Bearer $TOK" "$H/v2/$R/tags/list"
```

`flagos-app` 下 vllm0.24.0 实际有 4 个 Ascend 镜像
（`ascend-cann{8.5.0,9.0.0}` 各带一个 `-910c` 变体）。表里 9 行现已全部过一遍 registry。
**教训**：写进 skill 的环境事实要留一条能重跑的校验命令，否则抄错也会被"confirmed"。

## L-091：发布闸门是本地背压，不是仓库规则——而且它曾被写死成"一次一个"

**现象**：基线 agent 手上 10 个算子全部就绪、用户已明确"继续提交不要停"，它仍然
决定「一次只开一个 PR，等前一个当前 head 的 CI 全绿再提下一个」。依据是 skill 里三处：

- `SKILL.md` Phase 5：`one admitted PR at a time by default`
- `batch-coordination.md` L54：`MAX_INFLIGHT_CI` 默认 **1**
- `main-repo-ci.md` L40：`publish one at a time`

而 `batch-coordination.md` 自己写着 `This is a local backpressure setting, not a
repository-mandated limit`；`main-repo-ci.md` 也写着 required checks 的 ruleset 是
`enforcement: disabled`，**GitHub 根本不会拦**。也就是说：拦住我们的是自己的文档。

**后果**：昆仑芯会话因为这个（以及我自己在 `CONTINUE_TASK.md` 里写的"不要一次开
5 个以上"）停在 batch-6，压着 `foreach_*` 那批不提，理由是"会违反硬性约束"。

**2026-11-02 用户裁定：全部作废。** skill 已改：无 PR 数量上限、不等兄弟 PR 的 CI、
`MAX_INFLIGHT_CI` 标为 Void。仍保留的只剩**证据**门（`TEST_COMMIT == HEAD`、树干净、
日志最新、master 没动）和**技术**门（先确认 workflow 的 concurrency group 是 per-PR，
否则并发 PR 会互相取消运行）。

**教训**：写进 skill 的"限制"要标明它到底是仓库约束还是我们自己的保守策略。
自己的策略必须能被一条用户指令推翻，否则它会变成一个谁也记不得来源、
谁也不敢违反的死规则。

## L-092（原燧原会话 L-088，2026-11-02 重新编号）：`--override` 会把任意名字**创建**成 `flag_gems` 的属性，于是"测试通过"可能测的是不存在的 API

**场景**：徐遥包里 `tests/test_foreach_atan_.py` 调用 `flag_gems.foreach_atan_`。
主树只导出 `_foreach_atan_`（`src/flag_gems/__init__.py:249-250`），
`hasattr(flag_gems, "foreach_atan_")` 为 False。但 evaluation 是用
`--override foreach_atan_:<file>:run` 跑的，注册表会
`setattr(flag_gems, "foreach_atan_", wrapper)` —— 于是这个属性"存在"了，
用例里 8/9 通过，看上去像在测主树实现。

去掉 override 立刻暴露：

```
AttributeError: module 'flag_gems' has no attribute 'foreach_atan_'
```

**教训**：

1. 一个用 `--override` 跑的准确性结果是**在测注入的那份代码**，不是主树。
   要判断"主树是否有这个 bug"，必须在**不带 override** 的情况下重跑同一测试。
   带名字不匹配的 override 更糟（见 #8126）。
2. 先 `hasattr(flag_gems, "<test 里用的名字>")` 再下结论。名字对不上说明
   测试文件与主树 API 不一致（多半是 solution 层包自带的测试），
   这种失败既不能算主树回归，也不能当 PR 证据。

## L-093（原燧原会话 L-089，2026-11-02 重新编号）：`tt.atomic_rmw` 是比 `libdevice.rint` 更早的阻塞，且要看**哪个实现的**日志

**场景**：`_fused_moving_avg_obs_fq_helper` 的失败证据有两个来源，指向不同层：

- `logs_v2_acc/*.acc.log`（**徐遥 baseline**，带 override）：16 failed，全是
  `ld.lld: relocation ... tops_roundeven_fp32` —— 链接阶段的 rint 符号问题。
- 主树（不带 override）直接跑：15 failed 后 **rc=134**。

主树的真实报错是：

```
_fused_moving_avg_obs_fq_helper.py:81:32: error: failed to legalize operation
'tt.atomic_rmw' that was explicitly marked illegal
```

即 `_reduce_minmax` 里的 `tl.atomic_min` / `tl.atomic_max`。**同一算子在不同实现下
卡在不同阶段**，把 baseline 的 `tops_roundeven` 当成主树的问题会得出错误结论。

判定顺序建议：先看有没有 `tt.atomic_rmw` / 未 legalize 的原子（编译器完全不支持），
再看 extern 符号链接（`tops_roundeven_fp32`、`tops_select_vbool`），
最后才是数值。

**实验记录**：把唯一可搬的 `z_sym = rint((qmin+qmax)/2)` 搬到 host（`round()`
即 banker's rounding）后结果与主树完全一致（同样 15 F 后崩溃）；把 `_rint` 整体换成
恒等（诊断用）仍有 42 例 `Pipeline run failed`。→ 宿主端预计算对 rint 类问题**无效**，
因为阻塞在原子操作，rint 只是更后面的一层。

## L-094（原燧原会话 L-090，2026-11-02 重新编号）：code-style 的本地复现要照 `.pre-commit-config.yaml` 跑**全部** hook，不是只跑 black

**场景**：PR #8126 的 `code-style` 在 `Run pre-commit` 阶段失败，annotation 只有
"Process completed with exit code 1"。本地 `black --check` 是 0，容易误判成 infra。
拉 job log 才看到真正的失败点：

```
Flake8...................................................................Failed
tests/core/test_override_name_mismatch.py:56:5: F841 local variable 'full_name'
is assigned to but never used
```

同一 job 里 `Check Yaml` / `End of Files` / `clang-format` / `isort` / `black` /
`black-jupyter` / `auto-sort __all__` 全部 Passed，**只有 flake8 红**。

**做法**：本地提交前按 hook 用的**同样的参数**跑：

```bash
python -m flake8 --ignore=F405,E731,W503,E203,E701,E704 --max-line-length=120 <changed files>
```

（参数取自 `.pre-commit-config.yaml:24`；不带这些参数会多报一堆 E501/E203 假阳性，
反而误导。）另外 `code-style` 失败要区分两种：annotation 是 `robust-checkout` → infra
（L-078）；annotation 是 `Process completed with exit code 1` 且 job log 里某个
hook 是 `Failed` → 真的代码问题，必须修。

## L-095（原燧原会话 L-083，2026-11-02 重新编号）：同一类守卫批量筛选的正确顺序是"先按 op 跑 base scan，再看失败原因是否 100% 落在守卫"

**场景**：第五批要从通用层剩余的硬编码 cuda 守卫里挑算子。`grep is_cuda` 在
`src/flag_gems/ops/` 命中 37 个文件 20 个含 raise/assert 的守卫点，但"有守卫"
不等于"测得出"：

- `replication_pad2d.py` 的守卫只对部分分支生效，master 上 57 passed，**压根没触发**；
- `special_modified_bessel_k0.py` 12 passed，同样没触发；
- `_coalesce` / `fp8_paged_mqa_logits` 在 `tests/` 下**没有** test 文件，无法做 A/B。

**做法**（每步都要有日志）：

1. 先列出所有 `is_cuda` / `device.type != "cuda"` 且 5 行内有 raise/assert 的位置；
2. 与 `tests/test_<op>.py` 取交集，剔除无测试的；
3. 在 clean master worktree 上逐个跑，记录 failed 数；
4. 对 failed>0 的，统计失败原因的**种类数**：只有"全部失败都是这个守卫抛的"才入选。
   本批 5 个候选都满足：`fix` 18、`hardtanh_backward` 54、`special_i0` 18、
   `special_modified_bessel_i1` 36、`special_modified_bessel_i0` 30，全部是守卫抛的。

## L-096（原燧原会话 L-084，2026-11-02 重新编号）：`grid.x` 也有 65535 上限，和 L-081 里的守卫后面藏阻塞是同一类陷阱

**场景**：`special_modified_bessel_i0` 通过上面的筛选（30 failed 全是守卫），
放松守卫后变成 **24 passed / 6 failed**，剩下的 6 例是：

```
triton.runtime.errors.OutOfResources: out of resource: grid.x,
    Required: 163840, Hardware limit: 65535
```

即该算子的 `grid = cdiv(numel, BLOCK)` 在最大 shape 上超出了 GCU 的 grid.x 上限。
这和 #8098 的 `grid.y` 是同一族问题，但**属于另一类改动**（要改发射几何或加
grid-stride），不能塞进守卫 PR。

**教训**：

1. `grid.x` 的 65535 上限在 Enflame launcher 里是硬编码检查
   （`/opt/flagtree/triton/backends/enflame/backend.py`：x>65535 / y>255 / z>255），
   选 `BLOCK` 时 `cdiv(numel, BLOCK)` 一旦过 65535 就整体不可用——不是性能问题，是跑不了。
2. 守卫类 PR 的入选判据要写成 **"放松守卫后 0 failed"**，不是"失败都来自守卫"。
   前者是本批 4 个算子（18/54/18/36 全绿），后者放进来就会带一个 6 failed 的尾巴。
3. 被摘掉的算子要把第二类阻塞的原始异常写进 PR 的 scope note（#8104 正文里就写了
   `grid.x` 的 Required/Hardware limit 数字），否则下次有人会以为它只是没测。

## L-097（原燧原会话 L-085，2026-11-02 重新编号）：一类缺陷的"候选池"会耗尽，耗尽时的正确交付是一张证据表，不是凑数的 PR

**场景**：硬编码 cuda 守卫这一类，#8099/#8100/#8104 已经吃掉了 7 个算子
（kl_div、arctanh、im2col、fix、hardtanh_backward、special_i0、
special_modified_bessel_i1）。第六批按同一套流程把 `src/flag_gems/ops/` 里
剩下的 25 个含 `is_cuda` / `device.type != "cuda"` 的算子全部在 clean master
上跑了一遍，结果没有第 8 个满足"放松守卫后 0 failed"：

| 算子 | master | 放松守卫后 | 第二类阻塞 |
|---|---|---|---|
| `new_zeros` | 75 failed | **3 failed** | `aten::empty.memory_format` 在 SparseCsr-gcu 上未实现 |
| `nnpack_spatial_convolution` | 137 failed | **4 failed** | `Pipeline run failed`（编译器，`make_gcuir`） |
| `special_scaled_modified_bessel_k0` | 311 failed | **4 failed** | 数值不匹配（`Tensor-likes are not close`） |
| `fft` | 9 failed | **9 failed** | `Pipeline run failed`（PassManager） |
| `upsample_bicubic2d` | 12 failed | **rc=134** | `@triton.autotune` → `do_bench` → 编译器 abort（B7） |
| `special_modified_bessel_i0` | 30 failed | **6 failed** | `grid.x` 163840 > 65535 |
| `svd` | 47 failed | 超时(>900s) | 原生 SVD 在本后端极慢 |
| `hadamard_transform` / `slice_copy` / `linalg_matrix_rank` | crash | — | 编译器/测试自身崩溃 |

守卫**没有触发**（本来就不该改）：`and_tensor` 18 passed、`as_strided_copy`
67 passed、`roll` 264 passed、`fill` 372 passed、`special_modified_bessel_k0`
12 passed、`replication_pad2d` 57 passed、`pack_padded_sequence` 38 passed、
`slow_conv_transpose2d` 21 passed、`linalg_lu` 20 passed、`scaled_mm` 27 passed。
无测试文件：`_coalesce`、`fp8_paged_mqa_logits`。

**教训**：当一批遵循"守卫放松后必须 0 failed"这条判据时，候选池是**有限**的。
耗尽信号很明确——开始出现"大数 → 个位数"的转化（75→3、137→4、311→4）。
此时不要：

- 把 3/4/6 failed 的算子塞进 PR 充当"又一个修好的守卫"；
- 把第二类阻塞（稀疏后端、编译器、grid 上限）顺手同一 PR 修掉；
- 为了凑 3–5 个而降低判据。

正确交付是把上面这张表写进日志/报告，说明该类已耗尽，并给出下一类候选
（每个都需单独成 PR：稀疏 empty、编译器 `make_gcuir`/PassManager、
grid 上限、autotune→do_bench）。评审者拿到这张表能直接判断"不是没找，是找完了"。

## L-098（原燧原会话 L-086，2026-11-02 重新编号）：`is_cuda` 出现在**快速路径谓词**里和出现在**拒绝型守卫**里，行为完全不同

**场景**：`topk.py:589` 的 `x.is_cuda` 写在

```python
if (HAS_TLE and sorted and descending and x.is_cuda and x.dtype in (...)
        and k >= 8 and topk_elem_cnt > 128 ...):
    # TLE radix 快路径
```

这是一个**布尔谓词**：为假就静默走通用路径，不抛错。实测 `tests/test_topk.py`
在 clean master 上 1500 s 内跑了 61 个用例**全过、0 失败**（只是慢，rc=124 超时）。
而 `fix.py:56` 的 `assert x.is_cuda` 是**拒绝型守卫**，为假直接把整个算子挡死
（18/18 全挂）。

**机械判据**：`grep -n is_cuda` 之后看该行 3–5 行内是否是
`raise` / `assert` / `return <error>`。是 → 拒绝型守卫（可能可提）；
否 → 快速路径谓词（改它等于动快路径选择，需要性能证据，不是可用性修复）。
L-083 里"5 行内有 raise/assert"这条过滤必须真的执行，否则谓词会混进候选表。

## L-099（原燧原会话 L-087，2026-11-02 重新编号）：`make_gcuir` 崩溃不要归因给 `@triton.autotune`——去掉 autotune 也照样崩

**场景**：一度以为 `upsample_bicubic2d` / `_batch_norm_with_update_functional` /
`linalg_matrix_rank` 的 abort 属于 PR_CANDIDATES 里的 B7（`autotune` → `do_bench`
→ L2 flush → `zero_kernel(ENABLE_I64=True)` 被拒）。abort 的调用栈里确实出现过
`triton/runtime/autotuner.py` 的帧，容易被读成"autotune 的问题"。

**决定性实验**：把 `upsample_bicubic2d` 的 `@triton.autotune` 整个删掉，
`BLOCK_W` 改成 host 端定值 + `num_warps=1` 直接发射，重跑 → **仍然 rc=134**，
栈变成 `upsample_bicubic2d.py:<launch> → jit.run → compile → make_gcuir`
——崩溃点一模一样，只是少了 autotuner 那一层。

而且这三个算子的 abort 日志**没有任何诊断文本**（没有 `no such option enable_i64`，
没有 `UNREACHABLE`），是 `make_gcuir` 里的硬崩溃。

**教训**：

1. 调用栈里出现 `autotuner.py` 只说明"当时在跑 autotune"，不说明"错在 autotune"。
   判断方法是**删掉 autotune 复跑**；崩溃点不变就与 autotune 无关。
2. `make_gcuir` 里无消息的 abort 是**编译器 bug**，flag_gems 层面无可提交的修复。
   这类算子（`upsample_bicubic2d`、`_batch_norm_with_update_functional`、
   `linalg_matrix_rank`、`special_bessel_j0`、`hadamard_transform`、`slice_copy`）
   应记为 `blocked-environment`，不要写成 PR 候选。

## L-100：分发 append-only 文件前必须先做标题级 diff，否则会覆盖远端写的新条目

**我犯的错（2026-11-02）**：把本地的 `references/lessons.md` 整份覆盖到燧原容器，
而燧原会话在同一时段也往同一个文件追加了 8 条（它自己的 L-083..L-090）。
我的版本已占用 L-083..L-090，覆盖后那 8 条**全部丢失**——而且编号还撞了，
从标题上看不出少了东西。发现方式是读到它的收尾汇报里提到「新增 L-088/L-089/L-090」
而当前文件里 L-088 是我的内容，回头翻 `.bak-*` 才确认。
已从两个备份里取出原文，重新编号为 L-092..L-099 补回。

**正确做法**：`lessons.md` 是 append-only 的共享账本，多个会话都会写。
分发前先比对：

```bash
# 远端标题里、本地没有的条目
ssh "$HOST" "grep '^## L-' $D/lessons.md" | sed 's/^## //' | sort > /tmp/remote.ids
grep '^## L-' lessons.md | sed 's/^## //' | sort > /tmp/local.ids
comm -23 /tmp/remote.ids /tmp/local.ids      # 非空就不能直接覆盖
```

非空时先把远端缺的条目取回来合并，再分发。编号冲突时不要沿用旧号，
按「原会话 L-xxx，日期重新编号」的格式改成新号，保留可追溯性。

**根因**：我把它当成"我维护的文档"，但实际上它是并发写入的共享状态。
这和 L-091 是同一个模式的另一面——skill 文件不是单写者。
