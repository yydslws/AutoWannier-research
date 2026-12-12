# 实验索引

2026-12-12 快照。集成版本见[版本表](version-map.md)，能力判据见[能力矩阵](capability-matrix.md)。分支以 [research](https://github.com/yydslws/AutoWannier-research/branches) 为准。下表的提交是可恢复的源码或归档入口。仅在原始记录明确时填写运行提交；缺失的 PBS 号、版本、最终结果与路径统一待 w003 恢复后核实。

## 阅读顺序

[当前进展](STATUS.md) · [37 项任务的容差与通道](benchmark-tasks.md) · [研究历程](progress-history.md) · [实验目录与旧协议](../experiments/README.md)。历史分析中的“盲测 37”采用原登记简称，比较前请核对任务分母。

## 在研工作

三条 agy 分支共同基于 2712c1a。下列 PBS 号来自断联前的队列记录，目录相对于 w003 的 autowannier-data。没有把实验功能合入 dev-lws。

| 课题与源码 | 任务、数据和证据 | 处理意见 |
|---|---|---|
| [X1 准原子轨道](https://github.com/yydslws/AutoWannier-research/tree/1071a111/experiments/qo) · agy/qo-proto | x1-qo-1211，2033716、2035749；QO 初始化及恢复运行 | 比对 09c116a 和 1071a11 的作业脚本。主线也改过 fewband.jl 和 job_scdm_entanglement.jl，先复核两处调用，再评估收益 |
| [X2/X2b 实空间尾部](https://github.com/yydslws/AutoWannier-research/tree/ca3fa737/experiments/x2_tail) · agy/tail-objective | x2-tail-1211，2033715、2035717；x2b-tail-1211 作业号待核。e4a4c0e 修正能带截取，ca3fa73 增加三方案选择 | 区分修正前后数据；核对梯度测试与选择集，暂不替换默认目标 |
| [X3 数据引擎](https://github.com/yydslws/AutoWannier-research/tree/63d4b81c/experiments/data-engine) · agy/data-engine | 63d4b81，开发批次 25 例，auto / 5 meV；已有 KMV 319 行、X3 118 行记录，行数不代表通过数 | 两清单名称和路径交集均为空。冻结的 16 例仅检查成员元数据，未运行。合入前复核数据来源和提取口径 |
| [Meta-agent](https://github.com/yydslws/AutoWannier-research/tree/da364586/experiments/meta-agent) · exp/meta-agent | 42 个独有提交，含窗口策略、固定初值重叠对照、ZrS2/GaS 调度和 SMV 重启记录 | 保留实验与调度证据。涉及旧版 window_search 和两个 jobs 驱动，按需求单独移植，不整支合并 |
| UMM 对照 · experiment/umm-1209 | 本地保全 2952bb4，4 个独有提交，包括对照脚本、网格选择与失败后续跑 | 按分支单独复查，与 [P14](progress-history.md) 的实测版本分开 |

新盲测清单仍只在 X3 分支。开发、验证和盲测按[基准协议](benchmark-protocol.md)隔离。旧盲测集的使用次数按该协议登记。

## 结果归档

链接固定到归档提交。仅保留为科研证据，不将结果分支合回代码主线。

| research 的 results/ 分支 | 算例与记录 | 已知运行信息 |
|---|---|---|
| [bulk-3d](https://github.com/yydslws/AutoWannier-research/tree/b4c7425a/results/bulk-3d) | 8 材料 SCDM / PDWF，保留初次失败 | 2019749；重交 2019806 使用 03e494f |
| [large-system-compare-20261202](https://github.com/yydslws/AutoWannier-research/blob/e07670da/experiments/development-20261204-am-large-system.json) | 大体系开发集 RMS、耗时与正交误差 | 含 2019715，按阶段比较 |
| [entangled-auto-step0](https://github.com/yydslws/AutoWannier-research/tree/bcfe22d1/results/restart-e1b) | E1b，324 个拟合终点，512 个开发点 | 2020938–2020955、2020976–2020988 |
| [restart-e1c](https://github.com/yydslws/AutoWannier-research/tree/80304fd2/results/restart-e1c) | 两阶段各 216 次，512 开发点和 512 验证点 | restart-e1c/batch-15000/fits，2021006–2021017、2021024–2021029、2021031 |
| [restart-e1d](https://github.com/yydslws/AutoWannier-research/tree/aae86dbf/results/restart-e1d) | 288 个终点，单列优化步长问题 | restart-e1d/fits，2021036–2021047，代码 044db6f |
| [restart-e5](https://github.com/yydslws/AutoWannier-research/tree/7dd68798/results/restart-e5) | 几何与轨道容量诊断 | 开发集，区分一阶位置矩阵与原子中心近似 |
| [e0-min-1207](https://github.com/yydslws/AutoWannier-research/tree/ed879110/results/e0-min-1207) | TBG76/148 联合收敛 | 缓存输入，不能直接作冷启动计时 |
| [goal-gap-pz2-1207](https://github.com/yydslws/AutoWannier-research/tree/714e1d85/results/pz2-1207) | 分块内存、独立评分与组装失败记录 | 分块与整体系指标分列 |
| [tbg1084-b1-1207](https://github.com/yydslws/AutoWannier-research/tree/b716426a/results/tbg1084-b1) | TBG1084 的四项 B1 诊断 | 训练和开发数据分列 |

### 本地验证（12-12，Apple Silicon，Julia 1.10.10）

- X1 的 test_qo_unit.jl 通过 50/50。X2 的 test_tail_grad.jl 通过 51/52，第 137 行有限差分相对误差 1.182734e-6，超过 1e-6。保留阈值，待在集群复测。
- Meta-agent 的 da36458 独立快照通过 15 项 Python 单测。没有重启历史队列。
- 主线 a5157cc 在本机的 MKL 不可用，release 在 solve cache 组出现 8 项错误并停止，CLI 契约通过 5/8。此轮未更改计算路径，未取得新的集群验证结果。

## 合入前的冲突清单

以 a5157cc 为基准执行 `git merge-tree --write-tree --name-only`，未修改任何分支。换基准后需重查。无文本冲突仍需独立测试。

| 分支 | 有文本冲突的文件 | 复核优先级 |
|---|---|---|
| agy/data-engine、agy/tail-objective | 无 | 先检查 X3 的划分与提取，再单独评估 X2 |
| agy/qo-proto | jobs/job_scdm_entanglement.jl | 对照 SOC、自旋和初始化路径 |
| fix/candidate-error-1210、experiment/umm-1209 | workflow/fewband.jl | 先隔离错误处理，再复核 UMM 网格改动 |
| exp/meta-agent | jobs/job_disentangle.jl、jobs/window_search_driver.jl、window_search.jl | 后两项涉及旧流程，保留为历史对照 |
| experiment/pdwf-mesh-1209 | jobs/job_scdm_entanglement.jl、workflow/fewband.jl、workflow/fewband_score.py | 对照当前主线的选择与评分规则 |
| perf/large-system | jobs/job_scdm_entanglement.jl、maximally_localized.jl、mlwf_backend.jl、subspace_opt.jl | 等有同口径的基准再移植 |

Meta-agent 建议分三部分复用。优先参考 e234ac2 的预算耗尽测试与 20fa651 的盲测延后机制；以 ffe741b、9307d69、a29f787 的重叠和驻点诊断作独立对照；从 0fd2f82 和 da36458 追溯 SMV 冻结策略和重启条件。不要将旧队列状态当作现行作业状态。

## 其余分支的处置

- 两边的 fix/critical-issues-20261130，以及 research 的 claude/w90-bvec-fix、feat/cache-reuse-trs 已在主线历史中。claude/fewband-acceptance-cache 的 6302a2f 有等效补丁。保留原引用。
- fix/candidate-error-1210 的 d7aa74f 和 5f84d59 仍需独立验证。主线仍有两处 rethrow(last_err)，缺少 pre_refine_same_set_rms_meV 字段。先覆盖全部候选失败与两类网格加密，再决定移植。
- experiment/pdwf-mesh-1209 保留 12b27d8，分别核对壳层选择、网格约束和内部本征向量预算。perf/large-system 保留 77e0713 的重叠配对与停滞判据，需单独回归。
- baseline/fixed 与 reference/original 分别作修正基线和原始参照。两个 main 保留历史。prep/nowcoding-1210 仅本地保存，单独核查后端与留出集评分时机。

新增记录需注明课题、实际运行提交及工作区差异、数据划分、关键参数、集群目录、作业号、结果与失败原因、证据路径和合入决定。只更新对应条目，原始大文件留在集群。
