# 实验索引

## 2026-12-14 四大优先方向集群实测与独立审计（`dev-lws @ bf53e8c`）

- **专题记录**：[TBG 系列原始稀疏能带叠加与误差源诊断（第 6 节）](research/tbg_original_ao_verification.md#6-2026-12-14-四大优先方向集群实测与独立审计)
- **分支与提交**：`w003:/home/public/dftcourse3/liwensheng/AutoWannier` 分支 `dev-lws`（代码修复与回归提交 `bf53e8c`，全部通过 `fewband_status.jl` 208/208、`runtests.jl`、`tools/check_repository.py` 及 `pytest` 116/116）。
- **Priority 1（TBG11164 35 点致密原 AO 叠图与 4/8/12/16 带口径厘清）**：`tbg11164_dense_kpath/{TBG11164_dense35_ao.csv,TBG11164_dense35_summary.json,TBG11164_band_scope_clarification.json,fig_tbg11164_dense35_overlay.{pdf,svg,png}}`（PBS `2048704–2048711`，34 独立 145,132-AO $k$ 点，残差 $\le 9.93\times 10^{-8}\text{ eV}$，$S$-正交 $\le 9.22\times 10^{-12}$；`TBG11164_snap12` 32W 在 28 离网路径点上 4/8/12/16 带误差分别为 `0.028/0.106`、`0.041/0.146`、`0.575/5.405`、`0.586/5.405 meV`，详见 `audit_12b_vs_16b_scope.py`）。
- **Priority 2（主线自动修复与流式内存优化实测）**：`p2_live_verify/{tbg148_autofix,tbg11164_snap12}/live_verify_summary.json`（PBS `2048755` / `2048762`；TBG148 `[-2,+2] eV` 自动解冻 $\sigma_{\min}(M): 4\times 10^{-6}\to 0.620$，离网最大误差 `297.28 → 119.36 meV`；TBG11164 自动选 `[6,6,1]` + 簇吸附 `8→16` 带 `[22323..22338]`，32W 峰值内存 `22.84 GB`，9 个 BZ 内部离网点 16 带 `0.102 / 0.550 meV`）。
- **Priority 3（真实 DeepH-UMM 48.08M 参数大超胞与 `TBG3676 halo22`）**：`umm_large_supercells/{umm_large_supercells_summary.json,fig_deeph_umm_large_supercells.{pdf,svg,png}}`（`MoS2_8x8_Vs` `0.974 meV`、`hBN_10x10_Vb` `0.627 meV`、`TBG148_UMM` `0.991 meV` 与 OpenMX DFT 同构对比、3D `GaP_4x4x4` / `GaP_4x4x4_Vp` 对照、`TBG3676 halo22` 47,788 AO 40W 迁移 `0.190 meV`）。
- **Priority 4（外部成熟软件 `WannierTools wt.x` 与 `postw90.x` 物性实算）**：`external_wt_tbg/{all_wt_tbg_summary.json,fig_external_software_properties.{pdf,svg,png},fig_wt_deeph_umm_supercells.{pdf,svg,png}}` 与 `external_postw90_umm/all_postw90_summary.json`（10 组 `wt.x` 能带差 $\le 5.0\times 10^{-10}\text{ eV}$；TBG11164 双 VHS 态密度与 2D 费米面；TBG3676 $6\times 6$ vs $4\times 4$ 狄拉克 DOS 实证；8 组 `postw90.x` DOS $r=1.000000$ 与 300 K BoltzWann 二维片层输运），以及按物性外部优先调度实测 `p4_dispatch_verify/live_dispatch_summary.json`（PBS `2048849`：`hBN` `wanniertools+postw90` 与 `TBG3676_6x6` 单次 `wt.x` 合并 `bands+dos` 积分 `79.999997/80`，均 `native_skipped=true`；`pytest tests/physics tests/structured` 110/110）。
- **万原子级真实 DeepH-UMM 端到端闭环与溯源审计（Item 2）**：`deeph_10k_e2e/{deeph_10k_e2e_summary.json,audit/tbg11164_provenance_audit.json,fig_deeph_10k_end_to_end.{pdf,svg,png}}`（真实 `DeepH-UMM P48M-Eagle` 48.08M 参数：`hBN_72x72_Vb` 10,367 原子 / 134,771 AO → 12 W [11,231×]，36 块 halo-18 Å 拼缝 RMS `0.063 meV`，原 AO 路径离网 `0.0010 / 0.0030 meV`，`wt.x` DOS `24.0000` / 能带差 `1.0 neV`；全新不分块 `TBG1084` 14,092→32 W 原 AO 离网 `0.345 / 0.737 meV`、`wt.x` `3.0 neV`；`TBG3676` 直接推理实测 `179.43 GB` XLA OOM 边界；`TBG11164` 15/15 权重 SHA-256 与 194/194 分块日志审计通过）。
- **集群根路径**：`/home/public/dftcourse3/liwensheng/group-meeting-20261213/`

## 2026-12-13 组会后大体系原始 $H(\mathbf{k}),S(\mathbf{k})$ 叠加核验

- **专题记录**：[TBG 系列原始稀疏能带叠加与误差源诊断](research/tbg_original_ao_verification.md)
- **分支与基准**：服务器工作树 `/home/public/dftcourse3/liwensheng/AutoWannier-advisor-feedback` 分支 `refactor/advisor-feedback`（基于冻结基线 `dev-lws @ 3049397`）
- **核验范围**：`TBG76`（DFT / DeepH-UMM，988 AO）、`TBG148`（1,924 AO，失败归因）、`TBG1084`（14,092 AO，$N_W=8/24/32/48$ 对照）、`TBG3676`（47,788 AO，$4×4$ 漏 $K$ 点劈裂诊断及 $6×6$ 多节点验证）、`TBG11164`（145,132 AO，中央 4 魔角平带最大误差 0.30 meV）；外部物性软件实测对拍 `WannierTools (wt.x)` 与 `postw90.x`（`hBN` DeepH-pack）。
- **集群原始数据目录**：`/home/public/dftcourse3/liwensheng/group-meeting-20261213/tbg_kpath_overlay/`

2026-12-13 更新（已完成 `w003` 现场核验与分支集成）。集成版本见[版本表](version-map.md)，能力判据见[能力矩阵](capability-matrix.md)。分支以 [research](https://github.com/yydslws/AutoWannier-research/branches) 为准。下表的提交是可恢复的源码或归档入口。

## 阅读顺序

[当前进展](STATUS.md) · [37 项任务的容差与通道](benchmark-tasks.md) · [研究历程](progress-history.md) · [实验目录与旧协议](../experiments/README.md)。历史分析中的“盲测 37”采用原登记简称，比较前请核对任务分母。

## 在研工作与 2026-12-13 `w003` 核验处置

三条 agy 判别分支共同基于 `2712c1a`，2026-12-13 恢复 `w003` 连接后已逐项核对运行目录、日志与单测结果，并据此执行集成或归档：

| 课题与源码 | 任务、数据和 `w003` 实测证据 | 处置决定 |
|---|---|---|
| [X1 准原子轨道](https://github.com/yydslws/AutoWannier-research/tree/1071a111/experiments/qo) · `agy/qo-proto` | `x1-qo-1211`（`job_x1_qo` 跑完 14/15 触 3h walltime，`job_x1_qo_cu4sc2` 补齐 `Cu4Sc2`），`all_qo_summary.json` 含 15/15 完整记录；`w003` 复测 `test_qo_unit.jl` 与 `runtests.jl` 全过。纯最小价态 `a_min_val` 误差 23–1121 meV 且大量假带，最优 0 假带变体（`b_pdwf_*`：`Fe_up` 3.019、`Cu4Sc2` 6.179、`InPd` 33.388 meV）显著弱于主线 `algo-1210` V 基线（15/15，0.008–4.596 meV） | **不合入主线**（负结果 + `jobs/job_scdm_entanglement.jl` 冲突）；保留 `agy/qo-proto` 分支与 `w003` `x1-qo-1211` 原始数据作负实验证据 |
| [X2/X2b 实空间尾部](../experiments/x2_tail) · `agy/tail-objective` | `x2-tail-1211` 5/5 完成（`W` 3.758→1.576、`AgSc` 1.856→1.027、`InPd` 3.083→2.507、`Cu4Sc2` 4.596→3.824，`O2Pb2` 4.407→4.627）；`x2b-tail-1211` 双作业触 6h walltime 共完成 7/44（`TBG148` 26.90→16.06 假带 33→23、`Si` 10.39→7.00、`Bi2Se3_SOC` 0.597→0.187、`InP` 0.727→0.163、`ZnPS3` 0.204→0.193；`MoS2`/`MoTe2_SOC` 由选择集安全退回起点）；`w003` 复测 `test_tail_grad.jl` 全过（`exit=0`） | **已作为 opt-in 合入主线**（`tail_objective.jl` + `experiments/x2_tail/`），不改动默认 spread 目标，仅作带选择集兜底的可选精炼 |
| [X3 数据引擎](../experiments/data-engine) · `agy/data-engine` | `x3-data-1211` `batch1` 25 例已完成（22/25 通过 5 meV；未过：`TBG148` 26.90、`Fe_NC_111` 10.40、`Si` 10.39 meV）；`records_KMV.jsonl` 319 行、`records_x3_batch1.jsonl` 118 行；`w003` 核查 `batch1` 25/25 与冻结盲测 `blind-new-1211.json` 16/16 路径全存在、零重叠（新盲测未运行） | **已合入主线**（`experiments/data-engine/`），并在 `tools/check_repository.py` 与 `tools/experiment-artifacts.txt` 登记 |
| 六类评价指标 · `feat/six-metrics-1212` | `cc63882`：`w003` 实测 `runtests.jl` PASS、`structured` 26/26、`cli` 80/80（含真实 `wannier90.x`）、`hBN` 端到端通过（`target_rms=0.432 meV`，0 假带，`spread_mean=0.847`） | **已合入主线** |
| 物性框架与原型 · `agy/aw-next-property-framework`（含 `agy/aw-next-prototype`） | `7d1a1c7`（含 `ae73f31`）：40 项物性计算器、精确重叠 CSR/缓存/g 壳层、统一 `property` CLI、服务器脚本；`w003` 实测 `runtests.jl` PASS、`structured` 26/26、`cli` 80/80、`wt.x` Haldane AHC `193.70 S/cm` 与 `HopTB.jl 0.8.2` `-193.71 S/cm` 吻合理论 `e²/(hc)=193.70 S/cm`；Python 原型 `aw_next build` 在 `MoS2` 通过（1.61 meV），但在默认粗网格下 `hBN`/`MoTe2`/`MoTe2_soc` 为 15.6–26.2 meV，定位为次代原型与物性引擎，不替代 Julia 主求解器 | **已合入主线**（同步修复 2 项集群环境变量测试隔离与 4 项集群外部后端/脚本适配） |
| [Meta-agent](https://github.com/yydslws/AutoWannier-research/tree/da364586/experiments/meta-agent) · `exp/meta-agent` | 42 个独有提交，含窗口策略、固定初值重叠对照、ZrS2/GaS 调度和 SMV 重启记录 | 保留分支与历史调度证据，按需单点移植，不整支合并 |
| UMM 对照 · `experiment/umm-1209` | 本地保全 `2952bb4`，4 个独有提交 | 保留独立分支作对照，不并入主线 |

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
