# AutoWannier 当前进展

**2026-12-13 · 已恢复 `w003` 现场核验并完成有效分支集成。** 仓库已覆盖从 DeepH 输入、自动构造、六类固定口径评价指标、可选实空间尾部精炼、扩展数据引擎到 40 项物性计算与独立 k 点验收的完整流程。当前主线 5 meV 档位稳定，1 meV 严格容差与超胞泛化仍在推进。

## 最近验证到了哪一步

| 问题 | 有证据的结论 | 仍需解决 |
|---|---|---|
| 自动选带在常用容差下是否稳定？ | `2695b27` / `algo-1210` V 组开发集 15/15 全过（`0.008–4.596 meV`）；X3 新开发批 `batch1` 22/25 通过（5 meV）；历史 37 项回归 `blind-regress3-1211` 35/37 | `Ni3Al_dn`（6.62 meV）与 `tol1_W` 未过；X3 `batch1` 中 `TBG148`（26.90）、`Fe_NC_111`（10.40）、`Si`（10.39 meV）未达 5 meV |
| 严格容差 1 meV 是否普遍达到？ | P14 已完成 16 项中 13 项通过，P15 核实 `Bi2Se3_SOC` 0.953 meV 通过；X2 尾部目标在 `W`（3.76→1.58）、`AgSc`（1.86→1.03）、`InPd`（3.08→2.51）等硬算例上显著降误差 | `W`（1.10）、`Fe_NC_111`（1.01）、`AsB`（1.71）、`MoTe2_SOC`（1.73）、`Pd`（3.14）尚未达 1 meV；尾部目标仅作选择集兜底的可选精炼，不替换默认目标 |
| 能否处理超胞？ | P14 的 TBG11164 自动目标留出 RMS 0.107 meV，P15 的 Si63 缺陷加密后 0.507 meV；X2b 在 `TBG148` 将误差由 26.90 降至 16.06 meV（假带 33→23） | 网格与留出点密度不同，尚不能泛化到同规模任意结构 |
| 磁性与物性支持到哪一步？ | P15 `Fe_NC_111_tol5`（3.840 meV）与 `Co_NC_101_tol5`（3.400 meV，磁矩 `2.265 μB/cell`）通过；新集成的物性框架含 40 项计算器、统一 `./autowannier property` CLI，在 `w003` 上实测通过 `wt.x`（Haldane AHC `193.70 S/cm`）与 `HopTB.jl 0.8.2`（`-193.71 S/cm`）对照 | 非共线反铁磁与绝缘体待补充验证；`postw90.x` 需完整 `.chk`/`.eig` 检查点，WannierBerri/Z2Pack 集群未装 |

[逐轮证据与失败记录](progress-history.md) · [任务计数](benchmark-tasks.md) · [基准协议](benchmark-protocol.md) · [能力边界](capability-matrix.md) · [物性进度](property_progress.md)

## 分支核验与集成结论（2026-12-13 `w003` 实测）

- **已合入主线**：
  - `feat/six-metrics-1212`（`cc63882`）：六类固定口径指标、约束匹配与逐轨道展宽；`w003` 全套 Julia `runtests.jl`、26/26 `structured`、80/80 `cli`（含真实 `wannier90.x`）及 `hBN` 实测通过（`0.432 meV`，0 假带）。
  - `agy/aw-next-property-framework`（`7d1a1c7`，含 `agy/aw-next-prototype` `ae73f31`）：P0–P3 物性体系、精确重叠 CSR/缓存/g 壳层、统一 `property` CLI 与服务器脚本；修复了集群环境变量单测隔离、`HopTB.jl 0.8.2` `--project`/`Hall.getahc` 适配、`wt.x` `sigma_ahc.txt` 解析、DeepH v1 倒格矢推导及大超胞无惯性目标窗。
  - `agy/tail-objective`（`ca3fa73`，**仅可选调用**）：`w003` 复测 `test_tail_grad.jl` 全过（消除 Apple Silicon 137 行舍入超差），`tail_objective.jl` 仅作 opt-in 引入，不改变默认求解路径。
  - `agy/data-engine`（`63d4b81`）：`batch1` 25 例（22/25 通过）与冻结新盲测 16 例在 `w003` 上路径全部存在且零重叠（新盲测未运行）。
- **不合入，保留实验记录与原分支**：
  - `agy/qo-proto`（`1071a11`）：`w003` `x1-qo-1211` 全部 15/15 算例结果显示纯 QO 基组误差大且假带多，最优 PDWF 变体亦明显弱于主线 `algo-1210` V 基线，且与 `jobs/job_scdm_entanglement.jl` 存在冲突；保留独立分支与结果记录，不并入主线。
- **`w003` 现场核查**：`AutoWannier` 及 `X1`/`X2`/`algoL`/`Q`/`V`/`W` 全部 worktree 干净、零未推送改动；队列仅余 2 个历史挂起作业（`2025872`、`2025881`）。
- **DeepH 三大研究方向探索（`research/deeph-abc-low-energy`，2026-12-13 `w003` 实测）**：详见 [方向 A/B/C 实证报告](research/deeph-abc-exploration.md)——
  - **方向 A（稀疏 $S$-metric 降维）**：7 体系全通至 `TBG148`（$N_{\mathrm{AO}}=1924\to 8$，240.5× 压缩、88,987× 评估加速、正交残差 `1.1e-14`）；孤立流形 `MoS2` 单次即达 `1.77 meV`，纠缠体系需结合多候选容量自适应。
  - **方向 B（实时 `DeepH-UMM Eagle 48M` 推理）**：9 个真实材料中 **8/9 自动通过 AutoWannier 5 meV 门禁**（`hBN 0.21`、`AlN 1.41`、`MoS2 0.13`、`WS2 0.60`、`Si 2.75`、`GaAs 3.46`、`GaP 2.31`、`TBG76 2.50 meV`；`Si63 7.28 meV`），四通道分解确认 AutoWannier 降维仅引入 `< 0.2 meV` 端到端增量。
  - **方向 C（构型连续有效模型与非正交协变导数）**：在 `AlN`/`WS2` 共 58 个 DFT 与实时 UMM 构型上实现 100–600× $d_2$ 平滑、闭环精确零 holonomy，并证实中点稀疏度量 $S_{\mathrm{mid}}$ 优于单边 $G^{-1/2}$ 且孤立价带 Pulay 协变导数误差低至 `0.5–2.6 meV`（0.01%–0.06%）。

下一步推进 1 meV 硬算例与大超胞泛化，并在集群上用新集成的 `dev-lws` 开展端到端物性基准。见[路线图](roadmap.md)、[协作看板](multi-agent/board.md)、[实验索引](experiment-index.md)和[版本表](version-map.md)。
