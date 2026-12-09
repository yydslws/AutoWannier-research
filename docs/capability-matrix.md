# 能力矩阵（项目总纲之三）

2026-12-09 17:25 更新，按统一 `dev-lws` 实测（含 PR #2 修复后 P2 重跑、`MoTe2_SOC` v1 spinful 0.970 meV PASSED、CLI 对齐、DeepH-dock/PETSc 接入与 `position_matrix.h5` 支持）核对。每轮汇总时更新。
标记：✅ 已验证（有独立点数字）｜🟡 已实现、验证不足｜🔴 未做｜➡ 计划直接调用外部软件（以 `docs/research/prior-art-and-reuse.md` 为准）。
**未经验证的功能不标 ✅。**

## A. 体系覆盖

| 能力 | 状态 | 证据 / 缺口 |
|---|---|---|
| 二维小原胞，非磁无 SOC | ✅ | 26 材料独立 1000 点，全部目标带 RMS 中位 0.043 meV，24/26 < 1 meV（L7） |
| 三维小原胞 | 🟡 | 3D Wigner-Seitz 与深层半芯自动剔除已接入主链：`CaO` **1.38 meV / 0 假带（PASSED）**、`InP` **6.15 meV / 0 假带**、`AsB`（4 价带）**6.54 meV / 0 假带**（原 2437 meV，降 373×）；`O2Pb2` 与 `W` 金属默认窄窗仍待精调 |
| 一维体系 | 🔴 | 未测；b 向量代码支持任意维，未验证 |
| 金属 | 🟡 | W、InPd、NbSe₂（0.002 meV）；三维金属精度未达标 |
| 普通超胞（~100 原子） | ✅ | MoS74 0.0004 meV；TBG76 0.14、TBG148 0.29 meV（Ef±2 eV） |
| 千原子 | ✅ | TBG1084（14,092 AO）：4×4 `nw=48` 2.18 meV → **6×6 `nw=32`（440×）0.562 meV / 0 假带（PASSED）**；TBG3676（47,788 AO → 40 WF，1,195×，4×4）：**1.093 meV / 0 假带（PASSED）**，峰值 19.4 GiB |
| 万原子 | ✅ | TBG11164（145,132 AO→24 WF，降维 6,047×，DeepH `H_pred` 18 Å halo）：4×4 **3.202 meV / 0 假带** → **6×6 严格收敛（`g=9.54e-7`）全局 1.817 meV（`nw=32` 1.619 meV / Max 8.44 meV），非 Γ 128/142 态达 0.534 meV**，往返 `1.95e-14 eV`，峰值 44.4 GiB；单 k 点求解已借 Block Krylov-Schur 提速至 **10.8 min** |
| 缺陷超胞 | 🔴 | MoS₂ 缺陷未做 |

## B. 能带与自旋类型

| 能力 | 状态 | 证据 / 缺口 |
|---|---|---|
| 孤立能带快速路径（不解纠缠） | ✅ | 0.3 eV 能隙判据自动分支；12 个孤立 TMD 0.001–0.04 meV |
| 纠缠能带解纠缠 | ✅ | 小原胞 14 个二维材料；大体系 `SplitJointManifold` 已在 TBG76（3.72 meV / 0 假带）、TBG1084（0.562 meV）、TBG3676（1.093 meV）与 TBG11164（1.817 meV，非 Γ 0.534 meV）全尺度实测闭环 |
| SOC 非磁 | ✅ 2D / 🟡 3D | 已打通 `./autowannier` 主链并默认走 Kramers-safe 配对 QR SCDM + 1500 步 MLWF；经 `dock` 转 DeepH v1 spinful 实测 **`MoTe2_SOC_v1_12x12` PASSED（`rc=0`，0.970 meV / Max 4.72 meV / 0 假带 / Kramers `3.01e-7 meV` / 离网 TRS `0.007 meV`）**；3D 拓扑绝缘体 `Bi2Se3_SOC`（6×6×6 全价带窗 36.54 meV / 0 假带 / 离网 TRS `0.278 meV`）待 8×8×8 全价带窗压低至 `<10 meV` |
| 共线磁性 | 🟡 | 已实现自动自旋识别与 `spin_channel = "up"/"dn"` 拆通道及缓存隔离（CLI 契约测试 8/8 通过）；缺真实磁性 DFT 数据验证 |
| 非共线磁性 | 🔴 | 无代码、无数据；现有 SOC 路径强制偶数/Kramers，对磁性是错的 |

## C. 输入

| 能力 | 状态 | 证据 / 缺口 |
|---|---|---|
| DeepH v0（OpenMX 预处理格式） | ✅ | 全部历史实验 |
| DeepH v1 无自旋 | ✅ | TBG76（3.80 meV / 0 假带）与 TBG1084（2.18 meV / 0 假带）经统一 `./autowannier` CLI 端到端实测通过；v0（hBN/MoS₂）同步回归通过 |
| DeepH v1 spinful / `split_hkb` / 自旋分块序 | ✅ | 已通过 `dock convert deeph upgrade` 现场转成 DeepH v1 spinful 在 `MoTe2_SOC`（与 v0 偏差 `0.00025 meV`）与 `Bi2Se3_SOC` 端到端闭环；`split_hkb` 显式报错 `[ERR_INPUT_FORMAT]` |
| 真实 DeepH 网络预测 H | 🔴 | 所有材料都是 DFT H；26 材料中 21 个 `_pred` 与 DFT 逐字节相同 |
| 其他 DFT 软件转换 | ✅ | 已在 `w003` 隔离环境安装 `deeph-dock 0.1.0`（`deepx-dock 0.9.11`），经纯子进程 `workflow/dock_bridge.jl` 接入 `--from-dft`（支持 `openmx/abacus/fhi-aims/qe/siesta/vasp/deeph-v0`），已在 `MoTe2_SOC` 与 `Bi2Se3_SOC` 实测 |
| 输入校验（厄米、S 正定、单位、维度） | ✅ | `workflow/input_validate.jl` 已接入主流程：厄米残差、`S(Gamma)` 正定性（稠密特征值 / ≤50k 稀疏 Cholesky / >50k 对角保护）、1D/2D/3D 维度自动识别；7/7 单元测试 + 3 体系回归验证 |

## D. 求解与参数自动化

| 能力 | 状态 | 证据 / 缺口 |
|---|---|---|
| 稠密广义本征 | ✅ | |
| 稀疏移位求逆（Pardiso+Block Krylov-Schur / Arpack） | ✅ | 统一后端自动分层（`n≤512` 稠密，`n>512` 稀疏；`n≥4096 & nb≥16` 自动走 `jobs/block_krylov_schur.jl` 多右端块 Krylov-Schur 并复用同一 LU 分解兜底 Arpack），实测提速 **2.55×（TBG1084: 58.5 s）** / **2.40×（TBG11164: 10.8 min）**，逐带差 `<2.1e-9 meV`，配合 `LazyBlochS` 与零装配互易 `kmesh` |
| 多节点分布式求解 | 🟡 | 已新增 BSD-2 `workflow/petsc_slepc_solver.py` 并实测通过集群 `PETSc 3.26.2 / SLEPc 3.26.1`（与 LAPACK 最大差 `3.26e-15 eV`）；待 3 万+ 原子场景接多节点 MPI |
| 本征态/重叠缓存 | ✅ | `eigen_cache.jl` 支持双版本旧目录兼容、TRS 折叠、严格超集切片、惯性计数缓存、共线通道隔离、解耦邻点缓存（34/34 单测 + TBG1084 32/32 命中实测 2862s→2.74s + TBG11164 30/32 实测） |
| 费米能（电子数 + 惯性计数） | 🟡 | `inertia.jl`，TBG76 用过 |
| 目标空间：能窗 / N 条带 / 轨道 | ✅ | 统一 CLI 支持 `target_count`、`target_halfwidth_eV`、非对称 `target_window_eV=[emin,emax]` 与 `--auto-target`（最孤立组），已在 hBN/MoS₂/TBG76/TBG1084 实测通过 |
| 自动选 nw（容量） | ✅ 小 / 🟡 大 | 小原胞 5 档枚举 + 能隙判据；大体系缓存枚举在建 |
| 自动选外窗 | 🟡 | 方案 A 短跑筛选，5 材料回放 |
| 自动 k 网格收敛 | 🔴 | 现为固定网格；三维 2048 点上限会压稀 |
| 失败诊断与自动恢复 | 🟡 | 已落地三态 `report.json`、非零退出码（0/1/3/4）、结构化 `error_code`（`ERR_NON_HERMITIAN`/`ERR_S_NOT_PD`/`ERR_QUALITY_FAILED` 等）与 PBS 退出码记录；自动恢复策略待阶段 2 |

## E. 局域化与优化

| 能力 | 状态 | 证据 / 缺口 |
|---|---|---|
| MLWF（standard / log spread） | ✅ | L4 起 104/104 严格收敛 |
| SCDM-k / 加权 SCDM / SCDM-M（Y=S·C） | ✅ / 🟡 | SCDM-M 只在大体系路径 |
| PDWF | 🟡 | 自实现近似；原版 ➡ |
| SMV 解纠缠 | 🟡 | 有实现，未系统对照 |
| Grassmann×Unitary 联合优化 | ✅ | 新增 `SplitJointManifold`（双池零假带）+ `standard`-spread 暖启动 + `allow_f_increases=true`；TBG1084 `nw=40/48` 严格收敛（`g<1e-6`，2.18 meV / 0 假带）；22/22 单测通过 |
| 对称性适配（SAWF）、TRS 辛约束 | 🔴 | |
| 构型连续规范（CRAC） | 🟡 | WS₂/AlN/MoTe₂-SOC 三场景，未进主链 |

## F. 输出与下游

| 能力 | 状态 | 证据 / 缺口 |
|---|---|---|
| `wannier90_hr.dat` | ✅ | `write_wannier_hr` + 主流程自动往返自检（`hr_roundtrip_max_diff_eV < 1e-12 eV`，hBN/MoS₂/TBG76/TBG1084 全验） |
| `wannier90_tb.dat`（位置算符） | ✅ | 有限差分联络近似；已由 `WannierIO.read_w90_tbdat` 在 hBN/MoS₂/TBG76 读回验收（能带最大差 `0.0 eV`） |
| WS 简并权重 / MDRS | ✅ | 3D 网格（`mesh[3]>1`）主链 `write_wannier_hr` 已自动采用 `Wannier.get_Rvectors_ws`（CaO 3.31→1.38 meV、InP 16.03→6.15 meV，7/7 单测通过）；MDRS 接口已备于 `w90_bridge.jl` |
| `_centres.xyz`、`band.h5` | 🟡 | `wannier90_centres.xyz` 已接入必需交付文件与 CLI 契约测试（8/8 通过）；`band.h5` 待补 |
| HopTB | 🟡 | 位置矩阵与中心被置零，只能算能带/DOS |
| `report.json` 质量报告 | ✅ | 已含三态状态、目标带 RMS/Max、假带数、展宽 $\Omega$、`_hr.dat` 往返误差、输入校验、缓存统计、耗时/内存、降维比、人工参数计数与结构化 `error_code` |
| 正式 CLI | ✅ | `./autowannier <dir> --target window:a,b|abs-window:a,b|halfwidth:x|count:N|auto --tolerance-meV X --kmesh ... --spin-channel ... --from-dft ... -o <out>` 已对齐 `architecture.md` 设计稿（CLI 覆盖 TOML，8/8 契约 + 19/19 单测通过） |
| 位置算符严格值（来自 AO 位置矩阵） | 🟡 | 已实现 `deepx-dock` 格式 `position_matrix.h5` 解析与严格 $\langle w_m|\hat{\mathbf{r}}|w_n\rangle$ 变换（单测通过），缺该文件时 `report.json` 与 `_tb.dat` 显式标明 `finite_difference_approx_only`；待真带 `position_matrix.h5` 数据集验收 Berry 曲率 |
| 自旋算符 | 🔴 | |
| 能谱下游（能带/DOS/费米面） | ✅ | 自有插值 + `WannierTools 2.2.1 (wt.x)` 读回 `wannier90_hr.dat` 体能带实测最大差 `5.0e-10 eV`（hBN/MoS₂/TBG76 全验，见 `docs/research/p2-external-benchmark.md`） |
| 物性下游（Berry/光学/拓扑） | ➡ | 交 WannierTools / WannierBerri；前提是位置算符可信 |

## G. 工程

| 能力 | 状态 | 证据 / 缺口 |
|---|---|---|
| 单元/回归测试 | ✅ | `tests/release/runtests.jl` 全部通过 + `tests/cli/test_fewband_contract.py`（含真实 `wannier90.x` 验证 PR #2）**8/8** 通过 + `workflow/regression_stage0.py`（hBN/MoS₂/TBG76）3/3 端到端门禁通过 |
| 统一配置文件 | 🟡 | `wannier.toml`（fewband）与 JSON config（旧 CLI）两套 |
| 日志、错误码 | 🟡 | 结构化 `error_code` 与三态退出码已进 `report.json` 与 CLI 契约；统一结构化日志级别待补 |
| 许可证 | 🟡 | 核心 MIT；与 GPL 的 DeepH-dock 只走文件/子进程 |
