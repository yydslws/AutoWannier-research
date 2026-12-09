# 能力矩阵（项目总纲之三）

2026-12-09 15:00 更新，按统一 `dev-lws` 实测（含 TBG3676 / TBG11164 6×6、Block Krylov-Schur 加速与 P2/P3 验证）核对。每轮汇总时更新。
标记：✅ 已验证（有独立点数字）｜🟡 已实现、验证不足｜🔴 未做｜➡ 计划直接调用外部软件（以 `docs/research/prior-art-and-reuse.md` 为准）。
**未经验证的功能不标 ✅。**

## A. 体系覆盖

| 能力 | 状态 | 证据 / 缺口 |
|---|---|---|
| 二维小原胞，非磁无 SOC | ✅ | 26 材料独立 1000 点，全部目标带 RMS 中位 0.043 meV，24/26 < 1 meV（L7） |
| 三维小原胞 | 🟡 | 3D Wigner-Seitz 已接入主链（`jobs/wannier_hr.jl`），斜晶胞误差降 2.4–2.6×：`CaO` **1.38 meV / 0 假带（PASSED）**、`InP` **6.15 meV / 0 假带**；但 3D 金属/宽带隙默认 `nw` 自动选参（`W`、`AsB`、`O2Pb2`）仍待改进 |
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
| 纠缠能带解纠缠 | ✅ | 小原胞 14 个二维材料；大体系 `SplitJointManifold` 已在 TBG76（3.80 meV / 0 假带）与 TBG1084（2.18 meV / 0 假带，严格收敛）实测闭环；万原子验收在跑 |
| SOC 非磁 | 🟡 | MoTe₂-SOC 可用；强 SOC 离网 TRS 误差 0.4 meV，无辛约束 |
| 共线磁性 | 🟡 | 已实现自动自旋识别与 `spin_channel = "up"/"dn"` 拆通道及缓存隔离（CLI 契约测试 8/8 通过）；缺真实磁性 DFT 数据验证 |
| 非共线磁性 | 🔴 | 无代码、无数据；现有 SOC 路径强制偶数/Kramers，对磁性是错的 |

## C. 输入

| 能力 | 状态 | 证据 / 缺口 |
|---|---|---|
| DeepH v0（OpenMX 预处理格式） | ✅ | 全部历史实验 |
| DeepH v1 无自旋 | ✅ | TBG76（3.80 meV / 0 假带）与 TBG1084（2.18 meV / 0 假带）经统一 `./autowannier` CLI 端到端实测通过；v0（hBN/MoS₂）同步回归通过 |
| DeepH v1 spinful / `split_hkb` / 自旋分块序 | 🟡 | `deeph_v1.jl` 已兼容未倍增/预倍增 spinful overlap、`fermi_energy_eV` 别名与 `split_hkb` 显式 `[ERR_INPUT_FORMAT]` 报错（单元测试通过）；缺真实 v1 spinful 端到端数据验证 |
| 真实 DeepH 网络预测 H | 🔴 | 所有材料都是 DFT H；26 材料中 21 个 `_pred` 与 DFT 逐字节相同 |
| 其他 DFT 软件转换 | ➡ | 经 DeepH-dock 转换（待 Gemini 核实支持列表） |
| 输入校验（厄米、S 正定、单位、维度） | ✅ | `workflow/input_validate.jl` 已接入主流程：厄米残差、`S(Gamma)` 正定性（稠密特征值 / ≤50k 稀疏 Cholesky / >50k 对角保护）、1D/2D/3D 维度自动识别；7/7 单元测试 + 3 体系回归验证 |

## D. 求解与参数自动化

| 能力 | 状态 | 证据 / 缺口 |
|---|---|---|
| 稠密广义本征 | ✅ | |
| 稀疏移位求逆（Pardiso+Block Krylov-Schur / Arpack） | ✅ | 统一后端自动分层（`n≤512` 稠密，`n>512` 稀疏；`n≥4096 & nb≥16` 自动走 `jobs/block_krylov_schur.jl` 多右端块 Krylov-Schur 并复用同一 LU 分解兜底 Arpack），实测提速 **2.55×（TBG1084: 58.5 s）** / **2.40×（TBG11164: 10.8 min）**，逐带差 `<2.1e-9 meV`，配合 `LazyBlochS` 与零装配互易 `kmesh` |
| 多节点分布式求解 | ➡ | DeepH-dock PETSc/SLEPc；只做过单点对照 |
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
| 正式 CLI | ✅ | `./autowannier <dir> -o <out>` 已提交 `dev-lws`，支持无自旋/共线、对称与非对称能窗/带数/`--auto-target`，在 hBN/MoS₂/TBG76/TBG1084 全部端到端达标（旧 `autowannier.py` 待后续退休） |
| 位置算符严格值（来自 AO 位置矩阵） | 🔴 | 可读 dock `position_matrix.h5`；S2/J2 拟合线可作补充 |
| 自旋算符 | 🔴 | |
| 能谱下游（能带/DOS/费米面） | ✅ | 自有插值 + `WannierTools 2.2.1 (wt.x)` 读回 `wannier90_hr.dat` 体能带实测最大差 `5.0e-10 eV`（hBN/MoS₂/TBG76 全验，见 `docs/research/p2-external-benchmark.md`） |
| 物性下游（Berry/光学/拓扑） | ➡ | 交 WannierTools / WannierBerri；前提是位置算符可信 |

## G. 工程

| 能力 | 状态 | 证据 / 缺口 |
|---|---|---|
| 单元/回归测试 | ✅ | `tests/release/runtests.jl` 全部通过 + `tests/cli/test_fewband_contract.py` 8/8 通过 + `workflow/regression_stage0.py`（hBN/MoS₂/TBG76）3/3 端到端门禁通过 |
| 统一配置文件 | 🟡 | `wannier.toml`（fewband）与 JSON config（旧 CLI）两套 |
| 日志、错误码 | 🟡 | 结构化 `error_code` 与三态退出码已进 `report.json` 与 CLI 契约；统一结构化日志级别待补 |
| 许可证 | 🟡 | 核心 MIT；与 GPL 的 DeepH-dock 只走文件/子进程 |
