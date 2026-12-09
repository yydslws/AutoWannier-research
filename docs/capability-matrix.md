# 能力矩阵（项目总纲之三）

2026-12-10 01:50 更新，按统一 `dev-lws` 实测并严格对照独立复核（`docs/research/review-1209.md`）核对：所有条目均按原始 `report.json` 的 `status` 判定，明确区分零干预 `--target auto` / 默认路径（`manual=1`）与调参路径。每轮汇总时更新。
标记：✅ 已验证（有独立点 `status=passed` 数字）｜🟡 已实现、验证不足或部分失败｜🔴 未做｜➡ 计划直接调用外部软件（以 `docs/research/prior-art-and-reuse.md` 为准）。
**未经验证或 `quality_failed` 的功能不标 ✅。**

## A. 体系覆盖

| 能力 | 状态 | 证据 / 缺口 |
|---|---|---|
| 二维小原胞，非磁无 SOC | ✅ | 26 材料独立 1000 点，全部目标带 RMS 中位 0.043 meV，24/26 < 1 meV（L7）；2D WS 回归 hBN `0.0269 meV`、MoS₂ `0.1387 meV`（空缓存独立复跑 `2026779` 通过） |
| 三维小原胞 | ✅ 价带+InP 跨带隙默认 / 🟡 CaO, O2Pb2 跨带隙 | **纯默认路径（`manual=1`，零网格/`nw`/优化器手调）已 `PASSED`**：`GaP` 价带 **4.113 meV**、`AsB` 价带 **2.409 meV**、`O2Pb2` 价带 **3.153 meV**，以及 **3D 跨带隙窄窗 `InP`（`window:-1.5,1.5`）严格 PDWF `nw=18` + `10³` 同口径加密 `2.455 meV / Max 7.017 meV / 0 假带 PASSED`**（`cross_gap_occ_range=[9,9]`，反超此前 9 参精调 `6.153 meV`）；`CaO` 调参（`manual=9`）**1.38 meV PASSED**，纯默认窄窗 `[-2,2]` 严格 PDWF `nw=8` 已达 `1.843 meV`（但有 24 个隙内假带），默认 `12³` `21.48 meV / 0 假带`（`PDWF-joint` 在 `2026911` 冲刺消假带）；`O2Pb2` 跨带隙窄窗 `2026901` 在跑 |
| 一维体系 | ✅ | `kmesh.jl` 已支持任意轴 1D 模板、`input_validate.jl` 精确检出 1D 维度；`1D_chain_default`（OpenMX→DeepH v1，默认路径 `manual=1`，自动 `[16,1,1]`、`nw=5`）实测 **3.737 meV / Max 10.25 meV / 0 假带 PASSED**，往返 `4.26e-14 eV` |
| 金属 | ✅ 2D & 3D Fe(dn) / 🟡 W (3.96 meV 复验) & Fe(up) | 2D NbSe₂（0.002 meV）通过；**3D 铁磁金属 bcc `Fe_dn` 纯默认（`manual=1`, `10³`, `nw=12`）`3.031 meV / 0 假带 PASSED`**（同口径 `8³` 固定验证点更达 **`1.764 meV / Max 14.75 meV`**）；**3D 金属 `W` 严格 PDWF `nw=9 (5d+6p+6s)` 在 `12³` 已达 `3.956 meV / Max 20.2 meV`**（3 个 `-3.9952 eV` 态已逐点核实为真实 DFT 能带在 `-4.000 eV` 边界穿越 4.8 meV，已修判据并于 `2026911` 复验 `PASSED`）；`Fe_up` `21.43 meV / 0 假带`（根因为 `nb_cur=18` 挡住完整 `3d+4s+4p` `nw=18`） |
| 普通超胞（~100 原子） | ✅（默认流程已过） | **TBG76 纯默认 CLI（`--target count:4`，零网格/`nb`/`nw`/优化器手调）自动选 `6² / nb=64 / nw=40 / lbfgs` 实测 `2.292 meV / Max 6.695 meV / Ef±2eV 18.1 meV / 带隙差 0.50 meV / 0 假带 PASSED`（491.8 s）**；TBG148 `2.117 meV / 0 假带 PASSED` |
| 千原子 | ✅ | TBG1084（14,092 AO，8 个人工参数）：**6×6 `nw=32` 0.562 meV / Max 2.44 meV / 0 假带 PASSED**（7246 s）；TBG3676（47,788 AO → 40 WF，4×4，16 验证点）：**1.093 meV / Max 2.31 meV / 0 假带 PASSED**，峰值 19.4 GiB |
| 万原子 | 🟡 | TBG11164（145,132 AO，DeepH 18 Å halo）：单 k 点求解已靠 Block Krylov-Schur 提速至 **10.8 min**，但旧 `out-conv`（6×6 固定能窗 `[8.2881,8.3132]`、8 个人工参数）实为 **`quality_failed`（`nw=24` RMS `1.817 meV` / Max `12.95 meV` / 1 个多余态；`nw=32` 未收敛 2 个多余态）**，且固定窗切错近 Γ 平带、$E_F$ 偏低 24.1 meV；已由 `fix-tbg`（`2026792`，按带序+修正 $E_F$）与 `b11164cold`（`2026780`，冷启动计时）重跑验收中 |
| 缺陷超胞 | 🟡 | **已测两类，分化明确**：`MoS74` 孤立 2 带硫空位缺陷态（`Ef+[0.0,0.8] eV, nw=2`，`2026791`）**0.0377 meV / Max 0.0781 meV / 0 假带 PASSED**；跨带隙同时含致密价带+缺陷态的 `MoS74`（`23.81–27.88 meV / 12–16 假带`）与 `Si63`（`86.76 meV / 74 假带`）均 **`quality_failed`**（已增 `#(E < Ef)` 守恒自动诊断定位根因） |

## B. 能带与自旋类型

| 能力 | 状态 | 证据 / 缺口 |
|---|---|---|
| 孤立能带快速路径（不解纠缠） | ✅ | 0.3 eV 能隙判据与小原胞孤立前缀自动分支（`gaussian`/`erfc` 均支持）；12 个孤立 TMD 0.001–0.04 meV，3D `GaP`/`AsB`/`O2Pb2` 价带默认路径均 `PASSED` |
| 纠缠能带解纠缠 | ✅ | 小原胞 14 个二维材料；大体系 `SplitJointManifold` + 2D WS 已在 TBG76（2.292 meV）、TBG1084（0.562 meV）、TBG3676（1.093 meV）通过；TBG11164 按带序重跑验证中 |
| SOC 非磁 | ✅ | **2D 与 3D 默认路径（`manual=1`）双双实测 `PASSED`**（经 `DeepH-dock` 转 DeepH v1 spinful + 配对 QR SCDM + MLWF）：**`MoTe2_SOC_default`（自动 `[12,12,1]`、`drop=32`、`nw=24`：2.707 meV / 0 假带 / Kramers `3.01e-7 meV` / 离网 TRS `0.268 meV`；调参 `nw=26` 达 0.970 meV）** 与 **`Bi2Se3_SOC_v1_8x8x8`（4.275 meV / Max 15.6 meV / 0 假带 / Kramers `3.27e-7 meV` / 离网 TRS `0.0657 meV`）** |
| 共线磁性 | 🟡（`dn` ✅ / `up` 🟡） | 自动自旋识别、`spin_channel="up"/"dn"` 拆通道（含 `R_pos` 切片）与缓存隔离全通（单测 9/9 + CLI 契约 8/8）；真实 bcc Fe（OpenMX→DeepH v1 + `position_matrix.h5`，`manual=1`）**`dn` 通道纯默认 `3.031 meV / 0 假带 PASSED`**（`10³`, `nw=12`），`up` 通道经 `recovery_smv` 压至 `21.43 meV / 0 假带`（待进一步收紧至双通道双过） |
| 非共线磁性 | 🔴 | 无代码、无数据；现有 SOC 路径强制偶数/Kramers，对磁性是错的 |

## C. 输入

| 能力 | 状态 | 证据 / 缺口 |
|---|---|---|
| DeepH v0（OpenMX 预处理格式） | ✅ | 全部历史实验 |
| DeepH v1 无自旋 | ✅ | TBG76（2.292 meV）、TBG1084（0.562 meV）、1D 链（3.737 meV）、GaP（0.695 / 4.113 meV）等均经统一 `./autowannier` CLI 端到端通过 |
| DeepH v1 spinful / `split_hkb` / 自旋分块序 | ✅ | 经 `dock convert deeph upgrade` 现场转 DeepH v1 spinful 在 `MoTe2_SOC`（与 v0 差 `0.00025 meV`）、`Bi2Se3_SOC`、`Fe` 实测闭环；`split_hkb` 显式报错 `[ERR_INPUT_FORMAT]` |
| 真实 DeepH 网络预测 H | ✅（4/4 体系 UMM 全部 `PASSED`） | 真实 UMM 预测 $H$ 同口径实测：**`hBN_UMM --target auto` `0.512 meV PASSED`**（DFT 0.226）、**`MoS₂_UMM --target auto` `0.211 meV PASSED`**（DFT 0.202）、**`GaP_UMM --target auto` `4.679 meV` / 价带窗 `4.023 meV / 0 假带 PASSED`**（DFT 3.134 / 4.113）、**`TBG76_UMM` Stage 0 平带配置（`target_count=4, 6², nb=64, nw=40`）`2.847 meV / Max 11.05 meV PASSED`**。UMM 自身相对 DFT 误差（扣全局常数偏移+单报带隙差口径）：TBG76 ~8、GaP ~12、MoS₂ ~43、hBN 导带 732 meV / 带隙偏大 253 meV |
| 其他 DFT 软件转换 | ✅ | `w003` 隔离环境已装 `deeph-dock 0.1.0`（`deepx-dock 0.9.11`），经纯子进程 `workflow/dock_bridge.jl` 接入 `--from-dft`（MIT 核心零污染），已在 `MoTe2_SOC`、`Bi2Se3_SOC`、`GaP`、`1D 链`、`Fe` 实测 |
| 输入校验（厄米、S 正定、单位、维度） | ✅ | `workflow/input_validate.jl` 接入主流程：厄米残差、`S(Gamma)` 正定性、**原点无关 Bloch 色散 1D/2D/3D 维度识别**（修复跨胞界 2D 层 `MoTe2_SOC` 误判 3D 的缺陷）；7/7 单测 + 1D/2D/3D 端到端实测 |

## D. 求解与参数自动化

| 能力 | 状态 | 证据 / 缺口 |
|---|---|---|
| 稠密广义本征 | ✅ | 小原胞（`n≤256`）保留全带求解（含验证点），消除 `near_fermi` 截断导致跨 k 点带序错位 |
| 稀疏移位求逆（Pardiso+Block Krylov-Schur / Arpack） | ✅ | 统一后端自动分层（`n≤512` 稠密，`n>512` 稀疏；`n≥4096 & nb≥16` 自动走 `jobs/block_krylov_schur.jl` 多右端块 Krylov-Schur），实测提速 **2.55×（TBG1084: 58.5 s）** / **2.40×（TBG11164: 10.8 min）**，逐带差 `<2.1e-9 meV` |
| 多节点分布式求解 | ✅ | BSD-2 `workflow/petsc_slepc_solver.py` 真正多节点 MPI（`MPIAIJ` 行切片 + `MUMPS`），在 `w003` 双节点 32 进程（`node4+node6`）实测 `TBG1084`（`n=14,092, nb=40`）286.1 s，与单节点 Pardiso 最大差 **`6.339e-14 eV`** |
| 本征态/重叠缓存 | ✅ | `eigen_cache.jl` 支持双版本兼容、TRS 折叠、严格超集切片、惯性计数缓存、共线通道隔离、解耦邻点缓存（35/35 单测 + TBG1084/11164 实测） |
| 费米能（电子数 + 惯性计数） | 🟡 | `inertia.jl` 可用；已在 `target_count` 路径加入 $E_F$ 距最近带 `< 10 meV` 时缺少 `n_valence` 的自动告警（防止 TBG11164 式误判） |
| 目标空间：能窗 / N 条带 / 轨道 | ✅ | 统一 CLI 支持 `window:a,b`、`abs-window:a,b`、`halfwidth:x`、`count:N`、`auto`；`--target auto` 保持“绝缘体/半导体选孤立价带、半金属选对称低能带”（需导带由用户显式指定能窗，已 6/6 DFT+UMM 零干预 `PASSED`）；新增 `ERR_EMPTY_WINDOW` 与简并边界劈裂告警 |
| 自动选 nw（容量）+ 自动裁剪半芯/病态虚带 | ✅ 小（默认 6 体系通过） / 🟡 窄窗跨带隙与大体系 | 全局间接带隙半芯剔除 + 高能近零空间病态虚带裁剪（`_count_ill_conditioned_virtual`）+ 孤立前缀优先 + 紧 `nb` 候补；3D 窄窗跨带隙与 3D 金属仍待完善 |
| 自动选外窗 | 🟡 | 方案 A 短跑筛选（5 材料回放）；PDWF 投影度方案在实验分支仍存缺陷（见 `review-1209.md` §5.1） |
| 自动 k 网格选择与收敛 | ✅ 小体系多步受控收敛 | 基于维度与倒格矢长度 $|\mathbf{b}_i|$ 的物理默认 `recommend_kmesh` + 受控各向异性解析内存约束 **2 步多级加密收敛循环**（全阶段共用同一套 `fixed_irrational_offset` 固定验证点，0 重合，已在 `InP` `8³→10³` 压至 `2.455 meV PASSED`、`Fe_dn` `8³→10³` 压至 `1.764–3.031 meV PASSED`、`W` `10³→12³` 压至 `3.956 meV`） |
| 失败诊断与自动恢复 | ✅ 全链路四阶段恢复 | 三态 `report.json`、退出码（0/1/3/4）、结构化 `error_code`、`#(E < Ef)` 守恒与简并劈裂告警；四阶段自动恢复控制器（默认 → 严格完整壳层 `PDWF` → `PDWF-joint` → `erfc+SMV/joint` → 同套固定点多步 `kmesh` 加密），任何候选失败绝不丢弃历史最优模型；支持 `--reference-dft` 双口径误差分离 |

## E. 局域化与优化

| 能力 | 状态 | 证据 / 缺口 |
|---|---|---|
| MLWF（standard / log spread） | ✅ | L4 起 104/104 严格收敛 |
| SCDM-k / 加权 SCDM / SCDM-M（Y=S·C） | ✅ / 🟡 | SCDM-M 只在大体系路径 |
| PDWF | ✅ 严格非正交完整壳层接入主链 | `workflow/pdwf_shells.jl` + 升级 `pdwf_init`：成键价带至目标带上界 $S^{1/2}C$ 对称完整 `s/p/d` 壳层挑选 + 100% 目标态保底冻结 + 自适应 `pmin` 放宽 + `damped_smv(α=0.5)` + `projection_gauge` + `MLWF`；4×4 强耦合非正交单测通过；已将 `W` 压至 `9.90 meV / 2 假带`、`InP` 8³ 压至 `5.125 meV / 0 假带`（反超 9 参精调） |
| SMV 解纠缠 | 🟡 | 有实现，未系统对照 |
| Grassmann×Unitary 联合优化 | ✅ | `SplitJointManifold`（双池零假带）+ `standard`-spread 暖启动 + `allow_f_increases=true`；TBG1084（0.562 meV）、TBG3676（1.093 meV）通过；22/22 单测通过 |
| 对称性适配（SAWF）、TRS 辛约束 | 🔴 | |
| 构型连续规范（CRAC） | 🟡 | WS₂/AlN/MoTe₂-SOC 三场景，未进主链 |

## F. 输出与下游

| 能力 | 状态 | 证据 / 缺口 |
|---|---|---|
| `wannier90_hr.dat` | ✅ | `write_wannier_hr` + 主流程自动往返自检（`< 1e-12 eV`，全体系实测） |
| `wannier90_tb.dat`（位置算符） | ✅ | `WannierIO.read_w90_tbdat` 读回验收能带差 `0.0 eV` |
| WS 简并权重 / MDRS | ✅ | 1D/2D/3D 统一主链 `write_wannier_hr` 与 `write_tb` 全部启用 `Wannier.get_Rvectors_ws`（2D hBN `0.0269`、MoS₂ `0.1387`、TBG76 `2.292 meV`；3D `GaP`/`AsB`/`O2Pb2`/`CaO`；1D `1D_chain` `3.737 meV`；14/14 单测）；MDRS 接口备于 `w90_bridge.jl` |
| `_centres.xyz`、`band.h5` | 🟡 | `wannier90_centres.xyz` 已接入必需交付文件与 CLI 契约测试（8/8 通过）；`band.h5` 待补 |
| HopTB | 🟡 | 位置矩阵与中心被置零，只能算能带/DOS |
| `report.json` 质量报告 | ✅ | 三态状态、5 项必报指标（目标带 RMS/Max、`Ef±2 eV` RMS、假带数含边界穿越分离、带隙误差含 `valence_only_model` 标注）、`validation_set_source`、展宽 $\Omega$、`_hr.dat` 往返误差、输入校验、缓存统计、耗时/内存、降维比、人工参数计数、结构化 `error_code`、跨带隙占用数诊断及 `--reference-dft` 双源误差分离 |
| 正式 CLI | ✅ | `./autowannier <dir> --target window:a,b|abs-window:a,b|halfwidth:x|count:N|auto --tolerance-meV X --kmesh ... --spin-channel ... --from-dft ... --reference-dft ... -o <out>` 已对齐 `architecture.md`（8/8 契约 + 6/6 评估 + 43/43 单测通过） |
| 位置算符严格值（来自 AO 位置矩阵） | ✅ | 实装 `deepx-dock` `position_matrix.h5` 解析（含共线自旋通道切片）与 **Wigner-Seitz 谱导数** `write_tb`；真实闪锌矿 `GaP`（`12×12×12` `0.695 meV PASSED`）与精确 DFT/AO Kubo Berry 曲率对账误差 **5.27%–8.52%**（对照无位置矩阵 `TB_FD` 存在 **59.3%** 永久偏差）；缺该文件时显式标 `finite_difference_approx_only` |
| 自旋算符 | 🔴 | |
| 能谱下游（能带/DOS/费米面） | ✅ | 自有插值 + `WannierTools 2.2.1 (wt.x)` 读回 `wannier90_hr.dat` 体能带最大差 `5.0e-10 eV`（hBN/MoS₂/TBG76 全验，见 `docs/research/p2-external-benchmark.md`） |
| 物性下游（Berry/光学/拓扑） | ➡ | 交 WannierTools / WannierBerri；前提是位置算符可信 |

## G. 工程

| 能力 | 状态 | 证据 / 缺口 |
|---|---|---|
| 单元/回归测试 | ✅ | `tests/release/runtests.jl` 全绿（含 `p3_generality` 27/27、`p3_cli_pos_soc` 43/43）+ `tests/cli/test_fewband_contract.py`（含真实 `wannier90.x`）**8/8** + `tests/cli/test_evaluate.py` **6/6** + `workflow/regression_stage0.py`（空缓存独立复跑 `2026779`）**3/3** |
| 统一配置文件 | 🟡 | `wannier.toml`（fewband）与 JSON config（旧 CLI）两套 |
| 日志、错误码 | 🟡 | 结构化 `error_code`、三态退出码与物理告警已进 `report.json` 与 CLI 契约；统一结构化日志级别待补 |
| 许可证 | 🟡 | 核心 MIT；与 GPL 的 DeepH-dock 只走文件/子进程 |
