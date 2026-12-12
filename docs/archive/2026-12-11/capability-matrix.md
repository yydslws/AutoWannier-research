> **历史快照** · 取自 00210093，原文中的计划、强结论、状态与分母仅供追溯。解释与更正见[研究历程](../../progress-history.md)，当前入口见[项目首页](../../../README.md)。

# 能力矩阵（项目总纲之三）

下表日期和提交指实测范围。后续集成关系见[版本表](../../version-map.md)，独立实验见[实验索引](../../experiment-index.md)。

2026-12-11 13:40 更新，按 `c333eb7` 阶段的留出集实测更新：所有条目均按原始 `report.json` 核对，明确区分零目标参数 `--target auto`（`manual_target=0`）、手工指定能窗与调参路径；全部 Wannier90 对照以修复后的 `p9`（15/15 正 $\Omega_I$）为准。每轮汇总时更新。
标记：✅ 已验证（有独立点 `status=passed` 数字）｜🟡 已实现、验证不足或部分失败｜🔴 未做｜➡ 计划直接调用外部软件（以 `docs/research/prior-art-and-reuse.md` 为准）。
**未经验证或 `quality_failed` 的功能不标 ✅。**

> **12-10 留出集复核**：下表数字多为旧选择集数值。按密集留出集，hBN（3 条假带）、O₂Pb₂（5.40 meV）、Fe_dn 旧版（1 条假带）不通过；Fe_dn 2512199 版 2.86 meV 通过。完整列表见 [STATUS](../../STATUS.md)“12-10 留出集复核”。

## A. 体系覆盖

| 能力 | 状态 | 证据 / 缺口 |
|---|---|---|
| 二维小原胞，非磁无 SOC | ✅ | 26 材料独立 1000 点，全部目标带 RMS 中位 0.043 meV，24/26 < 1 meV（L7）；2D WS 回归 hBN `0.0269 meV`、MoS₂ `0.1387 meV`（空缓存独立复跑 `2026779` 通过） |
| 三维小原胞 | ✅ 孤立价带 5/5 + 零手工窗跨带隙 5/5 全过 | **零手工窗 `--target auto`（`manual_target=0`）跨带隙（价带+导带，全 `rc=0 PASSED`, 0 假带）**：`MoS₂` **`0.098`**、`hBN` **`2.685`**、`O₂Pb₂` **`3.783`**、`CaO` **`3.987`**、`InP` **`4.761 meV`**（同网格修复后 Wannier90 公平对照：`0.112` / `6.088` / `45.681` / `7.811` / `36.876 meV`，双侧全 0 假带、正 $\Omega_I$）；孤立价带 `--target auto:valence` 5/5 全部 `< 3 meV`（`GaP`/`AsB`/`O₂Pb₂` 与 W90 精确对齐） |
| 一维体系 | ✅ | `1D_chain` 零手工窗 `--target auto`（自动 `[16,1,1]`, `[-1.5,+1.5] eV`, `nw=8`）实测 **`0.007 meV / Max 0.010 meV / dEg 0.009 meV / 0 假带 PASSED`**（修复后 W90 公平对照 **`0.006 meV / 0 假带`**） |
| 金属 | ✅ 开发集 W / InPd / Fe / AgSc / Cu4Sc2 全过；盲测 12 金属 18/18 | 12-10 精确 PAO 重叠矩阵后：Fe_up 1.71、AgSc 1.86、Cu4Sc2 3.80、InPd 3.11、W 3.87 meV；冻结盲测（Al、Nb、NiAl、Pd、Pt、Ti、Co、CoPt、Cr、FeCo、Ni、Ni3Al，磁性分上下自旋）18/18 通过，旧代码 9/18。详见 STATUS“12-10 晚” |
| 普通超胞（~100 原子） | ✅（DFT & UMM 默认全过） | **TBG76 纯默认 CLI（`--target count:4`，零网格/`nb`/`nw`/优化器手调）自动选 `6² / nb=64 / nw=40 / lbfgs` 实测 DFT `2.292 meV PASSED` / UMM `2.754 meV PASSED`（0 假带）**；**`MoS₂` 2D 纠缠 d 带默认 `0.136 meV / 0 假带 PASSED`**；TBG148 `2.117 meV PASSED` |
| 千原子 | ✅（`--target auto` 零参全过） | `TBG1084 --target auto`（`69a32c3`, `p14-overnight`, 自动 `4×4→6×6`）：**`1.986 meV` / Max `6.40 meV` / `0 假带 PASSED`**（`nw=24`, 26.6 min）；历史 `6×6 nw=32` `0.562 meV PASSED`；`TBG3676` `1.093 meV PASSED` |
| 万原子 | ✅（`--target auto` 正式含留出集 `rc=0 PASSED`） | `TBG11164 --target auto`（11,164 原子 / 145,132 轨道，`69a32c3`, `p14-overnight/out/tbg11164_auto/report.json`, `manual_target=0`）：**`status=passed, rc=0`，`[3,3,1]` 留出集 `0.107 meV` / Max `0.508 meV`（1.4% 平带带宽）/ `0` 假带 / 带隙差 `0.172 meV`**（选择集 `0.579 meV`；`./autowannier check` 验证平带带宽 `35.85 meV`，`edge/origin=1.15e-4`）；`tbg-6.toml` 暖缓存亦 `0.067 meV PASSED` |
| 缺陷超胞 | ✅ `MoS74` & `Si63` 双双零调参过关！ | **`MoS74` `--target auto` `0.013–0.041 meV / 0 假带 PASSED`**；**`Si63_defect`（63 原子空位超胞 `n=819`，`c333eb7` 解锁 3D 中型超胞 Phase 3 `4³→6³` 自动加密，`--target auto --tolerance-meV 5.0`）`0.507 meV` RMS / Max `1.62 meV` / `0` 假带 `PASSED`（`nw=14`, 19.9 min）** |

## B. 能带与自旋类型

| 能力 | 状态 | 证据 / 缺口 |
|---|---|---|
| 孤立能带快速路径（不解纠缠） | ✅ | 0.3 eV 能隙判据与小原胞孤立前缀自动分支（`gaussian`/`erfc` 均支持）；12 个孤立 TMD 0.001–0.04 meV，3D `GaP`/`AsB`/`O2Pb2` 价带默认路径均 `PASSED` |
| 纠缠能带解纠缠 | ✅ | 小原胞 14 个二维材料；大体系 `SplitJointManifold` + 2D WS 已在 TBG76（2.292 meV）、TBG1084（0.562 meV）、TBG3676（1.093 meV）通过；TBG11164 按带序重跑验证中 |
| SOC 非磁 | ✅（零手工窗 + 严格 TRS 辛流形双过） | **`FastTRSSymplecticPowerManifold` 实测双过（0 假带，离网 `(k,-k)` TRS 误差降至 `10⁻⁷–10⁻⁵ meV`）**：**`Bi₂Se₃_SOC`**（`exact_pao`）`tol=5.0` **`1.877 meV`** / `tol=1.0` **`0.953 meV PASSED`**（离网 TRS `1.46×10⁻⁵ meV`，缺陷 `3.2×10⁻¹³`）；**`MoTe₂_SOC`** `tol=5.0` **`3.248 meV PASSED`**（离网 TRS `2.97×10⁻⁷ meV`，较旧版降 210 万倍，Berry 反对称误差 `3.0×10⁻⁹ Å²`） |
| 共线磁性 | ✅ Fe 上下自旋 + 盲测 6 种铁磁/反铁磁全过 + 7/7 磁矩物性对账 | 精确重叠逐通道生效；`5 meV` 开发集 `Fe_up 1.71` / `Fe_dn 3.81`、`1 meV` 冲刺 **`Fe_up 0.865` / `Fe_dn 0.741 meV`** 双通道破 1 meV；`./autowannier check` 实测 7/7 磁矩全部吻合 DFT/实验：`Fe 2.265`、`Ni 0.615`、`Co 1.632`、`FeCo 2.295 μB/atom`、`CoPt 2.309`、`Ni₃Al 0.709 μB/f.u.`、反铁磁 `Cr 0.0002 μB/cell` |
| 非共线磁性 | ✅（真实 OpenMX+SOC 2/2 零调参过关 + 矢量磁矩精确核对） | `spin_mode = noncollinear_magnetic`（`trs_breaking_norm` 自动识别 + 一般旋量 SCDM/PDWF + 旋量 `exact_pao` + 矢量磁矩审计）：**`Fe_NC_111`** **`3.840 meV / 0g PASSED`**（`nw=18`, `10³`, `[1.291, 1.291, 1.291] μB`, `|M|=2.236` vs OpenMX `2.278 μB`, 倾角差 `0.000°`）；**`Co_NC_101`** **`3.400 meV / 0g PASSED`**（`nw=36`, `10×10×6`, `[2.2964, 0.0001, 2.3026] μB/cell`, 倾角 `44.923°` vs OpenMX `44.926°`, `|M|=3.252` vs `3.192 μB`）；尚缺非共线反铁磁（如 Mn₃Sn）实测 |

## C. 输入

| 能力 | 状态 | 证据 / 缺口 |
|---|---|---|
| DeepH v0（OpenMX 预处理格式） | ✅ | 全部历史实验 |
| DeepH v1 无自旋 | ✅ | TBG76（2.292 meV）、TBG1084（0.562 meV）、1D 链（3.737 meV）、GaP（0.695 / 4.113 meV）等均经统一 `./autowannier` CLI 端到端通过 |
| DeepH v1 spinful / `split_hkb` / 自旋分块序 | ✅ | 经 `dock convert deeph upgrade` 现场转 DeepH v1 spinful 在 `MoTe2_SOC`（与 v0 差 `0.00025 meV`）、`Bi2Se3_SOC`、`Fe` 实测闭环；`split_hkb` 显式报错 `[ERR_INPUT_FORMAT]` |
| 真实 DeepH 网络预测 H | ✅（4/4 UMM 全部 `< 2.8 meV` + 双源分账闭环） | 真实 UMM 预测 $H$ 全口径实测（`--reference-dft` 同套固定点分账）：**`hBN_UMM` 拟合 `0.544 meV`**（UMM 对 DFT `97.66` / 带隙差 `+267 meV`）、**`MoS₂_UMM` `0.240 meV`**（`24.39` / `+2.3 meV`）、**`GaP_UMM` `0.604 meV`**（`10.55` / `+26.8 meV`）、**`TBG76_UMM` 默认 `2.754 meV`**（`9.83` / `+2.9 meV`，`0 假带`） |
| 其他 DFT 软件转换 | ✅ | `w003` 隔离环境已装 `deeph-dock 0.1.0`（`deepx-dock 0.9.11`），经纯子进程 `workflow/dock_bridge.jl` 接入 `--from-dft`（MIT 核心零污染），已在 `MoTe2_SOC`、`Bi2Se3_SOC`、`GaP`、`1D 链`、`Fe` 实测 |
| 输入校验（厄米、S 正定、单位、维度） | ✅ | `workflow/input_validate.jl` 接入主流程：厄米残差、`S(Gamma)` 正定性、**原点无关 Bloch 色散 1D/2D/3D 维度识别**（修复跨胞界 2D 层 `MoTe2_SOC` 误判 3D 的缺陷）；7/7 单测 + 1D/2D/3D 端到端实测 |

## D. 求解与参数自动化

| 能力 | 状态 | 证据 / 缺口 |
|---|---|---|
| 稠密广义本征 | ✅ | 小原胞（`n≤256`）保留全带求解（含验证点），消除 `near_fermi` 截断导致跨 k 点带序错位 |
| 稀疏移位求逆（Pardiso+Block Krylov-Schur / Arpack） | ✅ | 统一后端自动分层（`n≤512` 稠密，`n>512` 稀疏；`n≥4096 & nb≥16` 自动走 `jobs/block_krylov_schur.jl` 多右端块 Krylov-Schur），实测提速 **2.55×（TBG1084: 58.5 s）** / **2.40×（TBG11164: 10.8 min）**，逐带差 `<2.1e-9 meV` |
| 多节点分布式求解 | ✅ | BSD-2 `workflow/petsc_slepc_solver.py` 真正多节点 MPI（`MPIAIJ` 行切片 + `MUMPS`），在 `w003` 双节点 32 进程（`node4+node6`）实测 `TBG1084`（`n=14,092, nb=40`）286.1 s，与单节点 Pardiso 最大差 **`6.339e-14 eV`** |
| 重叠矩阵 M(k,b) | ✅ 精确 PAO 积分（小原胞，需 OpenMX 输入） | `overlap_mode = exact_pao`：v0 / v1、共线、SOC、1D / 2D / 3D；b=0 自检；无输入或 n > 256 时用中点近似。中点近似在高能带最大奇异值 2.6–407，精确积分 ≤ 1（`docs/research/overlap-m-check-1210.md`） |
| 本征态/重叠缓存 | ✅ | `eigen_cache.jl` 支持双版本兼容、TRS 折叠、严格超集切片、惯性计数缓存、共线通道隔离、解耦邻点缓存（35/35 单测 + TBG1084/11164 实测） |
| 费米能（电子数 + 惯性计数） | 🟡 | `inertia.jl` 可用；已在 `target_count` 路径加入 $E_F$ 距最近带 `< 10 meV` 时缺少 `n_valence` 的自动告警（防止 TBG11164 式误判） |
| 目标空间：能窗 / N 条带 / 轨道 | ✅（实现完成，全类实测在跑） | 统一 CLI 支持 `window:a,b`、`abs-window:a,b`、`halfwidth:x`、`count:N`、`auto`、`auto:fermi`、`auto:valence`；`f84fc4b` 将 `--target auto` 升级为按体系自动选带（超胞孤立平带/隙内缺陷态、金属 `Ef±2.0 eV`、半导体/绝缘体跨带隙近费米能窗 `[min(Ef-1.5,VBM-0.5), max(Ef+1.5,CBM+0.5)]`），并修复 `manual_parameter_count` 完整计入目标参数与输入覆盖；17 体系零能窗实测正在 `p9-auto-fm` 运行 |
| 自动选 nw（容量）+ 自动裁剪半芯/病态虚带 | ✅ 小（默认 6 体系通过） / 🟡 窄窗跨带隙与大体系 | 全局间接带隙半芯剔除 + 高能近零空间病态虚带裁剪（`_count_ill_conditioned_virtual`）+ 孤立前缀优先 + 紧 `nb` 候补；3D 窄窗跨带隙与 3D 金属仍待完善 |
| 自动选外窗 | 🟡 | 方案 A 短跑筛选（5 材料回放）；PDWF 投影度方案在实验分支仍存缺陷（见 `review-1209.md` §5.1） |
| 自动 k 网格选择与收敛 | ✅ 小体系多步受控收敛 | 基于维度与倒格矢长度 $|\mathbf{b}_i|$ 的物理默认 `recommend_kmesh` + 受控各向异性解析内存约束 **2 步多级加密收敛循环**（全阶段共用同一套 `fixed_irrational_offset` 固定验证点，0 重合，已在 `InP` `8³→10³` 压至 `2.455 meV PASSED`、`Fe_dn` `8³→10³` 压至 `1.764–3.031 meV PASSED`、`W` `10³→12³` 压至 `3.956 meV`） |
| 失败诊断与自动恢复 | ✅ 全链路四阶段恢复 + 根因诊断 | 三态 `report.json`、退出码（0/1/3/4）、结构化 `error_code`、**自动失败归因 `diagnosis` 与可执行建议 `recommendations`**（`6836cc7`）；四阶段自动恢复（默认 → 严格完整壳层 `PDWF` → `PDWF-joint` → `erfc+SMV/joint` → 3 步同套固定点 `kmesh` 收敛），不丢最优，支持 `--reference-dft` 双源误差分离 |

## E. 局域化与优化

| 能力 | 状态 | 证据 / 缺口 |
|---|---|---|
| MLWF（standard / log spread） | ✅ | L4 起 104/104 严格收敛 |
| SCDM-k / 加权 SCDM / SCDM-M（Y=S·C） | ✅ / 🟡 | SCDM-M 只在大体系路径 |
| PDWF | ✅ 严格非正交完整壳层接入主链 | `workflow/pdwf_shells.jl` + 升级 `pdwf_init`：成键价带至目标带上界 $S^{1/2}C$ 对称完整 `s/p/d` 壳层挑选 + 100% 目标态保底冻结 + 自适应 `pmin` 放宽 + `damped_smv(α=0.5)` + `projection_gauge` + `MLWF`；4×4 强耦合非正交单测通过；已将 `W` 压至 `9.90 meV / 2 假带`、`InP` 8³ 压至 `5.125 meV / 0 假带`（反超 9 参精调） |
| SMV 解纠缠 | 🟡 | 有实现，未系统对照 |
| Grassmann×Unitary 联合优化 | ✅ | `SplitJointManifold`（双池零假带）+ `standard`-spread 暖启动 + `allow_f_increases=true`；TBG1084（0.562 meV）、TBG3676（1.093 meV）通过；22/22 单测通过 |
| 严格 TRS 辛流形约束 SOC 优化 | ✅ | `FastTRSSymplecticPowerManifold`（32/32 单测 + `MoTe₂_SOC` `2.97×10⁻⁷ meV`、`Bi₂Se₃_SOC` `1.46×10⁻⁵ meV` 离网 TRS 实测通关） |
| 对称性适配（SAWF） | 🔴 | 未实现 |
| 构型连续规范（CRAC） | 🟡 | WS₂/AlN/MoTe₂-SOC 三场景，未进主链 |

## F. 输出与下游

| 能力 | 状态 | 证据 / 缺口 |
|---|---|---|
| `wannier90_hr.dat` | ✅ | `write_wannier_hr` + 主流程自动往返自检（`< 1e-12 eV`，全体系实测） |
| `wannier90_tb.dat`（位置算符） | ✅ | `WannierIO.read_w90_tbdat` 读回验收能带差 `0.0 eV` |
| WS 简并权重 / MDRS | ✅ | 1D/2D/3D 统一主链 `write_wannier_hr` 与 `write_tb` 全部启用 `Wannier.get_Rvectors_ws`（2D hBN `0.0269`、MoS₂ `0.1387`、TBG76 `2.292 meV`；3D `GaP`/`AsB`/`O2Pb2`/`CaO`；1D `1D_chain` `3.737 meV`；14/14 单测）；MDRS 接口备于 `w90_bridge.jl` |
| `_centres.xyz`、`band.h5` | 🟡 | `wannier90_centres.xyz` 已接入必需交付文件与 CLI 契约测试（8/8 通过）；`band.h5` 待补 |
| HopTB | 🟡 | 位置矩阵与中心被置零，只能算能带/DOS |
| `report.json` 质量报告 | ✅ | **12-10 起成绩与 `status` 来自与选择集不相交的留出集（`holdout_validation`），此前各条目数字均为选择集数值、靠近容差时偏乐观**；三态状态、5 项必报指标（目标带 RMS/Max、`Ef±2 eV` RMS、假带数含边界穿越分离、带隙误差含 `valence_only_model` 标注）、`validation_set_source`、展宽 $\Omega$、`_hr.dat` 往返误差、输入校验、缓存统计、耗时/内存、降维比、人工参数计数、结构化 `error_code`、跨带隙占用数诊断及 `--reference-dft` 双源误差分离 |
| 正式 CLI | ✅ | `./autowannier <dir> --target window:a,b|abs-window:a,b|halfwidth:x|count:N|auto --tolerance-meV X --kmesh ... --spin-channel ... --from-dft ... --reference-dft ... -o <out>` 已对齐 `architecture.md`（8/8 契约 + 6/6 评估 + 43/43 单测通过） |
| 位置算符严格值（来自 AO 位置矩阵） | ✅ | 实装 `deepx-dock` `position_matrix.h5` 解析（含共线自旋通道切片）与 **Wigner-Seitz 谱导数** `write_tb`；真实闪锌矿 `GaP`（`12×12×12` `0.695 meV PASSED`）与精确 DFT/AO Kubo Berry 曲率对账误差 **5.27%–8.52%**（对照无位置矩阵 `TB_FD` 存在 **59.3%** 永久偏差）；缺该文件时显式标 `finite_difference_approx_only` |
| 自旋算符 | 🟡 | 占据态矢量自旋磁矩审计 `<σ_x, σ_y, σ_z>` 已实装并经 `Fe_NC_111` / `Co_NC_101` 实测核对（误差 `< 2%`、倾角 `< 0.003°`）；完整 `wannier90.spn` 矩阵导出尚未实现 |
| 能谱下游（能带/DOS/费米面） | ✅ | 自有插值 + `WannierTools 2.2.1 (wt.x)` 读回 `wannier90_hr.dat` 体能带最大差 `5.0e-10 eV`（hBN/MoS₂/TBG76 全验，见 `docs/research/p2-external-benchmark.md`） |
| 物性下游（Berry/光学/拓扑） | ➡ | 交 WannierTools / WannierBerri；前提是位置算符可信 |

## G. 工程

| 能力 | 状态 | 证据 / 缺口 |
|---|---|---|
| 单元/回归测试 | ✅ | `tests/release/runtests.jl` 全绿（含 `p3_generality` 27/27、`p3_cli_pos_soc` 43/43）+ `tests/cli/test_fewband_contract.py`（含真实 `wannier90.x`）**8/8** + `tests/cli/test_evaluate.py` **6/6** + `workflow/regression_stage0.py`（空缓存独立复跑 `2026779`）**3/3** |
| 统一配置文件 | 🟡 | `wannier.toml`（fewband）与 JSON config（旧 CLI）两套 |
| 日志、错误码 | 🟡 | 结构化 `error_code`、三态退出码与物理告警已进 `report.json` 与 CLI 契约；统一结构化日志级别待补 |
| 许可证 | 🟡 | 核心 MIT；与 GPL 的 DeepH-dock 只走文件/子进程 |
