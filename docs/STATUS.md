# 现状（2026-12-10 01:25）

每轮结束时更新。一页以内。旧版见 git 历史。

## 项目总纲（12-08 导师重定目标）

AutoWannier = 面向 DeepH 工作流的通用自动 Wannier 化工具包。成功标准：DeepH 用户只给输入、目标物理空间和精度，尽量少人工干预就拿到经过质量验证的 Wannier 模型。正确性、通用性、自动化、效率、可靠性优先；大体系主线优先（≥ 75% 可用节点）；核心保持 MIT，与 GPL 的 DeepH-dock 只走文件/子进程。

- 架构：`docs/architecture.md`｜路线与验收：`docs/roadmap.md`｜能力现状：`docs/capability-matrix.md`｜外部基准：`docs/research/p2-external-benchmark.md`｜独立复核：`docs/research/review-1209.md`

## 阶段进展总览（统一在 `dev-lws`，已严格按独立复核口径区分默认路径与调参路径）

1. **阶段 0（软件骨架 + 外部读回 + CLI 对齐 + 1D/2D/3D 统一 WS 折叠）— 已闭环**：
   - 测试全绿：`tests/release/runtests.jl` 100% 通过（含 `soc_scdm` 36/36、`split_joint_manifold` 22/22、`solve_cache` 35/35、`input_validate` 7/7、`p2_bridge` 9/9、`p3_generality` 27/27 含 4×4 非正交强耦合 PDWF、`block_krylov` 8/8、`p3_cli_pos_soc` 36/36 含固定验证集零重合测试）；`tests/cli/test_fewband_contract.py` **8/8**。
   - **2D+3D 统一 Wigner-Seitz 折叠**（`jobs/wannier_hr.jl`，同步作用于 `_hr.dat` 与 `_tb.dat`）：`workflow/regression_stage0.py`（预设配置，空缓存独立复跑 `2026779`）**3/3 PASSED** — **`hBN` `0.0269 meV`、`MoS₂` `0.1387 meV`、`TBG76` `2.2924 meV`（反超 W90 SMV 2.662 meV），全 0 假带**。
   - **CLI 对齐 `docs/architecture.md`**（`--target`、`--tolerance-meV`、`--kmesh`、`--spin-channel`、`--config`、`--backend`、`--from-dft`）；外部读回 `WannierIO` `0.0 eV`、`WannierTools 2.2.1` `4.95–4.99e-10 eV`。
2. **阶段 1（大体系主线 + 数值加速 + 多节点 MPI）— 千原子闭环，万原子修正重跑中**：
   - **已通过（调参路径）**：`TBG76`（2.292 meV）→ `TBG148`（2.117 meV）→ **`TBG1084`（6×6 `nw=32`，0.562 meV / Max 2.44 meV / 0 假带 PASSED，8 个人工参数）** → **`TBG3676`（47,788 AO → 40 WF，1.093 meV / Max 2.31 meV / 0 假带 PASSED，16 验证点）**。
   - **万原子 `TBG11164`（145,132 AO，当前未过验收，重跑修正中）**：旧 `out-conv`（6×6 固定窗 `[8.2881, 8.3132] eV`、8 个人工参数）实为 **`quality_failed`（`rc=3`，`nw=24` RMS `1.817 meV` / Max `12.95 meV` / 1 个多余态；`nw=32` 未收敛且 2 个多余态）**。独立复核确认固定能窗在数学上无法无错切 4 条平带且 `Ef=8.2822 eV` 偏低 `24.1 meV`；已加入 `target_count` 费米能距带告警，修正作业 `fix-tbg`（`2026792`，按带序 `target_count=4` + `Ef=8.3063 eV` + `n_valence=44656`）与冷启动计时 `b11164cold`（`2026780`）运行中。
   - **求解加速与分布式 MPI 闭环**：单节点 `jobs/block_krylov_schur.jl` 在 TBG1084 提速 **2.55×（58.5 s）**、TBG11164 提速 **2.40×（10.8 min）**（差 `<2.1e-9 meV`）；双节点 32 进程 MPI `PETSc 3.26.2 / SLEPc 3.26.1 + MUMPS`（`2026770`）跨 `node4+node6` 实测 `TBG1084` 286.1 s，与单节点 `Pardiso+BKS` 最大差 **`6.339e-14 eV`**。
3. **阶段 2（外部生态基准与复用 + `DeepH-dock` 集成）— 已闭环**：
   - PR #2 外部同口径基准完成（`docs/research/p2-external-benchmark.md`）；`deeph-dock 0.1.0` 纯子进程桥接 `workflow/dock_bridge.jl` 支持 `--from-dft` 转换（MIT 核心零污染）。
4. **阶段 3–5（跨家族泛化 + 严格完整壳层 PDWF + 三阶段自动恢复 + 4/4 真实 UMM 闭环）**：
   - **严格非正交完整壳层 PDWF 与三阶段自动恢复落地**（`workflow/pdwf_shells.jl`、`jobs/job_scdm_entanglement.jl`、`subspace_opt.jl`、`scdm_entanglement.jl`、`workflow/fewband_lib.jl`、`workflow/fewband.jl`）：
     - 完整修正 `review-1209.md` §5.1(a) 全部 4 处 PDWF 缺陷：按成键价带至目标带上界（`1..max_target_idx`）的 $S^{1/2}C$ Löwdin 权重对称整壳挑选 `s/p/d` 轨道（排除 `f` 极化壳，绝不拆散 $p/d$ 壳层与等价原子）；100% 保底冻结目标态并按投影度排序截断；外窗不足自适应放宽 `pmin` 与满秩正交补；配 `damped_smv(α=0.5)` + `projection_gauge` + `MLWF`；
     - Phase 3（`refined_kmesh`）严格使用与新旧网格均 0 重合的**同一套固定验证点**（`initial_halfgrid_disjoint` 或 `shared_irrational_offset`）同口径打分并在 `report["validation_set_source"]` 透明记录；
     - 拍板口径：`--target auto` 保持“绝缘体/半导体选孤立价带、半金属选对称低能带”（需导带由用户显式指定能窗）；UMM vs DFT 误差按“扣全局常数能级偏移 + 单报带隙差”口径评估。
   - **真正零干预 `--target auto`（零目标窗/零网格/零 `nw`/零求解器参数）6/6 全胜 `PASSED`**：
     - **`hBN`**：DFT **`0.226 meV`** / UMM **`0.512 meV`**（`[2..4]`, `12²`, `nw=3`）；
     - **`MoS₂`**：DFT **`0.202 meV`** / UMM **`0.211 meV`**（`[7..13]`, `12²`, `nw=7`）；
     - **`GaP`**：DFT **`3.134 meV`**（`[7..9]`, `8³`, `nw=6`） / UMM **`4.679 meV`**（`[7..9]`, `8³`, `nw=7`，价带窗 `4.023 meV / 0 假带`）。
   - **4/4 真实 UMM 预测 $H$ 全部 `< 5 meV PASSED`**：上述 `hBN (0.512)`、`MoS₂ (0.211)`、`GaP (4.023 / 4.679)` 外，真 Stage 0 平带配置的 **`TBG76_UMM_s0`（`target_count=4, 6², nb=64, nw=40`）实测 `2.847 meV / Max 11.05 meV PASSED`**（注：此前 `92.0 meV` 为误传 `±2 eV` 宽窗的异常运行，已剔除）。
   - **跨带隙纠缠导带 & 3D 金属硬骨头严格 PDWF 突破（全部纯默认 `manual=1`）**：
     - **3D 金属钨 `W`**：严格 PDWF 精准选中 `nw=9 (5d+6p+6s)`，由原默认 `806.8 meV` / 调参 `109.6 meV` / 上轮 `38.08 meV (12 假带)` 暴降至 **`9.900 meV / Max 54.90 meV / 2 假带`**（降 11–81×）；
     - **3D 跨带隙窄窗 `InP`（`window:-1.5,1.5`）**：严格 PDWF 在 `8³` 网格已达 **`5.125 meV / Max 12.53 meV / 0 假带`**（`nw=18`，反超此前 9 参精调的 `6.153 meV / Max 29.19 meV`！），`2026901` 正在 `10³` 同口径加密冲刺 `< 5 meV`（随后继续跑 `CaO`、`O₂Pb₂`，`2026902` 正在跑 `Fe_up`）；
     - **3D 共线铁磁金属 bcc Fe（`dn` 通道，含真 `position_matrix.h5`）**：纯默认 `10³ / nw=12` **`3.031 meV / 0 假带 PASSED`**（在与 `8³`/`10³` 均 0/512 重合的同一套 `8³` 固定验证点上同口径复核更达 **`1.764 meV / Max 14.75 meV / 0 假带`**）；
     - 其余纯默认 `manual=1` 已 `PASSED` 体系：`1D_chain`（**`3.737 meV`**）、`MoTe2_SOC`（**`2.707 meV`**）、`Bi2Se3_SOC`（**`4.275 meV`**）、`GaP`（**`4.113 meV`**）、`AsB`（**`2.409 meV`**）、`O2Pb2` 价带（**`3.153 meV`**）。
   - **真实 `position_matrix.h5` + WS 谱导数 Berry 曲率闭环**：`GaP` `12×12×12`（调参 `0.695 meV PASSED`）相对精确 DFT/AO Kubo Berry 曲率误差 **5.27%–8.52%**（对照无位置矩阵 `TB_FD` 死卡在 **59.3%**）。
   - **缺陷超胞**：`MoS74` 孤立 2 带硫空位缺陷态（`Ef+[0.0,0.8] eV, nw=2`）**`0.0377 meV / 0 假带 PASSED`**；跨带隙同时含致密价带+缺陷态的 `MoS74`（`23.81–27.88 meV`）与 `Si63`（`86.76 meV`）均 `quality_failed`（已装 `#(E < Ef)` 守恒自动告警）。

## 剩余诚实缺口

1. **万原子 `TBG11164` 验收**：待 `fix-tbg`（`2026792`）按带序+修正 $E_F$ 跑出 0 假带通过结果及 `b11164cold`（`2026780`）冷启动端到端耗时。
2. **部分跨带隙窄窗与 3D 金属收口**：`W`（已压至 `9.90 meV / 2 假带`）、`InP`（`8³` 已压至 `5.125 meV / 0 假带`，`10³` 在跑）、`CaO`/`O2Pb2` 跨带隙窄窗、`Fe_up`（`2026902` 在跑）及 `hBN count:4`（`11.89 meV`）仍待进一步压进 `< 5 meV`。
3. **跨带隙缺陷超胞（`MoS74` / `Si63`）**：需分流形建模或包入完整孤立价带簇以保证 `#(E < Ef)` 守恒。
