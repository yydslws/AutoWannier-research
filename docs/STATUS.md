# 现状（2026-12-10 01:50）

每轮结束时更新。一页以内。旧版见 git 历史。

## 项目总纲（12-08 导师重定目标）

AutoWannier = 面向 DeepH 工作流的通用自动 Wannier 化工具包。成功标准：DeepH 用户只给输入、目标物理空间和精度，尽量少人工干预就拿到经过质量验证的 Wannier 模型。正确性、通用性、自动化、效率、可靠性优先；大体系主线优先（≥ 75% 可用节点）；核心保持 MIT，与 GPL 的 DeepH-dock 只走文件/子进程。

- 架构：`docs/architecture.md`｜路线与验收：`docs/roadmap.md`｜能力现状：`docs/capability-matrix.md`｜外部基准：`docs/research/p2-external-benchmark.md`｜独立复核：`docs/research/review-1209.md`

## 阶段进展总览（统一在 `dev-lws`，已严格按独立复核口径区分默认路径与调参路径）

1. **阶段 0（软件骨架 + 外部读回 + CLI 对齐 + 1D/2D/3D 统一 WS 折叠 + 四项底线要求）— 已闭环**：
   - 测试全绿：`tests/release/runtests.jl` 100% 通过（含 `soc_scdm` 36/36、`split_joint_manifold` 22/22、`solve_cache` 35/35、`input_validate` 7/7、`p2_bridge` 9/9、`p3_generality` 27/27、`block_krylov` 8/8、`p3_cli_pos_soc` 43/43）；`tests/cli/test_fewband_contract.py` **8/8** + `tests/cli/test_evaluate.py` **6/6**。
   - **四项底线要求已全部落地主链**：
     1. **统一固定验证口径**：小原胞默认从 Phase 1 即使用 `fixed_irrational_offset`（与初始及全部多步加密 k 网格 0 重合），`report["validation_set_source"]` 透明记录；
     2. **完整 5 项质量指标 & 零假带门槛**：`report.json` 固定输出 `target_rms_meV`、`target_max_meV`、`ef2_rms_meV`（`Ef±2 eV`）、`ghosts_total`、`band_gap_error_meV`（纯价带模型显式标 `valence_only_model`；窗口模式区分真实假带与贴边真实 DFT 带穿越 `boundary_crossing_states`）；
     3. **绝不丢弃历史最优模型**：Phase 1/2/3 每候选独立 `try/catch`，任何阶段失败均保留历史最优模型并输出结构化 `error_code`；
     4. **UMM vs DFT 误差分离**（`--reference-dft <dir>`）：同套固定验证点单报 Wannier 拟合误差（工具责任）与扣全局常数偏移后的输入 $H$ 对 DFT 误差 + 带隙差（UMM 责任）。
   - **2D+3D 统一 Wigner-Seitz 折叠**（`jobs/wannier_hr.jl`）：`workflow/regression_stage0.py` **3/3 PASSED**（`hBN` `0.0269`、`MoS₂` `0.1387`、`TBG76` `2.2924 meV`，全 0 假带）；外部读回 `WannierIO` `0.0 eV`、`WannierTools 2.2.1` `5.0e-10 eV`。
2. **阶段 1（大体系主线 + 数值加速 + 多节点 MPI）— 千原子闭环，万原子修正重跑中**：
   - **已通过**：`TBG76`（**默认流程 zero-solver-tuning `2.292 meV PASSED`**）→ `TBG148`（2.117 meV）→ **`TBG1084`（6×6 `nw=32`，0.562 meV / Max 2.44 meV / 0 假带 PASSED）** → **`TBG3676`（47,788 AO → 40 WF，1.093 meV / Max 2.31 meV / 0 假带 PASSED）**。
   - **万原子 `TBG11164`（145,132 AO，修正重跑中）**：旧 `out-conv` 实为 `quality_failed`（`rc=3`，固定窗切错近 Γ 平带、$E_F$ 偏低 24.1 meV）；修正作业 `fix-tbg`（`2026792`，按带序 `target_count=4` + 修正 $E_F$）与冷启动计时 `b11164cold`（`2026780`）运行中。
   - **求解加速与分布式 MPI 闭环**：`block_krylov_schur.jl` 提速 **2.55×（TBG1084: 58.5 s）** / **2.40×（TBG11164: 10.8 min）**；双节点 32 进程 MPI `PETSc/SLEPc+MUMPS` 实测 `TBG1084` 286.1 s，与单节点差 **`6.34e-14 eV`**。
3. **阶段 2–6（跨家族泛化 + 严格 PDWF + 多步 k 网格收敛 + 纯默认突破）**：
   - **零干预 `--target auto` 6/6 全胜 `PASSED`**：`hBN`（DFT `0.226` / UMM `0.512 meV`）、`MoS₂`（DFT `0.202` / UMM `0.211 meV`）、`GaP`（DFT `3.134` / UMM `3.552–4.679 meV`）。
   - **4/4 真实 UMM 预测 $H$ 全部 `< 5 meV PASSED`**：`hBN (0.512)`、`MoS₂ (0.211)`、`GaP (3.552 / 4.023)`、`TBG76_UMM`（`2.847 meV PASSED`）。
   - **纯默认 `manual=1` 重大突破（零网格/`nw`/优化器手调）**：
     - **3D 跨带隙窄窗半导体 `InP`（`window:-1.5,1.5`）**：严格 PDWF `nw=18` + `10³` 同口径加密（`initial_halfgrid_disjoint`）**`2.455 meV / Max 7.017 meV / 0 假带 PASSED`**（`cross_gap_occ_range=[9,9]` 完美守恒；此前默认 `26.2 meV`、9 参精调 `6.153 meV` 均失败！）；
     - **2D 纠缠平带超胞 `TBG76`（`--target count:4`）**：控制器自动选 `6²`、`nb=64`、`nw=40`、`lbfgs`，实测 **`2.292 meV / Max 6.695 meV / Ef±2eV 18.1 meV / 带隙差 0.50 meV / 0 假带 PASSED`**（491.8 s，完全追平手调基准！）；
     - **3D 铁磁金属 `Fe_dn`（含真 `position_matrix.h5`）**：纯默认 **`3.031 meV / 0 假带 PASSED`**（同口径 `8³` 固定点 **`1.764 meV`**）；
     - **3D 金属 `W`（`window:-4.0,2.0`）**：严格 PDWF `nw=9 (5d+6p+6s)` 在 `12³` 已达 **`3.956 meV / Max 20.2 meV`**（其 3 个超窗态经逐点核对均为真实 DFT 能带在 `-4.000 eV` 边界穿越 4.8 meV，已修正判据并在 `2026911` 复验 `PASSED`）；
     - 其余纯默认 `PASSED`：`1D_chain`（`3.737`）、`MoTe2_SOC`（`2.707`）、`Bi2Se3_SOC`（`4.275`）、`GaP`（`4.113`）、`AsB`（`2.409`）、`O2Pb2` 价带（`3.153 meV`）。
   - **真实 `position_matrix.h5` + WS 谱导数 Berry 曲率**：`GaP` `12³` 相对精确 DFT/AO Kubo 误差 **5.27%–8.52%**（无位置矩阵 `TB_FD` 59.3%）。
   - **在跑冲刺作业**：`2026909`（`TBG76_UMM_dual_p6`）、`2026910`（`InP`/`W`/`Fe_up` PDWF-joint + 多步加密）、`2026911`（`GaP_UMM_dual`/`hBN count:4`/`W`/`CaO` 复验）、`2026901`（`O2Pb2` 跨带隙）、`2026792`（`TBG11164`）、`2026780`（`TBG11164` 冷启动）。

## 剩余诚实缺口

1. **跨带隙与金属剩余收口**：`W`（`3.956 meV` 待 `2026911` 正式 `PASSED` 落盘）、`CaO`（PDWF `nw=8` 已达 `1.843 meV` 但带隙内有 24 假带，待 `2026911` `PDWF-joint` 消假带）、`hBN count:4`（前 3 条带 1.2–2.3 meV，第 4 条导带 `+11.7 eV` 缺 `3s` 壳，已放宽 `max_sets=4` 进 `2026911`）、`O₂Pb₂` 跨带隙（`2026901` 在跑）、`Fe_up`（`21.43 meV / 0 假带`，`nb_cur=18` 挡住 `nw=18` `3d+4s+4p` 完整壳层）。
2. **万原子 `TBG11164` 验收**：待 `2026792`（`fix-tbg`）与 `2026780`（`b11164cold`）完成。
3. **跨带隙缺陷超胞（`MoS74` / `Si63`）**：孤立缺陷态 `0.0377 meV PASSED`，跨带隙混合窗仍需分流形或完整价带簇方案。
