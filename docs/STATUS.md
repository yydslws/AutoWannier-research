# 现状（2026-12-10 00:05）

每轮结束时更新。一页以内。旧版见 git 历史。

## 项目总纲（12-08 导师重定目标）

AutoWannier = 面向 DeepH 工作流的通用自动 Wannier 化工具包。成功标准：DeepH 用户只给输入、目标物理空间和精度，尽量少人工干预就拿到经过质量验证的 Wannier 模型。正确性、通用性、自动化、效率、可靠性优先；大体系主线优先（≥ 75% 可用节点）；核心保持 MIT，与 GPL 的 DeepH-dock 只走文件/子进程。

- 架构：`docs/architecture.md`｜路线与验收：`docs/roadmap.md`｜能力现状：`docs/capability-matrix.md`｜外部基准：`docs/research/p2-external-benchmark.md`｜独立复核：`docs/research/review-1209.md`

## 阶段进展总览（统一在 `dev-lws`，已严格按独立复核口径区分默认路径与调参路径）

1. **阶段 0（软件骨架 + 外部读回 + CLI 对齐 + 1D/2D/3D 统一 WS 折叠）— 已闭环**：
   - 测试全绿：`tests/release/runtests.jl` 100% 通过（含 `soc_scdm` 36/36、`split_joint_manifold` 22/22、`solve_cache` 35/35、`input_validate` 7/7、`p2_bridge` 9/9、`p3_generality` 19/19、`block_krylov` 8/8、`p3_cli_pos_soc` 33/33）；`tests/cli/test_fewband_contract.py`（含真实 `wannier90.x` 验证 PR #2）**8/8**。
   - **2D+3D 统一 Wigner-Seitz 折叠**（`jobs/wannier_hr.jl`，同步作用于 `_hr.dat` 与 `_tb.dat`）：`workflow/regression_stage0.py`（预设配置，空缓存独立复跑 `2026779`）**3/3 PASSED** — **`hBN` `0.0269 meV`、`MoS₂` `0.1387 meV`、`TBG76` `2.2924 meV`（反超 W90 SMV 2.662 meV），全 0 假带**。
   - **CLI 对齐 `docs/architecture.md`**（`--target`、`--tolerance-meV`、`--kmesh`、`--spin-channel`、`--config`、`--backend`、`--from-dft`）；外部读回 `WannierIO` `0.0 eV`、`WannierTools 2.2.1` `4.95–4.99e-10 eV`。
2. **阶段 1（大体系主线 + 数值加速 + 多节点 MPI）— 千原子闭环，万原子修正重跑中**：
   - **已通过（调参路径）**：`TBG76`（2.292 meV）→ `TBG148`（2.117 meV）→ **`TBG1084`（6×6 `nw=32`，0.562 meV / Max 2.44 meV / 0 假带 PASSED，8 个人工参数）** → **`TBG3676`（47,788 AO → 40 WF，1.093 meV / Max 2.31 meV / 0 假带 PASSED，16 验证点）**。
   - **万原子 `TBG11164`（145,132 AO，当前未过验收，重跑修正中）**：旧 `out-conv`（6×6 固定窗 `[8.2881, 8.3132] eV`、8 个人工参数）实为 **`quality_failed`（`rc=3`，`nw=24` RMS `1.817 meV` / Max `12.95 meV` / 1 个多余态；`nw=32` 未收敛且 2 个多余态）**。独立复核确认固定能窗在数学上无法无错切 4 条平带且 `Ef=8.2822 eV` 偏低 `24.1 meV`；已加入 `target_count` 费米能距带告警，修正作业 `fix-tbg`（`2026792`，按带序 `target_count=4` + `Ef=8.3063 eV` + `n_valence=44656`）与冷启动计时 `b11164cold`（`2026780`）运行中。
   - **求解加速与分布式 MPI 闭环**：单节点 `jobs/block_krylov_schur.jl` 在 TBG1084 提速 **2.55×（58.5 s）**、TBG11164 提速 **2.40×（10.8 min）**（差 `<2.1e-9 meV`）；双节点 32 进程 MPI `PETSc 3.26.2 / SLEPc 3.26.1 + MUMPS`（`2026770`）跨 `node4+node6` 实测 `TBG1084` 286.1 s，与单节点 `Pardiso+BKS` 最大差 **`6.339e-14 eV`**。
3. **阶段 2（外部生态基准与复用 + `DeepH-dock` 集成）— 已闭环**：
   - PR #2 外部同口径基准完成（`docs/research/p2-external-benchmark.md`）；`deeph-dock 0.1.0` 纯子进程桥接 `workflow/dock_bridge.jl` 支持 `--from-dft` 转换（MIT 核心零污染）。
4. **阶段 3–4（跨家族泛化 + 三阶段自动恢复控制器 + 真实 UMM 预测 $H$ 与共线铁磁金属闭环）**：
   - **三阶段自动恢复控制器 + 智能 `--target auto` 落地**（`subspace_opt.jl`、`scdm_entanglement.jl`、`workflow/fewband_lib.jl`、`workflow/fewband.jl`）：根治 `compress_active_problem` / `frozen_complete` 秩亏崩溃；单候选 `try/catch` 异常隔离（单个 `nw` 报错绝不丢弃前序有效模型）；`--target auto` 自动在对称带群与完整孤立价带簇间按最大边界带隙择优并直通孤立快速路径；自适应 `scdm_sigma`、`count:N` 半芯/虚带裁剪与简并边界劈裂告警；放开中大体系 `auto_esc`（`n ≤ 2048`）；默认未达标自动依次执行 **Phase 2a（Vitale `erfc` + 冻结精确 `damped_smv(α=0.5)` + `MLWF`）→ Phase 2b（SMV 暖启动 `erfc` 流形优化）→ Phase 3（受控各向异性解析内存约束 1 步 `refine_kmesh`）**。
   - **真正零干预 `--target auto`（仅指定 `--tolerance-meV 5.0`，零目标窗/零网格/零 `nw`/零求解器参数）全胜闭环**：
     - **`hBN`**：DFT **`0.226 meV PASSED`** / **UMM 预测 $H$ `0.512 meV PASSED`**（自动选孤立价带 `[2..4]`、`12×12×1`、`nw=3`，66 s）；
     - **`MoS₂`**：DFT **`0.202 meV PASSED`** / **UMM 预测 $H$ `0.211 meV PASSED`**（自动选孤立价带 `[7..13]`、`12×12×1`、`nw=7`，73–77 s）；
     - **`GaP`**：DFT **`3.134 meV PASSED`**（自动选完整 3 重价带顶 `[7..9]`、`8³`、`nw=6`，113 s；UMM 价带窗 `GaP_UMM_val` **`4.023 meV / 0 假带 PASSED`**，73.5 s，`GaP_UMM_auto` 与 `TBG76_UMM_s0` 正在 `2026881` 收尾）。
   - **纯默认路径（仅 `--target` + `--tolerance-meV`，`manual=1`，零手调 `kmesh/nw/sigma/mode/kernel`）端到端 `PASSED`（已扩至 8 体系）**：
     - **1D 链**：`1D_chain_default`（自动 `[16,1,1]`、`nw=5`）→ **`3.737 meV / Max 10.25 meV / 0 假带 PASSED`**；
     - **2D SOC（DeepH v1）**：`MoTe2_SOC_default`（自动 `[12,12,1]`、`drop=32`、`nw=24`）→ **`2.707 meV / 0 假带 / Kramers 3.01e-7 meV / 离网 TRS 0.268 meV PASSED`**（调参 `nw=26` 可达 `0.970 meV`）；
     - **3D 拓扑绝缘体 SOC（DeepH v1）**：`Bi2Se3_SOC_v1_8x8x8`（自动 `drop=10`、`nw=34`）→ **`4.275 meV / Max 15.6 meV / 0 假带 / Kramers 3.27e-7 meV / 离网 TRS 0.0657 meV PASSED`**；
     - **3D 价带（`GaP`、`AsB`、`O2Pb2`）**：`GaP`（真 `position_matrix.h5`，自动 `[8,8,8]`、`nw=9`）**`4.113 meV PASSED`**；`AsB`（自动 `[10,10,10]`、`nw=4`）**`2.409 meV PASSED`**；`O2Pb2` 价带（自动 `[6,6,6]`、`nw=8`）**`3.153 meV PASSED`**；
     - **3D 共线铁磁金属 bcc Fe（`dn` 通道，含真 `position_matrix.h5`）**：经三阶段自动恢复（`default 16.70 → SMV 9.16 → 10³ 3.031 meV`，`nw=12`、`drop_sc=8`、`drop_virt=10`；且在与 `8³`/`10³` 均 0/512 重合的**完全相同 `8³` 固定验证点**上同口径复核更达 **`1.764 meV / Max 14.75 meV / 0 假带`**）→ **`PASSED`**（原 `792.4 meV / 15 假带`；`up` 通道经 `recovery_smv` 压至 **`21.43 meV / 0 假带`**）；
     - **真实 UMM/DeepH 网络预测 $H$（`GaP_UMM_val`）**：与 DFT 相同纯默认命令（自动 `[8,8,8]`、`nw=9`、`drop_virt=9`，73.5 s）→ **`4.023 meV / 0 假带 PASSED`**（与 DFT `4.113 meV` 持平）；`TBG76_UMM_count4` 达 **`9.622 meV`**（与 DFT `10.16 meV` 持平，较旧版 60.2/124.7 meV 大降 6–12×）。
   - **其他硬骨头纯默认显著改善（仍未 `< 5 meV`）**：`hBN (count:4)` 由崩溃 `rc=1` 改善至 **`11.38 meV`**（`12² 19.80 → joint 15.90 → 16² 11.38 meV`）；3D 金属 `W` 由 `806.8 / 109.6 meV` 改善至 **`38.08 meV / 12 假带`**（`recovery_joint` RMS 低至 `16.44 meV / 14 假带`）。
   - **真实 `position_matrix.h5` + WS 谱导数 Berry 曲率闭环**：`GaP` `12×12×12`（调参 `0.695 meV PASSED`）相对精确 DFT/AO Kubo Berry 曲率误差 **5.27%–8.52%**（对照无位置矩阵 `TB_FD` 死卡在 **59.3%**）。
   - **缺陷超胞**：`MoS74` 孤立 2 带硫空位缺陷态（`Ef+[0.0,0.8] eV, nw=2`）**`0.0377 meV / 0 假带 PASSED`**；跨带隙同时含致密价带+缺陷态的 `MoS74`（`23.81–27.88 meV`）与 `Si63`（`86.76 meV`）均 `quality_failed`（已装 `#(E < Ef)` 守恒自动告警）。

## 剩余诚实缺口

1. **万原子 `TBG11164` 验收**：待 `fix-tbg`（`2026792`）按带序+修正 $E_F$ 跑出 0 假带通过结果及 `b11164cold`（`2026780`）冷启动端到端耗时。
2. **窄窗跨带隙 3D 体系与部分 3D 金属**：`InP`（默认 `26.2` / 调参 `6.15 meV`）、`CaO` 窄窗、`O2Pb2` 跨带隙窄窗、`W`（`38.1 meV`）、`Fe_up`（`21.4 meV`）以及 `--target count:4` 硬跨宽带隙场景仍未达 `< 5 meV`。
3. **跨带隙缺陷超胞（`MoS74` / `Si63`）**：需分流形建模或包入完整孤立价带簇以保证 `#(E < Ef)` 守恒。
