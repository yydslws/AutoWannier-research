# 现状（2026-12-09 18:50）

每轮结束时更新。一页以内。旧版见 git 历史。

## 项目总纲（12-08 导师重定目标）

AutoWannier = 面向 DeepH 工作流的通用自动 Wannier 化工具包。成功标准：DeepH 用户只给输入、目标物理空间和精度，尽量少人工干预就拿到经过质量验证的 Wannier 模型。正确性、通用性、自动化、效率、可靠性优先；大体系主线优先（≥ 75% 可用节点）；核心保持 MIT，与 GPL 的 DeepH-dock 只走文件/子进程。

- 架构：`docs/architecture.md`｜路线与验收：`docs/roadmap.md`｜能力现状：`docs/capability-matrix.md`｜外部基准：`docs/research/p2-external-benchmark.md`

## 阶段闭环总览（统一在 `dev-lws`，已同步 GitHub `origin/dev-lws`）

1. **阶段 0（软件骨架 + 外部读回 + CLI 对齐 + 2D/3D WS 折叠）— 100% 闭环**：
   - 完整测试全绿：`tests/release/runtests.jl` 100% 通过（`soc_scdm` 36/36、`split_joint_manifold` 22/22、缓存 35/35、`input_validate` 7/7、`p2_bridge` 9/9、`p3_generality` 11/11 含 2D+3D WS、`block_krylov` 8/8、`p3_cli_pos_soc` 21/21）；`tests/cli/test_fewband_contract.py`（含真实 `wannier90.x` 验证 PR #2）**8/8**。
   - **2D+3D 统一 Wigner-Seitz 折叠已落地**（`jobs/wannier_hr.jl`，同步作用于 `_hr.dat` 与 `_tb.dat`）：`workflow/regression_stage0.py` **3/3 PASSED**，误差全面骤降 — **`hBN` `0.0269 meV`（7.3×）、`MoS₂` `0.1387 meV`（3.2×）、`TBG76` `2.2924 meV`（1.62×，反超 Wannier90 SMV 2.662 meV），全 0 假带**。
   - **CLI 已对齐 `docs/architecture.md`**（`--target`、`--tolerance-meV`、`--kmesh`、`--spin-channel`、`--config`、`--backend`、`--from-dft`）；外部读回 `WannierIO` `0.0 eV`、`WannierTools 2.2.1` `4.95–4.99e-10 eV`、`Wannier.jl` vs `Wannier90` $\Omega_I$ 精确一致到 7–9 位。
2. **阶段 1（大体系主线 + 生产级数值加速 + 多节点 MPI 验收）— 100% 闭环**：
   - **五尺度跨度曲线**：`TBG76`（2.292 meV）→ `TBG148`（2.117 meV）→ `TBG1084`（6×6 **0.562 meV**）→ `TBG3676`（47,788 AO → 40 WF，**1.093 meV**）→ **`TBG11164`（145,132 AO → 24 WF，6,047× 降维）**：6×6 严格收敛全局 **1.817 meV**（`nw=32` 1.619 meV），非 Γ 128/142 态 **0.534 meV**，峰值 44.4 GiB。
   - **单节点生产求解加速**（`jobs/block_krylov_schur.jl`）：TBG1084 提速 **2.55×（58.5 s）**、TBG11164 提速 **2.40×（10.8 min）**，差 `<2.1e-9 meV`。
   - **双节点分布式 MPI 求解验收闭环**（`workflow/petsc_slepc_solver.py`，`PETSc 3.26.2 / SLEPc 3.26.1 + MUMPS`）：跨 `node4 + node6` 32 进程实测 `TBG1084`（`n=14,092, nb=40`），耗时 `286.1 s`，与单节点 `Pardiso+BKS` 逐带最大偏差 **`6.339e-14 eV`（`6.34e-11 meV`）**。
3. **阶段 2（外部生态基准与复用 + `DeepH-dock` 集成）— 100% 闭环**：
   - PR #2 修复后外部同口径全对照完成（`docs/research/p2-external-benchmark.md`）；`deeph-dock 0.1.0` 纯子进程桥接 `workflow/dock_bridge.jl` 支持 `--from-dft` 转换（MIT 核心零污染）。
4. **阶段 3（跨家族泛化 + 真 `position_matrix.h5` Berry 曲率验证）— 核心目标全面打通**：
   - **2D + 3D SOC（DeepH v1 spinful）双端到端 `PASSED`**：
     - **`MoTe2_SOC_v1_12x12`**（`12×12×1`, `nw=26`）：**`PASSED (rc=0)`，RMS `0.970 meV`、0 假带、Kramers `3.01e-7 meV`、离网 TRS `0.007 meV`**；
     - **`Bi2Se3_SOC_v1_8x8x8`**（3D 拓扑绝缘体，纯默认 `--target window:-1.5,1.5`，自动剔除 10 条亚价带，`nw=34`）：**`PASSED (rc=0)`，RMS `4.275 meV`（原 105.1 meV / 328 假带）、0 假带、Kramers `3.27e-7 meV`、离网 TRS `0.0657 meV`、回读 `3.38e-13 eV`**。
   - **真实 `position_matrix.h5` + WS 谱导数 Berry 曲率验收闭环**：经 `dock convert openmx to-deeph --export-r` 导出真实非中心对称闪锌矿 **`GaP`** `position_matrix.h5`，验证厄米恒等式 $\|r^\dagger - (r + i\partial S)\| \approx 1.1\times 10^{-4}$；`write_tb` 升级为 **Wigner-Seitz 谱导数**（消除 $O(b^2)$ 有限差分误差），`GaP 12×12×12`（`0.695 meV PASSED`）与精确 DFT/AO Kubo Berry 曲率 $\mathbf{\Omega}(\mathbf{k})$ 误差压至 **5.27%–8.52%**（对照无位置矩阵 `TB_FD` 死卡在 **59.3%** 永久偏差，且精确满足 $\mathbf{\Omega}(-\mathbf{k})=-\mathbf{\Omega}(\mathbf{k})$）。
   - **3D 泛化**：已 `PASSED` — `GaP`（`0.695 meV`）、`CaO`（`1.38 meV`）、`AsB` 价带（`2.030 meV`，原 2437 meV 降 1200×）、`InP`（`6.15 meV / 0 假带`，已修正 `_count_deep_semicore` 全局间接带隙判据防误剔 `sp³` s 带）；跨带隙窄窗 `O2Pb2`（`897.9 → 75.13 meV`）与 3D 金属 `W` 窄窗仍需更优自动选参策略。

## 剩余诚实缺口

1. **窄窗跨带隙 3D 氧化物/金属（`O2Pb2`、`W`）**：窄能窗导致 >50% k 点空冻结且上下纠缠，仍待基于态密度/投影轨道的自动选窗或 SMV 混合策略。
2. **缺陷超胞 & 共线磁性真实数据**：`MoS74`/`Si63` 带隙缺陷态与 bcc Fe 共线磁性联合公共 $E_F$ 实测。
