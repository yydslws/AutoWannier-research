# 现状（2026-12-09 21:45）

每轮结束时更新。一页以内。旧版见 git 历史。

## 项目总纲（12-08 导师重定目标）

AutoWannier = 面向 DeepH 工作流的通用自动 Wannier 化工具包。成功标准：DeepH 用户只给输入、目标物理空间和精度，尽量少人工干预就拿到经过质量验证的 Wannier 模型。正确性、通用性、自动化、效率、可靠性优先；大体系主线优先（≥ 75% 可用节点）；核心保持 MIT，与 GPL 的 DeepH-dock 只走文件/子进程。

- 架构：`docs/architecture.md`｜路线与验收：`docs/roadmap.md`｜能力现状：`docs/capability-matrix.md`｜外部基准：`docs/research/p2-external-benchmark.md`｜独立复核：`docs/research/review-1209.md`

## 阶段进展总览（统一在 `dev-lws`，已严格按独立复核口径区分默认路径与调参路径）

1. **阶段 0（软件骨架 + 外部读回 + CLI 对齐 + 1D/2D/3D 统一 WS 折叠）— 已闭环**：
   - 测试全绿：`tests/release/runtests.jl` 100% 通过（含 `soc_scdm` 36/36、`split_joint_manifold` 22/22、`solve_cache` 35/35、`input_validate` 7/7、`p2_bridge` 9/9、`p3_generality` 14/14、`block_krylov` 8/8、`p3_cli_pos_soc` 27/27）；`tests/cli/test_fewband_contract.py`（含真实 `wannier90.x` 验证 PR #2）**8/8**。
   - **2D+3D 统一 Wigner-Seitz 折叠**（`jobs/wannier_hr.jl`，同步作用于 `_hr.dat` 与 `_tb.dat`）：`workflow/regression_stage0.py`（预设配置，空缓存独立复跑 `2026779`）**3/3 PASSED** — **`hBN` `0.0269 meV`、`MoS₂` `0.1387 meV`、`TBG76` `2.2924 meV`（反超 W90 SMV 2.662 meV），全 0 假带**。
   - **CLI 对齐 `docs/architecture.md`**（`--target`、`--tolerance-meV`、`--kmesh`、`--spin-channel`、`--config`、`--backend`、`--from-dft`）；外部读回 `WannierIO` `0.0 eV`、`WannierTools 2.2.1` `4.95–4.99e-10 eV`。
2. **阶段 1（大体系主线 + 数值加速 + 多节点 MPI）— 千原子闭环，万原子修正重跑中**：
   - **已通过（调参路径）**：`TBG76`（2.292 meV）→ `TBG148`（2.117 meV）→ **`TBG1084`（6×6 `nw=32`，0.562 meV / Max 2.44 meV / 0 假带 PASSED，8 个人工参数）** → **`TBG3676`（47,788 AO → 40 WF，1.093 meV / Max 2.31 meV / 0 假带 PASSED，16 验证点）**。
   - **万原子 `TBG11164`（145,132 AO，当前未过验收，重跑修正中）**：旧 `out-conv`（6×6 固定窗 `[8.2881, 8.3132] eV`、8 个人工参数）实为 **`quality_failed`（`rc=3`，`nw=24` RMS `1.817 meV` / Max `12.95 meV` / 1 个多余态；`nw=32` 未收敛且 2 个多余态）**。独立复核确认固定能窗在数学上无法无错切 4 条平带且 `Ef=8.2822 eV` 偏低 `24.1 meV`；已加入 `target_count` 费米能距带告警，修正作业 `fix-tbg`（`2026792`，按带序 `target_count=4` + `Ef=8.3063 eV` + `n_valence=44656`）与冷启动计时 `b11164cold`（`2026780`）运行中。
   - **求解加速与分布式 MPI 闭环**：单节点 `jobs/block_krylov_schur.jl` 在 TBG1084 提速 **2.55×（58.5 s）**、TBG11164 提速 **2.40×（10.8 min）**（差 `<2.1e-9 meV`）；双节点 32 进程 MPI `PETSc 3.26.2 / SLEPc 3.26.1 + MUMPS`（`2026770`）跨 `node4+node6` 实测 `TBG1084` 286.1 s，与单节点 `Pardiso+BKS` 最大差 **`6.339e-14 eV`**。
3. **阶段 2（外部生态基准与复用 + `DeepH-dock` 集成）— 已闭环**：
   - PR #2 外部同口径基准完成（`docs/research/p2-external-benchmark.md`）；`deeph-dock 0.1.0` 纯子进程桥接 `workflow/dock_bridge.jl` 支持 `--from-dft` 转换（MIT 核心零污染）。
4. **阶段 3（跨家族泛化 + 默认路径自动化修复 + 真 `position_matrix.h5` Berry 曲率）— 重大突破，余项诚实收敛中**：
   - **默认路径（仅 `--target` + `--tolerance-meV`，`manual=1`，自动维度/k 网格/半芯/孤立前缀）端到端 `PASSED`（6 体系）**：
     - **1D 链**（首次验证 1D）：`1D_chain_default`（自动 `[16,1,1]`、`nw=5`）→ **`3.737 meV / Max 10.25 meV / 0 假带 PASSED`**；
     - **2D SOC（DeepH v1）**：`MoTe2_SOC_default`（修复跨胞界 2D 维度判据 + 小原胞全带半芯检测，自动 `[12,12,1]`、`drop=32`、`nw=24`）→ **`2.707 meV / 0 假带 / Kramers 3.01e-7 meV / 离网 TRS 0.268 meV PASSED`**（原默认 151.9 meV / 6 假带；调参 `nw=26` 可达 `0.970 meV`）；
     - **3D 拓扑绝缘体 SOC（DeepH v1）**：`Bi2Se3_SOC_v1_8x8x8`（自动 `drop=10`、`nw=34`）→ **`4.275 meV / Max 15.6 meV / 0 假带 / Kramers 3.27e-7 meV / 离网 TRS 0.0657 meV PASSED`**；
     - **3D 价带（`GaP`、`AsB`、`O2Pb2`）**：`GaP`（含真 `position_matrix.h5`，自动 `[8,8,8]`、`nw=9`）**`4.113 meV PASSED`**；`AsB`（自动 `[10,10,10]`、`drop=5`、`nw=4`）**`2.409 meV PASSED`**；`O2Pb2` 价带（自动 `[6,6,6]`、`drop=12`、`nw=8`）**`3.153 meV PASSED`**。
   - **空窗与跨带隙自动守卫**：`CaO` 落在带隙内的 `window:-1.5,1.5` 快速报 **`ERR_EMPTY_WINDOW`**；跨带隙模型自动检查训练网格 `#(E < Ef)` 守恒并在跳变时输出告警（已在 `MoS74` 自动触发 `occ_range=[11,13]`）。
   - **真实 `position_matrix.h5` + WS 谱导数 Berry 曲率闭环**：`GaP`（`dock convert openmx --export-r`）实测 $\|r^\dagger - (r+i\partial S)\| \approx 1.1\times 10^{-4}$，`12×12×12`（调参 `0.695 meV PASSED`）相对精确 DFT/AO Kubo Berry 曲率误差 **5.27%–8.52%**（无位置矩阵 `TB_FD` 死卡在 **59.3%**）。
   - **缺陷超胞**：`MoS74` 孤立 2 带硫空位缺陷态（`Ef+[0.0,0.8] eV, nw=2`）**`0.0377 meV / 0 假带 PASSED`**；跨带隙同时含致密价带+缺陷态的 `MoS74`（`23.81–27.88 meV / 12–16 假带`）与 `Si63`（`86.76 meV / 74 假带`）均 `quality_failed`。
   - **共线磁性 bcc Fe**：修复共线通道 `R_pos` 切片 bug 与高能近零空间病态虚带截断（消除 $\Omega_I = -112.2$ 负展宽，恢复物理局部化 $\Omega = 6.91\ \text{Å}^2$；自旋向下由 `792.4 meV / 15 假带` 降至 `12.07 meV / 0 假带`，自旋向上 `nw=14` 降至 `41.90 meV / 0 假带`，`2026828` `nw=16` 与 `dn` 仍在运行中）。

## 剩余诚实缺口

1. **万原子 `TBG11164` 验收**：待 `fix-tbg`（`2026792`）按带序+修正 $E_F$ 跑出 0 假带通过结果及 `b11164cold`（`2026780`）冷启动端到端耗时。
2. **窄窗跨带隙 3D 体系与 3D 金属**：`InP`（调参 `6.15 meV` / 默认 `26.2 meV`，均 `quality_failed`）、`CaO` 窄窗（`40.6 meV` 默认；调参 `1.38 meV PASSED`）、`O2Pb2` 跨带隙窄窗（`75.1 meV`）、`W`（`96.5–109.6 meV`）与 `Fe` 3D 磁性金属全自动选窗/解纠缠仍未达 `< 5 meV`。
3. **跨带隙缺陷超胞（`MoS74` / `Si63`）**：需分流形建模或包入完整孤立价带簇以保证 `#(E < Ef)` 守恒。
