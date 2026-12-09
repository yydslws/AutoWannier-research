# 现状（2026-12-09 17:25）

每轮结束时更新。一页以内。旧版见 git 历史。

## 项目总纲（12-08 导师重定目标）

AutoWannier = 面向 DeepH 工作流的通用自动 Wannier 化工具包。成功标准：DeepH 用户只给输入、目标物理空间和精度，尽量少人工干预就拿到经过质量验证的 Wannier 模型。正确性、通用性、自动化、效率、可靠性优先；大体系主线优先（≥ 75% 可用节点）；核心保持 MIT，与 GPL 的 DeepH-dock 只走文件/子进程。

- 架构：`docs/architecture.md`｜路线与验收：`docs/roadmap.md`｜能力现状：`docs/capability-matrix.md`｜外部基准：`docs/research/p2-external-benchmark.md`

## 阶段闭环总览（统一在 `dev-lws`，已同步 GitHub `origin/dev-lws`）

1. **阶段 0（软件骨架 + 外部读回 + CLI 对齐设计稿 + PR #2 修复）— 100% 闭环**：
   - 完整测试全绿：`tests/release/runtests.jl` 全通过（含 `soc_scdm` 36/36、`split_joint_manifold` 22/22、缓存 35/35、`input_validate` 7/7、`p2_bridge` 9/9、`p3_generality` 7/7、`block_krylov` 8/8、`p3_cli_pos_soc` 19/19）；`tests/cli/test_fewband_contract.py`（含真实 `wannier90.x` 验证 PR #2 修复）**8/8**；`workflow/regression_stage0.py` **3/3 PASSED**（hBN 0.197 meV、MoS₂ 0.443 meV、TBG76 3.717 meV，0 假带）。
   - **CLI 已对齐 `docs/architecture.md`**：支持 `./autowannier <dir> --target window:a,b | abs-window:a,b | halfwidth:x | count:N | auto --tolerance-meV X --kmesh nx,ny,nz --spin-channel up|dn --config path --backend ... --from-dft ... -o <out>`（命令行覆盖 TOML，向下兼容旧调用）。
   - **位置算符诚实标注 + `position_matrix.h5` 解析入库**：`workflow/deeph_v1.jl` 支持按 `deepx-dock` 格式读入 `position_matrix.h5`（spinless/spinful）并在 `write_tb` 计算严格 $\langle w_m|\hat{\mathbf{r}}|w_n\rangle$；缺位置矩阵时 `report.json` 与 `_tb.dat` 显式标明 `position_operator_quality = "finite_difference_approx_only"`（仅承诺能带/DOS）。
   - 外部读回与展宽对账全部达标：合入 PR #2 修正 `aw.mmn` 错位后，`Wannier.jl` 与 `Wannier90` 的 $\Omega_I$ 精确一致到 **7–9 位有效数字**，`WannierIO.read_w90_tbdat` 偏差 **`0.0 eV`**，`WannierTools 2.2.1 (wt.x)` 偏差 **`4.95–4.99e-10 eV`**。
2. **阶段 1（大体系主线 + 生产级数值加速）— 100% 闭环**：
   - **五尺度跨度曲线**（`tools/report_scaling.py`）：`TBG76`（3.717 meV）→ `TBG148`（2.117 meV）→ `TBG1084`（4×4 `2.180` → 6×6 **0.562 meV**）→ `TBG3676`（47,788 AO → 40 WF，**1.093 meV** / 0 假带）→ **`TBG11164`（145,132 AO → 24 WF，6,047× 降维）**：4×4 `3.202 meV` → **6×6 严格收敛（`g=9.54e-7`）全局 1.817 meV（`nw=32` 达 1.619 meV / Max 8.44 meV），非 Γ 128/142 态 0.534 meV**，回读 `1.95e-14 eV`，峰值 44.4 GiB。
   - **生产求解器加速入库**（`jobs/block_krylov_schur.jl` → `jobs/near_fermi.jl`，自动对 $n\ge 4096, n_b\ge 16$ 启用，同 LU 分解兜底 Arpack）：生产路径实测 **TBG1084 提速 2.55×（149.1 s → 58.5 s，差 `2.06e-9 meV`）**、**TBG11164 提速 2.40×（26.0 min → 10.8 min，差 `1.60e-11 meV`，残差 `9.61e-8 < 1e-7`，42.0 GiB）**。
3. **阶段 2（外部生态基准与复用 + DeepH-dock & PETSc/SLEPc 就位）— 100% 闭环**：
   - 合入 PR #2 后已完成 `Wannier.jl` / `WannierIO.jl` / `Wannier90 v3.1.0` / `WannierTools 2.2.1` 清零重跑对照（详见 `docs/research/p2-external-benchmark.md`：`hBN/MoS₂` 原生 0.197/0.443 meV 远稳于 W90 SMV 的 819.8/177.6 meV；`TBG76` 原生 3.717 meV / 0 假带，W90 透传 WS 2.591 meV，W90 SMV 2.662 meV / 0 假带，Wannier.jl 6.905 meV / 122 假带）。
   - **`deeph-dock 0.1.0`（`deepx-dock 0.9.11`）** 已装入隔离 `dock-venv` 并经纯子进程 `workflow/dock_bridge.jl` 接入 `--from-dft`（MIT 核心零污染）；**`PETSc 3.26.2 / SLEPc 3.26.1`** 外部求解器 `workflow/petsc_slepc_solver.py` 实测最大差 **`3.26e-15 eV`**。
4. **阶段 3（跨家族泛化：SOC / DeepH v1 spinful / 3D 体系）— SOC 首个端到端 `PASSED`，3D 精调进行中**：
   - **SOC + DeepH v1 spinful 首个严格验收 `PASSED`**：放宽 `mlwf_iterations` 默认至 1500（搭配 Kramers-safe 配对 QR SCDM）后，经 `DeepH-dock` 现场转 DeepH v1 spinful 的 **`MoTe2_SOC_v1_12x12`**（`12×12×1`, `window:-1.5,1.5`, `nw=26`）实测 **`PASSED (rc=0)`：RMS `0.970 meV`、Max `4.721 meV`、0 假带、$\Omega=11.87\ \text{\AA}^2$、Kramers TRIM `3.01e-7 meV`、离网 TRS `0.007 meV`、回读 `2.06e-13 eV`**；
   - **`Bi2Se3_SOC_v1`**（3D 拓扑绝缘体，`nw=30`）：`6×6×6` 全价带 p 窗（`[-4,1]`）得 36.54 meV / **0 假带** / 离网 TRS `0.278 meV`，`8×8×8` 窄窗（`[-1,1]`）出现 328 假带（需改用全价带窗重跑加密网）。
   - **3D 泛化**：3D Wigner-Seitz 折叠已使 `CaO` 达 **1.38 meV / 0 假带 PASSED**、`InP` 达 **6.15 meV / 0 假带**；深层半芯自动剔除使 **`AsB_3D_4val`** 从 `2437 meV` 压降至 **`6.543 meV / 0 假带`**（373× 改善）；`O2Pb2` 与 `W` 3D 金属仍在精调（已补 `subspace_opt_mode="none"` 下的缺秩 SCDM 兼容）。

## 下一步明确重点

1. **2D Wigner-Seitz 实空间折叠**：将 `jobs/wannier_hr.jl` 的 WS 折叠从 3D 推广至 2D 斜晶胞（P2 透传对账已证明同一组 `U` 可让 `hBN/MoS₂/TBG76` 直接降至 `0.038 / 0.137 / 2.591 meV`）。
2. **P3 剩余难点收口**：`Bi2Se3_SOC` `8×8×8` 全价带窗压至 `<10 meV / 0 假带 PASSED`；`AsB`/`O2Pb2`/`W` 3D 宽带与金属稳健化；真 `position_matrix.h5` Berry 曲率验证与缺陷超胞/共线磁性实测。
