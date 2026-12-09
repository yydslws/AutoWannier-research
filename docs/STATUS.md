# 现状（2026-12-09 16:00）

每轮结束时更新。一页以内。旧版见 git 历史。

## 项目总纲（12-08 导师重定目标）

AutoWannier = 面向 DeepH 工作流的通用自动 Wannier 化工具包。成功标准：DeepH 用户只给输入、目标物理空间和精度，尽量少人工干预就拿到经过质量验证的 Wannier 模型。正确性、通用性、自动化、效率、可靠性优先；大体系主线优先（≥ 75% 可用节点）；核心保持 MIT，与 GPL 的 DeepH-dock 只走文件/子进程。

- 架构：`docs/architecture.md`｜路线与验收：`docs/roadmap.md`｜能力现状：`docs/capability-matrix.md`｜外部基准：`docs/research/p2-external-benchmark.md`

## 阶段闭环总览（统一在 `dev-lws`，已同步 GitHub `origin/dev-lws`）

1. **阶段 0（软件骨架 + 外部读回 + CLI 对齐设计稿）— 100% 闭环**：
   - 完整测试全绿：`tests/release/runtests.jl`（含 `soc_scdm` 36/36、`split_joint_manifold` 22/22、缓存 35/35、`input_validate` 7/7、`p2_bridge` 9/9、`p3_generality` 7/7、`block_krylov` 8/8、`p3_cli_pos_soc` 19/19）；`tests/cli/test_fewband_contract.py` **8/8**；`workflow/regression_stage0.py` **3/3 PASSED**（hBN 0.197 meV、MoS₂ 0.443 meV、TBG76 3.804 meV，0 假带）。
   - **CLI 已对齐 `docs/architecture.md`**：支持 `./autowannier <dir> --target window:a,b | abs-window:a,b | halfwidth:x | count:N | auto --tolerance-meV X --kmesh nx,ny,nz --spin-channel up|dn --config path --backend ... --from-dft ... -o <out>`（命令行覆盖 TOML，向下兼容旧调用）。
   - **位置算符诚实标注 + `position_matrix.h5` 解析入库**：`workflow/deeph_v1.jl` 支持按 `deepx-dock` 格式读入 `position_matrix.h5`（spinless/spinful）并在 `write_tb` 计算严格 $\langle w_m|\hat{\mathbf{r}}|w_n\rangle$；缺位置矩阵时 `report.json` 与 `_tb.dat` 显式标明 `position_operator_quality = "finite_difference_approx_only"`（仅承诺能带/DOS）。
   - 外部读回全部达标：`WannierIO.read_w90_tbdat` 偏差 **`0.0 eV`**，`WannierTools 2.2.1 (wt.x)` 偏差 **`5.0e-10 eV`**。
2. **阶段 1（大体系主线 + 生产级数值加速）— 100% 闭环**：
   - **五尺度跨度曲线**（`tools/report_scaling.py`）：`TBG76`（3.804 meV）→ `TBG148`（2.117 meV）→ `TBG1084`（4×4 `2.180` → 6×6 **0.562 meV**）→ `TBG3676`（47,788 AO → 40 WF，**1.093 meV** / 0 假带）→ **`TBG11164`（145,132 AO → 24 WF，6,047× 降维）**：4×4 `3.202 meV` → **6×6 严格收敛（`g=9.54e-7`）全局 1.817 meV（`nw=32` 达 1.619 meV / Max 8.44 meV），非 Γ 128/142 态 0.534 meV**，回读 `1.95e-14 eV`，峰值 44.4 GiB。
   - **生产求解器加速入库**（`jobs/block_krylov_schur.jl` → `jobs/near_fermi.jl`，自动对 $n\ge 4096, n_b\ge 16$ 启用，同 LU 分解兜底 Arpack）：生产路径实测 **TBG1084 提速 2.55×（149.1 s → 58.5 s，差 `2.06e-9 meV`）**、**TBG11164 提速 2.40×（26.0 min → 10.8 min，差 `1.60e-11 meV`，残差 `9.61e-8 < 1e-7`，42.0 GiB）**。
3. **阶段 2（外部生态基准与复用 + DeepH-dock & PETSc/SLEPc 就位）— 100% 闭环**：
   - `Wannier.jl` / `WannierIO.jl` / `Wannier90 v3.1.0` / `WannierTools 2.2.1` 全对照完成（`docs/research/p2-external-benchmark.md`）。
   - **`deeph-dock 0.1.0`（`deepx-dock 0.9.11`）** 已装入隔离 `dock-venv` 并经纯子进程 `workflow/dock_bridge.jl` 接入 `--from-dft`（MIT 核心零污染）；**`PETSc 3.26.2 / SLEPc 3.26.1`** 外部求解器 `workflow/petsc_slepc_solver.py` 实测最大差 **`3.26e-15 eV`**。
4. **阶段 3（跨家族泛化：SOC / DeepH v1 spinful / 3D 体系）— 关键链路打通，精调进行中**：
   - **SOC + DeepH v1 spinful 全链路打通**：`workflow/fewband.jl` 放开 `noncollinear` 并默认走 Kramers-safe 配对 QR SCDM + MLWF；经 `DeepH-dock` 现场转换的 DeepH v1 spinful 实测通过：
     - `MoTe2_SOC_v1_dock`（`nw=26`, 6×6×1, 7.5 eV 窗）：**0 假带、Kramers `3.01e-7 meV`、离网 TRS `0.065 meV`**、回读 `3.55e-14 eV`（宽窗粗网 RMS 25.89 meV，远优于拆池前的 126.4 meV / 3999 meV Kramers）；
     - `Bi2Se3_SOC_v1_dock`（`nw=30`, 6×6×6, 3D 拓扑绝缘体）：**0 假带、Kramers `7.33e-8 meV`、离网 TRS `0.278 meV`**、回读 `6.57e-14 eV`（5 eV 窗 RMS 36.54 meV）。
   - **3D 泛化改进**：3D Wigner-Seitz 折叠已使 `CaO` 达 **1.38 meV / 0 假带 PASSED**、`InP` 达 **6.15 meV / 0 假带**；深层半芯自动剔除（`AsB` 踢 5、`O2Pb2` 踢 8、`W` 踢 3）与多档 `nw` 达标即停升级已入库。

## 下一步明确重点（P3 精调）

1. **稀疏冻结 3D 宽带体系保护**：当窄能窗导致 >50% k 点空冻结（`AsB` / `O2Pb2` / `W`）时，零锚定 `joint_manifold` (`prox=0`) 在空冻结区会漂移，需增加稀疏冻结保护（切 `prox > 0` 或 `erfc` SCDM + MLWF 回退）。
2. **真 `position_matrix.h5` 物性验收**：待获取带 `position_matrix.h5` 的真实 DFT 输出（或用 `dock convert openmx/abacus --export-r` 导出），结合 `WannierTools` / `WannierBerri` 对照 Berry 曲率。
3. **缺陷超胞 & 共线磁性真实数据**：`MoS74`/`Si63` 带隙缺陷态与 bcc Fe 共线磁性联合公共 $E_F$ 实测。
