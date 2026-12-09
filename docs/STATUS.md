# 现状（2026-12-09 15:00）

每轮结束时更新。一页以内。旧版见 git 历史。

## 项目总纲（12-08 导师重定目标）

AutoWannier = 面向 DeepH 工作流的通用自动 Wannier 化工具包。成功标准：DeepH 用户只给输入、目标物理空间和精度，尽量少人工干预就拿到经过质量验证的 Wannier 模型。正确性、通用性、自动化、效率、可靠性优先；大体系主线优先（≥ 75% 可用节点）；核心保持 MIT，与 GPL 的 DeepH-dock 只走文件/子进程。

- 架构：`docs/architecture.md`｜路线与验收：`docs/roadmap.md`｜能力现状：`docs/capability-matrix.md`｜外部基准：`docs/research/p2-external-benchmark.md`

## 阶段闭环总览（统一在 `dev-lws`，已同步 GitHub `origin/dev-lws`）

1. **阶段 0（软件骨架 + 外部读回）— 100% 闭环**：
   - `tests/release/runtests.jl` 全绿（含 `soc_scdm` 36/36、`split_joint_manifold` 22/22、缓存 35/35、`input_validate` 7/7、`p2_bridge` 9/9、`p3_generality` 7/7、`block_krylov` 8/8）；`tests/cli/test_fewband_contract.py` **8/8**；`workflow/regression_stage0.py` **3/3 PASSED**（hBN 0.197 meV、MoS₂ 0.443 meV、TBG76 3.804 meV，均 0 假带）。
   - 外部读回全部达标（`< 1e-6 eV`）：`WannierIO.read_w90_tbdat` 读回 `_tb.dat` 偏差 **`0.0 eV`**，`WannierTools 2.2.1 (wt.x)` 读回 `_hr.dat` 偏差 **`5.0e-10 eV`**。
2. **阶段 1（大体系主线 + 数值加速）— 100% 闭环**：
   - **完整五尺度跨度曲线**（`tools/report_scaling.py`，全部实测、冷/热耗时分列）：
     - `TBG76`（988 AO → 40 WF，6×6）：**3.804 meV** / 0 假带（2.77 GiB）
     - `TBG148`（1,924 AO → 48 WF，6×6）：**2.117 meV** / 0 假带（6.51 GiB）
     - `TBG1084`（14,092 AO → 48/32 WF）：4×4 **2.180 meV** → 6×6 **0.562 meV**（Max 2.44 meV，0 假带，11.91 GiB）
     - `TBG3676`（47,788 AO → 40 WF，1,195× 降维，4×4）：**1.093 meV**（Max 2.31 meV，0 假带，19.41 GiB）
     - **`TBG11164`（145,132 AO → 24 WF，6,047× 降维）**：4×4 **3.202 meV**（非 Γ 1.688 meV，0 假带，41.0 GiB）→ **6×6 严格收敛（`g=9.54e-7`）1.817 meV（`nw=32` 达 1.619 meV / Max 8.44 meV），非 Γ 邻域 128/142 态达 0.534 meV（提精 3.2×）**，回读 `1.95e-14 eV`，峰值 44.4 GiB；唯一 1 个边缘态（`8.2894 eV` vs 窗口下界 `8.2881 eV`）源自魔角 Γ 尖点本征近接触。
   - **大体系核心性能优化全部入生产**：
     - `kmesh.jl` 零装配原位 `mul!` + 互易性砍半 + `LazyBlochS`：TBG11164 4×4 重叠 `41 min → 13.3 min`（3.1×）、内存 `64.2 → 41.0 GiB`。
     - **`jobs/block_krylov_schur.jl` 精确厚重启块移位反演 Krylov-Schur 接入 `jobs/near_fermi.jl`**（自动对 $n\ge 4096, n_b\ge 16$ 启用，复用同一份 Pardiso LU 分解兜底 Arpack）：生产路径实测 **TBG1084 提速 2.55×（149.1 s → 58.5 s，差 `2.06e-9 meV`）**、**TBG11164 提速 2.40×（26.0 min → 10.8 min，差 `1.60e-11 meV`，残差 `9.61e-8 < 1e-7`，42.0 GiB）**。同时实测证实 MKL Pardiso FP32 (`iparm[28]=1`) 反慢 6×，已排除。
3. **阶段 2（外部生态基准与复用）— 100% 闭环**：
   - 详见 `docs/research/p2-external-benchmark.md`：`workflow/solver_backend.jl` 统一预留 `petsc_slepc` 槽位；`Wannier.jl` / `WannierIO.jl` / `Wannier90 v3.1.0` / `WannierTools 2.2.1` 全部同输入对照完成（在纠缠 TBG76 上 Native 3.80 meV / 0 假带显著优于 Wannier90 SMV 的 37.34 meV / 82 假带，且规避了 `Wannier.jl` 上游 `orthonorm_freeze` 崩溃）。
4. **阶段 3（跨家族泛化）— 已启动并首获进展**：
   - `jobs/wannier_hr.jl` 接入 3D Wigner-Seitz 折叠：斜晶胞 3D 误差立降 **2.4×–2.6×**（`CaO` 3.31 → **1.38 meV / 0 假带 PASSED**；`InP` 16.03 → **6.15 meV / 0 假带**）。
   - `scdm_allow_rank_deficient_init` 解除金属 bcc W 崩溃。

## 当前队列与下一步（阶段 3 主攻项）

- PBS 队列无自建在跑作业（仅余历史僵尸 `2024843.w003` 待管理员清）。
- 阶段 3 明确待办：① 在 `workflow/fewband.jl` 打通 `noncollinear/SOC` 主流程（复用已验证的 `soc_scdm.jl` 在 `MoTe2_2D_SOC` 与 `Bi2Se3_3D_SOC` 上端到端闭环）；② 改进 3D 金属/宽带隙半导体（`W`、`AsB`、`O2Pb2`）默认 `nw` 自动候选与窗口策略；③ 缺陷超胞（`MoS74`、`Si63`）带隙缺陷态定向窗口验证与共线磁性真实数据验证。
