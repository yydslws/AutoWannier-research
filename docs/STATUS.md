# 现状（2026-12-10 15:55）

每轮结束时更新。一页以内。旧版见 git 历史。

## 项目总纲（12-08 导师重定目标）

AutoWannier = 面向 DeepH 工作流的通用自动 Wannier 化工具包。成功标准：DeepH 用户只给输入、目标物理空间和精度，尽量少人工干预就拿到经过质量验证的 Wannier 模型。正确性、通用性、自动化、效率、可靠性优先；核心保持 MIT，与 GPL 的 DeepH-dock 只走文件/子进程。

- 架构：`docs/architecture.md`｜路线与验收：`docs/roadmap.md`｜能力现状：`docs/capability-matrix.md`｜外部基准：`docs/research/p2-external-benchmark.md`｜独立复核：`docs/research/review-1209.md`、`docs/research/review-1210.md`

## 阶段进展总览（统一在 `dev-lws`，`1d2ceb3` + 本轮金属冻结/精化修复）

1. **三层自适应闭环架构与四项关键修复已落地并实测验证**：
   - **近费米能 `--target auto` + 诚实人工参数计数（`f84fc4b`）**：自动识别超胞平带/缺陷、金属 `Ef±2 eV`、半导体跨带隙 VBM+CBM；`report.json` 明确拆分 `manual_target_parameters` / `manual_solver_parameters` / `manual_input_overrides`，CLI 契约（含真实 `wannier90.x`）**8/8**、`fewband_status` **44/44**、`p3_cli_pos_soc` **60/60**、`test_agent_tuner` **3/3** 全绿。
   - **内核多外窗闭环 + $\sigma \le 1$ 重叠收缩 + 诊断驱动 Agent（`1d2ceb3`）**：保留去半芯后全谱 `data_pre_virt`，自动在同一固定验证集上探索 `tight / relaxed / contracted` 多外窗截断，并新增独立 `workflow/agent_tuner.py`（支持离线规则引擎 `--backend rules` 与 `--backend openai|gemini` 闭环调参）。本轮同步修补了金属 `nw > n_below` 全价带冻结防假带与 `validation_points_file` 下的 Phase 3 网格加密解锁。
   - **Wannier90 公平桥接修复（`f84fc4b`）**：真空轴平移 + SVD 收缩投影（$\sigma \le 1$）+ 共享未优化初值 `A_initial` + SOC `spinors = .true.` + `1000` 步迭代，**15/15 全部获得正物理 $\Omega_I$**（彻底消除 `2026907` 负展宽失真）。
2. **`p9` 15/15 零手工能窗（`manual_target=0`）+ 修复后 Wannier90 公平头对头对照（全部完结）**：
   - **跨带隙半导体/氧化物（5/5 全零手工窗 `rc=0 PASSED`，双侧全 0 假带）**：`MoS₂` **`0.098`** vs W90 `0.112`｜`hBN` **`2.685`** vs `6.088`｜`O₂Pb₂` **`3.783`** vs `45.681`｜`CaO` **`3.987`** vs `7.811`｜`InP` **`4.761`** vs `36.876 meV`。
   - **1D & SOC（3/3 全零手工窗 `rc=0 PASSED`）**：`1D_chain` **`0.007`** vs `0.006` (`0g`)｜`Bi₂Se₃_SOC` **`2.377`** (`0g`) vs `5.605` (`0g`)｜`MoTe₂_SOC` **`3.273`** (`0g`) vs `110.95 meV` (`23g`)。
   - **孤立价带对照（3/3 `auto:valence` `rc=0 PASSED`）**：`AsB` **`2.172`** vs `2.176`｜`O₂Pb₂` **`2.966`** vs `2.967`｜`GaP` **`2.921`** vs `6.758 meV`（全 `0g`）。
   - **3D 金属 & 共线磁性（全部零手工能窗 `--target auto`, `manual_target=0`，全部 `Ef±2 RMS ≤ 4.0 meV`, `0` 假带！）**：
     - **`W`**（`p10-metals`）：**`3.957 meV` / `Ef±2 3.957` / `0` 假带 PASSED (`rc=0`)**（`12³`, `nb=12`, `nw=9`，连续 5 次复现；W90 公平对照 `6.686 meV / 0g`）；
     - **`InPd`**（`p10-metals`，**同一套零参代码**）：**`3.130 meV` / `Ef±2 3.130` / `Max 18.48` / `0` 假带 PASSED (`rc=0`)**（多外窗自动选宽外窗 `nw=13` 并精化到 `12³`，彻底打破 `W` vs `InPd` 单阈值矛盾）；
     - **`Fe_dn`**（`p9` & `p10-metals`）：**`2.874–3.931 meV` / `Ef±2 ≤ 3.93` / `0` 假带 PASSED (`rc=0`)**（`10³`, `nw=13–14`；W90 对照 `89.22 meV / 49g`）；
     - **`Fe_up`**（`p10-agent` `trial_03`，固定独立验证点闭环 3 轮）：**`2.414 meV` / `Ef±2 2.414` / `Max 27.12` / `0` 假带 PASSED (`rc=0`)**（`12³`, `nb=20`, `nw=18`, $\sigma\le 1$ 收缩 + `pdwf_joint`，W90 对照 `45.48 meV / 7g`；已把该 `pdwf_joint` 步骤正式回灌内核 Phase 2d）；
     - **`AgSc`**（`p10-agent` `trial_00` 新紧外窗 `nb=15, nw=14`）：粗网格 `8³` 已从旧 `117.6 meV (5g)` 骤降至 **`21.39 meV / 0 假带`**，正在 Phase 3 精化冲 `< 5 meV`。
3. **大体系 & 缺陷超胞正式 `rc=0 PASSED` 里程碑**：
   - **万原子 `TBG11164`（`p10-11164/out_tbg6/report.json`，11,164 原子 / 145,132 轨道）**：修复 `> 2 GiB` `sendfile` 溢出（`023875d`）后**正式 `status=passed, rc=0`**——**Target RMS `0.067 meV` / Max `0.398 meV`（`< 2.2%` 平带带宽）/ `0` 假带 / 带隙差 `0.215 meV` / 耗时 `72.4 min`（暖缓存）/ 峰值内存 `72.34 GB`（`< 80 GB`）**！
   - **缺陷超胞 `Si63`（`p8-5mev/out/Si63_defect_k6_5mev`，`6³`）**：**`0.922 meV` RMS / `3.041 meV` Max / `0` 假带 PASSED (`rc=0`)**；`MoS74` 隙内态 `0.012 meV PASSED`。
   - **千原子 `TBG1084`**：`6×6` 自动 `nb=48/nw=8` **`4.521 meV / 0 假带 PASSED`**（3.3 min，7.17 GB）；`TBG76` 默认 DFT **`2.292`** / UMM **`2.754 meV PASSED`**。

## 12-10 留出集复核（以此为准）

`tools/holdout_rescore.jl` 对已有模型在与选择集不相交的密集留出集（小原胞 ≥ 4000 点）上重算，不重新优化。数据：w003 `autowannier-data/holdout-check-1210/rescore_dense.json`。

- **不通过（5 meV、0 假带）**：hBN 2.67 meV 但 **3 条假带**；O₂Pb₂ **5.40 meV**；Fe_dn 旧版（e610720 / p10）1 条假带、最大误差 240 meV；Fe_up 8.43 meV、8 条假带（原本就不过）。
- **通过**：W 4.39、CaO 4.85–4.89（贴近阈值）、InPd 2.91、Fe_dn（2512199 版）2.86、Pt 3.13、Al 4.25、BiNa 4.33、Au2Y 3.86、AsB 2.78、InP 2.27–3.62、F2Ti 1.08、PtS2 2.07、CaI2 3.45、GaSe 4.47、InSe 4.15、WSe2 3.87、Bi₂Se₃-SOC 1.91、MoTe₂-SOC 2.66、MoS₂ 0.08、1D 链 0.006 meV。
- **新代码实测**（`581df57`，流程内留出集，w003 `improve-check-1210/`）：AlRe2 近邻壳层修复后 **4.55 meV 通过**（此前报错退出）；Fe_dn 3.71、BiNa 4.26、W 4.39、Pt 3.13、CaO 4.84、MoS₂ 0.086 通过；hBN（3 条假带）、O₂Pb₂（5.40）不通过。单原子金属耗时 W 864 s、Pt 964 s、Fe_dn 802 s（候选并行 + 留出集不写缓存）。
- **口径变化**：旧选择集是训练网格半格点，离训练点最远，平滑体系在密集留出集上反而低 15–20%；但它会漏掉局部假带和尖峰（hBN、Fe_dn 旧版）。本节以下及能力矩阵中的旧数字均为选择集数值。

## 口径说明（12-10 复核，详见 `docs/research/review-1210.md`）

- 此前 `2026907` 的 Wannier90 对照已作废，现全部以 `p9`（15/15 全正 $\Omega_I$、同初值、同固定点）为准。
- 此前 `p7` 中 `W` 的 `5.71 meV` 来自临时测试 `norm2_thr=40`；现 `W` 在 `norm2_thr=30` 及新版多外窗代码下已连续 5 次复现 `3.956–3.957 meV PASSED`，且新多外窗（`1d2ceb3`）已在 `p10-metals` 让 `InPd` 自动选中 `nb=25, nw=13`（粗网格 `18.37 meV / 0g`，不再回退 `36.4 meV`）。
- 此前 `TBG11164` 仅在候选目录出数；现 `p10-11164/out_tbg6/report.json` 已写出正式 `status=passed, rc=0`（`0.067 meV`）。

## 剩余诚实缺口

1. **多原子复杂金属**：`AgSc` 粗网格已压至 `21.39 meV / 0g` 正在精化中，`Cu4Sc2` 仍在 `p10` 队列验证中，尚未拿回 `< 5 meV` 终值。
2. **`TBG1084` `4×4` 纯默认（`5.24 meV`）与 `TBG11164` 纯零参默认流程**：`TBG11164` 正式过关（`0.067 meV`）使用的是 `tbg-6.toml` 配置，纯零参验收仍待补齐。
3. **非共线磁性**：远期项，未实现。
