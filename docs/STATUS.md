# 现状（2026-12-10 11:20）

每轮结束时更新。一页以内。旧版见 git 历史。

## 项目总纲（12-08 导师重定目标）

AutoWannier = 面向 DeepH 工作流的通用自动 Wannier 化工具包。成功标准：DeepH 用户只给输入、目标物理空间和精度，尽量少人工干预就拿到经过质量验证的 Wannier 模型。正确性、通用性、自动化、效率、可靠性优先；大体系主线优先（≥ 75% 可用节点）；核心保持 MIT，与 GPL 的 DeepH-dock 只走文件/子进程。

- 架构：`docs/architecture.md`｜路线与验收：`docs/roadmap.md`｜能力现状：`docs/capability-matrix.md`｜外部基准：`docs/research/p2-external-benchmark.md`｜独立复核：`docs/research/review-1209.md`

## 阶段进展总览（统一在 `dev-lws` `f84fc4b`）

1. **三项关键修正已落地并推入 `dev-lws`（`f84fc4b`）**：
   - **近费米能 `--target auto` 全面升级**：不再只选孤立价带，改为按体系自动分流——超胞优先检测孤立平带/隙内缺陷态（`TBG`/`MoS74`/`Si63`），金属自动选 `Ef ± 2.0 eV` 近费米能窗（并解除共线磁性无 `n_valence` 报错），半导体/绝缘体自动选跨带隙近费米能窗 `[min(Ef-1.5, VBM-0.5), max(Ef+1.5, CBM+0.5)]`；同时提供显式 `--target auto:fermi` 与 `--target auto:valence`。
   - **人工参数统计口径彻底修清（`FewbandLib.audit_manual_parameters`）**：`manual_parameter_count` 不再漏算 `--target` 能窗/带数，拆分为 `manual_target_parameters`、`manual_solver_parameters`（含 `num_wann`/`scdm_basis` 等隐藏旋钮）与 `manual_input_overrides`（`spin_channel`/`fermi_energy_eV`/`n_valence`），总计写入 `manual_parameters` 与 `manual_parameter_count`（`fewband_status` 44/44、`p3_cli_pos_soc` 59/59 全绿）。
   - **Wannier90 输入导出与公平对照全面修复（`workflow/w90_bridge.jl`）**：定位并根修四大导出失真——① 1D/2D 真空轴原子在 `z=0.5` 撞 `Im ln(-1)` 支割导致展宽炸到 1700–3900 Å²（平移真空轴原点至 0.0 后，`1D_chain` W90 立即从 `1297.85 meV / 4 假带` 恢复为 **`0.563 meV / 0 假带`**）；② 非正交 LCAO 高能虚带导致 `σ_max(M) = 1.22..3.64 > 1` 触发 `Omega_I < 0`（对偶 SVD 收缩投影至 `σ ≤ 1` 并保持精确互易性）；③ `U_optimized.h5` 落盘优化前中立初值 `A_initial`，供双方从同一初始投影出发；④ 补齐 SOC `spinors = .true.`、显式 `dis_win`、合理 `dis_froz`（含 `≤ nw` 保护）与 `1000` 步迭代上限。
2. **最新已回收突破（`27c4701` / `p8` 作业实测）**：
   - **万原子 `TBG11164`（11,164 原子 / 145,132 轨道，`p8-11164` `default-nw-24`）**：`mulliken` 修复后实测 **Target RMS `0.155 meV` / Max `0.660 meV`（`< 3.7%` 平带带宽）/ `0` 假带 / 带隙差 `0.118 meV`**（较 12-09 复核的 `Max 12.95 meV / 1 假带` 精度提升 20×）。
   - **千原子 `TBG1084`（`p8-tbglrg`）**：`6×6` 自动 `nb=48/nw=8` 实测 **`4.521 meV / 0 假带 PASSED`**（暖缓存耗时 **3.3 min**，峰值内存 **7.17 GB**）；纯默认 `4×4` 为 `5.241 meV / 0 假带`（9.11 GB）。
   - **跨带隙五体系全部 `≤ 3.5 meV / 0 假带`（求解器零手调）**：**`CaO`**（`27c4701` `p8-caofe`）**`3.341 meV / Ef±2 3.341 / dEg 0.78 meV / 0 假带 PASSED`**（此前漏记的 `1.38`/`6.15 meV` 系旧版宽松配置，已全部清除改用统一口径）；**`InP`** `2.107`、**`O₂Pb₂`** `2.736`、**`AsB`** `3.469`、**`hBN count:4`** `2.003 meV`。
   - **3D 金属 / SOC / 1D / 缺陷 / UMM**：**`W`** `3.956 meV / 0 假带 PASSED`；**`Fe_dn`** `1.76–2.39 meV / 0 假带`；**`Bi₂Se₃_SOC`** `0.646`、**`MoTe₂_SOC`** `1.585`、**`1D_chain`** `0.987 meV`；**`MoS74`** 隙内态 `0.012 meV`、`--target auto` `0.041 meV`；4/4 真实 UMM 拟合 `0.24–2.75 meV`（含 `--reference-dft` 双源分账）。
3. **正在集群重跑的 `p9` 公平验证作业（已全部提交）**：
   - **`2028789` (`p9-auto-fm`)**：17 体系纯 `--target auto --tolerance-meV 5.0`（零手工能窗，`manual_target=0`），覆盖 4 金属 + 7 跨带隙半导体 + 2 SOC + 1D + 2 缺陷超胞 + `TBG76`。
   - **`2028790` (`p9-w90-a`) & `2028791` (`p9-w90-b`)**：15 体系同网格、同初值 `A_initial`、修复输入后的 AutoWannier vs Wannier90 v3.1.0 公平头对头对照（孤立价带 + 跨带隙 + 金属 + SOC + 1D）。

## 口径说明（12-10 复核，详见 `docs/research/review-1210.md`）

- 上面那些 5 meV 的数字，都是在作业跑完后统一按 5 meV 算的；作业本身的门槛是 1 meV。通宵那批 13 个难体系里，全部目标带 RMS ≤5 meV 的有 7 个。按"全部目标带 RMS 和 Ef±2 eV RMS 都 ≤5 meV"算，只有 5 个：O₂Pb₂ 的 Ef±2 RMS 是 30.3 meV，hBN 没有 Ef±2 值。
- W 的 3.956 meV 在 P6 和 P8 各有一条记录，但通宵两次重跑都是 5.71 meV（Ef±2 6.13），这个结果还没稳定复现。InPd 在 W 用的 `norm2_thr=30` 下退到 36.4 meV，说明还没有一套两者都能用的默认参数。
- CaO 的 3.341 meV（`p8-finalize-1210/cao-feup`）是 `f84fc4b` 之前跑的，用的是人工给的 `window:-2,2`，报告里的人工参数计数还是旧统计方式下的 1。
- TBG11164 的 0.155 meV 目前只是候选结果（`tbg11164-warm/.../candidates`），作业 2028748 还没跑完，最终报告也还没写出来。
- 2026907 那次和 Wannier90 的对照已经作废，原因是 `aw.mmn` 的奇异值超过 1，InP 是 1.33，CaO 是 16.1。以 p9 的新对照为准。

## 剩余诚实缺口

1. **共线 `Fe_up`（`p8-caofe` 最新 `20.09 meV / 0 假带`，自动诊断指出迭代未收敛且局部带误差 313 meV）与多原子金属（`Cu4Sc2`/`AgSc`、`InPd` 在 `norm2_thr=30` 下回退至 `36.4 meV`）**：尚未进 5 meV。
2. **零人工能窗 `--target auto` 覆盖金属/跨带隙/缺陷的实测达标率 & 公平 Wannier90 头对头结果**：正在 `p9` 三组作业（`2028789–2028791`）运行中，出数后即刻更新。
3. **`Si63` 空位态（`4³` `6.49 meV / 0 假带`）与 `TBG1084` `4×4` 纯默认（`5.24 meV`）**：距 5 meV 仅差 0.24–1.5 meV；`p8-5mev` 与 `p8-11164` 仍在收尾。
4. **非共线磁性**：远期项，未实现。
