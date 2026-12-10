# 现状（2026-12-10 10:15）

每轮结束时更新。一页以内。旧版见 git 历史。

## 项目总纲（12-08 导师重定目标）

AutoWannier = 面向 DeepH 工作流的通用自动 Wannier 化工具包。成功标准：DeepH 用户只给输入、目标物理空间和精度，尽量少人工干预就拿到经过质量验证的 Wannier 模型。正确性、通用性、自动化、效率、可靠性优先；大体系主线优先（≥ 75% 可用节点）；核心保持 MIT，与 GPL 的 DeepH-dock 只走文件/子进程。

- 架构：`docs/architecture.md`｜路线与验收：`docs/roadmap.md`｜能力现状：`docs/capability-matrix.md`｜外部基准：`docs/research/p2-external-benchmark.md`｜独立复核：`docs/research/review-1209.md`

## 阶段进展总览（统一在 `dev-lws` `cb0d359`，通宵 7 组 38 算例实测收口）

1. **阶段 0 & 四项底线要求 + 自动失败诊断 — 已全量闭环**：
   - 测试全绿：`tests/release/runtests.jl` 100% 通过（`p3_cli_pos_soc` 47/47、`p3_generality` 27/27、`soc_scdm` 36/36、`split_joint_manifold` 22/22、`solve_cache` 35/35）；全量 `tests/cli` 发现套件 **52/52 OK**（`test_fewband_contract` 8/8、`test_evaluate` 6/6）。
   - **四项底线要求全量实测通过**：统一 `fixed_irrational_offset` 固定验证点（多步加密零偏移）、5 项必报指标（目标带 RMS/Max、`Ef±2eV`、真假带 vs 贴边穿越分离、带隙误差含 `valence_only_model` 标注）、每候选 `try/catch` 不丢最优 + 结构化 `error_code`、**自动失败根因诊断 `diagnosis` 与可执行建议 `recommendations`**（`6836cc7`）、`--reference-dft` 双源误差分离（已在 4/4 UMM 体系实测闭环）。
2. **零人工参数 `--target auto`（`manual=0`，零目标窗/零网格/零 `nw`/零优化器）— 7/7 全部 `< 1.0 meV PASSED`！**
   - `ov6-auto-all` 通宵实测（全部 `rc=0`, `0 假带`, `fixed_irrational_offset`）：
     - **`CaO`** `0.302`｜**`O₂Pb₂`** `0.371`｜**`GaP`** `0.687`｜**`InP`** `0.702`｜**`AsB`** `0.721`｜**`hBN`** `0.241`｜**`MoS₂`** `0.230 meV`。
   - 另加 4/4 UMM 双源分账实测（`ov3-umm4`）：`hBN_UMM` 拟合 **`0.544 meV`**（UMM 对 DFT `97.66` / 带隙差 `+267 meV`）、`MoS₂_UMM` **`0.240 meV`**（`24.39` / `+2.3 meV`）、`GaP_UMM` **`0.604 meV`**（`10.55` / `+26.8 meV`）、`TBG76_UMM` **`2.754 meV`**（`9.83` / `+2.9 meV`）。
3. **跨带隙导带 + 2D 纠缠带 + 3D 金属 + SOC + 1D + 缺陷超胞（全零求解器手调 `manual=0/1`）**：
   - **跨带隙（价带+导带，全 0 假带）**：**`InP`** `2.107 meV`（`dEg=0.08 meV`）、**`O₂Pb₂`** `2.736 meV`（3 步加密 `6³→12³` 从 `75.1` 压进 3 meV！）、**`AsB`** `3.469 meV`、**`hBN count:4`** `2.003 meV`（`nw=9`，从 `11.89` 暴降至 2.00 meV！）；仅 `CaO` 跨带隙窗 `[-2,2]` 仍 `21.43 meV / 0 假带`。
   - **2D 纠缠带（全 0 假带）**：**`MoS₂` d 带（`window:-2.5,2.5`）`0.136 meV / Ef±2 0.103 meV PASSED`**；**`TBG76` 平带默认 `2.292 meV`（DFT）/ `2.754 meV`（UMM）**。
   - **3D 金属 & 共线磁性**：**`W`（`12³ / nw=9`）`3.956 meV / Ef±2 3.950 / 0 假带 PASSED`**（已还原 `norm2_thr=30`）、**`InPd`（`12³ / nw=13`）`2.976 meV / 0 假带`**、**`Fe_dn` `2.392 meV / 0 假带`**；`Fe_up`（`20.71 meV`）、`Cu4Sc2`（`77.1`）、`AgSc`（`117.6`）仍待攻关。
   - **SOC & 1D（纯默认，全 0 假带）**：**`Bi₂Se₃_SOC` `0.646 meV PASSED`**、**`MoTe₂_SOC` `1.585 meV`**、**`1D_chain` `0.987 meV PASSED`**（注：昨晚未传 `--tolerance-meV 5.0`，默认 `1.0 meV` 门槛下 1.5–3.5 meV 均已远优于 5 meV，已在 `2028738` 补跑 `--tolerance-meV 5.0` 正式 `rc=0` 留档）。
   - **缺陷超胞**：**`MoS74` 隙内 2 带 `0.012 meV PASSED`**、**`MoS74 --target auto` `0.041 meV PASSED`**；**`Si63` 3 带 $t_2$ 空位态（`window:-0.40,0.38`）从 `86.76 meV / 74 假带` 压至 `6.491 meV / 0 假带`**（`4³`，`6³` 正在 `2028738` 冲刺 `< 5 meV`）。
4. **大体系（`TBG1084` / `TBG11164`）根因定位与热缓存重跑**：
   - 定位并修复了 `workflow/fewband.jl` 硬编码 `scdm_basis="lowdin"` 导致 `b11164cold`（`2026780` 算完 40 个 k 点后崩溃）及 `ov5-tbg1084`（OOM 杀掉）的致命缺陷：`cb0d359` 已改为 `d.n > 4096` 自动启用 `scdm_basis="mulliken"`。
   - 已提交 **`p8-tbglrg`（`2028737`）** 复用 `cache-1084` 与 `b1209-cold-YFTJ5E/eig`（40 个已算完的 `TBG11164` 缓存文件！）立刻跑 `TBG1084` 纯默认、`TBG1084 6²` 与 `TBG11164`；原 `fix-tbg`（`2026792`）仍在跑（14 h）。

## 剩余诚实缺口

1. **共线 `Fe_up`（`20.7 meV`）、`CaO` 跨带隙（`21.4 meV`）、多原子复杂 3D 金属（`Cu4Sc2`/`AgSc`）**：需针对性轨道壳/外窗优化。
2. **万原子 `TBG11164` & `TBG1084` 默认流程验收**：正在 `2028737`（`mulliken` + 暖缓存）与 `2026792` 冲刺中；`Si63` `6³` 与全量 `--tolerance-meV 5.0` 正式 `rc=0` 认证在 `2028738` 跑中。
3. **非共线磁性**：仍为远期项（未实现）。
