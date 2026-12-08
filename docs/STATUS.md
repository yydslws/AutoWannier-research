# 现状（2026-12-08 21:35）

每轮结束时更新。一页以内。旧版见 git 历史。

## 项目总纲（12-08 导师重定目标）

AutoWannier = 面向 DeepH 工作流的通用自动 Wannier 化工具包。成功标准：DeepH 用户只给输入、目标物理空间和精度，尽量少人工干预就拿到经过质量验证的 Wannier 模型。正确性、通用性、自动化、效率、可靠性优先；大体系主线优先（≥ 75% 可用节点）；核心保持 MIT，与 GPL 的 DeepH-dock 只走文件/子进程。

- 架构：`docs/architecture.md`｜路线与验收：`docs/roadmap.md`｜能力现状：`docs/capability-matrix.md`｜外部调研：`docs/research/prior-art-and-reuse.md`

## 本轮已验证闭环（统一在 `dev-lws`）

1. **代码链统一**：PR #1（`claude/fewband-acceptance-cache`）与 `feat/cache-reuse-trs` 已合并到 `dev-lws`（基线 `5a1e62e`），`w003:~/liwensheng/AutoWannier` 同步更新；全套 Julia 释放测试（`tests/release/runtests.jl`，含 `soc_scdm.jl` 36/36、`split_joint_manifold` 22/22、缓存 34/34、`input_validate` 7/7、`fewband` 44/44）与 Python CLI 契约测试（`tests/cli/test_fewband_contract.py` 8/8）全部通过（`soc_scdm.jl:76` 在 w003 未复现失败）。
2. **缓存与对称性复用**：`jobs/eigen_cache.jl` 支持双版本旧缓存目录自动复用、`k↔-k` 实空间 TRS 折叠（省 2× 求解）、严格内含超集切片、惯性计数缓存（`cached_inertia`）、共线自旋通道隔离与解耦邻点缓存（`nbr-v2`）；TBG1084 全复用重跑验证谱耗时从 2862.6 s 降至 2.74 s（32/32 命中）。
3. **少带精度与 0 假带突破（`SplitJointManifold`）**：`subspace_opt.jl` 将未冻结空间拆分为价/导双 Grassmann 流形 $Q_k = Q_{v,k} \oplus Q_{c,k}$ 并加 50 步 `standard`-spread 暖启动与 `allow_f_increases=true`，从结构上消除跨带隙假带。
   - **TBG1084（1,084 原子，14,092 AO，4×4 独立 16 点，DeepH `H_pred`）**：`nw=40` 严格收敛（`g=9.5e-7`）至 **2.21 meV / 0 假带**；`nw=48` 严格收敛（`g=7.9e-7`）至 **2.18 meV（Max 4.63 meV）/ 0 假带**（旧版 29.44 meV / 20 假带），`_hr.dat` 往返误差 `1.42e-14 eV`，耗时 580.6 s，峰值 7.33 GiB。
4. **阶段 0 工程闭环**：
   - 输入校验与维度识别（`workflow/input_validate.jl`：厄米性、`S(Gamma)` 正定性、1D/2D/3D 自动检测）、DeepH v1 兼容增强（spinful 两种 overlap 惯例、`fermi_energy_eV` 别名、`split_hkb` 显式报错）、非对称能量窗 `target_window_eV = [emin, emax]`、后端自动分层（`n ≤ 512` 走 `dense_interior`，`n > 512` 走 `sparse_interior`）、`wannier90_centres.xyz` 输出、`_hr.dat` 往返自检、结构化 `error_code`、`w90_bridge.jl` 的 $\Omega_D$ 差异根因注释（2D `Wannier.get_bvectors` 附加面外 $\pm b_z$ 壳层）。
   - **Stage 0 端到端回归门禁（`workflow/regression_stage0.py`）3/3 全绿（退出码 0）**：
     - hBN（`dense_interior`，16×16，`nw=4` 孤立 4 价带）：**0.197 meV**（Max 0.854 meV），0 假带，往返 `5.40e-13 eV`；
     - MoS₂（`dense_interior`，12×12，`nw=11` d+p 流形）：**0.443 meV**（Max 4.138 meV），0 假带，往返 `1.19e-13 eV`；
     - TBG76（`sparse_interior`，6×6，`nw=40` 4 平带）：**3.804 meV**（Max 9.315 meV），0 假带，往返 `1.24e-14 eV`。
   - 跨尺度汇总脚本 `tools/report_scaling.py` 已落地（覆盖 TBG76 → TBG148 → TBG1084 → TBG3676 → TBG11164）。

## 万原子主线（TBG11164，11,164 原子，145,132 AO）实时进度

- **缓存已达 30/32**：5 个 24 线程 TRS 最小分片作业（`2026252`–`2026256`）全部退出码 0 完成，实测单 k 点仅 **24.5–28.1 分钟**（较旧 C0 的 3.3 h 提速 ~7×）。`cache_check.jl` 核实：**验证集 16/16 已全齐（8 exact + 8 TRS）**，训练集 14/16，仅剩最后 1 对共轭点 `[0.25, 0.75, 0]` / `[0.75, 0.25, 0]`。
- **在跑作业（21:24 核）**：
  - `2026273.w003`（`m11164-last`，R）：补算最后 1 点 `[0.25, 0.75, 0]`（消除 30/32 → 32/32 最后缺口，预计 ~25 min）；
  - `2026274.w003`（`aw11164-mod`，H，`depend=afterok:2026273`）：32/32 齐后自动运行统一 `./autowannier` 生成 11,164 原子少带模型（`target_halfwidth_eV=0.035`，`split_joint_manifold`，`nw ∈ [16, 24, 32]`）；
  - `2026101.w003`（`k11164-6`，R，旧参数脚本在跑）与僵尸 `2024843.w003`（node44，待管理员清）。

## 仍有效的导师规定

- 小材料批量对照暂停；≥ 75% 可用节点给大体系主线；提交作业注明消除的障碍；只报核实数字。
- 少带评价口径：目标带 RMS/最大误差、带宽与能隙误差、$\Delta E_{	ext{DeepH}}$ 与 $\Delta E_{	ext{Wannier}}$ 分开、耗时、峰值内存、降维比、人工参数个数、假带数。
