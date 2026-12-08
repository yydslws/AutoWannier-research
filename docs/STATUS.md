# 现状（2026-12-09 01:30）

每轮结束时更新。一页以内。旧版见 git 历史。

## 项目总纲（12-08 导师重定目标）

AutoWannier = 面向 DeepH 工作流的通用自动 Wannier 化工具包。成功标准：DeepH 用户只给输入、目标物理空间和精度，尽量少人工干预就拿到经过质量验证的 Wannier 模型。正确性、通用性、自动化、效率、可靠性优先；大体系主线优先（≥ 75% 可用节点）；核心保持 MIT，与 GPL 的 DeepH-dock 只走文件/子进程。

- 架构：`docs/architecture.md`｜路线与验收：`docs/roadmap.md`｜能力现状：`docs/capability-matrix.md`｜外部调研：`docs/research/prior-art-and-reuse.md`

## 本轮已验证闭环（统一在 `dev-lws`）

1. **代码链统一与测试全绿**：PR #1 与 `feat/cache-reuse-trs` 合并到 `dev-lws`；`tests/release/runtests.jl` 全部通过（含 `soc_scdm.jl` 36/36、`split_joint_manifold` 22/22、缓存 35/35、`input_validate` 7/7、`fewband` 44/44），`tests/cli/test_fewband_contract.py` **8/8 通过**，`workflow/regression_stage0.py` **3/3 通过（退出码 0）**：
   - hBN（`dense_interior`，16×16，`nw=4` 孤立 4 价带）：**0.197 meV**（Max 0.854 meV），0 假带，往返 `5.40e-13 eV`；
   - MoS₂（`dense_interior`，12×12，`nw=11` d+p 流形）：**0.443 meV**（Max 4.138 meV），0 假带，往返 `1.19e-13 eV`；
   - TBG76（`sparse_interior`，6×6，`nw=40` 4 平带）：**3.804 meV**（Max 9.315 meV），0 假带，往返 `1.24e-14 eV`。
2. **阶段 0 工程与大体系性能突破**：
   - 输入校验与维度识别（`workflow/input_validate.jl`）、非对称能窗 `target_window_eV`、后端自动分层、`wannier90_centres.xyz`、`_hr.dat` 往返自检、结构化 `error_code`、DeepH v1 兼容增强、跨尺度汇总 `tools/report_scaling.py`。
   - **大体系瓶颈专项优化**：TRS 规范代表点读取防漂移（`jobs/eigen_cache.jl`）、`kmesh.jl` 零稀疏装配原位 `mul!` + 精确互易性砍半（最大差 `9.06e-15`，消除 40 min 邻点瓶颈）、`jobs/near_fermi.jl` 对 `n > 4096` 启用 `LazyBlochS`（消除 ~45 GB 常驻 `S[ik]` 内存）。
3. **千原子闭环（TBG1084，1,084 原子，14,092 AO，DeepH `H_pred`，4×4 独立 16 点）**：
   - `SplitJointManifold` `nw=48`（降维 **293.6×**）严格收敛（`g=7.9e-7`）：**RMS 2.18 meV**（Max 4.63 meV）、**0 假带**、往返 `1.42e-14 eV`、耗时 580.6 s、峰值 7.33 GiB（旧版 29.44 meV / 20 假带）。
4. **万原子端到端首模型闭环（TBG11164，11,164 原子，145,132 AO，DeepH `H_pred` 18 Å halo，4×4 独立 16 点）**：
   - 24 线程分片 + TRS 折叠将单 k 点求解从旧 C0 的 3.3 h 压至 **24.5–28.1 min**（~7× 提速），32/32 缓存全齐。
   - 统一 `./autowannier`（`target_window_eV=[8.2881, 8.3132]`，4 平带 64/64 目标态全匹配，`split_joint_manifold + lbfgs`）全量完成，三档均 **0 假带**、`_hr.dat` 往返 `1.60e-14 eV`：
     - **`nw=24`（最佳，降维 6,047×）**：严格收敛（`g=9.20e-7`，优化仅 64.8 s），**RMS = 3.565 meV**（Max 16.90 meV），**0 假带**，带宽 24.89 vs 参考 18.82 meV（+6.07 meV），$\Omega = 25{,}408\,\text{\AA}^2$（$\xi \approx 32.5\,\text{\AA} = 0.25\,a$），峰值 64.2 GiB（优化前旧代码）；其中 **14/16 验证点已达 1.688 meV**（BZ 内部 0.39–1.20 meV），仅紧贴 $\Gamma$ 处 0.009 meV 触碰尖点的 1 对共轭点 `[0.875, 0.125]`/`[0.125, 0.875]` 偏高（8.99 meV），证实现有 `4×4` 网格在 $\Gamma$ 尖点采样偏稀（升至 `6×6` 可解）。
     - `nw=32`（4,535×）：严格收敛（`g=9.21e-7`，54.7 s），RMS 5.326 meV，0 假带；`nw=40`（3,628×）：RMS 4.580 meV，0 假带。

## 当前队列与下一步

- PBS 队列无自建在跑作业（仅余僵尸 `2024843.w003` 待管理员清）。
- 下一步可选主线：① TBG11164 升 `6×6` 网格（19 个独立 TRS 点，验证 $\Gamma$ 尖点压进 `< 1.8 meV`）与单精度 Pardiso + 双精度精化数值加速；② 阶段 2（强 SOC / 磁性 / 三维真实数据验证 + WannierBerri 外部读回）。
