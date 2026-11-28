# 任务 ③ 方案登记：冻结硬约束子空间优化（Phase A 轻量对照 + Phase B 完整版）

- **任务编号**：`task3-subspace`
- **分支与基线**：`feat/subspace-opt`（基于 `feat/cli-final-policy @ b70ed43`）
- **数据输出目录**：`/home/public/dftcourse3/liwensheng/autowannier-data/campaign-20261128/task3-subspace/`
- **登记日期**：2026-11-28
- **数据红线**：`development_only = true`，全程仅在 26 材料 224 开发集上消融与回归，严禁读取任何 `holdout/` 路径。

## 改动清单
1. `subspace_opt.jl`：实现冻结态机器精度不变参数化 $U(k) = [F_k, E_{\mathcal{U},k} Q_k] W_k$、Phase A 轻量对照（`damped_smv`：带 $W_0$ 尺度归一化阻尼 SMV + 目标保真 $\lambda$ + 近端锚定 $\mu_{\text{prox}}$）与 Phase B 完整版（`joint_manifold`：复用 `SpreadWorkspace` 在 $\prod_k (\mathrm{St}(n_u(k), n_r(k)) \times U(n_w))$ 上联合最小化 $\Omega_{\log} + \lambda \mathcal{L}_{\text{ut}} + \mu_{\text{prox}} \mathcal{L}_{\text{prox}}$）。
2. `jobs/job_scdm_entanglement.jl`、`workflow/solver.jl`、`sparse_calc_scdm_frozen_band.jl`：按 `subspace_opt_mode`（默认 `"none"` 保持逐位兼容）接入 Phase A / Phase B，写入完整审计字段。
3. `tests/release/subspace_opt.jl`、`tests/release/runtests.jl`：中心有限差分梯度（`< 1e-7`）、冻结不变性（`< 1e-12`）、正交性（`< 1e-12`）、近端退化极限与单调性单测。

## 实验规程与锁定验收标准
- **Pilot（10 材料：8 高误差 + MoTe2/ZrS2 哨兵）**：对比 Phase A（$\lambda \in \{2, 5, 10\} \times \mu_{\text{prox}} \in \{0.1, 0.5\}$）与 Phase B（取最优 2 组超参）。
- **全 26 材料开发集回归**：锁定胜出模式与**唯一一套全局超参数**，一次性跑全 26 材料开发集（禁止看到 26 材料后再调超参）。
- **定量验收门槛**：
  1. 8 个高误差材料至少 **4/8** 开发全目标 RMS 下降 **≥ 30%** 或降至 **< 1.0 meV**；
  2. **BP、GaTe 的 `Ef±2` 开发 RMS 不比旧基线差**（BP ≤ 2.893 meV，GaTe ≤ 1.018 meV）；
  3. 其余 18 个材料增幅 $\le \max(+0.05\text{ meV}, +5\%)$；
  4. 全部 26 材料用同一套超参数；约束误差全部 `< 1e-8`。
