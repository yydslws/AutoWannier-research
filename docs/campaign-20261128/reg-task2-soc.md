# 任务 ② 方案登记：非磁 SOC 支持（旋量 SCDM、偶数防切裂冻结窗与 Kramers 审计）

- **任务编号**：`task2-soc`
- **分支与基线**：`feat/soc-support`（基于 `feat/cli-final-policy @ b70ed43`）
- **数据输出目录**：`/home/public/dftcourse3/liwensheng/autowannier-data/campaign-20261128/task2-soc/`
- **设计依据**：`docs/campaign-20261128/DESIGN-TASK2-SOC.md`
- **登记日期**：2026-11-28
- **数据红线**：`development_only = true`，仅使用新种子离网格开发点，严禁读取任何 `holdout/` 路径或使用留出种子 `2026112619007319`。

## 改动清单
1. `workflow/targets.py`、`workflow/prepare.py`、`workflow/selection.py`：支持 `ao.spinful == True`，实现 per-atom `[up, down]` 旋量索引映射、成对 `column_pool`、旋量 Löwdin 投影度、偶数 `EXTRAS_SOC = (0, 2, 4, 8, 12)` 与简并团保护的偶数冻结窗容量计算。
2. `scdm_entanglement.jl`、`jobs/job_scdm_entanglement.jl`：放开 spinful 限制，实现块列主元成对选列 `paired_qr`（及 `spin_avg_lift` 备选）、接线 `spinor_rules.degeneracy_groups`（`soc_degeneracy_tol_eV = 0.005`）的偶数防切裂冻结窗、辛酉（TRS 保持）随机初猜及 TRIM 点 Kramers 劈裂在线审计。
3. `tests/release/soc_scdm.jl`、`tests/release/runtests.jl`：新增旋量成对选列、偶数冻结窗、复数 $H(R)$ 虚部保持与 TRIM Kramers 简并单元测试。

## 锁定验收标准
- `MoTe2_soc` 开发集全目标 RMS **≤ 0.15 meV**；
- 另补 1 个强 SOC、有纠缠二维材料（OpenMX 现场跑 SOC）开发集全目标 RMS **< 1.0 meV**；
- 全部 TRIM 点 Kramers 劈裂 **< 0.1 meV**；
- 原有全部 Python/Julia 测试及新增 SOC 单测全过。

> **TRS 约束范围修正（2026-11-29 审计）**：SOC 分支在随机初猜阶段采用辛酉矩阵 $R \in \mathrm{Sp}(n_w/2)$，但随后的 MLWF 迭代仍在普通幺正流形 $U(n_w)$ 上进行（非辛流形约束）。因此不能仅凭成对初猜声称全流程严格保持 TRS；实测显示强 SOC 体系 `1-QL Bi2Se3` 即使在网内 TRIM 点 Kramers 劈裂仅 $7.33\times 10^{-8}\,\mathrm{meV}$，离网格 $(k,-k)$ 插值仍可出现 $0.44\,\mathrm{meV}$（最优种子）至 $43.6\,\mathrm{meV}$（劣局部极小）的 TRS 破缺。现已在 `disentangle-report.json`、`workflow/run.py` 与 `tools/final/evaluate.py` 中强制显式记录 `trs_optimization_constrained: false` 及离网格 $(k,-k)$ 最大本征值差 `trs_k_minus_k_offgrid_max_diff_meV`。
