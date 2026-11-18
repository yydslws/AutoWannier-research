# baseline/fixed：修正版代码（默认基线）

本分支的代码 = 原作者代码 `1278e092` + 五处数值修正（`decf7dc` 及之前五个提交）+ Gram 稳定修正（`5c776489`）+ 本征配对修正（本提交）。与原版的全部差异：`git diff 1278e092 baseline/fixed`。当前开发在 `main` 分支；全关入口默认运行的就是这份代码。

- 五处数值修正：k 点相位去掉多余的 2π；中点重叠对称化；spread 梯度两端都求导；偶数网格 Nyquist 端点权重；double-erfc 窗口边界。SCDM 选列和 MLWF 算法不变。
- Gram 稳定修正：`Ksi'Ksi` 最小本征值 < 1e-10 时用 SVD 极分解构造初始 U（旧称 B1.2）。13 组回归逐位不变，hBN 初值酉性误差 1e44 → 5e-12。

以下是本征配对修正前的历史结果（修正版固定为 `5c776489`，不能当作新版 fixed 的结果）。原版与修正版的配对比较（详见 main 的 [experiments/original-vs-fixed](https://github.com/yydslws/AutoWannier-research/tree/main/experiments/original-vs-fixed)）：

| MoTe2 SOC14，16²，论文锚点，MLWF | 严格 RMS / max（meV） | 梯度收敛 |
|---|---:|---|
| 原版，强制收敛 | 1.550 / 14.18 | 否 |
| 修正版，强制收敛 | 0.110 / 1.49 | 是 |

非 SOC MoTe2（[-7, 0] eV）：路径 RMS 3.099 → 1.283 meV。

本征配对修正：仅修改 `jobs/job_anchor.jl` 和 `jobs/job_diag_all_k.jl`，按能量排序并用对称 S 正交化因子保持能量与向量列的配对。2026-11-18 完成 13 组严格等步数认证，用户明确决定并入；本提交保留之前所有历史。认证结果并非一致改善：13/13 H/S/U 均非逐位相同，SOC16 最佳锚点 500 步的 Ef ± 2 RMS 从 8.8223 升至 10.4133 meV。完整结果见 main 的 [experiments/fixed-baseline-certification](https://github.com/yydslws/AutoWannier-research/tree/main/experiments/fixed-baseline-certification)。未修改 MLWF 的默认迭代数、阈值或时间设置。
