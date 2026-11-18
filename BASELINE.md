# baseline/fixed：修正版代码（默认基线）

本分支的代码 = 原作者代码 `1278e092` + 五处数值修正（`decf7dc` 及之前五个提交）+ Gram 稳定修正（`5c776489`）。与原版的全部差异：`git diff 1278e092 5c776489`。当前开发在 `main` 分支；全关入口默认运行的就是这份代码。

- 五处数值修正：k 点相位去掉多余的 2π；中点重叠对称化；spread 梯度两端都求导；偶数网格 Nyquist 端点权重；double-erfc 窗口边界。SCDM 选列和 MLWF 算法不变。
- Gram 稳定修正：`Ksi'Ksi` 最小本征值 < 1e-10 时用 SVD 极分解构造初始 U（旧称 B1.2）。13 组回归逐位不变，hBN 初值酉性误差 1e44 → 5e-12。

原版与修正版的配对比较（详见 main 的 [experiments/original-vs-fixed](https://github.com/yydslws/AutoWannier-research/tree/main/experiments/original-vs-fixed)）：

| MoTe2 SOC14，16²，论文锚点，MLWF | 严格 RMS / max（meV） | 梯度收敛 |
|---|---:|---|
| 原版，强制收敛 | 1.550 / 14.18 | 否 |
| 修正版，强制收敛 | 0.110 / 1.49 | 是 |

非 SOC MoTe2（[-7, 0] eV）：路径 RMS 3.099 → 1.283 meV。

待认证：本征值/本征向量配对修正（见 main 的 [experiments/fixed-baseline-certification](https://github.com/yydslws/AutoWannier-research/tree/main/experiments/fixed-baseline-certification)），通过后作为新提交加到本分支。
