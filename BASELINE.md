# reference/original：原版参照

原版仅作参照；唯一基线是 `fixed`。本分支的代码就是原作者的提交 `1278e092`，一行未改。当前开发在 `main` 分支。

用这份代码复现论文数字的结果（详见 main 的 [experiments/reproduction](https://github.com/yydslws/AutoWannier-research/tree/main/experiments/reproduction)）：

| 体系 | 量 | 论文 | 复现 |
|---|---|---:|---:|
| MoTe2 非 SOC | 最佳锚点 + MLWF 路径 RMS | 3.099 meV | 3.0987 meV |
| MoTe2 SOC 16² | 论文锚点 (1/12, 2/12, 0) + SCDM η | 3.92 meV | 3.917687 meV |
| MoTe2 SOC 16² | 论文锚点 + MLWF η | 1.26 meV | 1.256970 meV |
| MoTe2 SOC 16² | Γ 锚点 + MLWF η | 18.2 meV | 18.201752 meV |

注意：SOC 必须用论文锚点；论文的 1.26 meV 是函数值提前停止的结果（梯度 0.0102，未收敛）。

修正版代码在 `baseline/fixed` 分支。
