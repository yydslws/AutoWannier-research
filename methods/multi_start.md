# `multi_start`：多初值

默认关闭。旧名 `multistart` 仍可用，会打印弃用提示。

用原始规范加 3 个固定种子的随机酉规范作为 4 个起点分别优化，在达到梯度阈值的起点中选 Ω 最小的；没有起点收敛时返回 Ω 最小的有限终点，并在报告里标 `selected_unconverged: true`。

- 配置：`"methods": {"multi_start": true}`，可选 `init_gauge_seeds`、`mlwf_backend`。归一化后内部写成 `init_gauge = "multistart"`。
- 实现：`mlwf_backend.jl`、`jobs/job_mlwf.jl`、`jobs/job_disentangle.jl`。
- **证据：无收益。** 等总 CPU 下 4/5 材料不变，唯一的改进（MoTe2-SOC）在正式入口下不能复现。不推荐用于改进 SOC。见 [experiments/multistart](../experiments/multistart/)。
