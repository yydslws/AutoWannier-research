# `column_select_by_spread`：按初始展宽选 SCDM 列

默认关闭。旧名 `c2` 仍可用，会打印弃用提示。

SCDM 需要从原子轨道里选出 num_wann 列作初猜。默认规则（`min_eig`）选全 BZ 加权列 Gram 最小本征值最大的列集合。本开关改为：在候选列集合中，按最小本征值排序取前 5 个，要求初始最小对角重叠 ≥ 0.1，再选**初始展宽 Ω 最小**的那个。

- 配置：`"methods": {"column_select_by_spread": true}`。归一化后内部写成 `selection_rule = "c2"`。
- 实现：`selection_rules.jl`、`jobs/job_find_valid_anchors.jl`、`jobs/job_anchor.jl`。只用于孤立能带；`find_valid_anchors` 必须先跑。
- **证据：有潜力，但没有与修正基线直接对照；独立难例不够。** 见 [experiments/column-selection](../experiments/capacity-selection/)。
