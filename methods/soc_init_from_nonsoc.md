# `soc_init_from_nonsoc`：用非 SOC 模型作 SOC 初猜

默认关闭。旧名 `spin_double` 仍可用，会打印弃用提示。

把同一结构、同一网格上已经收敛的非 SOC Wannier 规范按原子逐个自旋加倍，作为 SOC 计算的 MLWF 初猜。

- 配置：`"methods": {"soc_init_from_nonsoc": true}`，`mlwf_initial_ao_path` 指向非 SOC 模型的 `W_AO.h5`。
- 实现：`spinor_rules.jl`、`jobs/job_mlwf.jl`。会检查来源已收敛、AO 基组相同、网格相同、带数正好加倍；不假设一般 k 点上的 Kramers 简并。
- **证据：未测。** 消融里非 SOC 来源没有收敛，从未得到合法的评价。
