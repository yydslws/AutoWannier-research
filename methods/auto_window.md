# `auto_window`：自动选窗（纠缠能带）

默认关闭。旧名 `smv_window_search` 仍可用，会打印弃用提示。

纠缠能带做 SMV 解纠缠之前，自动确定外窗和冻结窗：在正式 k 网格上随机搜索若干组窗口（默认 40 组），只用训练 k 点上的误差选窗，然后 SMV + MLWF。

- 配置：`"methods": {"auto_window": true}`，并给出 `target_orbitals`、`num_wann`、`semicore_min_bands`。可选 `window_search` = `"random"`（默认）或 `"de"`（差分进化）、`window_search_evaluations`、`window_search_seed`。
- 实现：`disentangle.jl`、`window_search.jl`、`jobs/job_disentangle.jl`。
- 开启后 `run` 只执行 `disentangle` 一步。`target_orbitals` 要按体系核实，不能套用孤立带的定义。
- **证据：有效。** 5 个材料 Ef ± 2 eV 误差 150–3700 → 0.18–3.7 meV，等预算对照通过。见 [experiments/window-search](../experiments/window-search/)。
