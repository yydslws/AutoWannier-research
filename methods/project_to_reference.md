# `project_to_reference`：投影到参考子空间（跨构型）

默认关闭。旧名 `reference_subspace` 仍可用，会打印弃用提示。

跨构型时，先把目标结构的能带投影到参考结构的 Wannier 子空间（P1），再做 50 步 SMV 和参考对齐；之后**不做** MLWF。

- 配置：`"methods": {"project_to_reference": true}`，需要 `reference_ao_path`、`cross_overlap_path`、`target_orbitals`、`num_wann`。开启后走 `disentangle`，`use_MLWF` 被置为 false。
- 实现：`reference_transport.jl` 的 p1、`jobs/job_disentangle.jl`。保存冻结投影残差和 SMV 残差。
- **证据：有潜力，没有与修正基线直接对照**（早期 round12 构型集上线性误差有改善）。
