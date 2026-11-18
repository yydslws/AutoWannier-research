# `align_to_reference_gauge`：对齐到参考规范（跨构型）

默认关闭。旧名 `gauge_transport` 仍可用，会打印弃用提示。

多个构型（比如应变序列）共用一个预先固定的参考结构。目标结构优化完后，用参考与目标之间的物理交叉 AO 重叠做极分解，把规范对齐到参考，便于跨构型比较。

- 配置：`"methods": {"align_to_reference_gauge": true}`，`reference_ao_path`（参考的 `W_AO`，形状 AO×Wannier×k）、`cross_overlap_path`（`cross_overlap`，形状 AO_ref×AO_target×k）。
- 实现：`reference_transport.jl`、`methods/reference_io.jl`。不做遍历式传输；输出的 Ω 和梯度按对齐后的规范评价。
- **证据：有潜力，没有与修正基线直接对照**（只有早期构型集上的结果）。
