# 纠缠能带的自动选窗（`auto_window`）

**结论：可选方法里唯一有强信号的一项。** 五个材料、三个随机种子，Ef ± 2 eV 内的能带误差降低两到三个数量级。

## 问题

纠缠能带用 SMV 解纠缠时，默认窗口和自动搜索的窗口相比误差差多少？窗口应该在粗网格还是正式网格上搜索？

## 设置

- 对照：修正版 + SMV + 默认窗口规则（报告里叫 B2），对比修正版 + SMV + 在正式 k 网格上随机搜索 6 个窗口候选、按训练点误差选窗。
- 材料：MoTe2、MoS2、SnSe2、ZrS2、GaS（非 SOC，纠缠能带）。
- 三个随机种子，报中位数 [min, max]；失败种子不删。

## 结果（Ef ± 2 eV RMS，单位 meV）

| 材料 | 默认窗口 | 自动选窗（中位数 [min, max]） |
|---|---:|---:|
| MoTe2 | 153.7 | 1.24 [1.22, 1.25] |
| MoS2 | 983.1 | 0.249 [0.248, 0.463] |
| SnSe2 | 2516 | 0.209 [0.202, 55.8] |
| ZrS2 | 1506 | 0.176 [0.118, 0.577] |
| GaS | 3673 | 3.70 [3.50, 35.1] |

- 等预算复核：把默认窗口的优化预算放大到 5 倍，误差仍在 150–2500 meV。改进来自窗口，不是来自更多的优化时间。
- 正式网格：MoS2 固定 40 个窗口候选，4×4 粗网格上排第一的窗口在 12×12 正式网格上只排第 21（测试 η₂ 约 16.8 对 0.14）。粗网格选窗已从代码中删除。

## 信号强度和注意事项

- **强**：效应量两到三个数量级，五个材料、三个种子方向一致，通过等预算对照。
- 原消融报告的二元判定写的是"无独立贡献"，原因是那套判据把"没有达到梯度收敛"直接算作失败；自动选窗的大部分运行是函数值停止，梯度没有收敛。误差上的改进是实打实的，但**收敛性要单独说明**。
- **只针对 Ef ± 2 eV。** 全目标带误差在 ZrS2（约 635 meV）、GaS（约 1142 meV）上仍然很大，SnSe2 约 12 meV。远离费米面的能带没有修好。
- SnSe2 和 GaS 的最差种子到 55.8 和 35.1 meV，对随机种子有一定敏感性。

## 重跑

状态：配置待补（`configs/`）。

每个材料两份配置：`<材料>-default.json`（全关 + `calc_job: "disentangle"` 的默认窗口对照，需要按旧消融的做法构造）和 `<材料>-auto.json`（`"methods": {"auto_window": true}`），种子 202611111/2/3。`target_orbitals`、`num_wann`、`semicore_min_bands`、窗口搜索预算（6 个候选）从旧仓库 `exp/ablation` 的 `experiments/ablation/plan.json`（任务 2）提取；各材料输入位置见 `docs/data-locations.json`。期望值见上表（Ef ± 2 eV RMS）。

## 证据位置

- 旧仓库 [`exp/ablation@b3b1ef9`](https://github.com/yydslws/AutoWannier-lws/tree/b3b1ef9a4c35fbbfb27afd6b9c7a6dcbf9838135/experiments/ablation)（`RESULTS.md` 任务 2、`EQUAL_BUDGET.md`、完整 `results.json`）
- 粗网格对照：旧仓库 `release/structured@8477552` 的 `results/final-coarse-inventory.json`
