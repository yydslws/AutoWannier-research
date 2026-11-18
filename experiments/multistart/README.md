# 多初值（`multi_start`）

版本说明（2026-11-18）：本页 fixed 结果使用本征配对修正前的 `5c776489`，未用新版 `78fe95f` 重跑。历史源码可用 `baselines/materialize.py fixed-pre-eigpair DEST` 导出。

**结论：没有收益，属于负面结论。** 唯一的正面结果（MoTe2-SOC）在正式入口下不能复现。保留为可选功能，默认关闭，不推荐用来改进 SOC。

## 问题

总 CPU 预算相同时，"原始规范 + 三个随机种子"四个起点取最优，能否比单起点得到更好的模型？

## 设置

- 每组每种子总预算 9900 CPU 秒：单起点一条跑 9900 秒；多起点四条各 2475 秒。
- 只按 Ω 和梯度选起点，不看测试误差。
- 5 个材料 × 3 个种子，共 75 条起点轨迹。

## 结果（Ef ± 2 eV RMS 中位数，单位 meV）

| 材料 | 单起点 | 多起点 | 判定 |
|---|---:|---:|---|
| MoTe2 | 1.074 | 1.083 | 不变 |
| MoTe2-SOC | 10.06 | 5.41 | 降低（但见下文） |
| SnS2 | 0.559 | 0.528 | 不变 |
| WSe2 | 1.646 | 1.642 | 不变 |
| InSe | 0.933 | 0.935 | 不变 |

**正式入口复核（2026-11-14，MoTe2-SOC14，修正基线，四起点）**

- 默认 `mlwf_f_tol = 1e-5`：各起点 71–180 步就停止，全部未收敛，Ef ± 2 RMS 5.75 meV。
- `mlwf_f_tol = 0`（强制跑到收敛）：选中的起点梯度 8.6e-6、Ω 32.51，但 Ef ± 2 RMS 升到 11.53 meV（2.01 倍）。

## 信号强度和注意事项

- **四个材料不变；唯一的改进不可复现。** MoTe2-SOC 的 10.06 → 5.41 meV 依赖实验脚本从终点续跑，正式入口不续跑，复现不出来。
- **在 MoTe2-SOC 上，Ω 更小不等于能带误差更小。** 以 Ω 为目标的优化在 SOC 体系上可能和能带精度冲突，值得记住。
- 正式入口复核是单材料单种子，只用来决定默认值（`mlwf_f_tol` 保持 1e-5）。

## 重跑

状态：已试跑（2026-11-18，代码 `6c47124`；配置及结果见本节提交）。

配置为 `configs/mote2-soc-multistart.json`（f_tol=1e-5）与 `configs/mote2-soc-multistart-strict.json`（f_tol=0）。设置 `$AW_RUNS`、`$AW_JULIA`、`$AW_PYTHON` 后运行 `bash experiments/multistart/run.sh mote2-soc-multistart`。输入复制自仓库 `tests/MoTe2_soc/preprocessed`，全部输出写入 `$AW_RUNS/multistart/`；每起点 600 秒，原始规范加三个冻结种子，native 后端，不从终点续跑。

本次仅试跑默认 f_tol=1e-5 配置：Ef ± 2 eV RMS **5.665985 meV**（期望约 5.75），全目标 RMS **4.724132 meV**；符合单种子量级要求。四个起点都未达到梯度收敛，保留负面结论，不把 Optim 的函数值停止标志当作梯度收敛。严格配置未试跑；完整等 CPU 对照仍见旧仓库 `exp/multistart-v2` 的 `experiments/multistart-v2/plan.json`。

## 证据位置

- 旧仓库 [`release/structured@8477552:experiments/multistart-v2`](https://github.com/yydslws/AutoWannier-lws/tree/847755274ce45746656e9ce188a18ebbc4c8f02f/experiments/multistart-v2)
- 正式入口复核记录：`/share/lws/projects/autowannier/control/ftol-check-a0edebb-20261114/REPORT.md`
