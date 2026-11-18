# SCDM 选列规则

版本说明（2026-11-18）：本页 fixed 结果使用本征配对修正前的 `5c776489`，未用新版 `78fe95f` 重跑。历史源码可用 `baselines/materialize.py fixed-pre-eigpair DEST` 导出。

**结论：未解决，信号弱且不一致。** 这是目前最大的瓶颈：默认规则在部分体系上选到不能收敛的列集合；几种替代规则在同一体系内有区分能力，但在独立难例上没有通过"可靠救回"判据。

## 问题

SCDM 选哪些原子轨道列决定了 MLWF 的起点。比较的规则：

| 规则 | 报告里的代号 | 选法 |
|---|---|---|
| 默认（`min_eig`） | R_λ | 全 BZ 加权列 Gram 最小本征值最大的集合 |
| `column_select_by_spread` | C2 | 前 5 个候选中，初始最小对角重叠 ≥ 0.1，再取初始 Ω 最小 |
| 初始展宽 | Ω0 | 所有候选中初始 Ω 最小 |
| 短跑展宽 | Ω20 | 每个候选独立跑 20 步 MLWF 后 Ω 最小（代码里没有这个开关） |

## 实验链（按时间）

| 实验 | 设计 | 结果 |
|---|---|---|
| 轨道集合全景（11-11） | 5 个体系，枚举全部轨道集合 | 同体系配对 AUC：R_λ 0.710、Ω0 0.984、Ω20 1.000；C2"失败案例不足，无法检验" |
| 新材料盲测（11-12） | 10 个材料，跑前登记 | 五条规则都是 9/10 成功；默认规则失败的例子太少，无法区分 |
| 难例救回（11-12） | 56 个组合中专门找难例 | 可救回难例只有 3 个（< 8）：**难例不足，无法判定** |
| 难例确认集（11-12） | 13 个新 SOC 体系，104 个组合 | 7 个独立可救回组，Ω20 只救回 2/7；与旧结果合并（8 组）后"Ω20 可靠救回：否"，"优于等预算：是" |
| hBN 九候选重评（11-13） | 固定 9 个候选，修正基线 | 科学成功 3/9，五条规则全部失败 |

## 信号强度和注意事项

- **弱且不一致。** 同体系 AUC 很高（Ω20 = 1.0），说明"跑 20 步看 Ω"能把好集合和坏集合分开；但跨体系的独立确认集上救回率只有 2/7，组合层面 Ω0（43%）反而高于 Ω20（26%）。
- 方法论上的提醒：AUC 比较的是同一体系的候选，它们彼此不独立；真正有意义的是按材料组计数的救回率，它没有过线。
- 难例本身稀少（大部分体系默认规则就能成功），统计检验很难做。下一步更可能需要换思路（比如利用对称性），而不是继续扩大候选池。[center-diagnosis](../center-diagnosis/) 检验过"成功模型的中心不在原子上"这条思路，结论是否定的。

## 重跑

状态：已试跑（2026-11-18，代码 `7e3d0b4`；配置及结果见本节提交）。

`configs/hbn-set-001.json` … `hbn-set-009.json` 固定旧实验的九个有序列集合。公开 CLI 支持 `chosen_orbitals`，显式指定时跳过选锚点/选列，其他默认行为不变。

忠实复核旧实验时，运行 `bash experiments/column-selection/run.sh hbn-set-002`，需设置 `$AW_DATA`、`$AW_RUNS`、`$AW_JULIA`、`$AW_PYTHON`。脚本只读加载旧实验冻结的 E/V/K，用 materialize 导出的 fixed 内核重新初始化，按旧方法每次最多 500 步、f_tol=1e-5，从终点继续直到 g≤1e-5 或累计 9900 CPU 秒；每次调度片最多 2800 秒，可重提同一命令续算。不要以当前重新对角化的本征空间替换冻结输入来比较旧选列实验。全部输出在 `$AW_RUNS/column-selection/`，原始数据只读。

set-002 实测：154 步，Ω **1.9719960403176646**，梯度 **8.800025e-6**，科学成功；与旧结果 Ω、梯度和 H 数据集逐位相同。按旧测试点的 RMS **1.019470781463 meV**，max **5.279655442640 meV**，符合约 1.02 meV。其余八个候选未试跑。

口径核实：旧脚本发现 Ef ± 2 eV 内没有目标态时，以全目标带代替，标记 `Ef_window_fallback=true`；上述 1.01947 实际是这个回退值。`evaluation-historical.json` 保留该标记和旧科学成功判据；标准 `evaluation.json` 的 Ef 窗口数为 0，RMS 为 null，不伪造非空窗口结果。固定候选初始化会触发小 Gram 本征值警告，fixed 的 SVD 极分解稳定分支正常处理了它。

## 证据位置

- 旧仓库 [`exp/columns@781fba0`](https://github.com/yydslws/AutoWannier-lws/tree/781fba09e9103305faac9c8f6b5c7bdb550cef4d)、[`exp/blind-columns@3907efd`](https://github.com/yydslws/AutoWannier-lws/tree/3907efd66024f8d426c315a5bfe5d6de7c5e6d5f)、[`exp/hard-columns@c8a3bdb`](https://github.com/yydslws/AutoWannier-lws/tree/c8a3bdb313a00e2bdf0f1e12aed7c601c7fa7897)、[`exp/hard-columns-2@8a6b690`](https://github.com/yydslws/AutoWannier-lws/tree/8a6b6909be4791cd050af815a0424bc740470fc6)（确认集报告是该分支根目录的 `RESULTS.md`）
- hBN 九候选：[`release/structured@8477552:experiments/task3a`](https://github.com/yydslws/AutoWannier-lws/tree/847755274ce45746656e9ce188a18ebbc4c8f02f/experiments/task3a)
