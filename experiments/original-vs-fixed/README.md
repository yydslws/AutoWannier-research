# 原版 → 修正版

版本说明（2026-11-18）：本页 fixed 结果使用本征配对修正前的 `5c776489`，未用新版 `78fe95f` 重跑。历史源码可用 `baselines/materialize.py fixed-pre-eigpair DEST` 导出。

**结论：数值修正带来明确、可解释的改进，信号强。** 在相同锚点、相同网格、相同停止规则下配对比较，修正版在好锚点上把误差降低一个数量级，而且第一次真正达到梯度收敛。

## 问题

五处数值修正在不改 SCDM 选列和 MLWF 算法的前提下，对结果有多大影响？

五处修正：k 点相位去掉多余的 2π；中点重叠对称化；spread 梯度两端都求导；偶数网格 Nyquist 端点权重；double-erfc 窗口边界。

这组实验是用 `decf7dc`（只有五处修正）跑的。现在的 `fixed` 基线多了 Gram 稳定修正：在 13 组认证回归（含 SOC14 的 Γ 和重新搜索的最佳锚点）上它与 `decf7dc` 逐位相同（见 [fixed-baseline-certification](../fixed-baseline-certification/)），但**论文锚点那几组不在回归里**。Gram 修正只在最小本征值 < 1e-10 时生效，论文锚点上大概率不触发，重跑时要确认（日志里没有 "very small eigenvalue" 警告、数字一致）。

## 设置

- 原版 = `1278e092`，修正版 = `decf7dc`。两边都用原 SCDM 和原 Optim CG/Stiefel MLWF，所有方法关闭。
- 数据：仓库自带的 MoTe2 SOC（第 33–46 带）和 MoTe2 非 SOC。
- 两种口径：论文口径（Γ–M–K–Γ 路径 90 点）；严格口径（固定的 200 个离网格 k 点，统一对称插值）。
- "原设置" = 500 步，函数值阈值 1e-5；"严格" = 关闭函数值停止，要求梯度 g ≤ 1e-5。

## 结果

**SOC14，16² 网格，论文锚点，MLWF**

| | 论文 η | 严格 RMS / max | Ω (Å²) | 收敛 |
|---|---:|---:|---:|---|
| 原版，原设置 | 1.257 | 0.898 / 7.22 | 272.2 | 否（g = 0.0102） |
| 原版，严格 | 2.741 | 1.550 / 14.18 | 272.6 | 否（g = 0.0046） |
| 修正版，原设置 | 0.153 | 0.113 / 1.58 | 28.2 | 否（g = 4.5e-4） |
| **修正版，严格** | **0.149** | **0.110 / 1.49** | **26.5** | **是（g = 9.5e-6）** |

12² 网格同样的趋势：原版严格 10.33 meV（未收敛），修正版严格 0.616 meV（收敛）。

**非 SOC MoTe2（7 带，[-7, 0] eV 窗口）**：路径 RMS 3.099 → 1.283 meV。

**SOC14 完整 16 组矩阵**（原版/修正版 × 12²/16² × Γ/最佳锚点 × SCDM/MLWF）：16/16 完成。修正版有/无运行外壳、新入口全关三种方式输出的 H/S/U 逐位相同（15 项检查）。

## 信号强度和注意事项

- **强**：同输入同锚点配对，误差差一个数量级；只有修正版达到梯度收敛；有逐位回归保证可复现。
- 单项归因（只加一项修正）：相位修正影响最大；单独的 erfc 修正在这个输入上不改变结果；Fourier 权重只影响导出，不影响求得的规范。各项之间有交互，单项差值不能相加。
- **Γ 锚点对修正版没有帮助**：16² Γ 锚点严格结果 13.8 meV，梯度发散（g = 251）。改进的前提是锚点选得好。
- 16² 网格在修正版自己重新搜出的"最佳锚点"上只有 10.8 meV，同样没有收敛。锚点和选列仍是瓶颈，见 [column-selection](../column-selection/)。
- Ω 的定义本身随修正改变（重叠和梯度公式都变了），原版与修正版的 Ω 不能直接比较，只能比较能带误差。

## 重跑

状态：已试跑（2026-11-18，运行代码 SOC16 `0b0be49`，SOC12/非 SOC `23b5b79`）。

执行 `bash experiments/original-vs-fixed/run.sh <配置名>`，设置 `AW_RUNS`（仓库外）、`AW_JULIA`、`AW_PYTHON`。输入复制到输出目录后运行。严格评价通过 `autowannier.py evaluate --kpoints configs/evaluation-kpoints.json` 使用旧 `paper-compare/plan.json` 冻结的 200 点；CLI 默认随机点集不同，不能用来逐位对照旧数值。

| 配置 | 实测 RMS / max（meV） | 梯度无穷范数 | 核验 |
|---|---:|---:|---|
| soc16-paper-strict | 0.109751278 / 1.489627515 | 9.34888e-6 | 打印为 0.110 / 1.49，梯度收敛 |
| soc12-paper-strict | 0.616033453 / 4.999063243 | 9.21614e-6 | 打印为 0.616，梯度收敛 |
| nonsoc | 路径 RMS 1.282785386 | — | 打印为 1.283 |

三组日志均无“very small eigenvalue”警告。SOC 梯度用最终 U 和固定本征空间独立重算。SOC16 的默认 CLI 点集结果另留档（全目标 RMS/max 0.101958630 / 1.187205978 meV），未用它替代历史口径。

| 配置 | 基线 | 关键设置 | 期望 |
|---|---|---|---|
| `soc16-paper-strict.json` | `fixed` | `tests/MoTe2_soc`，16×16，`anchor_point` = [1/12, 2/12, 0]，`mlwf_f_tol` = 0，g 阈值 1e-5 | 严格 RMS 0.110 meV，max 1.49 meV，梯度收敛 |
| `soc12-paper-strict.json` | `fixed` | 同上，12×12 | 严格 RMS 0.616 meV，梯度收敛 |
| `nonsoc.json` | `fixed` | `tests/MoTe2`，沿用 `scdm_config.json` | 路径 RMS（[-7, 0] eV）1.283 meV |

严格 RMS 用 `autowannier.py evaluate`（200 个离网格点）。这三项同时用来确认 `fixed` 在论文锚点上与 `decf7dc` 结果一致。精确配置见旧仓库 `exp/paper-compare` 的 `plan.json`（A 组 `A-B1-16-paper-strict`、`A-B1-12-paper-strict`）。

## 证据位置

- 旧仓库 [`release/structured@8477552:experiments/soc14`](https://github.com/yydslws/AutoWannier-lws/tree/847755274ce45746656e9ce188a18ebbc4c8f02f/experiments/soc14)（16 组矩阵、`results.csv`、逐位回归 `regression.json`）
- 旧仓库 [`exp/paper-compare@3f0fcec`](https://github.com/yydslws/AutoWannier-lws/tree/3f0fcec2d65e22d7c00dc135c51217e4352a45ba)（A 节配对比较）
