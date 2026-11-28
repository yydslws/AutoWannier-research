# 第二阶段五项新任务完整材料验收结果（`development_only = true`）

- **第一阶段科研快照**：`route-a-stage1-20d3a0d`（`20d3a0d`，成熟可独立成文）。
- **第二阶段验收环境**：`w003`（OpenMX 3.9 + Julia 1.10.13 + Python 3.12），全程严格未触碰任何 `holdout/` 数据。

## 1. 任务 ①：命令行入口 `select --capacity-policy final`

- **Layer A 确定性等价**（`ZrS2` 固定种子有限迭代）：`5/5` 候选与旧脚本误差差 **`0.0%`**（见 `task1-cli/layerA-equivalence.json`）。
- **Layer B 从头重跑 & 新材料一条命令闭环**（见 `task1-cli/results.csv`）：
  - `MoTe2`（`24×24×1`）：`all_target = 0.0258 meV`
  - `ZrS2`（`24×24×1`）：`all_target = 0.0321 meV`
  - `hBN`（`24×24×1`）：`all_target = 7.6796 meV`
  - `SnSe2`（新材料一条命令闭环）：`all_target = 0.0305 meV`

## 2. 任务 ②：非磁 SOC 支持（含离网格 `(k, -k)` TRS 审计）

> **重要方法学说明**：SOC 路径在随机初猜使用辛酉矩阵 $R \in \mathrm{Sp}(n_w/2)$，但随后 MLWF 仍在普通幺正流形 $U(n_w)$ 上优化（`trs_optimization_constrained = false`）。因此必须通过网内 TRIM 与**离网格 $(k,-k)$** 共同事后验证，不能仅凭成对初猜声称全流程严格保持 TRS。

| 材料 | 选中候选/种子 | `all_target` (meV) | `Ef±2` (meV) | TRIM Kramers 劈裂 (meV) | 离网格 `(k,-k)` 最大 TRS 差 (meV) | AO 参考离网格 TRS 差 (meV) |
|---|---|---:|---:|---:|---:|---:|
| `MoTe2_soc` (`24×24`) | `seed=2026112314` | `0.0216` | `0.0147` | `3.01e-07` | `2.29e-04` | `2.83e-07` |
| `1-QL Bi2Se3` (`24×24`) | `seed=2026112212` | `0.5091` | `0.0784` | `7.33e-08` | **`0.4388`**（其余劣局部极小高达 `6.37–43.60 meV`） | `1.62e-05` |

详细 5 候选池与 224 点开发集评估见 `task2-soc/results.csv`、`task2-soc/summary.json` 及 `stage2-hardening-w003-verification.json`。

## 3. 任务 ③：精确冻结态联合流形子空间优化（全 26 材料开发集）

- **全局单一超参**：`subspace_opt_mode = "joint_manifold"`, `lambda = 100.0`, `prox = 0.50`, `outer_pad_eV = 25.0`, `min_omega_i_per_wann = 0.75`, `freeze_targets_when_extra = true`, `post_mlwf = true`。
- **精度汇总**（详见 `task3-subspace/results-26mat.csv` 与 `summary-26mat.json`）：
  - 8 个高误差材料：**6/8 达标**（`GaN -93.6%`, `InSe -82.8%`, `BP -78.1%`, `GaSe -69.9%`, `GaS -68.6%`, `hBN -55.1%`）；`HfS2` 如诊断预期为网格主导（`-0.6%`）；`GaTe` 近费米窗 `Ef±2` 降至 `0.748 meV`（-17.3%，满足 `≤ 1.018`），全窗 `all_target` 上升 `+54.1%`（如实披露）。
  - 其余 18 个材料：**0/18 退化**（13 个光滑体系经无监督门控跳过，精确 `+0.0000 meV`；5 个触发体系中 4 个改善、`InS` `+0.0381 meV ≤ +0.05 meV`）。
- **两阶段收敛与门控跳过修正审计（P1 & P2）**：
  - 全 26 材料中：**13 个实际执行了子空间优化**，**13 个由门控跳过**（修正后 `subspace_opt_performed = false`）。
  - 在 13 个实际执行子空间优化的材料中：**联合流形阶段收敛 `≤ 1e-6` 为 2/13**（`GaN`、`hBN`），其余 11/13 停在 `2.3e-5 .. 1.6e-3`；**后置固定子空间 MLWF 阶段收敛 `≤ 1e-6` 为 10/13**。新代码已将两阶段收敛状态与梯度严格拆分报告，且总 `MLWF_converged` 仅在两阶段均达标时为 `true`。

## 4. 任务 ④：最小价基自动推导目标带

- 全 26 材料 + `MoTe2_soc` 逐一对照（见 `task4-autotarget/26mat-comparison.csv`、`summary.json`）：**25/26 与历史登记完全一致**，外加 `MoTe2_soc (28, 26)` 一致；唯一差异为 `GaS`（自动 `(10, 16)` 含 S 3s 能带、总 `sp` 权重 `9.0616`，对比历史 `(12, 16)` 权重 `8.1399`）。

## 5. 任务 ⑤：3D `kmesh` 连通性修复与体相材料验证

- 全部 3D 开发点集均通过 `check_offgrid_points` 校验（256 点与粗/细训练网格零重合，见 `task5-3d/results.csv` 与 `stage2-hardening-w003-verification.json`）。
- **体相 `2H-MoS2`**（`16×16×4`, 26 带，`select --capacity-policy final`）：**`0.1757 meV`**（`< 1.0 meV` 达标）。
- **`Si` / `GaAs` 孤立 4 价带**（`24³`，见 `task5-3d/summary.json` `diag-3d-final`）：**`Si = 0.0394 meV`**、**`GaAs = 0.1035 meV`**（均 `< 0.2 meV`）。
- **`Si` / `GaAs` 8 带纠缠 `sp³`**：`12³` 原生 `select --capacity-policy final` 为 `Si = 10.6946 meV`、`GaAs = 20.1615 meV`；叠加任务 ③ 在 `16³` 探索达到 `Si = 1.0535 meV`（`Ef±2 = 0.436`）、`GaAs = 1.6587 meV`（`Ef±2 = 0.682`）。

## 6. P0/P1/P2 加固修复后的 `w003` 新代码实测记录

详见 `stage2-hardening-w003-verification.json`：
- **P0**：`prepare_training()` 显式校验并透传全部 12 个顶层 `subspace_opt_*` 参数至自动生成的候选配置，经 `w003` 上 `autowannier.py select --capacity-policy final` 实测（`MoTe2` 门控跳过 + 端到端单测激活路径）验证闭环。
- **P1（SOC TRS）**：`MoTe2_soc`（`8×8×1` 新代码实时求解 + `24×24` `evaluate.py` 复评）与 `Bi2Se3_soc`（`24×24` `evaluate.py` 复评）均如实输出 `trs_optimization_constrained: false` 及离网格 `(k,-k)` 最大 TRS 差。
- **P1（两阶段收敛）**：`disentangle-report.json`、`receipt.json` 与 `tools/final/evaluate.py` 均拆分报告 `subspace_opt`（联合）与 `post_mlwf`（规范）收敛，后置规范收敛不再掩盖联合未收敛。
- **P1（3D 离网格检查）**：`Si`、`GaAs`、`MoS2_bulk` 实测通过 256 点无重合校验，注入任一粗网格重合点即刻抛 `ValueError` 拦截。
- **P2（门控跳过审计）**：`MoTe2` 经门控跳过时实测输出 `subspace_opt_requested: true`、`subspace_opt_skipped: true`、`subspace_opt_performed: false` 且 `subspace_change_after_MLWF <= 1e-8`。
