# AutoWannier 第二阶段（2026-11-28）五项推广任务完整验收档案

> **与第一阶段快照的关系**：第一阶段完整科研成果已冻结于 `route-a-stage1-20d3a0d`（提交 `20d3a0d169ae1a1567854de915fa292e6a76822a`），对应 `experiments/final-validation/`，可直接用于第一阶段论文整理，不依赖本目录中的第二阶段扩展工作。本目录仅包含第二阶段五项任务在 `development_only = true` 约束下的完整材料验收明细与 `w003` 超算实测核验记录（全程零访问第一阶段留出集 `holdout/`）。

## 目录索引

- `RESULTS.md` — 五项任务完整材料验收总表、透明披露及 P0/P1/P2 加固实测结论。
- `stage2-hardening-w003-verification.json` — 修复 P0/P1/P2 后的新代码在 `w003` 上实测核验输出（3D 离网格校验、SOC 224 点离网格 `(k,-k)` TRS 评估、SOC `8×8×1` 新代码求解、`select --capacity-policy final` 顶层 `subspace_opt_*` 透传与门控跳过审计）。
- `task1-cli/` — 任务 ① `select --capacity-policy final`：`layerA-equivalence.json`、`results.csv`、`summary.json`（含 `MoTe2`、`ZrS2`、`hBN` 从头重跑与新材料 `SnSe2` 一条命令闭环）。
- `task2-soc/` — 任务 ② 非磁 SOC：`results.csv`、`summary.json`（`MoTe2_soc` 与 `1-QL Bi2Se3` 全部 5 候选池及 TRIM / 离网格 `(k,-k)` TRS 实测审计）。
- `task3-subspace/` — 任务 ③ 子空间优化：`results-26mat.csv`、`summary-26mat.json`、`registration.json`（全 26 材料开发集逐项对照，附分开统计的联合流形收敛与后置 MLWF 收敛审计）。
- `task4-autotarget/` — 任务 ④ 自动目标带：`26mat-comparison.csv`、`summary.json`（26 材料 + `MoTe2_soc` 逐一对照）。
- `task5-3d/` — 任务 ⑤ 3D 验证：`results.csv`、`summary.json`（`2H-MoS2` 体相、`Si`、`GaAs` 完整 `select --capacity-policy final` 实测、3D 离网格校验与 4 价带 / `16³` 探索对照）。
