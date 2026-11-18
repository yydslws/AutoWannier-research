# 实验

每个实验一个目录，`README.md` 写清楚问题、设置、结果、信号强弱、注意事项，以及怎么重跑；`configs/` 放能用 `autowannier.py` 直接重跑的配置。大文件（模型、日志、完整结果 JSON）不进仓库，需要时重跑，或到旧仓库对应提交里看（README 末尾有链接）。

## 结论一览（按时间顺序）

| 实验 | 结论 | 信号 |
|---|---|---|
| [reproduction](reproduction/) | 原版代码复现论文：非 SOC 3.0987 meV；SOC 1.256970 / 3.917687 / 18.201752 meV，逐项吻合。SOC 必须用论文锚点 | 强 |
| [original-vs-fixed](original-vs-fixed/) | SOC14 16² 论文锚点：严格 RMS 1.55 → 0.110 meV，只有修正版达到梯度收敛 | 强 |
| [fixed-baseline-certification](fixed-baseline-certification/) | Gram 稳定修正：13/13 逐位回归，hBN 初值酉性误差 1e44 → 5e-12。本征配对修正：13 组等步数认证完成，按用户决定并入 fixed；非一致精度改善 | 强（数值正确性） |
| [window-search](window-search/) | `auto_window`：5 个材料 Ef ± 2 eV 误差 150–3700 → 0.18–3.7 meV，通过等预算对照 | 强 |
| [convergence-budget](convergence-budget/) | 三种优化方式都只有 18/30 收敛，MoTe2-SOC 0/3；换优化器无效 | 中（局限性） |
| [multistart](multistart/) | `multi_start`：4/5 材料无变化，唯一改进不可复现；SOC 上 Ω 更小反而误差翻倍 | 负面 |
| [column-selection](column-selection/) | 同体系内 AUC 高，独立确认集上 Ω20 只救回 2/7 组 | 弱 / 未解决 |
| [center-diagnosis](center-diagnosis/) | 成功模型只有 1/9 非原子中心，跑前假设（≥ 80%）被否定 | 负面 |

## 没有收录的实验

以下实验的结论不够严谨或没有形成结论，只在旧仓库归档，完整去向见 [docs/inventory.md](../docs/inventory.md)：

- **auto-target / protocol**：第一轮按冻结判据未通过；第二轮修改了能带数判据后才"通过"。事后改判据，不作为结论。
- **ao-irreps**：真实材料全部停在 AO 协变性验证门，没有材料结果。
- **`soc_init_from_nonsoc`、`align_to_reference_gauge`、`project_to_reference`、`reuse_window`**：从未与修正基线直接对照（`soc_init_from_nonsoc` 的非 SOC 来源甚至没有收敛），状态是"未测"或"有潜力"。
- **round1–16、improvements、pilots**：早期探索，结论已被后来的统一复算多次勘误。

## 怎么加新实验

1. 在 `main` 上开分支 `exp/<主题>`。
2. 新建 `experiments/<主题>/`，先写 `SUMMARY.md`（跑前冻结的问题、设置、判据）并提交，再开始计算。
3. 脚本和配置里的路径一律走环境变量：`AW_DATA`（数据根目录）、`AW_JULIA`、`AW_PYTHON`。
4. 跑完写 `README.md`（结论、信号强弱、重跑方法），配置放 `configs/`，只提交结论用到的小文件。
5. 在本页的表里加一行，合并回 `main`，删掉实验分支。

2026-11-18 基线版本说明：本征配对修正已作为 `78fe95f` 并入 fixed。除认证表外，本目录此前 original-vs-fixed、window-search、column-selection、multistart 的 fixed 结果使用历史 `5c776489`，并未用新版重跑；不能当作新版数值结果。历史源码可用 `fixed-pre-eigpair` 导出。
