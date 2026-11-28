# 任务 ⑤ 方案登记：3D 体相材料验证（Si、GaAs、体相 2H-MoS2）

- **任务编号**：`task5-3d`
- **分支与基线**：`exp/3d-validation`（基于 `feat/cli-final-policy @ b70ed43`）
- **数据输出目录**：`/home/public/dftcourse3/liwensheng/autowannier-data/campaign-20261128/task5-3d/`
- **登记日期**：2026-11-28
- **网格策略**：按 Step 0 冻结 `auto_dk`（$\Delta k_{\text{fine}}=0.16\,\text{Å}^{-1}$，粗网格为细网格 2/3 偶数取整）：Si/GaAs `8³ → 12³`，体相 2H-MoS2 `10×10×4 → 16×16×4`。
- **开发点**：每材料 256 个 3D 离网格均匀随机点（种子 `2026112851/52/53`，显式排除全部粗/细 3D 训练网格点）。
- **锁定验收标准**：3/3 全部跑通收敛；开发集全目标 RMS：**Si < 0.2 meV**、**GaAs < 0.2 meV**、**体相 2H-MoS2 < 1.0 meV**。
