# Final-validation 能带图

16 张 `*-bands.png` / `*-bands.pdf` 和 `RMS-overview.png` / `.pdf`。

- 使用 final-validation 已冻结的 **all_target 最终主指标端点**，候选、种子、实际模型 nw、固定目标带数、模型哈希和输入哈希见 `provenance.json`。不重跑优化，不打开留出坐标，不重新评分。
- 直接检查输入 `lat.dat`：16 个登记结构的面内晶格均为六角晶格（包含这里登记的六角 GaTe），路径为 Γ–M–K–Γ。分数倒空间坐标为 `(0,0,0) → (1/2,0,0) → (1/3,1/3,0) → (0,0,0)`，每段 161 点，端点去重，共 481 点；横轴按实际倒空间距离取值。
- 黑实线：PAO 广义本征问题直接对角化；红虚线：冻结最终模型的 Wannier 插值。只显示登记的固定目标带。插值使用训练 kmesh，并对 Nyquist 边界作对称像分配，与历史评分使用的 `tools/evaluation.py` 一致。
- 蓝点线仅在 hBN、ZrS2、ZrSe2、GaSe、MoSe2、GaTe 中显示：`start-A-standard` 的第一个登记种子 **2026112211**；固定此种子，不按曲线或留出误差选种子。
- 纵轴为相对于物理 Ef 的 eV，Ef 用灰色点划线标出。绿色阴影和边界表示最终配置的实际冻结窗；金色阴影表示逐 k 的 PAO 目标带能量包络，图例给出目标带索引（从 1 开始）。纵轴覆盖全部绘制曲线、冻结窗及 Ef。
- 图下一行是材料、模型 **nw**、最终端点在既有 **1000 点留出集**上的全目标 / Ef±2 RMS（meV），并非这条高对称路径的误差。nw 可能大于固定目标带数。hBN 的 Ef±2 没有目标态，显示 N/A。
- 总览使用原报告的起点三种子 RMS 算术均值，与冻结最终 all_target 端点比较，纵轴取对数。它和蓝线单种子口径不同，图例已注明。InSe 最终端点有限但未收敛，保留原冻结结果。

`*-bands.npz` 包含实际用于绘图的路径、坐标及相对 Ef 的能量，可独立检查和重新绘图。`provenance.json` 中 `path_target_minmax_eV` 是这条路径的目标带极值，不是全布里渊区极值。

从缓存重新绘图（需 numpy、scipy、h5py、matplotlib；使用仓库的 `tools/evaluation.py`）：

```bash
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
"$AW_PYTHON" experiments/final-validation/figures/plot_bands.py
```

从原始冻结模型重新提取路径并绘图：

```bash
"$AW_PYTHON" experiments/final-validation/figures/plot_bands.py \
  --extract "$AW_DATA/final-validation-20261123"
```
