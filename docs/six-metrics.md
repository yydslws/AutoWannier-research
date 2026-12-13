# 模型评价与复现

本分支默认验收容差为 5 meV。用 `--tolerance-meV 1` 显式做严格精度实验。历史协议与成绩不变。调优器读取 TOML 需要 Python 3.11 或更新版本。

## 配置

以下内容可写入输入目录的 wannier.toml。示例权重仅演示语法。将固定目标窗、参考谱、k 点和评价参数共同用于比较。若按带序号选取，请用目标带数替代能窗，勿同时指定。

```toml
target_window_relative_eV = [-2.0, 2.0]
[evaluation]
weighting = "windows"
energy_weights = [[-2.0, -0.5, 1.0], [-0.5, 0.5, 3.0], [0.5, 2.0, 1.0]]
# max_match_delta_meV = 100
sensitivity_meV = [50, 100, 200]
```

默认不设匹配上限。100 meV 仅作启用示例。也可在 TOML 顶层给出 max_match_delta_meV，不得重复声明。敏感性分析只产生对照值，不更改主匹配。

不提供权重时为 uniform。固定能区以参考费米能为零，按参考态能量落入左闭右开区间赋权。区间不得重叠，未覆盖部分权重为 1。权重仅影响加权 RMS。改用 Gaussian 时将上面的整个 evaluation 表替换为：

```toml
[evaluation]
weighting = "gaussian"
sigma_eV = 1.0
nu_eV = 2.0
tau_eV = 0.1
eta_reference = "fermi"
```

Gaussian 使用 exp(−(E_DFT−E_F)²/(2σ²))。半导体或绝缘体可将 eta_reference 改为 cbm，并提供固定的 cbm_eV（与输入谱同一绝对能量零点）。由用户提供同一 DFT 参考 CBM，避免每个模型自行估计。

## 如何读 report.json 和 metrics.json

| 类别 | 字段 | 定义 |
|---|---|---|
| 留出误差 | holdout_rmse、raw_rmse、unweighted_rmse | 未使用距离阈值的目标带 RMS，单位 meV。只有留出点才写有效 holdout_rmse |
| 能区权重 | weighted_rmse、eta2_meV | sqrt(Σw ΔE² / Σw)，单位 meV。η₂ 独立计算，不替代默认 RMS |
| 最大误差 | max_error、max_matched_error | 无阈值和约束匹配后的最大绝对误差，单位 meV |
| 完整性 | spurious_count、missing_count | 跨 k 点累计的目标窗内假带与未匹配目标态个数，保留原窗口边界例外 |
| 平均展宽 | spread_mean | 最终模型所有轨道标准二次展宽的算术平均，Å² |
| 最大展宽 | spread_max | 同一组逐轨道展宽的最大值，Å² |

η₂ 采用 [Vitale 等的双谱 Fermi–Dirac 权重](https://arts.units.it/retrieve/e2913fde-4b95-f688-e053-3705fe0a67e0/NPJCM_2020_main_and_supplementary.pdf)，即 w=√(f_DFT f_W)，f(E)=1/(1+exp((E−E_ref−ν)/τ))。默认 ν=2 eV、τ=0.1 eV。此处使用固定目标带匹配和输入能量零点，不额外拟合平移量。与 SCDM、PDWF 比较时必须使用相同目标带、能量零点、参考、点集和匹配方式。历史路线 A 曾使用 VBM，不能直接混比。预测输入的参考谱来自输入模型，不自动等同于真实 DFT。

## 匹配和缺测

逐 k 点处理，简并态按重数保留。无上限时沿用最小总绝对误差的一对一指派。启用上限时先最大化合法配对数，再最小化总平方误差。matched_rms 是合法对上的诊断值，match_sensitivity 按阈值记录同类数据。

- unmatched_wannier_count 和 unmatched_wannier_ratio 统计所有未匹配 Wannier 态，含窗外轨道。spurious_ratio 只把经过目标范围与边界判定的假带计入分子。两者分母均为全部采样 Wannier 态。
- missing_ratio 和 coverage 分别为未匹配和已匹配目标态占参考目标态总数的比例。所有比例用 0 到 1 表示；空分母为 null。
- 有缺带时禁止通过验收，target_rms_meV 为空。若仅阈值排除了高误差态，raw_rmse、weighted_rmse、eta2_meV 和 max_error 仍保留这些误差。若连无上限匹配也无法覆盖目标，完整距离为 null；没有配对或有效权重时对应诊断为空。
- 候选选择不使用留出误差。调优器锁定选择点、目标范围和评价配置。额外权重和展宽不新增验收门槛。逐轨道展宽只对主程序最终交付模型计算，单独用 hr 文件重评分无法恢复轨道展宽。
