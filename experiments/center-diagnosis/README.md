# Wannier 中心诊断

**结论：跑前登记的假设被否定，属于干净的负面结论。**

## 问题

hBN 选列失败的一个假说：成功的 Wannier 模型，中心大多不在原子位置（例如在键中点或空位），所以按原子轨道选列天然不利。跑前登记的支持阈值：成功模型中 ≥ 80% 为非原子中心。

## 设置

- 对已有模型的规范做只读的几何中心审计，不重新优化。
- 判据：面内距离 d_xy < 0.3 Å 且 |z_WF − z_A| < 1e-6 Å 算原子中心，两个条件分别判断。
- hBN 九个修正基线模型，加 MoTe2 两组作对照。

## 结果

- 成功的 hBN 模型中只有 1/9（11.1%）是非原子中心，远低于 80% 的阈值。
- 单侧 Fisher p = 0.991（描述性；同一模型内的 WF 彼此相关）。
- 数值校验：W†SW 误差 < 8.5e-15，Python/Julia 的 Ω 实现差 4.1e-13 Å²。

## 信号强度和注意事项

- **负面结论清楚。** "成功模型的中心不在原子上"这条思路可以排除，不必再沿这个方向改选列规则。
- 跟进实验 ao-irreps（用原子轨道不可约表示预测中心）在真实材料上全部停在 AO 协变性验证门，没有拿到材料结果，只归档。

## 重跑

状态：不需要单独配置。输入是 [column-selection](../column-selection/) 里 hBN 九候选的输出模型；分析脚本在旧仓库 `exp/center-diagnosis` 的 `experiments/center-diagnosis/`（`analyze.py`、`dimensional.py`）。

## 证据位置

- 旧仓库 [`exp/center-diagnosis@3770bdc`](https://github.com/yydslws/AutoWannier-lws/tree/3770bdce83dceef9e131b08e6f7d334131d20e8b)（`RESULTS.md`、`centers.csv`、`results.json`）
