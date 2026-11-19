# Fixed recipe verification and GaS transfer

Three fresh initializations 2026111921/22/23, fixed 600-second MLWF cap; no configuration search or blind evaluation.

| Material/recipe | Development all-target RMS median (meV) | Ef±2 median (meV) | Gradient converged |
|---|---:|---:|---:|
| ZrS2 frozen winner | 3.441926 | 1.584169 | 3/3 |
| GaS original baseline | 19.661714 | 3.578737 | 0/3 |
| GaS transferred recipe | 12.004568 | 4.972971 | 2/3 |

ZrS2 reproduced: individual RMS 3.443123 / 3.441926 / 3.441844 meV.
GaS full-target improvement is 38.9445%, but near-Ef worsens 38.959% and fails
max(1.2*baseline,baseline+0.2meV) protection. This is an exploratory full-band
benefit with an accuracy tradeoff, not general success and not agent attribution.

All three seeds appear separately in each plot; black reference and dashed red
Wannier share the same physical Ef, without fitted shifts. Additional model bands
are faint blue and excluded from the common target metric. Gamma-M-K-Gamma path
is only a visualization; scores above use the established development set.

Figures, complete numerical plot data, per-seed metrics, gradients, configs and
raw solver logs: /home/public/dftcourse3/liwensheng/autowannier-data/fixed-recipe-20261119
PNG/PDF: ZrS2-bands.*, GaS-bands.*. recipe-configs.json freezes full settings.
Initial archived job failed before science because Git metadata were unavailable;
retry recorded AW_CODE_COMMIT explicitly. No configuration was tuned on rerun.

## 配置变化与 MLWF 收敛：单独观察

用户指定的历史对照计数为 ZrS2 0/2→3/3、GaS 0/3→2/3。ZrS2 的
0/2 是该历史对照的样本数，不与其他批次的 0/3 或 0/9 混用；本次固定
赢家三个新初始化均梯度收敛，GaS 迁移后两个收敛，原配置三个均未收敛。

这些观察支持“不收敛可能与配置有关（包括 Wannier 维数、深能级 s 轨道
的候选资格、权重和冻结窗），不能仅凭旧配置不收敛就归咎于 MLWF 实现”。
多个配置参数同时变化，初始化也不同，尚不能确定维数或深能级 s 轨道
分别是原因，也不能据此排除梯度/MLWF 实现方面的问题。这是配置敏感性的
证据及后续机制假设，不是实现正确性证明。GaS 全目标改善同时伴随近 Ef
误差中位数从 3.579 升至 4.973 meV，未通过近 Ef 保护，需并列报告。
