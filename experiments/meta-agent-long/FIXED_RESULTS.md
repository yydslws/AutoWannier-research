# Fixed winner rerun and GaS recipe transfer

Three new initialization seeds1921/22/23, unchanged fixed recipes registered before execution; development224points, not a new blind certification. Nine receipts completed without solver/constraint failures. Gamma–M–K–Gamma reference overlays inspected for all initializations: no obvious target-band index shift or missing branch; common physical Ef, no fitted energy shift. Light blue extra model bands are not substituted into the fixed target score. Full numerical plots, PDF/PNG and receipts remain in `$AW_DATA/fixed-recipe-20261119`.

| Setting | Three development all-target RMS (meV) | Median |
|---|---|---:|
| ZrS2 fixed20 | 3.443123, 3.441926, 3.441844 | 3.441926 |
| GaS original16 | 19.661714, 20.216959, 19.647360 | 19.661714 |
| GaS transferred22 | 12.004905, 12.004568, 11.708957 | 12.004568 |

GaS median improves ~38.9% on development. This supports an exploratory capacity/weighting/freezing/pool recipe transfer; it does not identify which changed parameter is causal and does not prove agent judgment. ZrS2 rerun reproduces the previous DEVELOPMENT score near3.44; previous3.40was a different blind point set, so those are not expected to be identical.

The transfer is now a separately fixed strong reference in formal E/B; no parameter was modified after observing these reruns. The fresh formal blind remains closed. E/B search can proceed under committed SUMMARY, six candidates, three complete long initializations each and unchanged paired success guards.

Near-Ef tradeoff: Zr Ef±2 median1.58417meV, outside median3.78246meV. GaS transfer Ef±2 median4.97264meV versus baseline3.57874meV (~39% worse); outside median12.53115 versus20.67250meV. The transfer fails the baseline near-Ef protection (max(1.2*3.57874,3.57874+.2)=4.29449meV). Thus it improves full/outer targets but is not uniformly better, and does not automatically qualify as an E/B search winner. All nine endpoint diagnostics are in fixed-diagnostics.json. Zr3/3, Ga transfer2/3, Ga baseline0/3 converge. Unconverged endpoints remain reported.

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
