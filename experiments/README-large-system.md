# 大体系结果（截至 2026-12-03 北京时间约 10:50）

本分支只放结果，不放代码。原始数据在 w003：
`/home/public/dftcourse3/liwensheng/autowannier-data/large-system-compare-20261202`（38 GB）和
`.../large-system-perf-20261202`（45 GB）。这里只收了结果摘要、日志、PBS 脚本和图，
筛选规则见 `experiments/select_results.py`：跳过代码副本、`raw/`、`preprocessed/`、`deeph-new/`、`mpl/`，
对比目录收 10 MB 以下文件，提速目录收 1 MB 以下文件外加 10 MB 以下的 json/csv（不收 `wannier-AO-real-space.npz` 等矩阵）。

## 1. 大体系对比 `large-system-compare-20261202/`

体系：MoS74（MoS₂ 空位）、Si63（Si 空位）、TBG76、TBG148、W54。
方法：AutoWannier（目录名 `ours`，r16 版流程）、SCDM-erfc（目录名 `vitale`）、PDWF（目录名 `pdwf`）。
三种方法用同一套 DFT、同一个独立测试集 k 点（`holdout.json`）打分。

已出的独立测试集结果（单位 meV，由 `*/*/holdout-score.json` 自动生成，见 `holdout-summary.tsv`）：

| 体系 | 方法 | η₂ | Ef±2 eV RMS | 全部目标带 RMS | 耗时 | 峰值内存 |
|---|---|---:|---:|---:|---:|---:|
| MoS74 | AutoWannier | 0.00016 | 0.00023 | 0.00043 | 7.0 h | 13.0 GB |
| MoS74 | SCDM-erfc | 0.00017 | 0.00023 | 0.00043 | 1.3 h | 9.5 GB |
| TBG76 | SCDM-erfc | 0.24 | 0.020 | 181.7 | 0.9 h | 11.3 GB |
| TBG76 | PDWF | 0.25 | 0.24 | 2651 | 1.8 h | 12.1 GB |
| TBG148 | SCDM-erfc | 0.86 | 0.059 | 182.4 | 1.1 h | 未采到 |
| W54 | SCDM-erfc | 1.49 | 1.99 | 27.2 | 1.4 h | 未采到 |

- 耗时、峰值内存取自各作业的 PBS 日志；TBG148、W54 的内存采样是中途才开始的，所以空着。
- MoS74 的目标带是孤立的，用不到解纠缠，两种方法精度一样，只能比速度：AutoWannier 慢约 5.5 倍。
- TBG 的"全部目标带 RMS"误差几乎全来自 Ef−3 到 Ef+5 eV 以外的能带，不适合拿来比，以 η₂ 和 Ef±2 eV 为准。
- `MoS74/bands.png`、`Si63/bands.png` 是两个空位体系的 DFT 能带图，已检查无异常。

**还没出的**（推送时仍在跑或排队）：AutoWannier 在 Si63、TBG76、TBG148、W54；PDWF 在 MoS74、Si63、TBG148、W54；SCDM-erfc 在 Si63。
其中 W54 的 AutoWannier 有碰到 24 小时上限的风险。W54 用的是 r16 版流程，r16 在 16 材料回测里 W 不通过（见下），
这个问题大概率也会体现在 W54 上。`TBG76/*-failed-R11` 是第一次提交失败的记录，已重提。

## 2. 大体系提速 `large-system-perf-20261202/`

`stage2/r3` … `stage2/r16` 是逐轮的提速改动与等价性检查，`stage2/*.diff` 是对应补丁。
`stage2/r16/` 是 r16 版在 16 个材料上的回测（独立测试集，和老流程比），`comparison.csv` 为汇总：

- 判定标准（回测前锁定）：全部目标带 RMS 或 η₂ 比老流程差 20% 以上，并且多出的误差超过 0.5 meV，算不通过。
- 15 个通过，**W 不通过**：全部目标带 RMS 34.6 → 79.9 meV，η₂ 37.8 → 34.6 meV，耗时 13 → 107 分钟。
- 其余 15 个三项比值的中位数：RMS 1.00，η₂ 1.00，耗时 0.92。
- W 变差的原因是 r16 新加的两条规则（WF 数等于目标带数时只做 MLWF；WF 数多于目标带数时直接做 joint）在纠缠能带上起反作用。
  修复后需要换一批没参与过回测的材料验证，不能在这 16 个上补规则再判通过。

对应代码改动在分支 `perf/large-system`，尚未在完整基准上验证，未合入 `dev-lws`。
