# disentanglement

SMV 搜窗曾大幅改善近 Ef 误差，但 SCDM→SMV 未保住远 Ef 精度；因此最终采用非迭代冻结补全与固定子空间 MLWF。SMV 及其窗口搜索现已从当前实现删除，历史结论保留为条件实验。

## 数据与版本

整理前代码/全部实验：`d1f420cec860695725e81717293f5c94f9e3bce0`。原件（含原始 JSON、gz、回执、运行脚本、原 README、表格/Excel）完整归档：

`/home/public/dftcourse3/liwensheng/autowannier-data/dev-lws-cleanup-20261123/experiments-before/`。本组子目录：window-search, scdm-entanglement, scdm-smv, frozen-scdm, frozen-scdm-extension。

校验清单：`/home/public/dftcourse3/liwensheng/autowannier-data/dev-lws-cleanup-20261123/archive-manifest.json`。计算输出原始路径仍见各原 README/registration；不移动正在引用的服务器数据。

## 关键结果

### window-search

| 材料 | 默认窗口 | 自动选窗（中位数 [min, max]） |
|---|---:|---:|
| MoTe2 | 153.7 | 1.24 [1.22, 1.25] |
| MoS2 | 983.1 | 0.249 [0.248, 0.463] |
| SnSe2 | 2516 | 0.209 [0.202, 55.8] |
| ZrS2 | 1506 | 0.176 [0.118, 0.577] |
| GaS | 3673 | 3.70 [3.50, 35.1] |

完整结论、限制和后续更正：服务器原件 `window-search/README.md`。

### scdm-entanglement

|材料|核/表示/锚点|全目标RMS meV|Ef±2eV RMS meV|
|---|---|---:|---:|
|ZrS2|erfc / PAO / optimal|98.559|0.410|
|ZrS2|erfc / Lowdin / optimal|78.056|0.314|
|ZrS2|erfc / Lowdin / Gamma|46.207|0.474|
|ZrS2|gaussian / PAO / optimal|3784.131|2643.237|
|MoTe2|erfc / PAO / optimal|1.563|1.646|
|MoTe2|erfc / Lowdin / optimal|1.402|1.492|
|MoTe2|gaussian / PAO / optimal|617.379|627.625|

|材料|SMV配置|全目标RMS meV|Ef±2eV RMS meV|
|---|---|---:|---:|
|ZrS2|default|22158.186|760.954|
|ZrS2|random6 seed1901|229.244|38.102|
|ZrS2|random6 seed1902|413.713|0.546|
|ZrS2|random6 seed1903|150.490|2.041|
|MoTe2|default|518.429|138.565|
|MoTe2|random6 seed1901|1.670|1.992|
|MoTe2|random6 seed1902|1.670|1.992|
|MoTe2|random6 seed1903|1.670|1.992|

完整结论、限制和后续更正：服务器原件 `scdm-entanglement/RESULTS.md`。

### scdm-smv

|方法|开发全目标|开发近Ef|留出全目标|留出近Ef|留出远Ef|实际秒/次中位数|
|---|---:|---:|---:|---:|---:|---:|
|A-smv|229.2358|2.0405|229.6035|2.0863|256.0886|63.3688|
|B-pao|281.0251|62.8194|195.0227|41.3707|217.1052|35.4443|
|C-lowdin|114.0309|21.2619|81.5990|13.4636|91.0016|26.2998|
|D-seeded|232.5999|1.6212|233.4147|1.3656|260.3572|71.2841|

|窗口|A|D|D残差|D严格收敛|
|---|---|---|---:|---|
|2026111901|229.6035/37.1195/256.0886|233.4147/37.2457/260.3572|9.93e-08|True|
|2026111902|414.5958/0.5895/463.6356|414.7153/1.3656/463.7688|2.27e-07|False|
|2026111903|166.6368/2.0863/186.3443|167.3075/1.1797/187.0963|9.97e-08|True|

完整结论、限制和后续更正：服务器原件 `scdm-smv/RESULTS.md`。

### frozen-scdm

|材料|方法|全目标|Ef±2eV|远Ef|全目标max|近Ef max|
|---|---|---:|---:|---:|---:|---:|
|ZrS2|direct|77.9651|12.1574|86.8226|1064.0093|125.7736|
|ZrS2|frozen|43.7327|4.6720|48.7634|485.8799|39.5922|
|MoTe2|direct|1.8021|1.7807|1.8168|17.1159|11.8650|
|MoTe2|frozen|1.7836|1.7717|1.7919|17.1159|11.8650|

|材料|方法|开发全目标|开发近Ef|训练全目标|训练近Ef|
|---|---|---:|---:|---:|---:|
|ZrS2|direct|114.031|21.2619|77.3692|12.0569|
|ZrS2|frozen|60.5486|7.13873|1.33675e-05|2.01618e-11|
|MoTe2|direct|1.70589|1.9474|0.312469|0.174331|
|MoTe2|frozen|1.64003|1.93113|2.06831e-09|1.74026e-11|

完整结论、限制和后续更正：服务器原件 `frozen-scdm/RESULTS.md`。

### frozen-scdm-extension

| 材料 | 方法 | 全部目标带 | Ef±2eV | 远离Ef |
|---|---|---:|---:|---:|
| ZrS2 | 直接SCDM | 78.908 | 12.383 | 88.237 |
| ZrS2 | 冻结补足 | 55.563 | 5.921 | 62.217 |
| ZrS2 | 冻结补足+MLWF (n=2) | 28.470 (24.860–32.080) | 6.186 (5.475–6.897) | 31.762 (27.731–35.793) |
| MoTe2 | 直接SCDM | 1.859 | 1.656 | 1.988 |
| MoTe2 | 冻结补足 | 1.826 | 1.643 | 1.944 |
| MoTe2 | 冻结补足+MLWF (n=3) | 1.490 (1.489–1.491) | 1.220 (1.220–1.220) | 1.653 (1.652–1.655) |
| GaS | 直接SCDM | 75.166 | 62.985 | 76.207 |
| GaS | 冻结补足 | 73.057 | 57.429 | 74.353 |
| GaS | 冻结补足+MLWF (n=3) | 18.787 (18.442–19.216) | 4.368 (3.922–4.941) | 19.601 (19.227–20.059) |
| MoS2 | 直接SCDM | 0.472 | 0.514 | 0.453 |
| MoS2 | 冻结补足 | 0.472 | 0.514 | 0.453 |
| MoS2 | 冻结补足+MLWF (n=3) | 0.314 (0.314–0.314) | 0.253 (0.253–0.253) | 0.337 (0.337–0.337) |
| SnSe2 | 直接SCDM | 1.325 | 1.102 | 1.406 |
| SnSe2 | 冻结补足 | 1.324 | 1.095 | 1.407 |
| SnSe2 | 冻结补足+MLWF (n=3) | 0.815 (0.813–0.815) | 0.238 (0.238–0.238) | 0.954 (0.953–0.954) |

完整结论、限制和后续更正：服务器原件 `frozen-scdm-extension/THREE-ERRORS.md`。

## 怎么重跑

历史协议的脚本已归档，不用新默认值覆盖历史配置。导出整理前快照（包含原目录及脚本），按其原 README 的登记预算/输入与环境运行：

```bash
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
mkdir -p "$AW_DATA/replay/d1f420c"
git archive d1f420c | tar -x -C "$AW_DATA/replay/d1f420c"
```

留存的单模型配置放在本目录 `configs/`；用其显式历史字段和对应版本运行 `autowannier.py run --config CONFIG --deeph_dir INPUT --scdm_dir NEW_OUTPUT`。固定基线须显式写 `baseline=original/fixed`；更早 fixed 表须导出对应提交。已开封留出结果仅从归档表读，不重新开封或据此调整任何配置。

`configs/*-registered.json` 是从原登记中提取、去重的配置列表（`ids` 保留原登记键），不含原始结果/回执。历史复现先按所选条目的 `config` 导出单个 JSON，再用所登记版本运行；其运行种子和预算以原协议为准，不拿当前默认值覆盖历史。
