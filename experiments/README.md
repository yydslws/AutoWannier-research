# 实验目录导航

当前开发看[进展](../docs/STATUS.md)，跨分支的源码、结果和 PBS 号看[实验索引](../docs/experiment-index.md)。此处收录 17 个版本化目录。原始集群路径只作定位，Mac 上不可直接访问。

## 按研究问题找代码

| 方向 | 目录 |
|---|---|
| AO 覆盖与目标 | [ao-target-coverage](ao-target-coverage/)、[gap-capacity-audit](gap-capacity-audit/)、[training-band-overlap](training-band-overlap/) |
| 三维与批量验证 | [bulk-3d](bulk-3d/)、[campaign-20261128](campaign-20261128/) |
| 自动解纠缠、联合优化与重启 | [entangled-auto](entangled-auto/)、[joint-checkpoints](joint-checkpoints/)、[restart](restart/)、[restart-e3](restart-e3/) |
| 稀疏与大体系 | [sparse-m0](sparse-m0/)、[sparse-m1](sparse-m1/) |

## 路线 A 的六组历史实验

原 29 个目录的映射见[对照表](reproduction/directory-map.csv)。归档还含 PDF、NPZ、图表和少量输入。非通用产物逐路径登记在[保留清单](../tools/experiment-artifacts.txt)。旧目录的 README 和 RESULTS 仅解释当时的代码与任务。

|目录|内容|
|---|---|
|[reproduction](reproduction/)|论文复现、原版/修正版、数值认证|
|[disentanglement](disentanglement/)|SMV、直接/冻结 SCDM、扩展与诊断|
|[log-spread](log-spread/)|standard/log、优化预算、8 种子稳定性|
|[capacity-selection](capacity-selection/)|容量、壳层、锚点、选列、秩不足修复|
|[agent](agent/)|历史 agent 与结构化对照、归因更正|
|[final-validation](final-validation/)|冻结 16 材料方案、结果与 PNG 图、正式入口配置|

以上六组属路线 A（2026-11）。其登记 / 留出协议只约束这些实验：已打开的留出结果只归档，不重复评分或用于挑配置；历史结果不回改。当前主线实验的原始数据在 w003 `autowannier-data/`，结论汇总在 [STATUS](../docs/STATUS.md)。

## 复现边界

- final24-rule、final-hybrid-rule 和 mote2-final24-diagnosis 的 README 被验证脚本读取作为登记依据。请在上级索引补充更正，保留原文。
- hf-mesh-development、prospective-six、top-band-missing-components 的 README 由对应的 report.py、archive_final.py、analyze.py 生成。此次未运行这些脚本。
- final-validation 索引的两个绝对链接指向 w003 的 PAO 检查和制图清单；需在服务器上核实。不要用本地缺失判断实验失败。
