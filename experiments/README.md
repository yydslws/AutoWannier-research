# 实验索引

仓库保留结论、关键小表、可重跑配置，以及 final-validation 的 18 张 PNG 结果图；PDF 和 NPZ 缓存只放服务器。原 29 个目录合并为以下六组；逐目录映射见 reproduction/directory-map.csv。完整原件与 SHA256 清单在 `/home/public/dftcourse3/liwensheng/autowannier-data/dev-lws-cleanup-20261123/`。历史更正见 [findings](../docs/findings.md)。

|目录|内容|
|---|---|
|[reproduction](reproduction/)|论文复现、原版/修正版、数值认证|
|[disentanglement](disentanglement/)|SMV、直接/冻结 SCDM、扩展与诊断|
|[log-spread](log-spread/)|standard/log、优化预算、8 种子稳定性|
|[capacity-selection](capacity-selection/)|容量、壳层、锚点、选列、秩不足修复|
|[agent](agent/)|历史 agent 与结构化对照、归因更正|
|[final-validation](final-validation/)|冻结 16 材料方案、结果与 PNG 图、正式入口配置|

后续开发在 dev-lws；先登记协议再运行，不回改历史结果。已打开的留出结果只归档，不重复评分或用于挑配置。
