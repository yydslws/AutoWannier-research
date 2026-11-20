# 数据与复现

源数据目录：`/home/public/dftcourse3/liwensheng/autowannier-data/anchor-sensitivity-dev-20261120`，保留独立源码 `code/`、PBS脚本、完整日志、24个运行目录及模型终点。原自动规则输入与参数保存在 `registration.json`，新配置仅增加 `scdm_anchor_fixed_index`。

`ranking.json` 保存全部256个训练点的排序和选列。`results.json` 保存每次运行收据、三种子统计和相关系数。`validation.json` 保存训练谱傅里叶回代校验。`TABLES.md`、Excel及图表均由这些结果生成。图中误差条为三个初始化的样本标准差；标注数字为锚点排名。

脚本按 `rank.jl` → `launch.py` → 等待24个收据完成 → `report.py` 的顺序执行。先 source `/home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh`。Python使用 `$AW_PYTHON`；Julia使用 `$AW_JULIA --project=<工作目录>/code`。默认工作目录是上述源数据目录，迁移时可设置 `AW_ANCHOR_WORKDIR`。运行目录已存在时运行器拒绝覆盖，重新提交前须选择新工作目录。

独立 `code/` 来自 auto-rule 的归档版本 `0ecc0209033421fff40d188615eea9c7d26b3fea`，沿用上一轮诊断的固定锚点补丁。该文件的完整副本为 `fixed-anchor-scdm_entanglement.jl`，应放回归档源码的 `scdm_entanglement.jl`。公共求解器未修改。MLWF及所有科学参数保持原B16设置，不因结果失败或未收敛而追加修补。

此处只有8个按判据排名选取的锚点有误差结果。相同列、对称锚点和同分会使这些样本相互关联，相关系数只用于描述，不报告独立随机样本假设下的显著性。
