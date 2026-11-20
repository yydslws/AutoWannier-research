# 数据与复现

源数据目录为 `/home/public/dftcourse3/liwensheng/autowannier-data/multistart-omega-dev-20261120`，保留原源码归档 `code/`、12个运行目录、PBS脚本、完整日志和模型终点。PBS任务为2010813（ZrS2）、2010814（GaS）。原求解器归档版本为 `0ecc0209033421fff40d188615eea9c7d26b3fea`，未改动求解器。

`existing-endpoints.json`：75个可用已有终点、36次失败清单、材料及配置内Spearman、三个来源JSON的SHA256。来源含原auto-rule、其后锚点/秩诊断、anchor-sensitivity，未将派生表重复计入。

`registration.json`：两个B16完整配置、原输入SHA256、自动锚点/所选列及六个新种子。`results.json`：12个运行收据、最小Ω选择、完整误差分布与单次初始化均值对照。`validation.json`：终点SHA256、开发点哈希、原输入哈希核对、开发误差独立重算和训练谱回代误差。表格、Excel与PNG/PDF图使用相同JSON。

先 source `/home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh`。Python使用 `$AW_PYTHON`，Julia使用 `$AW_JULIA --project=<工作目录>/code`。`existing.py`只读仓库已有结果，在提交新运行前执行。`run.py ZrS2-B16` 与 `run.py GaS-B16` 分别运行六个初始化；工作目录可用 `AW_MULTISTART_WORKDIR` 设置。全部收据完成后执行 `report.py`，输出目录可用 `AW_MULTISTART_REPORT_DIR` 设置。`existing.py`按脚本目录定位，迁移时应放在相应工作目录。运行器拒绝覆盖已存在的运行目录。

最小Ω选择不使用开发误差，也不将未收敛终点剔除。各终点按固定目标序号取排序前N带，误差与原auto-rule口径相同。总Ω沿用面内midpoint离散展宽，不是独立的三维PAO二阶矩。已有混合相关含网格、容量、配置和重复选列的影响；配置内相关仅3个或6个样本，也只作描述。
