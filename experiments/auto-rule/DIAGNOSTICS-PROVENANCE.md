# 本次诊断的数据与复现位置

主表为 [DIAGNOSTICS-ANCHOR-RANK-A.md](DIAGNOSTICS-ANCHOR-RANK-A.md)，可筛选表为 [锚点与秩诊断.xlsx](锚点与秩诊断.xlsx)。

- `diagnostics-results.json`：完整原配置、九个新增配置、锚点/所选列、27个运行收据及汇总指标。
- `rank-diagnosis.json`：原B全部坏k点、全部冻结态的能量/参与度/壳层成分、缺失方向及矩阵诊断。
- `A-metrics.json`：30个现有A结果的指标、逐壳层参考投影及原终点文件SHA256。
- `diagnostics-validation.json`：配置差异核对、现有A文件未变校验，以及新ZrS2模型训练网格傅里叶回代误差。

原计算源码归档版本为 `0ecc0209033421fff40d188615eea9c7d26b3fea`；原结果对应提交为 `c40276fa72276c202792f20e9640fd477d231eb5`。本次工作目录是 `/home/public/dftcourse3/liwensheng/autowannier-data/auto-rule-diagnostics-dev-20261120`，保留独立 `code/`、`registration.json`、`runs/`、PBS脚本、日志及模型终点；原数据目录为同级 `auto-rule-dev-20261120`。三种子为2026111921/22/23。

入库的 `diagnostic-run.py`、`diagnostic-rank.jl`、`diagnostic-Ametrics.py`、`diagnostic-report.py` 是工作目录中 `run.py`、`rank.jl`、`Ametrics.py`、`report.py` 的原样副本，使用脚本目录定位数据。复现时应放回上述工作目录，并恢复原名；其中 `registration.json` 内容保存在 `diagnostics-results.json` 的 `registration` 字段。环境由 `/home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh` 提供。Python使用 `$AW_PYTHON`，Julia使用 `$AW_JULIA --project=code`。运行器参数是九个配置名之一；运行目录已存在时会拒绝覆盖。

独立源码相对原归档仅有 `diagnostic-fixed-anchor.patch`，给选列函数增加可选的固定锚点索引。公共求解器未修改。秩诊断直接重建原算法矩阵，保存检查失败前的Q以分析；没有额外做正交化或修复矩阵，也未重新优化原B或A。

投影中的极化/附加径向分类为明确的数值基组分类，完整纳入清单在主表与JSON中；它不保证径向序号唯一对应某个原子主量子数。最高三带投影取参考AO态，因此在不同A初始化及训练网格间相同。
