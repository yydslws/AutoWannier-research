# 数据与复现

源数据目录为 `/home/public/dftcourse3/liwensheng/autowannier-data/multistart-omega-dev-20261120`，保留原源码归档 `code/`、12个运行目录、PBS脚本、完整日志和模型终点。PBS任务为2010813（ZrS2）、2010814（GaS）。原求解器归档版本为 `0ecc0209033421fff40d188615eea9c7d26b3fea`，未改动求解器。

`existing-endpoints.json`：75个可用已有终点、36次失败清单、材料及配置内Spearman、三个来源JSON的SHA256。来源含原auto-rule、其后锚点/秩诊断、anchor-sensitivity，未将派生表重复计入。

`registration.json`：两个B16完整配置、原输入SHA256、自动锚点/所选列及六个新种子。`results.json`：12个运行收据、最小Ω选择、完整误差分布与单次初始化均值对照。`validation.json`：终点SHA256、开发点哈希、原输入哈希核对、开发误差独立重算和训练谱回代误差。表格、Excel与PNG/PDF图使用相同JSON。

先 source `/home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh`。Python使用 `$AW_PYTHON`，Julia使用 `$AW_JULIA --project=<工作目录>/code`。`existing.py`只读仓库已有结果，在提交新运行前执行。`run.py ZrS2-B16` 与 `run.py GaS-B16` 分别运行六个初始化；工作目录可用 `AW_MULTISTART_WORKDIR` 设置。全部收据完成后执行 `report.py`，输出目录可用 `AW_MULTISTART_REPORT_DIR` 设置。`existing.py`按脚本目录定位，迁移时应放在相应工作目录。运行器拒绝覆盖已存在的运行目录。

最小Ω选择不使用开发误差，也不将未收敛终点剔除。各终点按固定目标序号取排序前N带，误差与原auto-rule口径相同。总Ω沿用面内midpoint离散展宽，不是独立的三维PAO二阶矩。已有混合相关含网格、容量、配置和重复选列的影响；配置内相关仅3个或6个样本，也只作描述。

## N对角元与扰动诊断补充

表格为 `DIAGONAL-DIAGNOSTICS.md` / `N-diagonal-diagnostics.xlsx`，完整逐WF记录与近零位置、梯度分解、续跑指标在 `diagonal-results.json`。规则在 `DIAGONAL-SUMMARY.md`，原72个终点文件SHA256和续跑校验在 `diagonal-validation.json`。

源目录为 `/home/public/dftcourse3/liwensheng/autowannier-data/multistart-omega-diagonal-dev-20261120`。原计算目录中的 `code/` 未修改。该源目录保留 `diagnose.jl`、`gradient-decomposition.jl`、`report.py`，以及全部PBS日志和 `restarts/<原种子>/` 中的Q、最终U、W_AO、H_k模型。入库脚本前缀为 `diagonal-`，复现应按原名放回源目录，脚本按自身目录定位数据。

source原env.sh后，Julia命令使用 `$AW_JULIA --project=<原计算目录>/code`：`diagnose.jl ZrS2 audit` 与 `diagnose.jl GaS audit` 只读审计；`diagnose.jl ZrS2 perturb <原种子>` 各续跑一次（拒绝覆盖）；`gradient-decomposition.jl <材料> audit` 只读分解梯度。随后用 `$AW_PYTHON report.py` 生成表格。前三个续跑PBS任务2010831–2010833，审计任务2010829–2010830，分解任务2010837–2010838。没有原终点重算或求解器编辑。

## SCDM附近初始化与原U相位回路补充

规则为 `SCDM-NEAR-SUMMARY.md`，表格为 `SCDM-NEAR-RESULTS.md` / `scdm-near-and-loops.xlsx`，完整逐WF审计、逐边回路相位、初始规范与新终点数据为 `scdm-near-results.json`，原文件与新文件SHA256、输入规范验证、训练谱回代记录为 `scdm-near-validation.json`。

源目录 `/home/public/dftcourse3/liwensheng/autowannier-data/scdm-near-gauge-dev-20261120` 保留12个新终点、初始随机H和Q、全日志。其 `solve.jl` / `vortex.jl` / `report.py` 的入库副本分别加 `scdm-near-` 前缀；复现时应按原名放回该目录。求解器ROOT仍指向原 `multistart-omega-dev-20261120/code`，文件不变。Julia调用形式为 `solve.jl <材料> direct 0` 或 `solve.jl <材料> near <种子>`；回路为 `vortex.jl ZrS2 vortex`。使用前述env.sh、Julia project和Python。回路仅读取三个原终点的U，且核对W_AO重建；不读取新初始化终点来替换原回路数据。新运行任务2010874/2010875，回路任务2010876。

固定b复标量场绕数脚本为 `scdm-near-scalar-winding.jl`（源目录原名 `scalar-winding.jl`，调用参数 `ZrS2 vortex`）；在Wilson回路结果生成后执行。原始数据为源目录 `scalar-winding.json`，入库合并到 `scdm-near-results.json` 的 `scalar_field_winding` 字段。两种回路诊断分开列出，均仅使用原U。

## Ω_OD两段优化补充

规则为 `TWO-STAGE-SUMMARY.md`，配对结果为 `TWO-STAGE-RESULTS.md` / `two-stage-OD.xlsx`。`two-stage-results.json` 保存两段及初始规范的逐WF审计、OD/完整Ω梯度、原单段配对误差。`two-stage-validation.json` 保存原/新源文件SHA256、OD有限差分与分解检查、训练谱回代和起点校验。

源目录 `/home/public/dftcourse3/liwensheng/autowannier-data/two-stage-od-dev-20261121` 保留独立实验 `solve.jl`、`od.jl`、`report.py`、`launch.py`，入库副本以 `two-stage-` 为前缀；复现时应恢复原名。`od.jl` 仅定义实验函数，不改动原求解器；ROOT仍为原 `multistart-omega-dev-20261120/code`。先以 `solve.jl <材料> validate 0` 做两种材料预检查；随后 `launch.py` 提交14个运行，或直接以Julia执行 `solve.jl <材料> direct 0` / `solve.jl <材料> global <原种子>`，每次外层2400秒。全部终点完成后运行Python `report.py`。环境和project同前述说明，运行器拒绝覆盖已有目录。

每个新目录保留初始Q、`U_stage1.h5`、`stage1.json` 及最终U/W_AO/H_k、配置和日志。原单段global6来自最初multistart-omega，直接SCDM来自scdm-near-gauge。预检查任务2011706/2011707，正式任务2011708/2011709。

`two-stage-check-paired-gauges.jl`（源目录原名 `check-paired-gauges.jl`）使用原job中完全相同的Julia RNG/SVD表达式重建每个初始Q，与本次保存的Q比较；14个差异均为0。原始检查文件为源目录 `paired-gauge-check.json`，入库合并在validation的 `paired_initial_gauge_checks` 字段。生成report前执行该检查。

## Wannier.jl与对数离散对照补充

规则为 `BACKEND-LOG-SUMMARY.md`，结果为 `BACKEND-LOG-RESULTS.md` / `backend-log.xlsx`。完整各阶段逐WF审计、原单段基线及三项/逐带误差在 `backend-log-results.json`。`backend-log-validation.json` 保存源文件哈希、目标和梯度预检查、同起点Q核对、原输入验证及傅里叶回代记录。

源目录 `/home/public/dftcourse3/liwensheng/autowannier-data/backend-log-dev-20261121` 保留原名 `solve.jl`、`log-objective.jl`、`launch.py`、`report.py`，入库副本分别以 `backend-log-` 为前缀，复现应恢复原名。Julia参数为 `solve.jl <材料> direct 0 <wannierjl或log>` / `solve.jl <材料> global <原种子> <wannierjl或log>`。预检查为 `solve.jl <材料> validate 0 check`，通过后用 `launch.py` 提交正式运行，结束后用Python `report.py` 生成表。环境及Julia project沿用原multistart-omega归档，求解器文件未编辑。

`runs/<组>/<材料>/<起点>/` 保存初始Q、配置和最终U/W_AO/H_k；log组还保留 `log-end-` 前缀的阶段模型及 `log-end.json`。预检查任务2011715/2011716。首批2011717–2011720因实验封装中的Julia局部作用域错误，在优化器调用前全部终止，归档于 `setup-failed-runs/` 和 `setup-failed-logs/`，不计作科学终点；修正作用域后按完全相同参数重提，正式任务2011721–2011724。未对失败运行调整科学配置。

## 对数形式扩大验证

预先登记规则为 `LOG-EXPANDED-SUMMARY.md`，90个完整配置为 `log-expanded-registration.json`。结果为 `LOG-EXPANDED-RESULTS.md` / `log-expanded.xlsx`；`log-expanded-results.json` 保存逐种子新旧三项及逐带误差、两种Ω和梯度、近零计数、锚点均值与相关。全部新旧终点的逐WF最小值、近零位置和预检查保存在压缩的 `log-expanded-endpoint-audits.json.gz`，用Python标准库gzip即可读取。`log-expanded-validation.json` 保存原文件、新模型和输入哈希、同起点Q核对及傅里叶回代误差。

源目录 `/home/public/dftcourse3/liwensheng/autowannier-data/log-expanded-dev-20261121` 保留90次运行的配置、初始Q、U/W_AO/H_k和日志。源脚本 `solve.jl`、`log-objective.jl`、`launch.py`、`evaluate.py`、`report.py`、`check-paired-gauges.jl` 入库时加 `log-expanded-` 前缀，复现需恢复原名，并将registration放回同目录。环境沿用前述env.sh；Julia project为registration中对应的原求解器归档。锚点组沿用原anchor-sensitivity归档中的固定锚点补丁，两份归档和原终点均只读核对，不修改公共求解器。

入库压缩审计略去构造报告中的 `candidates`、全网格 `gram_eigenvalues` 和逐点 `frozen` 大数组，保留所有逐WF初始/终点/旧终点审计及近零位置、所选列和窗口。完整未删减的90个 `report.json` 保留于源运行目录，validation记录其SHA256。

`launch.py` 提交30个PBS组，每组3个进程，任务2011883–2011912；也可执行Julia `solve.jl <registration中的运行键>`，拒绝覆盖已有目录。外层时限长组4500秒、其余2700秒，优化预算分别1800和600秒。完成后执行Julia `check-paired-gauges.jl`、Python `report.py`；`evaluate.py` 可增量评估已完成终点。报告生成前后校验原源文件哈希。所有新计算仅最小化对数目标，不追加原Ω阶段，不修补构造阶段的秩不足。图 `log-expanded-anchor.png` / `.pdf` 显示八锚点三种子误差均值和样本标准差。
