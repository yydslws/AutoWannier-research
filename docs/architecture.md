# 从 DeepH 输入到模型验收

以下按当前 `dev-lws` 主线调用顺序描述，供定位代码和排查失败。早期架构草案保留在 git 历史中供追溯。

## 1. 入口与分层分工

仓库坚持**唯一主力建模器（Julia）+ 统一下游物性引擎（Python `physics/`）+ 统一用户入口（`./autowannier`）**：

- `./autowannier <deeph_dir> -o <out_dir> ...` → [fewband.jl](../workflow/fewband.jl)（Julia 建模引擎：自动选带、稀疏/分布式求解、解纠缠、局域化、输出保留策略与磁盘统计）
- `./autowannier preflight <deeph_dir> ...` → [preflight.jl](../tools/preflight.jl)（建模前结构、稀疏度、$E_F$ 与能窗预检）
- `./autowannier check <out_dir> ...` → [physics_check.py](../tools/physics_check.py)（基于 `physics/` 的基础一致性检查）
- `./autowannier property <model_dir> ...` → [physics/cli.py](../physics/cli.py)（下游物性与外部软件接口；**本阶段按现状保留，不再继续投入扩展**）

[fewband_lib.jl](../workflow/fewband_lib.jl) 负责解析参数、选择配置文件、定义目标、判定验收以及执行 `--output-policy`（`minimal`/`research`/`debug`，默认 `research`）与 `disk_usage` 统计。显式 CLI 参数优先，旧版 JSON 配置不参与此路径。

- [dock_bridge.jl](../workflow/dock_bridge.jl) 通过外部命令处理 `--from-dft`；直接提供 DeepH 数据时跳过转换。
- [input_validate.jl](../workflow/input_validate.jl) 检查厄米性、Γ 点重叠矩阵正定性和周期方向。Γ 点检查不能证明全网格正定。
- [spin_mode.jl](../workflow/spin_mode.jl) 区分无自旋、共线、非磁旋量与非共线磁性。共线按通道运行；非磁 SOC 默认开启 `soc_trs_enforce`，破缺 TRS 的磁性路径关闭 Kramers 配对和该约束。

## 2. 参考谱、目标与重叠

[solver_backend.jl](../workflow/solver_backend.jl) 管理求解后端；[inertia.jl](../workflow/inertia.jl) 用 MKL Pardiso 计数。稀疏与分布式求解有独立依赖。缓存命中不能替代对输入、版本和模型参数的记录。

程序从明确的带数、能窗或自动目标确定需要拟合的空间。`--target auto` 表示没有手工指定目标窗，网格、容差、后端仍可能由用户指定。区分目标参数与其他手工参数。

[kmesh.jl](../kmesh.jl) 负责网格与邻点。存在 PAO 输入且配置允许时可调用[精确 PAO 积分](../tools/exact_overlaps.py)（旧版 `d.n <= 256` 硬编码门槛已移除，详见 [HARDCODED_CUTOFF_AUDIT.md](HARDCODED_CUTOFF_AUDIT.md)），并记录实际 `overlap_mode` 与位置矩阵来源。

## 3. 构造与恢复

| 步骤 | 做什么 | 排查入口 |
|---|---|---|
| 初筛 | 尝试初始子空间、候选容量和优化预算 | [求解任务](../jobs/job_scdm_entanglement.jl)、[PDWF 壳层](../workflow/pdwf_shells.jl) |
| 补充搜索 | 条件触发 SCDM、SMV、联合优化、多外窗与 AO 反馈；部分路径可能被跳过 | [控制器 build](../workflow/fewband.jl)、[子空间优化](../subspace_opt.jl) |
| 网格精化 | 在受限预算内加密，比较相同选择点上的误差 | 查看 `controller`、候选记录和警告 |
| 严格离网评估 | 在不含构造网格、选择点及 TRS 等价点的离网 $k$ 点上与精确 AO 对照 | 运行 [eval_offgrid.py](../tools/eval_offgrid.py) 并经 [update_results_csv.py](../tools/update_results_csv.py) 汇总至 [results.csv](data/results.csv) |

## 4. 输出保留策略、磁盘统计与诊断

`judge_quality` 检查目标 RMS、未匹配目标态和假带，`check_files` 检查五项非空文件。`report.json` 区分计算过程、文件完整性和物理验收，同时记录 `software_version`、`output_policy`、`controller.selection_rationale` 与 `disk_usage`（含清理前后字节数、回收比例及分类统计）；所有候选方案参数、指标、选择依据与失败诊断另写入 `candidates_summary.json`。

默认采用 `research` 策略：保留最终入选方案的 `wannier90_*`、`H_k_wann.h5`、`U_optimized.h5` 与 `w_ao_reconstruction_manifest.json`（全量 `W_AO.h5` 在 `minimal`/`research` 下默认按需开启 `--save-w-ao`，`debug` 下默认保留），自动清理未入选候选临时文件；外部共享缓存（`AW_EIGEN_CACHE`）仅作只读统计，永不被策略删除。程序返回码见[首页](../README.md)；正式科研评估不设通过/不通过硬阈值，统一以 `tools/eval_offgrid.py` 写入 [results.csv](data/results.csv) 的离网数值为准。

[Wannier90 桥接](../workflow/w90_bridge.jl) 现为显式可选（默认跳过，传 `--benchmark-external` 才调用外部 `wannier90.x` SMV 对照）。`check` 和 `property` 不能替代严格离网能带评估。
