# 从 DeepH 输入到模型验收

以下按 `a5c3940` 集成后的调用顺序描述，供定位代码和排查失败。历史方案与设计取舍见[原架构草案](archive/2026-12-11/architecture.md)。

## 1. 入口与分层分工

仓库坚持**唯一主力建模器（Julia）+ 统一下游物性引擎（Python `physics/`）+ 统一用户入口（`./autowannier`）**：

- `./autowannier <deeph_dir> -o <out_dir> ...` → [fewband.jl](../workflow/fewband.jl)（Julia 建模引擎：自动选带、稀疏求解、解纠缠、局域化、独立 k 点验收、输出保留策略与磁盘占用统计）
- `./autowannier check <out_dir> ...` → [physics_check.py](../tools/physics_check.py)（基于 `physics/` 的快速物理体检）
- `./autowannier property <model_dir> ...` → [physics/cli.py](../physics/cli.py)（40 项下游物性计算、AO 交叉验证与外部后端对接）

[fewband_lib.jl](../workflow/fewband_lib.jl) 负责解析参数、选择配置文件、定义目标、判定验收以及执行 `--output-policy`（`minimal`/`research`/`debug`，默认 `research`）与 `disk_usage` 统计。显式 CLI 参数优先，旧版 JSON 配置不参与此路径。

- [dock_bridge.jl](../workflow/dock_bridge.jl) 通过外部命令处理 `--from-dft`；直接提供 DeepH 数据时跳过转换。
- [input_validate.jl](../workflow/input_validate.jl) 检查厄米性、Γ 点重叠矩阵正定性和周期方向。Γ 点检查不能证明全网格正定。
- [spin_mode.jl](../workflow/spin_mode.jl) 区分无自旋、共线、非磁旋量与非共线磁性。共线按通道运行；非磁 SOC 默认开启 `soc_trs_enforce`，破缺 TRS 的磁性路径关闭 Kramers 配对和该约束。

## 2. 参考谱、目标与重叠

[solver_backend.jl](../workflow/solver_backend.jl) 管理求解后端；[inertia.jl](../workflow/inertia.jl) 用 MKL Pardiso 计数。稀疏与分布式求解有独立依赖。缓存命中不能替代对输入、版本和模型参数的记录。

程序从明确的带数、能窗或自动目标确定需要拟合的空间。`--target auto` 表示没有手工指定目标窗，网格、容差、后端仍可能由用户指定。区分目标参数与其他手工参数。

[kmesh.jl](../kmesh.jl) 负责网格与邻点。发现 OpenMX 输入、维度不超过 256 且配置允许时尝试[精确 PAO 积分](../tools/exact_overlaps.py)。记录实际 `overlap_mode` 和位置矩阵来源；受输入、维度或自检限制时可能使用中点近似。

## 3. 构造与恢复

| 步骤 | 做什么 | 排查入口 |
|---|---|---|
| 初筛 | 尝试初始子空间、候选容量和优化预算 | [求解任务](../jobs/job_scdm_entanglement.jl)、[PDWF 壳层](../workflow/pdwf_shells.jl) |
| 补充搜索 | 条件触发 SCDM、SMV、联合优化、多外窗与 AO 反馈；部分路径可能被跳过 | [控制器 build](../workflow/fewband.jl)、[子空间优化](../subspace_opt.jl) |
| 网格精化 | 在受限预算内加密，比较相同选择点上的误差 | 查看 `controller`、候选记录和警告 |
| 独立验收 | 固定入选模型，再于留出点计分 | 对比 `selection_metrics` 与 `holdout_validation`，核实 `validation_set_source` |

## 4. 输出保留策略、磁盘统计与诊断

`judge_quality` 检查目标 RMS、未匹配目标态和假带，`check_files` 检查五项非空文件。`report.json` 区分计算过程、文件完整性和物理验收，同时记录 `software_version`、`output_policy`、`controller.selection_rationale` 与 `disk_usage`（含清理前后字节数、回收比例及分类统计）；所有候选方案参数、指标、选择依据与失败诊断另写入 `candidates_summary.json`。

默认采用 `research` 策略：完整保留最终入选方案的大型矩阵（`W_AO.h5`、`H_k_wann.h5`、`U_optimized.h5` 及 `wannier90_*`）和候选方案轻量元数据，自动清理未入选候选的大型矩阵与临时文件；`minimal` 进一步精简为最小交付集；`debug` 完整保留全部候选矩阵。外部共享缓存（`AW_EIGEN_CACHE`）只做只读统计，永不被策略删除。退出码见[首页](../README.md)。关闭留出验证时不得将选择集成绩标成独立验证。

[Wannier90 桥接](../workflow/w90_bridge.jl) 是可选复核。默认在存在 `wannier90.x` 时触发；强制导出不保证外部程序可运行。`check` 和 `property` 是基于 [`physics/`](../physics/__init__.py) 的下游物性分析，不能代替模型验收。
