# 方法与入口（路线 A：`autowannier.py`）

> 本页是路线 A 旧入口 `autowannier.py select/run` 的开关说明（2026-11）。当前主线 `./autowannier`（`workflow/fewband.jl`）不读这些开关，它有自己的四阶段恢复链（含 PDWF、SMV、联合优化、多外窗），见 [README](../README.md) 与 [能力矩阵](../docs/capability-matrix.md)。下文“已删除”“默认”都只就 `autowannier.py` 而言。

当时的推荐流程是 `autowannier.py select`：14 个固定候选→开发集分别挑全目标/Ef±2配置→每配置四种子→最小 Ω_log。
全部 16×16，筛选 native600 s，确认 native3600 s。完整规则、目标、结果见 [顶层 README](../README.md)。

单配置用 `autowannier.py run`。当前默认 `spread_form=log`；SCDM 开关启用时默认 `use_MLWF=true`、`scdm_frozen=true`、`scdm_basis=lowdin`、`scdm_frozen_allow_rank_deficient_alignment=true`。
省略冻结窗时，作业准备训练谱后计算绝对 [L−0.1,Ef+2]；显式 `scdm_frozen_bounds`（相对物理 Ef）或 `scdm_frozen_halfwidth` 优先。
冻结数超过 nw、原选列或补空间秩不足仍失败。SVD 开关仅允许最终 Q′X 零奇异方向幺正补全，不改变冻结子空间。

|开关|作用|证据边界|
|---|---|---|
|[scdm_entanglement](scdm_entanglement.md)|加权选列、非迭代冻结补全、子空间内 MLWF|最终非 SOC 二维流程|
|[column_select_by_spread](column_select_by_spread.md)|孤立带选列|非通用改进保证|
|[multi_start](multi_start.md)|旧的规范多初值|不同于 select 的四独立种子规则；历史无稳定收益|
|[soc_init_from_nonsoc](soc_init_from_nonsoc.md)|孤立带 SOC 初猜|未建立合法性能对照|
|[align_to_reference_gauge](align_to_reference_gauge.md)|物理 cross-AO overlap 的参考对齐|不做 SMV；未证明性能收益|

开关默认关闭，未知开关/非布尔值报错；SCDM 与其他方法互斥。
后端 native（默认）/wannierjl/auto 可显式选择，select 固定 native。
`autowannier.py` 中 SMV 及其窗口搜索、scdm_seed_smv、project_to_reference、reuse_window 已删除，配置显式报错；历史重跑使用归档源码。（fewband 主线另有独立的 SMV 恢复候选。）

显式 `baseline=original/fixed` 且不开方法时运行固定历史源码，保留历史 standard 及其他默认值；省略 baseline 的当前代码不再隐式导出 fixed。
`spread_form=standard`、`scdm_frozen_bounds=[-2,2]`、对齐补全 false 也可在当前单模型流程中显式设置。
