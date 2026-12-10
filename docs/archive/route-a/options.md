# 参数与兼容性

推荐 `autowannier.py select --config CONFIG --deeph_dir INPUT --development-kpoints DEV224 --scdm_dir NEW_OUTPUT`。
配置统一用 `target`；以下三种方式互斥：

```json
{"target": {"offset": 4, "count": 14}}
{"target": {"orbitals": "Mo:d, Se:p"}}
{"target": {"energy": [-6, 2], "reference": "fermi"}}
```

`offset` 从 0 开始。轨道按元素选完整第一径向壳层（`Mo:d2` 指第二径向），目标带数等于所选 AO 数；训练网格平均 Löwdin 投影权重最大的连续 N 带区间为固定目标，同分选较低带。能量范围默认相对物理 Ef，也可 `reference="absolute"`；取训练网格上曾落入闭区间的带，必须构成非空连续区间。解析结果写入 run.json 的 target_offset/count，开发点不参与目标定义。轨道/能量目标的容量检查和冻结均限定于选定输入带（排除下方带时记录 scdm_frozen_clip_to_manifold=true），支持位于价带内部或下界带能量交叠的情况；误差仍用固定带区间，不能解释成每点动态能量筛选。历史 offset/count 仍要求下方全局能隙。

`reference`、`expanded` 对象固定历史规则的原池/带数/μ/σ；兼容旧 target_offset/count 和 A/B。新旧同一字段同时出现会报错。历史 SMV/窗口搜索及固定 native 流程不使用的参数在选择预设入口删除，不再传给求解器。
开发点必须显式给出 224×3 数组，二维 z=0；老224沿用原路径点，新材料用不同随机种子生成。
`--workers` 1～8（默认4），每 worker 应单 BLAS/Julia 线程；`--julia` 或 AW_JULIA 指定解释器。

默认目标 log；显式 standard 保留旧目标。SCDM 默认冻结、Löwdin、允许最终对齐 SVD 补全；窗默认 [L−0.1,Ef+2]（绝对），显式 scdm_frozen_bounds 为相对 Ef。
底层见 [methods](../../../methods/README.md)。`scdm_exclude_bands` 固定输入排芯数，common_target_offset/count 固定误差目标；增加 num_wann 不改变目标。

单配置 `run` 保留孤立带 diag_all_k→find_valid_anchors→anchor→mlwf，和 SCDM 单阶段。
显式 baseline=original/fixed 时导出固定历史源码。当前无 baseline 的单配置不再隐式导出 fixed。
SMV、窗口搜索和依赖 SMV 的参考投影/窗口迁移配置会报错；复现它们请用服务器归档的 d1f420c 源码。

MLWF 后端 native/wannierjl/auto 仅单配置可选；正式 select 固定 native600/3600，g∞≤1e−6、f_tol=0、10000000迭代。
旧 multi_start 可选但不等同正式四种子确认。SOC 初猜与物理 cross-AO 对齐仅保留原孤立带选项，未证明一般性能收益。

模型插值：`autowannier.py bands --deeph_dir INPUT --scdm_dir MODEL`。
独立评价：`autowannier.py evaluate --deeph_dir INPUT --scdm_dir MODEL --offset O --occupied N --kpoints POINTS`；指标见 [evaluation](evaluation.md)。
已开封最终留出不再评估，复现只用开发集。输入、模型、完整结果/回执保存在服务器，见各组实验 README。

开发集单因素实验及按 k 点冻结/μ 的定义见 [实验协议](../../../experiments/final-validation/development-ablation.md)。这些策略目前显式选择，默认流程保持原规则。
