# 参数与兼容性

推荐 `autowannier.py select --config CONFIG --deeph_dir INPUT --development-kpoints DEV224 --scdm_dir NEW_OUTPUT`。
配置最简为 `{"target_offset":4,"target_count":14}`；可用 `A`、`B` 对象固定历史规则的原池/带数/μ/σ。
开发点必须显式给出 224×3 数组，二维 z=0；老224沿用原路径点，新材料用不同随机种子生成。
`--workers` 1～8（默认4），每 worker 应单 BLAS/Julia 线程；`--julia` 或 AW_JULIA 指定解释器。

默认目标 log；显式 standard 保留旧目标。SCDM 默认冻结、Löwdin、允许最终对齐 SVD 补全；窗默认 [L−0.1,Ef+2]（绝对），显式 scdm_frozen_bounds 为相对 Ef。
底层见 [methods](../methods/README.md)。`scdm_exclude_bands` 固定输入排芯数，common_target_offset/count 固定误差目标；增加 num_wann 不改变目标。

单配置 `run` 保留孤立带 diag_all_k→find_valid_anchors→anchor→mlwf，和 SCDM 单阶段。
显式 baseline=original/fixed 时导出固定历史源码。当前无 baseline 的单配置不再隐式导出 fixed。
SMV、窗口搜索和依赖 SMV 的参考投影/窗口迁移配置会报错；复现它们请用服务器归档的 d1f420c 源码。

MLWF 后端 native/wannierjl/auto 仅单配置可选；正式 select 固定 native600/3600，g∞≤1e−6、f_tol=0、10000000迭代。
旧 multi_start 可选但不等同正式四种子确认。SOC 初猜与物理 cross-AO 对齐仅保留原孤立带选项，未证明一般性能收益。

模型插值：`autowannier.py bands --deeph_dir INPUT --scdm_dir MODEL`。
独立评价：`autowannier.py evaluate --deeph_dir INPUT --scdm_dir MODEL --offset O --occupied N --kpoints POINTS`；指标见 [evaluation](evaluation.md)。
已开封最终留出不再评估，复现只用开发集。输入、模型、完整结果/回执保存在服务器，见各组实验 README。
