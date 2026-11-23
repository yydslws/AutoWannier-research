# 加权 SCDM 与冻结补全

`methods.scdm_entanglement=true` 选择 erfc/gaussian/mixture 加权 SCDM。`scdm_mu`、`scdm_sigma` 为绝对 eV，sigma 必须正；默认 Löwdin AO、optimal 锚点、冻结补全和固定子空间 MLWF。
optimal 对所有训练 k 的 QR 候选列，按全网格最差 Gram 本征值择锚；可显式 gamma。列池是 `scdm_column_pool` 的 1 起始 AO 索引。

冻结窗默认绝对 [L−0.1,Ef+2]，L 由目标训练带全局最小值确定。`common_target_offset/count` 指定固定目标（offset 0 起始），不填时从输入排芯之后取 num_wann 带。
显式 `scdm_frozen_bounds` 相对 Ef，或 `scdm_frozen_halfwidth` 保留历史对称窗。
冻结完成先包含全部冻结态，再取加权投影补空间；不做 SMV，不在 MLWF 中改变子空间。
`scdm_frozen=false` 可直接构造 SCDM；`use_MLWF=false` 可关闭规范优化。

`scdm_frozen_allow_rank_deficient_alignment=true` 是当前默认。冻结完成后 Q′X 的完整 SVD UΣV† 取 UV†；零奇异方向由 SVD 任意补齐幺正，不改子空间。显式 false 恢复遇秩不足即失败。原选列秩、冻结数≤nw、补空间秩、正交和冻结投影检查不放宽。

## 当前四种子规则

正式 `autowannier.py select` 对单种子开发集选择的配置，运行四个全新随机全局规范种子 2026112211/12/13、2026112314，各3600秒 native log。
所有满足约束的有限终点中取 Ω_log 最小，不按误差或收敛预筛；精确同分取种子登记顺序靠前者；全失败则失败。
两项指标独立挑配置、独立选种子，同配置可共享确认。Ω 只用于同配置内；四种子不保证误差最小。
候选、预算、失败规则及开发点见 [final-validation](../experiments/final-validation/README.md)。

输出 H_k_wann.h5、U_optimized.h5、W_AO.h5、scdm_config.json；沿用历史文件名 disentangle-report.json 保存 SCDM/冻结/MLWF 审计，并不调用 SMV。
