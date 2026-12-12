# 路线 A 归档（二维定型方法时期的规定与协议）

[原首页完整历史段](project-readme.md)保留历次对照、使用示例及旧命令。

2026-12-10 移入。这些文件约束的是路线 A（`autowannier.py select/run`、24×24 训练网格、224 开发点、26 材料一次性留出），
代码冻结在 tag `route-a-stage1-20d3a0d`。它们**不再约束**当前 `./autowannier`（fewband）主线；当前评价口径见
`report.json` 定义（[capability-matrix](../../capability-matrix.md) F 节）与 [testing](../../testing.md)。

| 文件 | 原位置 | 内容 |
|---|---|---|
| [evaluation.md](evaluation.md) | `docs/` | 11-11 统一评价协议（200 测试点、≤8 核 / Slurm 3600 s 预算） |
| [options.md](options.md) | `docs/` | `autowannier.py select` 参数与兼容性 |
| [known-evaluation-issues.md](known-evaluation-issues.md) | `docs/` | η₂ 评价器缺陷（12-03 起不再报 η₂） |
| [STAGE1-STAGE2-BOUNDARY.md](STAGE1-STAGE2-BOUNDARY.md) | `docs/` | 路线 A 第一 / 第二阶段边界 |
| [KNOWN-LIMITATIONS-route-a.md](KNOWN-LIMITATIONS-route-a.md) | `docs/KNOWN-LIMITATIONS.md` | 11-30 版限制说明（当前版见 [KNOWN-LIMITATIONS](../../KNOWN-LIMITATIONS.md)） |

“测试集只用一次、同口径对比”的原则保留在 [workflow](../../workflow.md) 的“研究原则”。
