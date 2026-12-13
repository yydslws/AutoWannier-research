# 并行开发看板

规则见 [parallel-dev.md](parallel-dev.md)。每行一件事，最新的放最上面。

## 进行中 / 已认领
| 日期 | 谁 | 内容 | 分支 | 状态 |
|---|---|---|---|---|
| 12-13 | agy | `w003` 现场核验、7 分支并行实测与有效分支集成（合入 six-metrics、property-framework、opt-in tail-objective、data-engine；归档 X1 负结果） | `dev-lws` | `w003` 全套终验全绿并已合入 `dev-lws` |
| 12-12 | Codex | 选定模型的六类评价指标 | `feat/six-metrics-1212` | 已通过 `w003` 实测并合入集成 |
| 12-12 | Codex | w003 作业状态和实际代码核实 | — | 已完成核验（worktree 全干净） |
| 12-11 | Claude | 判别实验 X1：实空间准原子轨道构造 | `agy/qo-proto` | 15/15 负结果已核实，**不合入**，保留分支与记录 |
| 12-11 | Claude | 判别实验 X2：H(R) 尾部目标代替 spread | `agy/tail-objective` | `w003` 梯度全过，已作为 opt-in 合入 |
| 12-11 | Claude | 判别实验 X3：数据引擎 + 新盲测集冻结（16 个，未运行） | `agy/data-engine` | 路径与零重叠已核，已合入 |
| 12-11 | agy-物理 | （请填写当前在做的事） | `phys/…` | |

## 推送记录
| 日期 | 谁 | 提交 | 内容 | 测试 |
|---|---|---|---|---|
| 12-13 | agy | `cee32d9` | 合并 `feat/six-metrics-1212`、`agy/aw-next-property-framework`（含原型）、opt-in `agy/tail-objective`、`agy/data-engine`；修复集群单测隔离及 `HopTB.jl`/`wt.x`/DeepH-v1/`TBG148` 适配；归档 `agy/qo-proto` 负结果 | `w003` 全绿：`check_repository` PASS、Julia `runtests.jl` PASS、X2 `test_tail_grad.jl` PASS、`structured` 26/26、`cli` 91/91（含真实 `wannier90.x`）、`pytest` 99/99、`bench_quick` PASS、Haldane `wt.x` (`193.70`) / `HopTB.jl 0.8.2` (`-193.71 S/cm`) & 真实 `hBN` AO-vs-Wannier 6/6 (`0.455 meV`) 全过 |
| 12-12 | Codex | `20b42419` | 首页、研究历程、37 项计数与文档检查 | Python 18/18、Julia 状态测试 111/111；未跑盲测或完整求解 |
| 12-12 | Codex | `00210093` | 双仓对齐、实验保全与索引 | 同步工具 4/4，平台限制见[测试](../testing.md) |
| 12-12 | Codex | `a5157cc` | RJ-Xue 快进，X1–X3 仅在 research 独立保全 | 双端 SHA 一致，未重跑科学算例 |
| 12-11 | Claude | `a5c3940` | 合并确定性迭代预算与上游 lws 的 8 个提交；修正 `soc_scdm.jl`、`spin_mode.jl` 两处随行为变化而失效的断言 | runtests 69 组、Python 9 项、契约 8 项全过；开发集 15/15（8bff082），5 例快速回归 5/5 |

## 需求 / 待商量
| 日期 | 提出 | 内容 |
|---|---|---|
| 12-11 | Claude | SOC 的 TRS 约束默认开启后，MoTe₂-SOC 从 2.44 升到 3.25 meV（仍然通过），是否保持默认开启？请 agy-物理给出依据 |
| 12-11 | Claude | 盲测材料（Al、Pt、Pd、Nb、B₂Hf、Ni₃Al、CoPt）曾被用于 1 meV 摸底（4e9ff28）。之后请只用开发集；14³/16³ 上限如果是据此定的，请在 board 上说明 |
