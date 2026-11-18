# MLWF 收敛预算与优化后端

**结论：有用的局限性结论，信号中等。** 现有优化器在三分之一的情况下达不到梯度阈值，MoTe2-SOC 在所有试过的优化方式上都不收敛；换优化器不能解决问题。

## 问题

MLWF/SMV 需要多少优化预算才能可靠收敛？LBFGS 或 Armijo 线搜索能否替代默认的 native CG？

## 设置

- 优化方式：native CG（默认）、LBFGS、Armijo 线搜索（后两者只存在于当时的实验脚本，不是公开选项）。
- 模型：MoTe2、MoTe2-SOC、SnS2 等，每个三个种子，每种方式共 30 条轨迹。
- 收敛标准：投影梯度 g ≤ 1e-5；同时报告误差。

## 结果

| 优化方式 | g ≤ 1e-5 |
|---|---:|
| native | 18/30 |
| LBFGS | 18/30 |
| Armijo | 18/30 |

- MoTe2-SOC：三种方式都是 0/3 收敛，误差中位数 8.3–10.4 meV。
- MoTe2 非 SOC、SnS2：三种方式都是 3/3 收敛，误差无显著差别。
- 这个预算下无法给出能保证 ≥ 90% 覆盖率的有限推荐预算。
- LBFGS/Armijo 速度门槛通过，但没有通过全部三个 Γ 点判据，所以默认保持 native。
- 由此定下的默认值：开启方法时 `disentangle_seconds` 缺省为不限时；迭代上限和梯度阈值不变。

## 信号强度和注意事项

- **中等**：结论是"做不到"，属于局限性结论，但实验设计干净（跑前冻结判据、三种方式配对）。
- Γ 诊断：困难端点上有微小的对角重叠，native 与 Wannier.jl 的导数在这些点上有差异；"相位在 ±π 端点"的假设没有得到支持。不收敛的根源还没有定位。
- 这解释了为什么 [original-vs-fixed](../original-vs-fixed/)、[window-search](../window-search/) 里很多运行是函数值停止而不是梯度收敛。

## 重跑

状态：可选，暂不补配置。LBFGS/Armijo 只在旧实验脚本里，重跑需要从旧仓库取回脚本。最值得复查的是 MoTe2-SOC 为什么不收敛，可以从 [original-vs-fixed](../original-vs-fixed/) 的 SOC 配置出发。

## 证据位置

- 旧仓库 [`release/structured@8477552:experiments/convergence-budget`](https://github.com/yydslws/AutoWannier-lws/tree/847755274ce45746656e9ce188a18ebbc4c8f02f/experiments/convergence-budget)（`RESULTS.md`、`DIAGNOSIS.md`、`validation.json`）
- 服务器原始数据：`/share/lws/projects/autowannier/control/convergence-budget-20261113/`
