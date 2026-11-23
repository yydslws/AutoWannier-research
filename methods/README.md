# 可选方法

所有方法都是可选功能，**默认关闭**，在配置的 `methods` 里显式写 `true` 才开启。全部关闭时，入口直接运行固定的修正基线（`fixed`，见 [baselines/](../baselines/README.md)），不经过下面任何一个方法的代码。

开关值必须是 JSON 布尔值；写错名字会直接报错。由 `switches.py` 统一解释。旧名字仍然能用，会打印弃用提示。

## 开关一览

| 开关 | 旧名 | 做什么 | 证据 |
|---|---|---|---|
| [`auto_window`](auto_window.md) | `smv_window_search` | 纠缠带自动搜索解纠缠窗口 | **有效** |
| [`column_select_by_spread`](column_select_by_spread.md) | `c2` | SCDM 选列时选初始展宽最小的候选 | 有潜力，未对照 |
| [`multi_start`](multi_start.md) | `multistart` | 多个初始规范，取 Ω 最小 | 无收益 |
| [`soc_init_from_nonsoc`](soc_init_from_nonsoc.md) | `spin_double` | 用收敛的非 SOC 模型自旋加倍作 SOC 初猜 | 未测 |
| [`align_to_reference_gauge`](align_to_reference_gauge.md) | `gauge_transport` | 跨构型时把规范对齐到参考结构 | 有潜力，未对照 |
| [`project_to_reference`](project_to_reference.md) | `reference_subspace` | 跨构型时先投影到参考子空间再解纠缠 | 有潜力，未对照 |
| [`reuse_window`](reuse_window.md) | `window_transfer` | 沿用另一个结构选好的窗口 | 有潜力，未对照 |

证据的含义：**有效** = 在冻结判据下对多个材料有可重复的改进；**有潜力** = 有正面结果，但只在一个材料或一组构型上，或者没有和修正基线直接对照；**无收益** = 测过，没看到改进；**未测** = 还没有合法的对照。误差和收敛分开判断。

已移除的旧开关：

- `formal_grid`：窗口搜索本来就在正式 k 网格上进行，开关没有作用，现在读到时忽略并提示。粗网格选窗已删除，配置里出现 `window_search_mesh` 会报错。
- `target_energy`：不是算法，改成普通配置项 `"target_energy_range": [lower, upper]`（相对物理费米能级，单位 eV），映射到 `Emin` / `Emax`。它不算方法，不会让入口离开基线。旧写法 `methods.target_energy` + `target_energy_range_eV` 仍然能读。

## 组合规则

- `project_to_reference` 开启时优先走投影流程；`reuse_window` 开启时优先用沿用的窗口。这两种固定约束都会禁用随机选窗。
- `column_select_by_spread` 只作用于孤立带选列，SMV 和投影流程不调用它。
- 跨构型的两个方法共用参考输入：`W_AO` 形状为 AO×Wannier×k，`cross_overlap` 形状为 AO_ref×AO_target×k，按 Julia 顺序读写。参考结构要在评价前固定，输入文件只读。

## 与基线比较

新方法的收益只能相对 `fixed` 基线、在相同设置下表述。不要把原版 → 修正版的改进（见 [experiments/original-vs-fixed](../experiments/original-vs-fixed/)）算成新方法的收益。

注意：开启任意方法时运行的是当前代码，它已经包含本征值/本征向量配对修正；`fixed` 基线还不包含（这个修正在认证中，见 [experiments/fixed-baseline-certification](../experiments/fixed-baseline-certification/)）。因此"开方法"和"全关"的对照目前多了这一处差异。

## 优化预算和后端

- `mlwf_backend` 可选 `native`（默认）、`wannierjl`、`auto`。收敛预算实验里另外试过 LBFGS 和 Armijo 线搜索（只存在于当时的实验脚本），三者收敛覆盖率相同（18/30），所以默认保持 native，见 [experiments/convergence-budget](../experiments/convergence-budget/)。
- 开启方法时，`disentangle_seconds` 缺省为不限时；显式值优先。迭代上限和梯度阈值不变。
- `mlwf_f_tol` 默认保持 1e-5。在 MoTe2-SOC 上设成 0（强制跑到梯度收敛）会让 Ω 更小，但 Ef ± 2 eV 误差翻倍，见 [experiments/multistart](../experiments/multistart/)。

## SCDM 解纠缠（新增，实验验证中）

`scdm_entanglement` 默认关闭；使用加权选列和Löwdin直接构造纠缠子空间，
可选固定子空间内MLWF。参数、锚点、PAO/Lowdin对照和无冻结窗局限见
[scdm_entanglement.md](scdm_entanglement.md)。不能与auto_window等开关混用。

`scdm_seed_smv` 默认关闭，需同时开启 `auto_window`，提供 `scdm_seed_ao_path`
及 `scdm_seed_ao_sha256`：把实际SCDM的W_AO以V†SW映射到AO本征基后，使用原
冻结/活动窗约束投影与SMV更新。只更换初猜，原目标AO投影与窗口规则不变。
固定窗口通过 `window_search=default`、`window_parameters`指定。
当前仅非SOC；来源AO基底/网格/维数须一致，度量/映射检查失败即退出。
比较登记见 `experiments/scdm-smv/PLAN.md`。

## 当前 SCDM 配置的四种子规则

2026-11-23 起，每个配置跑 4 个独立全局随机规范种子，在所有有效有限终点中
挑最终 Ω_log 最小者，不按开发误差或收敛标记先筛选；精确同分按登记种子顺序。
4 个全部失败则配置失败，选中未收敛终点必须标明。该规则在实验驱动层执行，
不改写历史结果，也不同于 `multi_start` 的起点/筛选规则。固定种子及详细口径见
[scdm_entanglement.md](scdm_entanglement.md#当前配置评价与种子选择规则2026-11-23-起)。

冻结对齐的 SVD 幺正补全开关 `scdm_frozen_allow_rank_deficient_alignment`
默认关闭，仅作用于冻结完成后 `Q′X` 的秩不足；不放宽冻结容量和原始选列秩检查。
