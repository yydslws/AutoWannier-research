# SCDM 解纠缠（默认关闭）

`methods.scdm_entanglement=true` 直接构造子空间和规范，不做 SMV；冻结态包含需显式开启 `scdm_frozen`。
参数 `scdm_entanglement=erfc|gaussian|isolated`，`scdm_mu`、`scdm_sigma>0` 单位eV，
mu使用与输入本征值相同的绝对能量零点；`num_wann` 是Wannier数。

- erfc: `0.5*erfc((E-mu)/sigma)`；gaussian: `exp(-((E-mu)/sigma)^2)`。
- 默认 `scdm_basis=pao`，以 `f(E) C†` 做QR选列和Löwdin。
  可选 `lowdin` 使用 `f(E) (S^(1/2) C)†`。
- 默认 `scdm_anchor=optimal`，遍历全部训练网格锚点，用其QR列索引计算全网格
  `min_k lambda_min(Xi_k† Xi_k)`，选最大者；精确同分取最先的网格点。
  可选 `gamma`，要求网格第一点为Gamma（当前constructmeshkpts成立）。
- 全部k点复用选中的AO列。以薄SVD的极分解实现Löwdin；秩不足直接失败。
- 默认输入全部AO本征带；`scdm_exclude_bands`可显式排除固定数目的深芯带，
  `scdm_last_band`可限定最后输入带（1起始、含端点）。这些是固定输入子空间，
  不是冻结窗。任何比较必须相同输入来源、目标带及显式排芯映射。
- `use_MLWF=false` 默认直接输出SCDM模型；true仅优化SCDM子空间内的方阵酉规范，
  不重新解纠缠。与其他方法开关组合暂不支持，SOC暂不支持。

```json
{"kmesh":[12,12,1],"num_wann":14,"fermi_level":-5.643869859136422,
 "scdm_mu":-3.643869859136422,"scdm_sigma":2.0,
 "scdm_entanglement":"erfc","scdm_exclude_bands":4,
 "use_MLWF":false,"methods":{"scdm_entanglement":true}}
```

使用原 `autowannier.py run --config ... --deeph_dir ... --scdm_dir ...`，或显式
`calc_job=scdm_entanglement`调用Julia入口。输出H、AO函数、规范及诊断报告。
不开 `scdm_frozen` 时，近费米带没有冻结精确保留保证；报告近费米训练态的投影覆盖（min/mean）。
评估范围由实验登记决定；本轮只用开发集，不访问任何留出点。

依据：Damle & Lin 2018 *Disentanglement via entanglement*，
[arXiv:1703.06958v2](https://arxiv.org/abs/1703.06958)，式(19)、(23)；权重直接乘f，
不是sqrt(f)。QE `PP/src/pw2wannier90.f90` 的 `scdm_occupation` 使用相同erfc/gaussian。
该arXiv版本以实空间采样、Gamma锚点为例；PAO系数约定遵循本项目原实现及用户要求，
全网格maximin锚点是用户指定的稳健性选取规则，不宣称为Wannier90默认锚点。
单位权重时与原孤立带 `gen_initial_guess_U` 在相同选列下逐元素完全相同（单测）。

可选 `scdm_frozen=true`（默认false）、`scdm_frozen_halfwidth=2.0`：直接SCDM后强制
包含Ef±halfwidth所有态，按原SCDM权重在去冻结投影后的SCDM空间中补足自由维数，
再以原选列矩阵极分解定规范。无SMV/变分迭代；冻结超容量、输入排除冻结态或规范
秩不足默认失败，绝不删除冻结态。只有下述显式开关能放行冻结对齐矩阵的秩不足。公式与新留出登记见experiments/frozen-scdm/PLAN.md。

## 冻结对齐秩不足的可选处理

`scdm_frozen_allow_rank_deficient_alignment=false` 默认关闭。设为 JSON `true`
时，只放行冻结完成后的方阵 `Q′X` 秩不足：若 `Q′X = L Σ R†`，使用完整
SVD 的 `L R†` 作幺正极因子，零奇异值方向由 SVD 任意正交补齐。
不除以奇异值，不改变已完成子空间 `Q Q†`，冻结态和正交约束仍须通过。
数值秩沿用 `1e-12*max(1,smax)` 阈值；极小非零方向也按此阈值记录为秩不足。
满秩时走原来的相同 SVD 乘法，结果逐元素不变。原始选列秩不足、冻结数超容量、
自由补全秩不足仍然失败。开关值和实际补全的 k 点会写进 `scdm` 审计；
`alignment_unitary_completion_used` 仅在确实放行奇异对齐时为 true。
零空间规范不唯一，跨 BLAS/平台的补全不承诺逐元素相同。

## 当前配置评价与种子选择规则（2026-11-23 起）

每个候选配置固定跑 **4 个独立全局随机初始幺正规范种子**：
`2026112211, 2026112212, 2026112213, 2026112314`。
每个种子单独从该配置的 SCDM 初态开始，以 `mlwf_initial_global_seed` 指定；
采用相同的 log 目标、后端、时间/迭代预算和梯度阈值，失败也消耗一个种子名额。
在构造、正交、冻结和子空间约束检查通过的有限终点中选择最终 **Ω_log 最小**者；
不按开发集误差或收敛标记先筛种子。精确同分保留上述种子顺序较早者。
4 个均无有效终点则配置失败；选中的终点未收敛必须明确标记，不能当作收敛解。
各配置之间若有后续选择，使用各自选中终点的指标，不再取三种子平均 Ω。
Ω 跨配置比较须采用已登记的同一目标和归一化口径，不能直接跨不同 nw 混排。

此规则用于后续实验，不改写历史三种子/八种子登记与结果。本轮 GaSe 修复验证
按用户指定每窗 3 个种子，属于开关验证；不是按新规则重新挑配置。
这个规则不同于 `methods.multi_start` 的“原始规范加三个扰动、优先收敛起点”机制，
应在实验驱动层明确执行四次独立运行。Ω 最小不能保证开发误差最小；
依据见 `experiments/convergence-seeds-20261123/`。
