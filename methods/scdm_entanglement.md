# SCDM 解纠缠（默认关闭）

`methods.scdm_entanglement=true` 直接构造子空间和规范，不做SMV或冻结窗。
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
近费米带**没有冻结精确保留保证**；报告近费米训练态的投影覆盖（min/mean），
并另外评价训练网格、开发点与留出点上的近费米/全目标带误差。

依据：Damle & Lin 2018 *Disentanglement via entanglement*，
[arXiv:1703.06958v2](https://arxiv.org/abs/1703.06958)，式(19)、(23)；权重直接乘f，
不是sqrt(f)。QE `PP/src/pw2wannier90.f90` 的 `scdm_occupation` 使用相同erfc/gaussian。
该arXiv版本以实空间采样、Gamma锚点为例；PAO系数约定遵循本项目原实现及用户要求，
全网格maximin锚点是用户指定的稳健性选取规则，不宣称为Wannier90默认锚点。
单位权重时与原孤立带 `gen_initial_guess_U` 在相同选列下逐元素完全相同（单测）。

可选 `scdm_frozen=true`（默认false）、`scdm_frozen_halfwidth=2.0`：直接SCDM后强制
包含Ef±halfwidth所有态，按原SCDM权重在去冻结投影后的SCDM空间中补足自由维数，
再以原选列矩阵极分解定规范。无SMV/变分迭代；冻结超容量、输入排除冻结态或规范
秩不足均失败，绝不删除冻结态。公式与新留出登记见experiments/frozen-scdm/PLAN.md。
