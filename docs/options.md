# 进阶参数

这些是底层参数，发布入口必须同时开启 [对应的 methods 开关](../methods/README.md)，否则会被归一化去掉。

- **多初值与后端**（开关 `multi_start`，内部写成 `init_gauge="multistart"`）：使用原规范及3个公共随机酉规范，按收敛后最小Ω选择，没有起点收敛时退回Ω最小的未收敛终点并标 `selected_unconverged`；`mlwf_backend="native"|"wannierjl"|"auto"`。省略 `mlwf_backend` 时，single 和 multistart 都用native（`mlwf-report.json` 记录实际所用后端）；`auto` 需显式指定，按native端点续算、原始初值Wannier.jl回退。`mlwf_iterations`、`mlwf_g_tol`、`mlwf_f_tol`、`mlwf_seconds`及`mlwf_wannier_iterations/seconds`控制预算。有限但未收敛端点可以导出，必须检查report残差，不能将导出等同成功。孤立能带默认 `mlwf_f_tol=1e-5`，优化常在梯度远未达阈值时按函数变化停止；这是有意保留的默认：MoTe2-SOC 上设 `mlwf_f_tol=0` 跑到梯度阈值后 Ef±2 RMS 由 5.75 升到 11.53 meV（见 [experiments/multistart](../experiments/multistart/)）。
- **SMV与自动窗口**（开关 `auto_window`）：`calc_job="disentangle"`、`num_wann`及`target_orbitals`（1起始AO编号）定义目标。默认窗口规则（代码和报告里叫 B2）依据AO投影和半芯能隙自动设置外/冻结窗；`semicore_min_bands`需核实。自动原子轨道目标只覆盖已映射元素，其他体系明确传入轨道；Mo用第二径向s和第一d，硫族用第一s+p。`disentangle_iterations/tol/seconds`控制SMV。
- **窗口搜索**：`window_search="random"`启用默认随机算法40次；`"de"`显式选择DE；`"default"`表示仅用B2不搜索。`window_search_evaluations/seed`固定预算与随机性；训练和测试k点独立，测试点不选窗。总是在正式 `kmesh` 上选窗。粗网格选项 `window_search_mesh` 已删除（粗网格优胜者在正式网格上排名会变，见 [experiments/window-search](../experiments/window-search/)），配置里出现会报错。搜索范围冻结上界[-1,6]、外上界[0,25]eV（相对B2能量参考）、log10投影阈值[-3,-1]，应按材料确认可行性。
- **SOC自旋加倍初猜**（开关 `soc_init_from_nonsoc`）：先计算同几何同网格非SOC收敛规范W_AO.h5，SOC配置`mlwf_initial_ao_path`指向它。逐原子[全部空间↑,全部空间↓]加倍，经SOC子空间的AO度量投影和极分解形成初猜。要求目标带数正好加倍，AO基组一致；不假定泛k点存在Kramers简并。支持孤立带和SMV后的子空间，可靠范围尚未经过合法验证（见 [methods/soc_init_from_nonsoc.md](../methods/soc_init_from_nonsoc.md)）。
- **统一参考传输**（开关 `align_to_reference_gauge`）：载入`disentangle.jl`后`include("reference_transport.jl")`，用`reference_transport.align(reference,cross,target)`。所有构型共用同一个低对称参考；cross[k]=〈AO_ref|AO_target〉，须有物理交叉AO重叠，不能默认单位阵。逐k极分解，无遍历顺序或MST。参考结构选择须在看测试误差前固定。
- **P1纠缠子空间**（开关 `project_to_reference`）：`reference_transport.p1(K,V,reference,cross,outer,frozen,nw)`执行参考投影、50步SMV、极分解对齐。参考本身保持自己的独立规范；目标不再MLWF。返回原始SMV诊断，应检查冻结投影、外窗及AO度量误差。历史MoTe2/MoS2具有改善，但不是任意结构/带区间保证。
- **跨构型窗口迁移**（开关 `reuse_window`）：低对称训练构型固定一次随机40搜索，输出`relative-window.json`。其他构型配置`transferred_window_path`指向该文件并`window_search="default"`，只把实际窗口边界按Ef平移，不重新做投影选窗或挑其他来源。模型可行性/收敛逐构型检查；平衡结构的窗口未必适合位移构型。
- **目标能量区间**：`"target_energy_range": [lower, upper]`（相对物理费米能级，eV）映射到 `Emin`/`Emax`；这是普通配置项，不是方法开关。
- **评价与截断**：`band_errors(ref,pred,cut)`返回meV；`gap_and_mass_errors`各模型独立求极值，质量用Cartesian Å⁻¹差分0.01/0.005/0.0025并保留步长敏感性。`truncation_cost`使用完整±R壳层，按直接晶格物理半径和1e-6 eV实际置零阈值（可配置）返回达到指定误差的元素数，并保留所有更大壳层均达标的稳定代价；相对DFT和相对自身完整模型的代价需分别报告。

## 逐步运行（旧用法）

`autowannier.py run` 只是按顺序调用下面这些步骤，需要单独重跑某一步时仍可以手动执行：

1. **准备数据**：OpenMX SCF → DeepH预处理，目录需含 `hamiltonians_pred.h5`、`overlaps.h5`、`lat.dat`、`rlat.dat`、`site_positions.dat`、`orbital_types.dat`、`element.dat`、`info.json`。能量eV、坐标Å、倒格矢含2π。请先复制到工作目录；旧CLI首次运行可能写`sparse_matrix.jld`，不要直接在原始数据目录运行。
2. **设置目标及选择初猜**：孤立能带设置num_band=num_wann；在config.json中先用`calc_job="diag_all_k"`，再`find_valid_anchors`、`anchor`。按展宽选列需显式设置 `methods.column_select_by_spread=true`（内部归一化为 `selection_rule="c2"`），必须先生成selection.json。默认`min_eig`沿用历史行为。按展宽选列时保留5个唯一列集合，最小对角重叠≥0.1，选择初始Ω最小者，保留列顺序。
3. **构造规范**：孤立带执行`calc_job="mlwf"`；纠缠带显式开启 `methods.auto_window=true` 并使用 `calc_job="disentangle"`完成B2选窗、SMV和MLWF。单步命令 `julia --project=. sparse_calc_scdm_frozen_band.jl --config config.json --deeph_dir WORK/preprocessed --scdm_dir WORK/model`。模型输出H_k_wann.h5、S_k_wann.h5、U_optimized.h5、W_AO.h5及收敛审计。
4. **插值及评价**：用`julia --project=. scdm2hoptb/calc_property.jl --help`查看模型导出/能带参数或`wannier_interp.py --help`进行插值；`tools/evaluation.py`提供可独立导入的η/η₂、离网格最大误差、连续极值带隙、有效质量和截断代价。η₂采用100meV Fermi平滑及几何平均权重；截断代价返回不可达状态，不将其写成0。

最小孤立带配置示例：
```json
{"calc_job":"mlwf","fermi_level":-4.139468336370994,"max_iter":300,"kmesh":[12,12,1],"num_band":7,"num_wann":7,"smearing":0.2,"smearing_mode":"double_erfc","Emin":-7,"Emax":0,"use_MLWF":true,"methods":{}}
```
先前步骤共用该配置，仅改变calc_job。测试MoTe2用费米面最近7条价带；选带必须检查整个k网格，不能仅按Γ点能量顺序认定孤立性。
