# AutoWannier

从 DeepH 预测（或 OpenMX 计算）的原子轨道哈密顿量出发，自动构造 Wannier 函数紧束缚模型：SCDM 选初猜，孤立能带直接做最大局域化（MLWF），纠缠能带先做 SMV 解纠缠和自动选窗，再 MLWF，最后插值能带并评价误差。

## 仓库结构

| 分支 | 内容 |
|---|---|
| `main` | 当前代码 + 实验结论（[experiments/](experiments/README.md)） |
| `reference/original` | 原版参照：原作者代码（`1278e092`，未改）+ 复现结论 |
| `baseline/fixed` | 修正版代码（`78fe95f` = 原版 + 五处数值修正 + Gram 稳定修正 + 本征配对修正）+ 原版/修正版对照 |
| `exp/<主题>` | 进行中的实验，做完合并回 `main` 后删除 |

本仓库由 [AutoWannier-lws](https://github.com/yydslws/AutoWannier-lws) 整理而来，旧分支的去向见 [docs/inventory.md](docs/inventory.md)。大文件（DFT 输入、模型、日志）不进仓库，放在服务器上：脚本通过环境变量 `AW_DATA` 找数据根目录（当前为 `/share/lws/projects/autowannier`），`AW_JULIA`、`AW_PYTHON` 指定解释器。各材料输入的位置见 [docs/data-locations.json](docs/data-locations.json)。

## 安装

需要 Julia 1.10、Python 3.10+、OpenMX/DeepH预处理输入。执行 `julia --project=. -e 'using Pkg; Pkg.instantiate()'`，Python环境安装 `numpy scipy h5py matplotlib`。Julia依赖包含MKL Pardiso（稀疏shift-invert）和可选运行时后端Wannier.jl；环境依赖由Project.toml/Manifest.toml固定。DFT与DeepH预处理程序需自行安装。

跑测试见 [docs/testing.md](docs/testing.md)。

## 输入

**准备数据**：OpenMX SCF → DeepH预处理，目录需含 `hamiltonians_pred.h5`、`overlaps.h5`、`lat.dat`、`rlat.dat`、`site_positions.dat`、`orbital_types.dat`、`element.dat`、`info.json`。能量eV、坐标Å、倒格矢含2π。请先复制到工作目录；旧CLI首次运行可能写`sparse_matrix.jld`，不要直接在原始数据目录运行。

## 孤立能带（如 MoTe2 费米面下 7 条价带）

```json
{"fermi_level":-4.139468336370994,"max_iter":300,"kmesh":[12,12,1],"num_band":7,"num_wann":7,
 "smearing":0.2,"smearing_mode":"double_erfc","Emin":-7,"Emax":0,"use_MLWF":true,"methods":{}}
```

```bash
python3 autowannier.py run   --config isolated.json --deeph_dir WORK/preprocessed --scdm_dir WORK/scdm
python3 autowannier.py bands --deeph_dir WORK/preprocessed --scdm_dir WORK/scdm
python3 autowannier.py evaluate --deeph_dir WORK/preprocessed --scdm_dir WORK/scdm --offset N --occupied M
```

`run` 依次执行 `diag_all_k → find_valid_anchors → anchor → mlwf`。配置里没写 `anchor_point` 时，用 `find_valid_anchors` 找到的最佳锚点（`--anchor gamma` 退回旧的 Γ 点）。每一步的配置、日志和运行清单写在 `WORK/scdm/stages/`，原配置文件不会被改。`evaluate` 在 200 个随机离网格 k 点上把模型能带和原子轨道能带对比，写出 `WORK/scdm/evaluation.json`：全目标带和 E_F±2 eV 的 RMS/max、η₂、带隙和有效质量误差、收敛类别。`--offset` 是第一条目标带在全部 AO 能带里的序号（从 0 开始），`--occupied` 是占据带数。这和已发布结果用的是同一个评价器（`tools/final/evaluate.py`），目前只支持正方形二维网格。孤立性要在整个 k 网格上检查，不能只看 Γ 点的能量顺序。

## 纠缠能带（如 MoTe2 11 个 Mo-d + Te-p 函数）

```json
{"kmesh":[12,12,1],"num_wann":11,"target_orbitals":[10,11,12,13,14,18,19,20,37,38,39],
 "fermi_level":-4.139468336370994,"semicore_min_bands":16,"use_MLWF":true,
 "window_search_evaluations":40,"methods":{"auto_window":true}}
```

命令同上。开启 `auto_window` 后 `run` 只执行 `disentangle` 一步：自动定外窗/冻结窗，在正式 k 网格上随机搜索 40 组窗口，按训练点误差选窗，然后 SMV + MLWF。`target_orbitals` 是从 1 开始的原子轨道编号，`semicore_min_bands` 需要按体系核实。

## 方法开关

所有方法都是可选功能，在配置的 `methods` 里显式写 `true` 才开启，默认全关。全关时运行固定的修正基线 `fixed`（可用兼容配置 `"baseline": "original"` 运行原版参照）。每个开关做什么、有没有证据，见 [methods/README.md](methods/README.md)。简要地说：`auto_window`（自动选窗）有效；`column_select_by_spread`、`project_to_reference`、`align_to_reference_gauge`、`reuse_window` 有潜力但没和修正基线对照过；`multi_start` 没看到收益；`soc_init_from_nonsoc` 还没测过。旧开关名（`smv_window_search`、`c2` 等）仍然能用。

进阶参数见 [docs/options.md](docs/options.md)，评价指标定义见 [docs/evaluation.md](docs/evaluation.md)，测试见 [docs/testing.md](docs/testing.md)，基线见 [baselines/](baselines/README.md)，**实验结论一览见 [experiments/](experiments/README.md)**。

开启方法时的优化预算：`disentangle_seconds` 缺省不限时，显式值优先；迭代上限和梯度阈值不变。全关时运行导出的基线源码，不受这些设置影响。依据见 [experiments/convergence-budget](experiments/convergence-budget/)。

## 已知局限

- hBN 等体系的 SCDM 选列规则未解决，见 [experiments/column-selection](experiments/column-selection/)。
- MoSe2：收敛后仍可能出现假凸起，不能只看Ω；历史带隙/质量误差不合格。
- 强SOC WSe2：默认自动流程未建立可靠性；`soc_init_from_nonsoc` 也不保证消除局部极小。
- 三维：代码有三维stencil，但Si四价带尚未取得安全收敛，8带η₂约81.18meV；不能宣称三维可用。只支持中点重叠。
- 倾斜二维晶格：局域化stencil与周期嵌入必须核验，几何检查通过不代表任意倾斜晶格有效。
- 磁性体系：非共线矩阵读取不等于磁性物理已验证；Kramers/自旋加倍假设不能直接照搬。

其他封存方法（对称性/拓扑诊断、exact PAO 重叠等）的代码已从本仓库移除，留在旧仓库的 [archive/](https://github.com/yydslws/AutoWannier-lws/blob/847755274ce45746656e9ce188a18ebbc4c8f02f/archive/README.md)。

新增默认关闭方法：[`scdm_entanglement`](methods/scdm_entanglement.md)，加权PAO选列
和Löwdin直接生成纠缠子空间，可选MLWF；没有冻结窗保护，实验结果另报。
本分支dev-lws从研究仓库main `ec84e54`接续，后续开发位于RJ-Xue/AutoWannier，
不包含暂停的meta-agent代码。

### 展宽离散形式

JSON字段 `spread_form` 可设为 `"standard"`（默认，沿用原Ω）或 `"log"`。后者将链接项 `1−|N_nn|²` 替换为 `−ln|N_nn|²`，相位/中心项不变；不钳制近零模长。目标、梯度、初始化选择和收敛判断使用所选形式。Wannier.jl后端在log时保留其LBFGS/流形算法，目标和梯度由本项目提供。两种形式的驻点一般不同；报告中的Ω与梯度对应所选形式。
