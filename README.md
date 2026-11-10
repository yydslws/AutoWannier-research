# AutoWannier — 自动化 Wannierization 工具链

基于 SCDM（Selected Columns of the Density Matrix）方法，将 DeepH 哈密顿量
自动转为 Wannier 紧束缚模型，并支持 HopTB 物性计算。

## 整体工作流

```
DeepH 数据 (preprocessed/)
      │
      ▼
sparse_calc_scdm_frozen_band.jl  ── 按 calc_job 分发
      ├── diag_all_k        对角化所有 k 点 → all_k_egval_egvec.jld
      ├── find_valid_anchors 搜索有效锚点  → best_anchor.dat
      ├── anchor            单点锚点 SCDM
      ├── anchor-k          超胞局部化锚点
      └── mlwf              MLWF 优化      → H_k_wann.h5 / S_k_wann.h5
      │
      ▼
后处理
      ├── wannier_interp.py         Wannier 能带插值 → openmx_wann.Band
      ├── plot_openmx_openmx_band.py 对比 DFT/Wannier 能带 + RMS
      └── scdm2hoptb/calc_property.jl HopTB 能带 / DOS / shift current
```

## 1. 环境配置

### Julia

需要 Julia 1.9+，安装依赖：

```bash
cd AutoWannier
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

> 注意：`Pardiso.jl` 依赖 MKL，首次实例化会下载 MKL 二进制（较大）；
> 需确认系统已装好 BLAS/MKL 运行库。

### Python（用于能带插值 / 绘图）

```bash
conda create -n wannier python=3.10 numpy scipy h5py matplotlib -y
conda activate wannier
```

## 2. 目录结构

```
AutoWannier/
├── sparse_calc_scdm_frozen_band.jl   # 主入口（按 calc_job 分发）
├── kmesh.jl                          # k 网格 / 近邻 (b 矢量、权重、重叠矩阵)
├── spread_functional.jl              # Marzari-Vanderbilt 展宽泛函 Ω 及梯度
├── maximally_localized.jl            # Stiefel 流形优化 U
├── scdm_utils.jl                     # 工具函数（Pardiso、Löwdin、锚点选择等）
├── jobs/                             # job_diag_all_k / job_anchor / job_find_valid_anchors
│                                     # job_anchor_k / job_mlwf
├── scdm2hoptb/                       # ft_transform.jl / create_tbmodel_from_scdm.jl / calc_property.jl
├── wannier_interp.py                 # 能带插值
├── plot_openmx_openmx_band.py        # 能带对比 + RMS
└── tests/MoTe2/                      # 最小测试样例
    ├── preprocessed/                 # DeepH 输入数据
    └── scdm/scdm_config.json         # 任务配置
```

## 3. 脚本与模块详解

### 3.1 主入口

**`sparse_calc_scdm_frozen_band.jl`** — 程序唯一入口：
- 命令行参数：`--deeph_dir/-d`（DeepH 输入目录）、`--scdm_dir/-s`（SCDM 输入输出目录）、`--config`（JSON 配置文件）
- 读取 `site_positions.dat`、`orbital_types.dat`、`rlat.dat`、`info.json`（判断 `isspinful`）
- 从 `hamiltonians_pred.h5` / `overlaps.h5` 构造实空间稀疏矩阵 `H_R/S_R`，缓存到 `sparse_matrix.jld`
- 按 `config["calc_job"]` 分发到对应 job

### 3.2 核心模块

**`kmesh.jl`** — k 网格与 k 点近邻构造
- `constructmeshkpts(nkmesh)`：生成 Monkhorst-Pack 网格
- `get_kpoints(...)`：构造每个 k 点的近邻（`Neighbor`：目标 k 索引、b 矢量、权重、重叠矩阵）
- `precompute_S_k(S_R, ks)`：预计算各 k 点的 `S_k`
- `get_w_b(...)`：按 2D/3D、正交/非正交晶格确定 b 矢量与权重（解二次约束）

**`spread_functional.jl`** — Marzari-Vanderbilt 展宽泛函
- `gen_initial_guess_U(egval, egvec, config, rep_orbitals)`：由代表轨道构造初始 U（含高斯 / double_erfc 展宽加权）
- `get_Omega(kpoints, U)`：计算展宽泛函 Ω
- `get_d_Omega_matrix(kpoints, U)`：计算 Ω 关于 U 的梯度

**`maximally_localized.jl`** — 最大局域化优化
- `optimize_U_on_stiefel_manifold(kpoints, U_vec_0)`：在 Stiefel 流形上用共轭梯度最小化 Ω

**`scdm_utils.jl`** — 工具函数
- `construct_linear_map(H, S)`：构造 Pardiso 线性映射（供 Arpack 解广义本征问题）
- `lowdin_transform` / `lowdin_half`：Löwdin 正交化
- `build_orbital_positions`：由 site_positions + 轨道数构造轨道位置
- `choose_reference_cell_anchors` / `choose_stable_anchors`：锚点选择
- `build_accumulated_projection` / `build_Psi_local`：投影与局域波函数
- `build_coarse_k_indices` / `build_local_cell_shifts`：粗 k 网格与超胞位移
- `check_matrix_identity` / `summarize_mlwf_constraints`：数值校验

### 3.3 jobs/ 任务模块（输入 → 输出）

- **`job_diag_all_k.jl`**：线程并行对角化所有 k 点 → 输出 `all_k_egval_egvec.jld`（`egval_vec`、`egvec_vec`）
- **`job_anchor.jl`**：在 `anchor_point` 处 QR 选代表轨道 → 输出 `chosen_orbitals.dat`、`q.dat`、`r_diag.dat`、`p.dat`、`egval.dat`
- **`job_find_valid_anchors.jl`**：遍历所有 k 点作为锚点候选 → 输出 `best_anchor.dat`、`valid_anchors_summary.dat`
- **`job_anchor_k.jl`**：超胞局部化锚点（需 `local_supercell`）→ 输出 `chosen_orbitals.dat` 及 local_supercell 相关文件
- **`job_mlwf.jl`**：生成初始 U + MLWF 优化 → 输出 `U_optimized.h5`、`H_k_wann.h5`、`S_k_wann.h5`

### 3.4 scdm2hoptb/ — Wannier → HopTB

- **`ft_transform.jl`**（FTTransform 模块）
  - `load_scdm_data`：读 `H_k_wann.h5` / `S_k_wann.h5`
  - `construct_mesh_kpts` / `generate_R_list`：k 网格与 R 列表
  - `fourier_transform_k_to_R`：k → R 傅里叶变换得到 `H_R/S_R`
  - `load_lattice` / `load_info`：读 `lat.dat` / `rlat.dat` / `info.json`
- **`create_tbmodel_from_scdm.jl`**：`create_tbmodel_from_scdm` 组装 HopTB `TBModel`；`build_tb_model` 构造模型
- **`calc_property.jl`**：命令行工具，调用 HopTB 计算 `band` / `dos` / `shift`（shift current）/ `all`

### 3.5 Python 脚本

- **`wannier_interp.py`**：将 `H_k_wann` / `S_k_wann` 傅里叶变换回 `H_R/S_R`，沿 `openmx.Band` 高对称路径插值能带 → 输出 `openmx_wann.Band`
- **`plot_openmx_openmx_band.py`**：读取 DFT（`openmx.Band`）与 Wannier（`openmx_wann.Band`）能带，画对比图并计算 RMS 误差 → 输出 `openmx_wann.jpg`
- **`tests/MoTe2_soc/plot_band_comparison.py`**：SOC 样例专用，对比 Python Wannier 插值与 HopTB SCDM 能带 → 输出 `band_comparison_wannier.png`

## 4. 跑通最小样例 MoTe2

```bash
cd tests/MoTe2
```

输入数据已在 `preprocessed/`：`hamiltonians_pred.h5`、`overlaps.h5`、
`rlat.dat`、`site_positions.dat`、`orbital_types.dat`、`info.json`、`lat.dat`。

### 4.1 SCDM/MLWF 万尼尔化（四步，改 calc_job 重跑）

编辑 `scdm/scdm_config.json`，依次将 `calc_job` 设为以下四值并分别执行：

```bash
# (1) 对角化所有 k 点
#     calc_job = "diag_all_k"
# (2) 搜索有效锚点
#     calc_job = "find_valid_anchors"
# (3) 锚点投影：把 best_anchor.dat 的 kx/ky/kz 写入 anchor_point
#     calc_job = "anchor"
#     生成 chosen_orbitals.dat（mlwf 需要，不能省略）
# (4) MLWF 优化
#     calc_job = "mlwf"

julia --project=../.. ../../sparse_calc_scdm_frozen_band.jl \
    --deeph_dir ./preprocessed \
    --scdm_dir ./scdm \
    --config ./scdm/scdm_config.json
```

产出（位于 `scdm/`）：

- `all_k_egval_egvec.jld`（diag_all_k）
- `best_anchor.dat`（find_valid_anchors）
- `chosen_orbitals.dat`（anchor，不能省略）
- `U_optimized.h5`、`H_k_wann.h5`、`S_k_wann.h5`（mlwf）

> 提示：`tests/MoTe2/scdm/` 已包含上述全部结果，可直接跳到 4.2 验证。
> 配置参数说明见第 5 节。

### 4.2 Wannier 能带插值

```bash
conda activate wannier
python ../../wannier_interp.py --deeph_dir ./preprocessed --scdm_dir ./scdm
# → 生成 openmx_wann.Band
```

### 4.3 对比 DFT 与 Wannier 能带

```bash
python ../../plot_openmx_openmx_band.py -d -7 -u 0
# → 生成 openmx_wann.jpg，打印目标窗口 [-7, 0] eV（相对费米能级）内的 RMS 误差
# 不加 -d/-u 时会把 Wannier 带与 DFT 最低的几条带直接配对，RMS 没有意义
```

### 4.4 HopTB 物性计算（能带 / DOS / shift current）

```bash
julia --project=../.. ../../scdm2hoptb/calc_property.jl \
    --data-dir . --calc-job band
# calc-job 可选: band | dos | shift | all
```

## 5. scdm_config.json 关键参数

| 字段 | 含义 |
|------|------|
| `calc_job` | `diag_all_k` / `find_valid_anchors` / `anchor` / `anchor-k` / `mlwf` |
| `kmesh` | 布里渊区 k 网格 |
| `local_supercell` | 仅 `anchor-k` 用 |
| `num_band` / `num_wann` | 冻结能带数 / 目标 Wannier 函数数 |
| `fermi_level` | 费米能级 (eV) |
| `smearing_mode` / `smearing` | 高斯 / double_erfc 展宽 |
| `Emax` / `Emin` | double_erfc 能量窗口 |
| `anchor_point` | 锚点 k 坐标 |
| `use_MLWF` | 是否做最大局域化优化 |

## 数值修正说明

1. `kmesh.jl`：`phase_b_matrix` 中的 b 已是含 2π 的笛卡尔倒空间矢量，去掉多乘的一次 2π。
2. `kmesh.jl`：相邻 k 点重叠改为未折回中点的对称近似 `C(k)† P(b/2) S(k+b/2) P(b/2) C(k+b)`，跨布里渊区边界同样处理，满足 M(k,b) 与 M(k+b,−b) 的厄米配对。
3. `spread_functional.jl`：展宽梯度同时累加每个重叠矩阵两端的贡献（原实现只算一端，梯度约偏 8%），并用有限差分验证。
4. `scdm2hoptb/ft_transform.jl`：偶数 k 网格的 ±N/2 Fourier 端点各分一半权重，避免 Nyquist 项重复计入。
5. `spread_functional.jl` 与 `jobs/`：double_erfc 窗口不再用同一参数覆盖上下界，保留非对称的 Emin/Emax。
6. README：补上 `anchor` 步骤。

轻量回归测试：

```bash
julia --project=. tests/improvements/runtests.jl
```

