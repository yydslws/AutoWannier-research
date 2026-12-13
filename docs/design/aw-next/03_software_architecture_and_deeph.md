# 03. 目标软件架构与 DeepH 生态深度支持方案

本文阐述将 `AutoWannier-research` 从科研专家脚本升级为可安装、可扩展、跨平台且深度原生支持 **DeepH 生态（R2）** 的工程软件的完整架构设计、模块映射与分阶段迁移路线。

---

## 1. 目标软件分层架构

目标软件以 **Python 作为统一编排层、CLI/SDK 入口与数据契约中枢**（对应原型包 `aw_next`），通过稳定、与语言无关的中间表示（`TightBindingIR`）及子进程/FFI 协议对接多计算后端：

```
+-------------------------------------------------------------------------+
|  1. 统一用户接口层 (CLI & Python SDK: `python3 -m aw_next` / `aw_next`)    |
|     - 子命令: validate / build / check (严格退出码 0, 1, 2, 3, 4)        |
|     - 结构化配置: BuildConfig / TargetSpec / EvaluationPolicy (TOML/CLI)  |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|  2. 输入适配与规范中间表示层 (`aw_next.adapters.deeph` -> `aw_next.ir`)    |
|     - DeepH v0 (复合 {'r','i'} HDF5) / DeepH v1 (CSR + position_matrix) |
|     - split_hkb (*_part*.h5) 检测与流式合并路线 / DeepH-dock (--from-dft)  |
|     - xDeepH / UMM 预测 H 对比 (--reference-dft) / 物理校验 & 自旋分类     |
+------------------------------------+------------------------------------+
                                     | TightBindingIR
                                     v
+-------------------------------------------------------------------------+
|  3. 可插拔数值求解引擎层 (`aw_next.backends` & `aw_next.wannier`)         |
|     - EigensolverBackend:                                               |
|         * DenseScipyBackend (eigvalsh + LDL^T 精确惯性, 零 MKL 依赖)       |
|         * SparseShiftInvertBackend (splu + eigsh 自适应窗口包络)          |
|         * ExternalSubprocessBackend (PETSc/SLEPc MPI 常驻 Worker 路线)   |
|     - Wannier Core: kmesh / 精确 PAO & Cauchy-Schwarz 压缩 / SCDM / PDWF |
|       / QO / Stiefel CG & L-BFGS / TRS 辛流形 (Julia 高性能内核路线)      |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|  4. 多维搜索调度与五维评价层 (`aw_next.search` & `aw_next.metrics`)          |
|     - CandidateGenerator + SuccessiveHalvingScheduler (替换 Phase 1-3)  |
|     - Selection Set 与 Holdout Set 物理隔离 + search_log.jsonl 轨迹     |
|     - 五维 Evaluator + 下游物理契约 check + W90/TB/XYZ 导出与往返校验     |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|  5. 可复现产物与诊断报告 (`report.json`, `report.md`, `metrics.json`)      |
+-------------------------------------------------------------------------+
```

### 解决现有工程化痛点的核心设计原则
1. **单包化与单入口（消除双轨分裂）**：通过标准 `pyproject.toml` 打包 `aw_next`，彻底终结 `autowannier`（Route B）与 `autowannier.py`（Route A）并存、以及 `sys.path.insert` 拼接路径的混乱局面。
2. **显式配置 Schema 替代隐式全局状态**：所有构建选项收敛到 `BuildConfig` 数据类，命令行参数显式覆盖 TOML，消除 9 个以上隐式环境变量的暗中耦合与 `_openmx_input_for` 的目录树猜测（改为显式 `--pao-dir` / `--openmx-dat` 或读取标准元数据）。
3. **无 MKL 可移植性（R3 保障）**：核心参考后端基于标准 NumPy/SciPy 与 optional `h5py`（支持 `.npz`/JSON 轻量回退），确保在 macOS Apple Silicon、通用 Linux 工作站及无 MKL 的容器内均可完成全流程运行与自动化测试。

---

## 2. DeepH 生态深度支持架构（R2）

为全面覆盖 DeepH 生态的演化版本与上下游工具链，设计统一的 `TightBindingIR` 与 `DeepHAdapter`：

### 2.1 规范中间表示 `TightBindingIR`

无论上游来自 DeepH v0、DeepH v1、DeepH-dock 还是未来 DeepH-2 / xDeepH / UMM，适配器层均输出结构完全一致的 `TightBindingIR` 对象：
- **晶格与几何**：实空间晶格矩阵 $\mathbf{A} \in \mathbb{R}^{3\times 3}$（Å）、倒空间晶格矩阵 $\mathbf{B} = 2\pi (\mathbf{A}^{-1})^T$、原子坐标、按轨道展开坐标 `orbital_positions` $\in \mathbb{R}^{3\times n_{\text{AO}}}$。
- **原子与轨道壳层元数据**：`OrbitalShell(atom, species, l, shell_in_atom, orbs)` 列表、每原子轨道数 `counts`、总维度 `n_ao`、化学元素序列。
- **实空间紧束缚算符**：稀疏或块稀疏映射 $H(\mathbf{R}), S(\mathbf{R}) : \mathbb{Z}^3 \to \mathbb{C}^{n_{\text{AO}}\times n_{\text{AO}}}$；可选精确原子轨道位置矩阵 $\mathbf{R}_{\text{pos}} = (X(\mathbf{R}), Y(\mathbf{R}), Z(\mathbf{R}))$。
- **电子与自旋元数据**：`fermi_energy_eV`、`n_valence`（若提供）、`orthogonal_basis`、`spinful`、自动判别的 `SpinMode`（`spinless`、`collinear`、`noncollinear`、`noncollinear_magnetic`）与 `trs_breaking_max_eV`、`provenance`（数据格式版本、来源 DFT 代码、SHA-256 指纹与轨道序规范）。

### 2.2 全版本格式与衍生工具链适配矩阵

| DeepH 生态输入形态 | 关键文件与数据结构 | 适配器关键处理逻辑（对齐并修复原仓库缺陷） |
|---|---|---|
| **DeepH v0** | `lat.dat`, `rlat.dat`, `site_positions.dat`, `orbital_types.dat`, `element.dat`, `info.json`, `hamiltonians*.h5`, `overlaps.h5` | 1. 同时支持普通 `complex128` 与 `tools/evaluation.py:10` 中的 HDF5 复合数据类型 `{'r','i'}`；<br>2. 优先读取 `hamiltonians_pred.h5`（若无则回退 `hamiltonians.h5`）；<br>3. `spinful=True` 时按 `solver_inputs.jl:12` 对 `overlaps.h5` 块执行 $\operatorname{diag}(S_{ij}, S_{ij})$ 自旋块扩展。 |
| **DeepH v1 / DeepH-pack** | `POSCAR`, `info.json`, `hamiltonian*.h5`, `overlap.h5`, 可选 `position_matrix.h5` | 1. 解析 CSR 分块键 `atom_pairs` (5×M)、`chunk_boundaries`、`chunk_shapes`、`entries`；<br>2. **精确处理 spinful 重叠变体**（对齐 `deeph_v1.jl:16-17`）：通过对比 `chunk_shapes` 与 `(counts[i], counts[j])`，自动识别“已预倍增（pre-doubled）”或“空间未倍增（需按 $[up; dn]$ 拷贝两次）”；<br>3. 支持 `position_matrix.h5` 的 `(num_entries, 3)` 与 `(3, num_entries)` 两种 HDF5 转置布局（对齐 `deeph_v1.jl:67-71`）；<br>4. 正交基 `orthogonal_basis=true` 时无需 `overlap.h5` 自动构造单位矩阵。 |
| **`split_hkb` 分片输出** | `hamiltonian*_part*.h5` | **当前原型**：主动检测分片文件并抛出结构化 `ERR_INPUT_FORMAT` 错误，附带清晰的分片清单与合并命令指引（修复 `deeph_v1.jl:96-97` 的简单报错）；<br>**蓝图流式合并路线**：实现懒加载分片归并器，按目标 $\mathbf{R}$ 向量流式聚合 `(atom_pairs, entries)`，避免 TBG 级超大超胞单文件合并时的内存峰值翻倍。 |
| **`DeepH-dock` (`--from-dft`)** | 原始 DFT 输出（`openmx`, `abacus`, `fhi-aims`, `qe`, `siesta`, `vasp`, `deeph-v0`） | 移除 `dock_bridge.jl:8` 的个人目录硬编码，通过 `--dock-bin` / `AW_DOCK` / `PATH` 发现 `dock` 并执行子进程转换（支持 `--export-r` 导出位置矩阵），对仅有 `hamiltonians_pred.h5` 的 v0 目录自动创建临时符号链接桥接 `dock convert deeph upgrade`。 |
| **xDeepH / UMM 预测 $H$** | 神经网络预测的 `hamiltonian_pred.h5`（通常缺少原始 DFT 波函数/PAO 与 `position_matrix.h5`） | 1. 集成 `--reference-dft` 常漂移能带对照（`constant_shift_band_error`），清晰分离“预测哈密顿量本身误差”与“Wannier 拟合误差”；<br>2. 若无 `position_matrix.h5` 且无精确 PAO，在 `report.json` 中强制将 `position_operator_quality` 标为 `finite_difference_approx_only` 并限制物性适用域声明。 |
| **跨 DFT 轨道序统一映射** | OpenMX / ABACUS / FHI-aims ↔ DeepH-dock `"wiki"` 序 | 将 `tools/exact_overlaps.py:93-102` 的 `openmx_to_wiki(l)` 提升为通用 `OrbitalOrderMapper` 注册表（支持 OpenMX、ABACUS、FHI-aims 与 wiki 实球谐置换表），在计算精确 PAO 重叠或读取不同底座的预测 H 时统一对齐到 `TightBindingIR` 规范序。 |

### 2.3 输入物理校验与自旋模式判别

在构造任何求解器之前，`DeepHAdapter` 强制执行四项前置物理门控（对应 `workflow/input_validate.jl` 与 `workflow/spin_mode.jl`）：
1. **厄米性残差**：检验 $H(-\mathbf{R}) = H(\mathbf{R})^\dagger$ 与 $S(-\mathbf{R}) = S(\mathbf{R})^\dagger$（容差 $10^{-4}\text{ eV}$），不满足或缺少 $-\mathbf{R}$ 配对即返回 `ERR_NON_HERMITIAN`。
2. **$S(\Gamma)$ 正定性**：构造 $S(\Gamma) = \sum_{\mathbf{R}} S(\mathbf{R})$，小体系直接特征值检查、大体系稀疏 Cholesky/对角占优检查，非正定则返回 `ERR_S_NOT_PD`。
3. **原点无关周期维度探测**：先按非零跃迁范围检测候选周期轴，再对小体系沿半倒格矢 $\mathbf{k} = 0.5\mathbf{b}_\alpha$ 计算色散差，防止晶胞边界跨层的二维/一维体系被误判为三维。
4. **自旋与 TRS 判别**：检测自旋块非对角耦合（阈值 $10^{-8}\text{ eV}$）与实空间 TRS 破缺范数 $\|H(\mathbf{R}) - (-i\sigma_y) H^*(\mathbf{R}) (i\sigma_y)\|_\infty$（阈值 $10^{-4}\text{ eV}$），区分 `spinless`、`collinear`（分 `up`/`dn` 通道投影）、`noncollinear`（非磁 SOC）与 `noncollinear_magnetic`；同时在蓝图中规划对反铁磁（AFM）等磁空间群 $\mathcal{T}\tau$ 对称性的支持。

---

## 3. 分阶段演进路线图（无痛迁移策略）

为保障已有 37 项回归算例与科研基线不退化，采用三阶段平滑演进：

1. **Stage A（架构原型验证 — 已在 `autowannier_prototype/` 落地）**：
   - 在完全独立目录建成可运行的纯 Python 参考内核 `aw_next`（覆盖 IR、DeepH v0/v1、`split_hkb` 检测、`DeepH-dock` 协议、`DenseScipy` / `SparseShiftInvert` / `ExternalSubprocess` 后端、SCDM/PDWF/Stiefel 优化、Successive Halving 调度、五维评价与 CLI）。
   - 在无 Julia / 无 MKL 的 macOS Apple Silicon 本地环境中跑通 100% 单元测试与端到端 CLI 契约测试（退出码 `0`–`4`）。
2. **Stage B（双语言高性能内核对接）**：
   - 保持 Python `aw_next` 作为唯一控制面、调度面与评价面；
   - 将原仓库已经过高度优化的 Julia 数值内核（`spread_functional.jl` 零分配 `SpreadWorkspace`、`maximally_localized.jl` 的 `FastPowerStiefel` 与 `FastTRSSymplecticPowerManifold`、`jobs/block_krylov_schur.jl`）封装为无全局状态的库函数，通过标准 IR（HDF5/Arrow/进程池）接入 `aw_next.backends`；
   - 将 `workflow/petsc_slepc_solver.py` 升级为基于 MPI 常驻 worker 的批量 $k$ 点服务。
3. **Stage C（主线替换与历史资产收口）**：
   - 合并经修复后的实验分支能力（`origin/feat/six-metrics-1212` 五维指标、`origin/agy/qo-proto` QO 初始化、梯度修正后的 `origin/agy/tail-objective` 实空间尾正则）；
   - 以 `aw_next` CLI 与五维验收门控在集群全量回归（37 项回归 + TBG/缺陷超胞 + 非磁/磁性 SOC）上与原 `fewband.jl` 并行比对验收，通过后废弃旧 `autowannier.py`（Route A）与 `fewband.jl` 瀑布流。

---

## 4. 蓝图设计到原型 `autowannier_prototype/aw_next/` 契约映射

为保证设计文档与可运行代码完全对齐，原型包 `aw_next` 严格实现并锁定以下公共接口契约：

| 蓝图架构模块 | 原型实现模块 (`autowannier_prototype/aw_next/`) | 关键职责与对齐契约 |
|---|---|---|
| **IR 与配置 Schema** | `aw_next/ir.py` | 定义 `TightBindingIR`, `OrbitalShell`, `SpinMode`, `TargetSpec`, `BuildConfig`, `EvaluationConfig`；校验全部锁定 TOML 键名与目标规格。 |
| **DeepH 生态适配器** | `aw_next/adapters/deeph.py` | 统一加载 DeepH v0（含 `{'r','i'}` 复合类型与 `.npz`/JSON 回退）、DeepH v1（CSR 与 `position_matrix.h5`、spinful 预倍增/未倍增自动识别）；检测 `split_hkb` 返回 `ERR_INPUT_FORMAT`；提供 `DeepH-dock` `--from-dft` 桥接及输入校验。 |
| **可插拔本征求解器** | `aw_next/backends/eigensolver.py` | 实现 `DenseScipyBackend`（`eigvalsh`/`ldl` 精确惯性）、`SparseShiftInvertBackend`（`splu`+`eigsh` 自适应扩展 + 无界 `count:N` 显式报错 `ERR_INERTIA_UNAVAILABLE`）、`ExternalSubprocessBackend`（兼容 `petsc_slepc_solver.py` 协议）。 |
| **Wannier 数值内核** | `aw_next/wannier/` | 实现 $k$ 网格与 $b$ 矢量模板、中点重叠与 Cauchy-Schwarz SVD 压缩钳位、SCDM（`erfc`/`gaussian`/`isolated`，`lowdin`/`pao`/`mulliken`，冻结补全）、PDWF 完整壳层选择、标准/对数展宽 $\Omega$ 与解析梯度、Stiefel CG/L-BFGS、`wannier90_hr.dat` / `tb.dat` / `centres.xyz` 导出与往返验证。 |
| **多保真度调度器** | `aw_next/search.py` | `CandidateGenerator` + `SuccessiveHalvingScheduler`，严格使用 Selection Set 选优并输出 `search_log.jsonl`，取代 Phase 1–3 硬编码级联。 |
| **五维评价与物理检查** | `aw_next/metrics.py` | 实现受限/无上限匈牙利匹配、$\eta_2$ / 加权 RMSE、逐轨道展宽 $\Omega_n$、$H_W(\mathbf{R})$ `edge_to_origin_ratio`、轨道特征投影保真度、TRS 审计、位置算符质量标记（`"exact"` / `"finite_diff_fallback"`）及下游 `check`（`run_physics_check`：能隙/有效质量/Berry/Chern/$Z_2$/2000 点 MC DOS 与 Drude $\omega_p$）。 |
| **流水线与 CLI** | `aw_next/pipeline.py`, `aw_next/cli.py`, `aw_next/__main__.py` | 锁定 `validate`、`build`、`check` 三大子命令；生成 `REQUIRED_FILES`（`wannier90_hr.dat`, `wannier90_tb.dat`, `wannier90_centres.xyz`, `reference.json`, `metrics.json`）及 `report.json`、`report.md`；严格遵循退出码 `0` (`passed`), `1` (`failed`), `2` (`usage`), `3` (`quality_failed`), `4` (`files_incomplete`)。 |

### 锁定的 CLI 与 TOML 参数清单
- **CLI 子命令**：
  - `python3 -m aw_next validate <deeph_dir> [--config <path>] [--out <json>]`
  - `python3 -m aw_next build <deeph_dir> -o <out_dir> [--target <spec>] [--tolerance-meV <val>] [--kmesh <nx,ny,nz>] [--spin-channel <up|dn>] [--config <path>] [--backend <auto|dense_scipy|sparse_shift_invert|external_subprocess>] [--from-dft <fmt>]`
  - `python3 -m aw_next check <out_dir> [--spin-down <dn_dir>] [--kgrid N] [--out <json>]`
- **`--target` 规格**：`window:a,b`、`abs-window:a,b`、`halfwidth:x`、`count:N`、`auto`、`auto:fermi`、`auto:valence`。
- **TOML 配置键（`wannier.toml` / `--config` / `AW_CONFIG`）**：`target_window_relative_eV`, `target_window_eV`, `target_halfwidth_eV`, `target_count`, `auto_target`, `auto_target_mode`, `tolerance_meV`, `kmesh`, `spin_channel`, `fermi_energy_eV`, `n_valence`, `eigensolver_backend`, `num_band`, `num_wann`, `scdm_entanglement_kernel`, `scdm_sigma`, `scdm_basis`, `max_ghost_states`, `holdout_validation`，以及 `[evaluation]` 表下的 `weighting`, `energy_weights`, `sigma_eV`, `nu_eV`, `tau_eV`, `eta_reference`, `max_match_delta_meV`。
