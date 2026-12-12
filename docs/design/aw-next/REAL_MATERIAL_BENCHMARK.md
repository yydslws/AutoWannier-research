# 真实材料本机实测与重构对比报告（`MoTe2` & `MoTe2_soc`）

- **测试日期**：2026-12-12
- **硬件与环境**：Apple Silicon (`arm64`)，10 核 CPU，16 GB RAM，纯 Python/NumPy/SciPy/h5py（无 Intel MKL、无 Julia）
- **输入数据**：仓库自带两套真实 OpenMX + DeepH v0 预处理数据
  - [`tests/MoTe2/preprocessed/`](../../../tests/MoTe2/preprocessed/)（无 SOC，$n_{\text{ao}} = 52$，2D 半导体，直接带隙 $1.1416\,\text{eV}$）
  - [`tests/MoTe2_soc/preprocessed/`](../../../tests/MoTe2_soc/preprocessed/)（非磁 SOC，$n_{\text{ao}} = 114$，2D 半导体，直接带隙 $0.9107\,\text{eV}$，SOC 耦合 $0.814\,\text{eV}$，输入 TRS 破缺 $2.38 \times 10^{-10}\,\text{eV}$）

---

## 1. 首次真实材料实测暴露出的 6 个通用缺陷及修复

仅用合成小体系（8 轨道）测试时以下问题均未暴露，在真实 $\text{MoTe}_2$ 上全部触发并完成通用物理修复（无任何针对特定材料的硬编码）：

1. **全轨道预截断污染真实价带重叠矩阵（最致命数值缺陷）**（`aw_next/search.py`）：
   - 修复前在 `_contract_kpoints` 之前对完整 $52\times 52$ 重叠矩阵调用 `clamp_overlaps`，高能虚带（$+50 \sim +76\,\text{eV}$，$\sigma_{\max}=4.14$）通过 SVD 耦合污染真实价带块（$\|\Delta M\|_F = 0.248$），使 $\Omega_I$ 虚增 9 倍（$8.0 \to 72.5\,\text{\AA}^2$）。
   - 修复：移除预截断，仅在子空间收缩（去除半芯层与高能虚带）或孤立带群切片后对干净物理子块截断（残余 $\sigma_{\max} \approx 1.02$）。
2. **`pdwf_init` 缺少向原子试探轨道的 Löwdin 规范对齐**（`aw_next/wannier/init.py`）：
   - 修复前未执行 $U_k = Q_k\,\text{polar}(Q_k^\dagger A_k)$，各 $k$ 点本征态随机相位导致初始展宽爆炸至 $56\text{--}131\,\text{\AA}^2$、对数展宽梯度达 $3 \times 10^{11}$ 并在第 1 步卡死。
   - 修复后对任意独立 $U(1)$ 随机 Bloch 相位严格不变（$< 10^{-10}\,\text{\AA}^2$）。
3. **$-40\,\text{eV}$ 深半芯层带污染 PDWF 壳层评分、SCDM `erfc` 与优化空间**（`aw_next/wannier/init.py`, `optimize.py`）：
   - 新增基于全局能隙（$\ge 6.0\,\text{eV}$）的 `detect_semicore_exclusion`（自动检出 `MoTe2` 14 条 / `MoTe2_soc` 28 条深半芯层）；`select_pdwf_projector_sets` 改用纯目标态 Löwdin 投影权重；`_contract_kpoints` 增加对称下界截断。
4. **直接带隙孤立复合带群自动发现**（`aw_next/wannier/init.py`, `search.py`）：
   - 新增 `detect_isolated_manifold`（按 $\min_{\mathbf{k}}(E_{b+1}(\mathbf{k})-E_b(\mathbf{k})) \ge 0.25\,\text{eV}$ 识别包含目标态的最小直接带隙孤立带群），自动生成纯幺正规范 `isolated_mlwf` 候选（零鬼带、自动在 `MoTe2` 发现 11 带 Mo $4d$ + Te $5p$、在 `MoTe2_soc` 发现 22 带）。
5. **候选排序防发散与选择集边界对齐**（`aw_next/search.py`, `pipeline.py`）：
   - 修正 `rank_key` 分层与 Rung 0 晋级配额，杜绝“发散卡死但窗内鬼带少的破损模型反超健康模型”；补传 `sel_ref_full` 使选择集与留出集共享一致的窗口边界穿越例外；默认优化器切换为黎曼 L-BFGS + 自适应步长与 `log`-spread 卡死自动标准展宽热启动。
6. **吸收 `feat/six-metrics-1212`（`cc638823`）关键指标规范 & 修正纯价带物相误判**（`aw_next/metrics.py`, `pipeline.py`）：
   - `match_states` 全面升级为归一化 $L_2$ 平方代价 + 严格无溢出 Big-M（$\min(m,n)+1$），打破 $L_1$ 交叉匹配平局；
   - 落盘 `reference_selection.json` 与 `evaluation_scope` 口径指纹，严格隔离 `selection_metrics` 与 `holdout` 指标防泄漏；
   - 修正 `aw_next check` 将纯价带/纯导带模型误判为 `metal` 的缺陷（正确识别 `valence_only_model` / `conduction_only_model`）。

---

## 2. 修复前后 9 组真实材料对照结果（同命令、同输入）

| 算例 | 网格 | 修复前状态 / Holdout RMS / Ghosts / 展宽 | 修复后状态 / Holdout RMS / Ghosts / 展宽 | 选中候选 (`nw`) | 改善幅度 |
|---|---|---|---|---|---|
| `MoTe2_val_8x8` (`auto:valence`) | 8×8×1 | PASSED · `3.62 meV` · `0 gh` · `6.89 Å²` | **PASSED** · **`3.14 meV`** · `0 gh` · **`0.604 Å²`** | `scdm_gaussian` (14) | 展宽收紧 **11.4×** |
| `MoTe2_auto_6x6` (`auto`) | 6×6×1 | FAILED · `5292.00 meV` · `10 gh` · `56.42 Å²` (`metal`) | FAILED · **`17.14 meV`** · **`0 gh`** · **`0.890 Å²`** (`semi`, gap `1.1416 eV`) | `iso_pdwf` (11) | RMS 降 **309×** |
| `MoTe2_win2_8x8` (`window:-2,2`) | 8×8×1 | FAILED · `374.57 meV` · `12 gh` · `5.70 Å²` (`metal`) | FAILED · **`5.83 meV`** · **`0 gh`** · **`0.950 Å²`** (`semi`, gap `1.1380 eV`) | `iso_pdwf` (11) | RMS 降 **64×** |
| `MoTe2_win2_12x12` (`window:-2,2`) | 12×12×1 | *(新增收敛对照)* | **PASSED** · **`1.044 meV`** · **`0 gh`** · **`0.998 Å²`** (gap 误差 `0.217 meV`) | `iso_scdm` (11) | 网格收敛达 **1.0 meV** |
| `MoTe2_11band_8x8` (`window:-6.5,4`) | 8×8×1 | FAILED · `389.79 meV` · `2 gh` · `5.97 Å²` (`metal`) | FAILED · **`55.31 meV`** · **`0 gh`** · **`0.328 Å²`** ($\eta_2 = 5.91\text{ meV}$) | `pdwf` (17) | RMS 降 **7×**，0 鬼带 |
| `MoTe2_soc_val_8x8` (`auto:valence`) | 8×8×1 | PASSED · `4.40 meV` · `0 gh` · `11.31 Å²` (`metal`) | **PASSED** · **`2.30 meV`** · **`0 gh`** · **`0.411 Å²`** | `scdm_erfc` (28) | RMS 降 **1.9×**，展宽 **27×** |
| `MoTe2_soc_auto_6x6` (`auto`) | 6×6×1 | FAILED · `6395.34 meV` · `2 gh` · `70.30 Å²` (`metal`) | FAILED · **`15.56 meV`** · **`0 gh`** · **`0.832 Å²`** (Kramers `3e-7 meV`) | `iso_scdm` (22) | RMS 降 **411×** |
| `MoTe2_soc_win2_8x8` (`window:-2,2`) | 8×8×1 | FAILED · `2013.87 meV` · `40 gh` · `129.13 Å²` (TRS `467.8 meV`) | FAILED · **`5.05 meV`** · **`0 gh`** · **`0.889 Å²`** (Kramers `3e-7 meV`) | `iso_pdwf` (22) | RMS 降 **398×** |
| `MoTe2_soc_win2_12x12` (`window:-2,2`) | 12×12×1 | *(新增收敛对照)* | **PASSED** · **`0.798 meV`** · **`0 gh`** · **`0.936 Å²`** (gap 误差 `0.318 meV`) | `iso_scdm` (22) | **亚 meV 级** + 精确 TRS |

---

## 3. 高对称路径对照 `openmx.Band`（$\Gamma \to M \to K \to \Gamma$，90 个 $k$ 点）

按 `docs/workflow.md` 研究原则，将 DeepH 误差与 Wannier 误差严格分开报告：

| 模型 | `nw` | $\Delta E_{\text{DeepH}}$ (vs OpenMX) | 全流形 $\Delta E_{\text{Wannier}}$ (RMS / Max) | $[-2, +2]\,\text{eV}$ 窗 $\Delta E_{\text{Wannier}}$ (RMS / Max) | 物理检查关键值（`aw_next check`） |
|---|---:|---:|---:|---:|---|
| `MoTe2_val_8x8` | 14 | `0.000 meV` | `2.458 / 10.801 meV` | — | $\Omega_z(K) = -8.51\,\text{\AA}^2$，$C = 0$ |
| `MoTe2_win2_12x12` | 11 | `0.000 meV` | **`0.934 / 7.771 meV`** | **`0.879 / 5.540 meV`** | 直接带隙 `1.1416 eV`，$m_e^* = 0.62\,m_0$，$m_h^* = 0.72\,m_0$，$\Omega_z(K) = -8.78\,\text{\AA}^2$ |
| `MoTe2_soc_val_8x8` | 28 | `0.000 meV` | `1.740 / 9.976 meV` | — | $Z_2 = 0$，*(注：解纠缠外态 TRIM Kramers 劈裂 82 meV，提示后续可将 TRS 纳入排序门控)* |
| `MoTe2_soc_win2_12x12` | 22 | `0.000 meV` | **`0.729 / 6.484 meV`** | **`0.709 / 4.471 meV`** | 直接带隙 `0.9107 eV`，$m_e^* = 0.51\,m_0$，$m_h^* = 0.59\,m_0$，TRIM Kramers `3.01e-7 meV`，离网 TRS `2.86e-7 meV`，$Z_2 = 0$，$\Omega_z(K) = -22.24\,\text{\AA}^2$ |

---

## 4. 第二轮优化（v4）：早停提速、TRS Kramers 门控与哈密顿量实空间平滑正则

针对首轮实测记录的 3 项优化点，完成了以下 3 项通用算法升级并通过全部 **24/24 `pytest`**（含哈密顿量平滑梯度 `< 1e-6` 有限差分单测、TRS 门控单测与早停单测）：

1. **两级早停与孤立带群优先通道（`aw_next/search.py`）**：
   - 将直接带隙 `isolated_mlwf` 候选置于搜索首位；当孤立带群候选经 Rung 1 精炼已以严格裕度达标（`rms <= 0.5 * tolerance_meV`、`ghosts == 0`、满足 TRS 门控且 `spread_mean < 15 Å²`）时立即返回；一般纠缠搜索在 Rung 1 精炼前 2 个领先候选达标后同样早停。
2. **非磁 SOC 的 TRIM Kramers 简并物理门控（`aw_next/search.py`, `pipeline.py`）**：
   - 当输入为时间反演对称的非共线 SOC（`spin_mode == noncollinear` 且输入 TRS 破缺 `< 1e-4 eV`）时，在 `_run_candidate` 中以 `< 0.5 ms` 开销计算 $2^d$ 个 TRIM 点的 Kramers 劈裂 `selection_kramers_meV`；超过 `trs_kramers_tol_meV = 2.0 meV` 的候选禁止进入 Tier 0 并在 Tier 1 按比例罚分。
3. **无量纲哈密顿量实空间平滑正则 + 2D 6×6 选择网格（`aw_next/wannier/spread.py`, `optimize.py`, `search.py`）**：
   - 在 `optimize_joint_manifold` 加入源自 `hamiltonian_objective.jl` 的无量纲实空间平滑项 $J_H(U) = \frac{1}{E_{\text{scale}}^2 N_k}\sum_{\mathbf{k},\mathbf{b}} w_b\|H_W(\mathbf{k})-H_W(\mathbf{k}+\mathbf{b})\|_F^2$（默认权重 `subspace_opt_hamiltonian_weight = 0.05`）及解析 Wirtinger 梯度；并将 2D 选择网格上限从 `4×4`（16 点）提升至 `6×6`（36 点），消除高对称 $M$ 点附近能带切入盲区。

### v3 → v4 实测收益对照（同机、同输入、同命令）

| 算例 | v3（耗时 / RMS / 关键物理指标） | v4（耗时 / RMS / 关键物理指标） | 收益 |
|---|---|---|---|
| `MoTe2_win2_12x12` | `200s` · `1.044 meV` · `0 gh`（评估 20 次） | **`16s`** · **`1.044 meV`** · **`0 gh`**（仅评估 3 次） | 提速 **12.5×**，精度完全无损 |
| `MoTe2_soc_win2_12x12` | `680s` · `0.798 meV` · `0 gh`（评估 20 次） | **`35s`** · **`0.798 meV`** · **`0 gh`**（仅评估 3 次） | 提速 **19.4×**，精度完全无损 |
| `MoTe2_val_8x8` | `76s` · `3.136 meV` · `max 12.39` · `decay 2.20e-3` | **`45s`** · **`2.323 meV`** · **`max 8.70`** · **`decay 9.68e-4`** | 快 **1.7×**，RMS 降 **26%**，衰减紧 **2.3×** |
| `MoTe2_soc_val_8x8` | `251s` · `2.302 meV` · **Kramers `82.04 meV`** · `decay 1.77e-3` | **`156s`** · **`2.763 meV`** · **Kramers `2.77e-6 meV`** · **`decay 6.77e-4`** | 快 **1.6×**，**Kramers 改善 $3\times 10^7$ 倍** |
| `MoTe2_11band_8x8` (`[-6.5,4]`) | `86s` · `55.31 meV` · `max 987.5 meV` | `106s` · **`9.490 meV`** · **`max 55.39 meV`** · `0 gh` | RMS 再降 **5.8×**，最大误差降 **17.8×** |
