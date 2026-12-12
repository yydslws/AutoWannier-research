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

## 4. 已知剩余优化空间（诚实记录）

1. **搜索耗时优化**：`MoTe2_soc_win2_12x12` 耗时 680s，主要耗在把 7 个候选都推进到 Rung 1（400 步）——而 `iso_scdm`/`iso_pdwf` 单独收敛只需几秒到十几秒。后续可在 `SuccessiveHalvingScheduler` 加入“当最优候选已提前满足 `tolerance_meV` 且 `ghosts == 0` 且梯度收敛时早停”或并行化候选评估。
2. **解纠缠态的 Kramers 门控**：在 `MoTe2_soc_val_8x8` 上，解纠缠候选 `scdm_erfc_nw28` 虽然价带 RMS 仅 `2.30 meV`，但未冻结的导带外态在 TRIM 点存在 `82 meV` Kramers 劈裂；在候选排序中引入 TRS 破缺惩罚即可优先保留精确 Kramers 配对模型。
3. **非孤立切窗边界（如 `MoTe2_11band_8x8` `[-6.5, 4.0]`）**：第 27 条带在 $M$ 点跌入 $+3.67\,\text{eV} < +4.0\,\text{eV}$，而其余大部分 $k$ 点在 $+4.0\,\text{eV}$ 以上，造成窗边切带最大误差 `987 meV`（但 $\eta_2$ 仅 `5.91 meV`），后续需配合光滑外窗权重或哈密顿量实空间衰减正则进一步改善。
