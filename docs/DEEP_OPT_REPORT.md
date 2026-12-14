# AutoWannier 深度优化与下一代多构型研究实测报告

**日期**：2026-12-14 · **分支**：`dev-lws` · **硬件环境**：`w003` 集群（`cmt` 节点：24 核 / 93 GiB RAM；全部性能与物理数据均来自真实 PBS 作业与原始稀疏 AO / 外部成熟软件独立对拍，无模拟或伪造结果）。

本报告完整记录 9 项已批准深度优化方向（Phase A / B / C）及 4 项新增跨构型/大规模研究方向（N1–N4）在 `w003` 上的实际收益、数值保真度、适用边界、失败/回退案例与遗留问题。

---

## 一、Phase A1：物化 I/O、实矩阵装载、SCDM 复用与产物策略（`opt/wave1-perf`）

### 核心改动
1. **精确 Marzari–Vanderbilt Berry 中心替代 Mulliken `write_centres_xyz`**（`workflow/fewband.jl`）：直接复用 `spread_functional.get_Omega` 的 Berry 中心（非周期真空轴使用非负投影权重），根治 `Fe_dn` 负 Mulliken 权重导致的 `0.979 Å` 中心外逸，并将 `TBG11164` 物化耗时从 `524 s` 降至 `<0.02 s`。
2. **`W_AO.h5` 改为显式 `--save-w-ao` 并附带严格规范指纹重建器**（`workflow/reconstruct_w_ao.jl`）：与 `--output-policy` 联动（`debug` 默认保存、`minimal`/`research` 默认跳过），同时写入 `w_ao_reconstruction_manifest.json`（含 `eigen_cache` 路径与每 $k$ 点文件/能带切片、`U_optimized.h5` SHA-256、输入指纹及每 $k$ 规范敏感 `c_gauge_sha256`）。重建 `W_AO = C * U` 时若检测到本征矢规范或 `U` 不匹配，强制报错 `[ERR_GAUGE_MISMATCH]` 拒绝拼接。
3. **小原胞 `wannier90.x` SMV / `Wannier.jl` 基准对照改为显式 `--benchmark-external`**（`workflow/w90_bridge.jl`）：保留快速 `WannierIO` `.tb` 读回与 Wigner–Seitz 兼容性检查，并给大网格 `get_Rvectors_mdrs` 增加规模门控（`GaP 10×10×10` 单独节省 `402 s`）。
4. **实矩阵 `DeepH-pack` 装载与 SCDM 去冗余**（`workflow/deeph_v1.jl`, `scdm_entanglement.jl`, `kmesh.jl`）：保留实 `SparseMatrixCSC{Float64,Int}` 块（避免 2× 复数内存膨胀）、线程并行 `by_cell` 组装、进程内模型加载去重、消除 `symR=true` 下 2× 重复厄米 SpMM、严格受控的无自旋 TRS `(k, -k)` 共轭折叠（对自旋/磁性体系无条件关闭）、移除 `[x[:, pool] for x in X]` ~5 GB 临时拷贝、跨候选 `nw` 两级缓存 `B_rep` 与 QRCP 枢轴前缀。

### `w003` 实测对照（同节点热缓存，基线 `9245348` vs 优化后，同目标物理空间）

| 体系（规模） | 墙钟时间（基线 → 优化） | 加速比 | SCDM 耗时 | 物化/外部耗时 | 峰值 RSS | 数值一致度 |
|---|---:|---:|---:|---:|---:|---|
| **`TBG11164_snap12`** (145,132→32, 6×6) | `1,964.4 → 492.2 s` | **3.99×** | `949.4 → 110.4 s` (**8.60×**) | 物化 `712.5 → 13.2 s` (**54.1×**) | `22.84 → 13.56 GiB` (**-40.6%**) | RMS 差 `1.8e-13 meV`；`reconstruct_w_ao.jl` `15 s` 校验重建 `2.5 GiB` |
| **`TBG3676_6x6`** (47,788→40, 6×6, 3 候选) | `1,252.6 → 499.2 s` | **2.51×** | `603.4 → 23.0 s` (**26.3×**) | 物化 `271.1 → 9.6 s` (**28.3×**) | `10.38 → 9.49 GiB` (**-8.6%**) | RMS 差 `4e-8 meV`，展宽差 `1e-7 Å²` |
| **`MoS2_8x8_Vs`** (2,867→16, 4×4, 3 候选) | `429.7 → 178.1 s` | **2.41×** | `234.7 → 55.1 s` (**4.26×**) | 外部 `43.9 → 5.0 s` | `8.48 → 5.44 GiB` (**-35.9%**) | RMS 差 `1.1e-11 meV`，展宽差 `1e-14 Å²` |
| **`GaP`** (39→18, 10×10×10) | `1,095.9 → 565.6 s` | **1.94×** | — | 外部 `554.6 → 4.2 s` (**131×**) | `5.87 → 4.95 GiB` (**-15.6%**) | 展宽差 `2.4e-9 Å²`；TB 读回差 `4.6e-14 eV` |
| **`Fe_dn`** (36→18, 8×8×8, 共线磁) | `602.5 → 315.0 s` | **1.91×** | — | 外部 `298.7 → 2.8 s` (**105×**) | — | RMS 差 **`0.0 meV`**、展宽 **16 位完全一致**；18 轨道中心误差 `<5.4e-6 Å` |

**适用条件**：`reconstruct_w_ao.jl` 依赖 `w_ao_reconstruction_manifest.json` 记录的 `eigen_cache` 文件；不使用 `AW_EIGEN_CACHE` 且需要 `W_AO.h5` 时应直接传入 `--save-w-ao`。

---

## 二、Phase A2：稀疏求解吞吐、安全全局带隙惯性复用与 Rank 8 混合精度可行性（`opt/wave1-solver`）

### 核心改动与实证发现
1. **求解器后端与 `iparm(8)` 实测**：`Pardiso.jl` 已链接 `MKL_jll 2025.0.1`（较集群系统 MKL 2020.1 新 5 年）。在 `TBG1084`（14,092 AO, 16 RHS）实测：**`iparm(8)=0` 比默认 `iparm(8)=2` 快 3.6×**（`0.231 s` vs `0.840 s`，残差 `1.1e-12`），而 `iparm(8)=-1` 开启扩展精度累加反而慢 9×（`2.061 s`）。SuiteSparse UMFPACK 慢 10–14×；单节点 PETSc/SLEPc MUMPS 8 进程超 1,500 s 未完成（对比 MKL Pardiso+BKS `16.3 s`）。
2. **TRIM 实对称求解（`mtype=-2`）+ Phase-11 符号分解复用 + 内存感知多 $k$ 打包 + 稠密中尺度谓词**：在严格验证矩阵实数性与对称性（绝不用于复 SOC/磁性体系）后，TRIM 点启用实 `Float64` 分解与实 BKS（LU 内存减半、加速 2–3.8×、附带免费 `iparm(23)` 惯性）；同 CSC 模式复用 Phase-11 符号分析（`iparm(2)=3`）；消除 `OPENBLAS_NUM_THREADS` 与 MKL 线程竞争并移除 `n>20000` 强制串行阈值；中尺度稠密矩阵（如 `TBG148` 54.4% 稠密度）自动转多线程 LAPACK `zhegvd`/`dsygvd`。
3. **严格门控的安全全局带隙惯性复用**（`workflow/inertia.jl`）：仅在同时满足（a）位移求逆圆盘局部谱完整、（b）全局带隙 `>= 0.05 eV`、（c）邻近 $k$ 色散不跨隙、（d）强制第二 $k$ 点（含奇数网格离网实 TRIM $M$ 点）精确复核全部通过时复用；金属体系（`Fe_up`, `W`）无条件回退逐 $k$ 惯性计算。

### `w003` 实测冷启动求解对照

| 体系 | 冷启动耗时（基线 → 优化） | 加速比 | 残差 / $S$-正交 / 与基线偏差 | 惯性复用行为 |
|---|---:|---:|---|---|
| **`TBG148`** (1,924 AO, 3×3×1, nb=64) | `70.05 → 11.60 s` | **6.04×** | `8.32e-14` / `2.41e-14` / `2.02e-11 meV` | 稠密全谱 |
| **`TBG1084`** (14,092 AO, 4×4×1, nb=40) | 求解 `407.00 → 139.15 s`（总 `471.93 → 209.84 s`） | **2.92×**（总 **2.25×**） | `2.32e-8` / `2.93e-12` / `1.07e-9 meV` | 24 meV 远隙 `<50 meV` 安全回退，精确一致 |
| **`TBG3676`** (47,788 AO, 4 冷 $k$ 点, nb=48) | 求解 `691.84 → 231.65 s`（总 `807.01 → 334.50 s`） | **2.99×**（总 **2.41×**） | `5.49e-8` / `1.21e-12` / `2.84e-10 meV` | 3 并发打包（822% CPU），`below=[7352]*4` 精确一致 |
| **`hBN_72x72_Vb`** (134,771 AO, $\Gamma$ / 3×3 惯性) | $\Gamma$ `472.46 → 122.65–136.79 s`；惯性 `1,123 → 75.9 s` | **3.45–3.85×** / 惯性 **14.8×** | `7.45e-8` / `3.59e-13` / `3.67e-10 meV` | `global_gap_reuse` 仅 2 次实 TRIM 分解，`below=[20734]*9` 精确一致 |
| **`Fe_up`, `W`** (金属安全对照) | — | — | 100% 精确一致 | 强制触发 `per_k_fallback`（`Fe_up=[16,18,19]`, `W=[5,6,7]`） |

### Rank 8 混合精度求解可行性实证（`workflow/mixed_precision_solver.jl`，严格 opt-in）
- **裸 FP32 (`iparm(28)=1`)**：在全部 4 个测试体系均发散失败（`TBG1084 res=3.56e-3`，`TBG3676 res=5.95e-3`，`hBN_72x72_Vb res=1.61e-3`，**`TBG11164` $K$ 点灾难性误差 `486.49 meV`、`res=4.28`**）。禁止裸 FP32。
- **FP32-LU + FP64 迭代精化 / 预条件 GMRES + 自动回退**：全系列降低 LU 内存 **39.4–44.6%**（`TBG3676` `6.21→3.50 GB`；`hBN_72x72_Vb` `6.77→4.10 GB`；`TBG11164_K` `21.55→11.95 GB`）。在 `TBG1084`、`TBG3676`（`0.083 meV` 劈裂误差 `4.97e-11 meV`）与 `hBN_72x72_Vb`（经 GMRES 救回）达到完整 FP64 精度（`<= 1.35e-9 meV`）；在极端病态的 `TBG11164` $K$ 点（`0.0018 / 0.111 meV` 魔角簇紧贴位移点）自动检测线性求解停滞并无损回退 FP64（`0.00 meV` 误差）。由于迭代精化与延迟选主元导致墙钟慢 2.4–3.6×，仅定位为 **opt-in ~43% 内存解压模式**，不替代默认 FP64。
- **邻近 $k$ 点 BKS 子空间热启动**：保持 `<5e-11 meV` 精度，单步降低 BKS 求解量 `1.4%–16.3%`。

---

## 三、Phase B：能带连通性、平滑冻结、算符完备与 Berry/自旋/量子度规保真（`opt/wave1-physics`）

### 核心改动与真实材料对照
1. **Berry 曲率 Gibbs 误差根治与非正交 AO Berry 修正**（`kmesh.jl`, `workflow/fewband.jl`, `physics/interpolation.py`）：
   - 修复 `physics/interpolation.py` 非正交 AO Berry 曲率公式：单层 `hBN` $K/K'$ 点达到 **`-2.628742 / +2.628742 Å²`**，与 6 位精确 FHS AO 参考差 **`3.77×10⁻⁸ Å²`**。
   - 修复 `write_tb` 位置矩阵 Gibbs 伪影（精确 PAO polar-logm 与无 PAO 文件时的稀疏协变 `R_pos+S(R)` Richardson-4 polar-logm）：`hBN_v1` Berry 曲率误差从历史 **`15.0%–24.2%`** 降至 **`1.31%` ($K$) / `1.28%` (路径 L2) / `1.14%` (36×36 L2)**——同 `12×12` 网格下比实测 `postw90.x` (`7.51%`) 精确 ~6×。
2. **纯几何稀疏 CSR PAO $X_\alpha(\mathbf{R}), Q_{\alpha\beta}(\mathbf{R})$ 与连续项量子度规**（`tools/exact_overlaps.py`, `physics/properties/quantum_geometry.py`）：
   - 移除 `d.n <= 256` 硬门槛（扩展至 `8192` 并自动启用 cKDTree 稀疏 CSR 与轨道对缓存）：在 **`hBN_10x10_Vb` (`n_ao = 2,587`，旧门槛 10×)** 上实测 **`98.0 s / 169.5 MB`** 完成全部 `13,855` 块 PAO $X_\alpha+Q_{\alpha\beta}$ 计算，无 OOM。
   - 在 `hBN` ($K$) 补齐连续基组 $Q_{\alpha\beta}$ 修正（`g_proj_xx = 2.50254`, `dg_cont_xx = +0.01162`, `g_total_xx = 2.51416 Å²`），严格满足 PSD、Cauchy–Schwarz、迹不等式与 `<1e-12` 规范不变性。
3. **原生稀疏自旋算符 `spin_R.h5` + Fortran 3 行 `.spn` + 真实 `postw90.x` 自旋霍尔电导**（`workflow/fewband.jl`, `physics/operators.py`, `physics/backends/external.py`）：
   - **`MoTe2_SOC`** (`12×12, nw=20`)：Kramers TRIM 劈裂 **`3.01×10⁻⁷ meV`**，$K$ 点 $\langle S_z \rangle$ 与精确 AO 误差 **`0.000000 ħ/2`**，离网平均 `0.00352 ħ/2`；真实 `postw90.x` (`read_spn=True, rc=0`) 算得 `SHC = -1.256 (ħ/e)·S/cm`。
   - **`Bi2Se3_SOC`** (`10×10, nw=28`)：Kramers TRIM 劈裂 **`7.33×10⁻⁸ meV`**，$\langle S_z \rangle$ 误差 `<2×10⁻⁴ ħ/2`；真实 `postw90.x` (`read_spn=True, rc=0`) 算得 `SHC = +14.606 (ħ/e)·S/cm`。
4. **全 BZ 连通图 + 局域 $k$-选择性平滑冻结（绝不缩减用户目标空间）+ $\Omega$ 标度惩罚 + `L_tail`**（`subspace_opt.jl`, `tail_objective.jl`, `jobs/job_scdm_entanglement.jl`）：
   - **`TBG11164`（145,132→32, 6×6，35 点精确 145k-AO 叠图）**：`12_gamma` 全路径 RMS **`0.1754 → 0.1087 meV`**（-38.0%）、最大误差 **`1.2200 → 0.5751 meV`**（**-52.9%**）；`16_snapped` 全路径 RMS **`3.6404 → 1.6396 meV`**（-55.0%）、25 离网点 RMS **`3.7112 → 1.3571 meV`**（**-63.4%**）；`KG_1_24` 夹挤边界带误差降 **4.4–4.8×**（`1.519/1.494 → 0.315/0.339 meV`），4 条魔角平带保持 `0.0668 meV` RMS，`Omega/nw` 降至 `999.6 Å²`。
   - **`TBG148 [-2,+2]` (`nb=56, 6×6`)**：由 `103.87 meV`（`m_min_sv=2.87e-4`）降至 **`8.89 meV`（11.7× 改善，`m_min_sv=0.576`, `Omega` 降 50%）**。诚实记录：在不缩小连续狄拉克锥目标窗且不扩增 `nb`/`kmesh` 时未能压至 `<5 meV`。
   - **`W` (`10×10×10, nw=9`) `L_tail`**：实空间边界截断幅值 `max_H_edge` 降 **43.0%**、边界/原点比降 **53.6%**、`Omega` 降 **23.1%**；因存在轻微能带/展宽权衡，保留在 Phase `2f` 严格选择门控下按需触发。

---

## 四、Phase C & Lever 5：架构解耦、原生 `.chk`、严格物理谓词、原胞反折叠与孤立缺陷提取

1. **原生 `WannierIO.write_chk` 导出（零 `wannier90.x` 调用）**（`workflow/chk_export.jl`, `workflow/w90_bridge.jl`）：在 `hBN`、`Si`、`Fe_up` 上直接写出 `.chk`（提速 `2.8–9.1×`，`hBN` 仅 `0.569 s`），真实 `postw90.x` 对拍 `wannier90.x` 生成 `.chk` 全部达到 **`<= 2.11×10⁻⁹`** 精度（DOS `0.00 / 1.06e-16`、BoltzWann `<= 2.11e-9`、Berry 曲率 `<= 1.16e-10`）。
2. **纯 Julia 内存评分器 `FewbandScore`**（`workflow/fewband_score.jl`）：完全替代逐候选 Python 子进程，在 9 个真实模型上实现 **`<= 6.2×10⁻¹⁵ eV`** 精确一致，大体系提速 **118×–491×**（`hBN_72x72_Vb` `566.5 → 1.155 ms`；`TBG11164` `637.3 → 3.731 ms`；`TBG3676` `667.2 → 5.637 ms`）。
3. **物理校验的自动费米能 `FermiLevel`**（`workflow/fermi_level.jl`）：强制检查电子数、价电子表、体系净电荷与自旋简并度；缺失输入时严格报错 `ERR_MISSING_PHYSICS_INPUTS`（`ef_eV = null`，绝不静默猜 `0 eV`）。输入完备时在金属 `W` 达到 **`+0.001 meV`** OpenMX DFT 精度，在 `Si`/`hBN`/`Bi2Se3_SOC` 精确落于带隙内，在共线 `Fe` 给出精确磁矩 `4.544 μB`。
4. **4 项物理谓词与 52 处硬阈值审计**（`workflow/physical_predicates.jl`, `docs/HARDCODED_CUTOFF_AUDIT.md`）+ **原生共线双自旋 `--spin both`**（在 `Fe-deeph-v1` 单命令生成 `spin_up/` + `spin_dn/` + `collinear_summary.json`）。
5. **四重门控 Fail-Closed MDR (`GatedMDR`)**（`workflow/mdr_ws.jl`）：在 8 个真实模型上实现 **0/8 退化**——自动拦截 `hBN_72x72_Vb`（朴素 MDR 退化 8.6×）与 `Fe_dn`（朴素 MDR 退化 30.5%），并在所有物理门控通过的 `TBG11164_snap12`（**+2.82%**）与 `hBN`（**+11.55%**）获得可靠增益。
6. **Lever 5 精确原胞反折叠与孤立中隙缺陷态提取**（`workflow/primitive_unfold.jl`, `workflow/defect_extract.jl`）：
   - **完美超胞精确折叠**（严格校验 $H(\mathbf{R}), S(\mathbf{R})$ 平移不变性）：`GaP_4x4x4`（2,048 → 32 AO = **64×**，FP32 DeepH 舍入容差 `1e-4 eV`）精确复现 2,048-AO 超胞能带（**`0.52 µeV` RMS**、Ku 求和规则误差 `3.27×10⁻¹³`、单 $k$ 提速 **4,521×**）。
   - **对称性破缺缺陷超胞（严格拒绝原胞折叠！）**：在 `MoS2_8x8_Vs`（3 缺陷带，**955.7×** 压缩，`0.00237 meV` RMS）、`hBN_10x10_Vb`（2 深中隙 N-2p 悬键带，**1,293.5×** 压缩，**`0.20 µeV` RMS**，`core6A=98.8%`）与 `GaP_4x4x4_Vp`（3 维 $t_2$ 三重态，**678.3×** 压缩，`3.874 meV` RMS）上精准提取局域缺陷模型；在莫尔负对照 `TBG148_UMM` 严格拒绝折叠并标记 `non_periodic_or_moire`。

---

## 五、四项新增跨构型与大规模研究方向（N1–N4，详见 `docs/NEXTGEN_RND_REPORT.md`）

1. **N1 跨结构复用 & N2 增量 Wannier 化**（`workflow/incremental_wannier.jl`, `continuous_gauge.jl`）：
   - **47,788 AO `TBG3676 halo18 → halo22`**：无稠密矩阵稀疏 $S$-度量投影仅耗时 **`15.16 s`**（9 $k$ 点，`min_sv = 0.999967`），热启动 BKS 总提速 **1.56–1.84×**（求解 **1.73–2.08×**，`<=5.6e-8 meV` 精度），离网 $M$ 点精确 AO 叠加误差降 **2.77×**（`17.05 → 6.16 meV`）。
   - **真实 DeepH-UMM 10 构型 `hBN` 参数扫描**：`0–2%` 应变实现 **`132×` 更平滑的 `H_W(R; ε)`**（`55.6–57.1 eV → 0.43–0.90 eV`）；`0.00–0.08 Å` 光学声子位移误差降 **8.4× (`0.02 Å`) / 17× (`0.04 Å`) / 22.5× (`0.06 Å`)**，并在 `0.08 Å` 带隙闭合处诚实检出带反转边界。
   - **跨扭角迁移 `TBG76 (76 at) → TBG148 (148 at)`**：自动提取 `87.6% C:p_z` 特征，经保真度门控安全回落至 `ao_character_scdm`，比冷启动展宽降 **-6.5%**、MLWF 提速 **1.7×**；同时识别并修复了 OpenMX v0 与 DeepH-pack v1 的基组置换差异（`||dS||/||S||: 0.945 → 8.18e-6`）。
2. **N3 自适应 $k$ 网格与多保真计算**（`workflow/adaptive_kmesh.jl`）：`MoS2` 谷 Berry 曲率自适应四叉树积分用 **240 点** 达到优于均匀 `64×64`（4,096 点）的精度（**17× 减点**）；`TBG148` 热点采样仅 6 点捕获 **96.0%** 全 BZ 最坏误差。诚实局限：均匀傅里叶 Wannier 插值在 $\ge 16$ 节点时仍优于散点标量 RBF 补丁。
3. **N4 多节点分布式超大规模求解**（`workflow/distributed_solve.py`）：在 `w003` 打通 OpenMPI 5.0 + PETSc 3.26 + SLEPc 3.26 + `SuperLU_DIST` 跨节点计算（解决 UCX `ulimit -l` 与 PRRTE 通信配置），实测 **`SuperLU_DIST` 比 MUMPS 快 3.53×**，并在 **`TBG3676_G`（47,788 AO, `nnz=49.73M`）2 节点 / 8 进程** 实现每节点峰值 RSS 下降 **-45.4%**（`18.34 → 10.00 GiB`，比单节点 Pardiso 低 15.5%，总内存仅增 8%，精度 `1.49e-8 meV`），明确了 2D 十万原子体系（12–16 节点 `SuperLU_DIST`）及 3D 十万–百万原子体系（无矩阵多项式滤波特征求解）的演进路线。

---

## 六、遗留问题与后续探索重点

1. **SOC-TRS 边界连续性**：`Bi2Se3_SOC` 上 `nw=32` 达 `1.66 meV`（`m_min_sv=0.0933` 略低于 `0.10` 门槛），后续可增加针对 SOC-TRS 外空间截断的温和恢复策略。
2. **3D 十万至百万原子无矩阵求解**：2D 层状体系在 12–16 节点 `SuperLU_DIST` 下可覆盖 ~100k 原子，3D 稠密近邻超胞的 LU 填充随 $N^{4/3}$ 增长，需向多项式滤波 / 预条件迭代（如 Chebyshev-filtered / FEAST / contour-integral）演进。
3. **大体系 `TBG148 [-2,+2]` 连续狄拉克锥高能窗**：在不缩减物理目标窗的前提下，进一步压至 `<5 meV` 需要更高 `num_band` 或局域自适应外空间。

---

## 七、Wave 3 深化集成与 S/A 级突破实测（2026-12-15，全部合入 `dev-lws`）

针对四项代码审计反馈与 S/A 级攻关方向，Wave 3 在 `w003` 上完成了全部生产级接入与真实验证：

### 1. 统一口径 `TBG11164` 核查与核心保护修复（`docs/TBG11164_UNIFIED_AUDIT.md`）
- 在完全相同的 **35 点 / 28 离网点 145,132-AO 参考 CSV** 上逐一复核：查明此前 Phase B 报告 `1.357 vs 3.711 meV` 的差异源自 2 带索引偏移、非单射匹配、25 vs 28 点子集及 `select_k_selective_frozen_ids` 中残留的 `|| true` 导致 540/576 态解冻（引发 21–27 条假带与 4 平带退化 2.93×）。
- 修复为**严格外边界剥离 + 内部核心带保护**（`subspace_opt.jl`）后，实时验证 **`wave3_fixed_sf_split`**：**0 假带 (`passed`)**、仅解冻 91/576 外边界夹挤态、`m_min_sv` 由 `0.8165` 升至 **`0.8252`**；同 28 离网点下 4 平带精确保持 `0.0377 meV`（带宽 `35.8512`、$K$ 劈裂 `0.1108 meV`），`12_gamma` RMS/Max 降 **-19% / -35%**（`0.575→0.466 / 5.405→3.503 meV`），`16_snapped` RMS/Max 降 **-9.5% / -22%**（`0.586→0.531 / 5.405→4.238 meV`）。

### 2. S1 · 全流程集成剖析与剩余冗余消除（`docs/PIPELINE_PROFILE_52A1FFA.md`）
- 消除多候选并发 SCDM 缓存惊群（`Base.Event`）、加入纯实 FMA 行连续 CSC SpMM（`2.58×`）与精确 MGS-QRCP（`4.21×` vs `zgeqp3`，枢轴按位一致）及 `SpreadWorkspace` 合并求值：
  - **`TBG11164_snap12`（热缓存）**：在 Phase A1（`1,964→492 s`）基础上再降 **`537.6 → 367.4 s`（1.46×，累计提速 5.35×）**，`scdm` **`132.2 → 43.5 s`（3.04×，累计 21.8×）**，12 位精确一致。
  - **`MoS2_8x8_Vs`（热缓存）**：`225.0 → 184.4 s`（1.22×），`scdm` CPU 降 **6.09×**，峰值 RSS **`7.81 → 5.19 GiB`（-33.5%）**。
  - **`TBG3676_6x6`（热缓存）**：`534.9 → 460.2 s`（1.16×），12 位精确一致。

### 3. S2 · 精确位置、自旋与量子几何算符扩展至 145,132 AO 万原子体系（`tools/exact_overlaps.py`, `workflow/large_operators.jl`）
- 引入真 PAO 截断半径裁剪、量化位移去重 + 精确 $SO(3)$ 实球谐键帧旋转与 1D 样条径向表（去重比 **1,649×–5,183×**），纯几何 PAO $X_\alpha+Q_{\alpha\beta}$ 全线突破万原子且 `b=0` 审计全过：
  - `hBN_10x10_Vb`（2,587 AO）：**`10.57 s` / `0.20 GiB`**（较 Wave 1 提速 9.2×）
  - `TBG3676`（47,788 AO，50.4M nnz）：**`282.87 s` / `1.13 GiB`**
  - `hBN_72x72_Vb`（134,771 AO，91.1M nnz）：**`547.97 s` / `0.43 GiB`**
  - **`TBG11164`（145,132 AO，153.2M nnz）**：**`871.27 s` / `1.44 GiB`**
- 无 `W_AO.h5` 流式块投影（`workflow/large_operators.jl`）直接算得万原子体系完整连续量子几何张量（全部满足 PSD / Cauchy–Schwarz / 迹不等式与 `10⁻¹⁴–10⁻¹⁶` 规范不变性）：
  - `TBG3676`（47,788 AO）：`699.3 s / 10.9 GiB`，4 平带 $\frac{1}{2\pi}\int\text{Tr}\,g = 18.789$，`324/324` 通过。
  - `hBN_72x72_Vb`（134,771 AO）：`325.4 s / 17.3 GiB`，证明仅投影项 `g_proj = 5×10⁻⁶ Å²` 偏小 6 个量级，而 PAO 连续项 $Q_{\alpha\beta}$ 精确恢复 `3.462 / 3.430 Å²`（与 `10×10` 精确 AO 误差 `0.4–1.3%`）。
  - **`TBG11164`（145,132 AO）**：`1,995.6 s` / 峰值仅 **`7.74 GiB`**，4 魔角平带连续项贡献约 `24%` 带隙区量子度规，`324/324` 通过。

### 4. S3 · 复杂纠缠能带与 SOC 子空间构造（`subspace_opt.jl`, `jobs/job_scdm_entanglement.jl`）
- 引入全局带隙双侧分离（价/导带独立）邻近正则化 Kramers 成对连续平滑（`smooth_outer_subspace_continuity!`）：
  - **`Bi2Se3_SOC`（`nw=32`）**：由 Wave 1 的 `1.66 meV, m_min_sv=0.0933 (warn), Omega=76.52` 彻底治愈为 **`passed` 胜出方案：`1.190 meV`（-28%）、`0` 假带、`m_min_sv=0.8198`（8.8×）、`Omega=38.27`（-50%）**，TRIM Kramers `7.33×10⁻⁸ meV`，真实 `postw90.x` SHC `14.10 (ħ/e)·S/cm`。
  - **`MoTe2_SOC`**：零退化（`3.663 meV, m_min_sv=0.4124, 0` 假带）；**`Fe_NC_111`（破 TRS 磁 SOC）**：`passed`, `4.817 meV`, `0` 假带，精确 `[1,1,1]` 磁矩 `(1.291, 1.291, 1.291) μB`。
  - **`TBG148 [-2,+2]`**：`8.89 → 5.509 meV`（-38%），最大误差 `86.1 → 33.97 meV`（-61%）；诚实界定无隙 148-$p_z$ 石墨烯在 `±2.0 eV` 切面必然存在光滑外态掠边。

### 5. 统一生产 CLI 接入（Issue 1 + A1 + A4）、严格 `<=1e-8` 增量求解与跨构型导数（A2）
- 全部 5 项新能力已接入 `./autowannier` 主控流程并通过真实 CLI 端到端测试（`--mode auto|wannier|primitive-unfold|defect-extract`、`--incremental-from --gauge-anchor-gamma --warm-solve`、`--solver-precision fp64|fp32-ir|fp32-ir-gmres|auto-ram-relief`、`--adaptive-k-audit`、`--distributed-nodes`）。
- **Phase-A2 + 严格 `<=1e-8` 残差增量求解（47,788 AO `TBG3676 halo18→halo22`）**：全 40 带残差收紧至 **`9.61×10⁻⁹`**（较 Wave 1 严格 **1,550×**），波函数重合度 **`min_sv = 1.0000000000`**，总耗时 **`350.74 s`**（较 Wave 1 `1,353 s` 快 **3.86×**，较 A2 冷启动 `438.42 s` 快 **1.25×**，求解阶段 **1.43×**、RHS 减 **1.52×**）。
- **跨构型连续有效哈密顿量与导数 `ConfigDerivatives`（`workflow/config_derivatives.jl`）**：在真实 DeepH-UMM `hBN_3x3` 扫描上精确验证非正交 Löwdin/Pulay 度规联系——应变带隙形变势 $\partial E_g/\partial\epsilon = -2.81084\text{ eV}$（精确 AO `-2.81081 eV`，**误差 `0.0010%`**；冷 Wannier 误差 `>2,500%`）；光学声子形变势 VBM `-1.8905 eV/Å`（精确 AO `-1.8900`，**误差 `0.03%`**；冷 Wannier 变号错 11×）、CBM `+0.4227 eV/Å`（精确 AO `+0.4201`，误差 `0.6%`）。

### 6. A3 无矩阵求解器、Rank 8 智能移位加速与 4 节点 145k-AO 实测（`docs/MATFREE_AND_MIXED_PRECISION_REPORT.md`）
- **Rank 8 零回退突破（0/5 回退）**：智能移位偏移（`+0.045 eV`）+ 活跃列批量 IR/FGMRES 彻底救回 **`TBG11164_DiracK`（145,132 AO）** 与 **`TBG1084_K`**（0 回退，LU 省 **`-44.6%` / `-42.7%`**，`0.110832 meV` 劈裂误差仅 **`2.84×10⁻¹¹ meV`**）；`hBN_72x72_Vb_G` 混合精度耗时降至 `341.13 s`（仅 FP64 的 **1.33×**，0 GMRES，省 **-39.4%** LU 内存）。
- **4 节点 96 核（352 GiB）真实 >130k-AO 分布式求解 + `AW_EIGEN_CACHE` 直出**：
  - `TBG3676_G`（47,788 AO）：4 节点 `241.82 s`（较 Wave 2 提速 **1.61×**），每节点 RSS **`5.02 GiB`**（较单节点 **-72.6%**，内存扩展效率 `98.6%`）。
  - `hBN_72x72_Vb_G`（134,771 AO）：4 节点 `645.84 s`，每节点 RSS **`9.99 GiB`**（`99.0%` 理想内存扩展，误差 `7.83×10⁻¹⁰ meV`）。
  - **`TBG11164_G`（145,132 AO，151.1M nnz）**：4 节点 `972.34 s`，每节点 RSS **`16.16 GiB`**（较单节点 **-50.9%**，误差 `7.64×10⁻⁹ meV`）。
- **无矩阵 `O(nnz)` 求解器实证（`workflow/matrix_free_solver.jl`）**：4 类零 LU 求解器 + 6 类 `O(nnz)` 预条件子在 `GaP_4x4x4_Vp` 达 `6.90×10⁻⁹` 精确收敛（仅 `81 MB` 内存），在 `TBG1084_G` 达 `0.03 µeV` 本征值精度（`0.406 GiB`）；同时定量揭示 >47k-AO 真实 LCAO 体系因 `kappa(S)=1,566–2,711` 与谱宽 `202–226 eV` 导致轻预条件子停滞的物理根因，指明下一步需转向区域分解/多重网格或不完全分解预条件。
