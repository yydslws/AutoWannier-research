# 02. 评价指标重构与求解器/优化器设计方案

本文面向 [01_current_diagnosis.md](01_current_diagnosis.md) 揭示的两大科学核心缺陷——**唯能带三指标盲区**与**MKL 锁死/级联脆弱性**——给出系统的数学与算法重构方案。

---

## 第一部分：多维评价指标体系重构

### 1.1 现有评价体系的深层缺陷

1. **三指标验收的物理盲区（`workflow/fewband_lib.jl:591-614`）**：
   - `judge_quality` 仅检查 `target_rms_meV <= tolerance_meV`、`unmatched_targets == 0`、`ghosts_total <= max_ghost_states`（默认 `0`）。
   - `choose_candidate` 仅按 `(unmatched_targets + ghosts_total, target_rms_meV, num_wann)` 三元组字典序选优，忽略了轨道特征、Wannier 展宽 $\Omega_n$ 与实空间衰减尾。
   - **反例**：若某非物理子空间通过高能空带强行混合在验证 k 点上凑出较低能带误差，虽满足三指标，但其投影权重偏离目标原子壳层，导致实空间跃迁 $H_W(\mathbf{R})$ 长程振荡或下游电声/光学响应失效。
2. **二分图匹配无距离上限（`workflow/fewband_score.py:45`）**：
   - 仅调用 `scipy.optimize.linear_sum_assignment(np.abs(diff))`。当子空间遗漏目标能带时，匈牙利算法会把相距数 eV 的远端能带强行配对，掩盖真实的缺失态问题；窗口假带判定又依赖硬编码的 `0.05` eV（50 meV）边界穿越特判（L84–91）。
3. **算符质量未纳入通过门槛（`workflow/fewband.jl:94-104, 1203, 2330-2342`）**：
   - 当 `position_matrix.h5` 与 OpenMX PAO 均不可用时，`write_tb` 回退到有限差分重叠联络（注释 L1203 记录其在 hBN 谷 Berry 曲率上造成 25–43% 误差）。尽管 `report.json` 记录了 `position_operator_quality = "finite_difference_approx_only"`，却仍以退出码 `0`（`passed`）结束，极易误导下游输运/拓扑计算。
4. **`feat/six-metrics-1212` 分支的启发与不足**：
   - 分支 `cc63882` 引入了受限匹配 `match_states`、Vitale 双谱 Fermi-Dirac 权重 $\eta_2$（`eta2_meV`）、分窗/高斯加权 `weighted_rmse` 与逐轨道展宽 `spread_mean` / `spread_max`；但仍将后两者定义为“仅报告不参与筛选与门控”，且缺失**轨道特征投影保真度**、**对称性/TRS 残差门控**及**实空间衰减门控**。

---

### 1.2 五维综合评价架构（`Evaluator`）

目标架构将模型评价从单维能带误差扩展为**五个正交物理维度**，并显式区分“候选筛选指标”“独立留出验收指标”与“分级物理适用域声明”：

#### 维度一：谱学保真度与 Fermi 加权精度（Spectral Fidelity）
- **无阈值完整距离**：`raw_rmse`（meV）、`target_max_meV` 与分位数 `error_percentiles_meV`（p50/p90/p95/p99），杜绝靠阈值剔除坏点美化 RMS。
- **能量权重加权误差**：支持三种 TOML `[evaluation]` 策略（兼容 `feat/six-metrics-1212`）：
  1. `uniform`：等权 RMS；
  2. `windows`：给定互不重叠的 `[lo, hi, weight]` 区间（相对 $E_F$）；
  3. `gaussian`：高斯核 $w(E) = \exp\big(-\frac{(E_{\text{ref}} - E_F)^2}{2\sigma^2}\big)$；
  4. **Vitale 双谱 Fermi-Dirac 指标 $\eta_2$**：
     $$\eta_2 = \sqrt{\frac{\sum_{k,n} \sqrt{f_{\text{ref}}(E_{k,n}^{\text{ref}})\, f_{\text{W}}(E_{k,n}^{\text{W}})}\, (E_{k,n}^{\text{W}} - E_{k,n}^{\text{ref}})^2}{\sum_{k,n} \sqrt{f_{\text{ref}} f_{\text{W}}}}}, \quad f(E) = \frac{1}{1 + \exp\left(\frac{E - (E_{\text{origin}} + \nu)}{\tau}\right)}$$
     其中金属默认 $E_{\text{origin}} = E_F$、半导体可显式固定参考 CBM（`eta_reference = "cbm"`），默认 $\nu = 2.0\text{ eV}, \tau = 0.1\text{ eV}$。
- **能隙与有效质量一致性**：对同时覆盖 VBM/CBM 的模型计算 `band_gap_error_meV` 与带边有效质量相对误差；对单侧模型显式标记 `valence_only_model` / `conduction_only_model`（防止错误报告 0 带隙）。

#### 维度二：子空间完备性与距离上限受限匹配（Subspace Completeness）
- **两阶段受限匈牙利匹配（`match_states`）**：
  给定容许配对阈值 $\Delta_{\max}$（`max_match_delta_meV`），构造代价矩阵：将 $|E^{\text{W}}_{k,j} - E^{\text{ref}}_{k,i}| > \Delta_{\max}$ 的边置为大惩罚 $M$（$M \gg \Delta_{\max}$），使 `linear_sum_assignment` 严格**先最大化合法配对数，再最小化配对误差平方和**。
- **完整完备性审计**：同时输出：
  - `unmatched_targets` 与 `missing_ratio`（严格门控必须为 `0`）；
  - `spurious_count`（`ghosts_total`）、`spurious_ratio`、`boundary_crossing_states`（区分真假带与能窗边缘穿越态）；
  - `unmatched_wannier_count`、`coverage`；
  - `match_sensitivity`：在多个阈值（如 50 / 100 / 200 meV）下无副作用地输出敏感性对照，防止匹配阈值敏感导致的虚假通过。

#### 维度三：局域化与实空间衰减（Localization & Real-Space Decay）
- **逐轨道与总体展宽**：基于最终模型的规范与邻近重叠矩阵计算 gauge-invariant 展宽 $\Omega_I$、gauge-dependent 展宽 $\tilde{\Omega}$、总展宽 $\Omega = \Omega_I + \tilde{\Omega}$，以及每个 Wannier 函数的标准二次展宽 $\Omega_n = \langle r^2 \rangle_n - |\langle \mathbf{r} \rangle_n|^2$（输出 `spread_mean`、`spread_max`、$\Omega_{\text{per\_wann}} = \Omega / N_w$）。
- **实空间 $H_W(\mathbf{R})$ 衰减审计**：计算 Wigner-Seitz 边界外层（$|\mathbf{R}| \ge 0.75 R_{\max}$）最大矩阵元与原点 $|\mathbf{R}|=0$ 最大矩阵元之比：
  $$\gamma_{\text{tail}} = \frac{\max_{|\mathbf{R}| \ge 0.75 R_{\max}} \|H_W(\mathbf{R})\|_\infty}{\|H_W(\mathbf{0})\|_\infty}$$
  对应 `edge_to_origin_ratio` 与 `max_H_edge_eV`（复用并升级 `fewband.jl:496-533` 与 `tools/evaluation.py:95-118` 的 `truncation_cost` 截断误差曲线）。当 $\gamma_{\text{tail}} > \gamma_{\text{warn}}$（或 `max_H_edge_eV > 50 meV`）时触发长程尾警告，并在候选平局时优先选择局域化更好、实空间衰减更快的模型。

#### 维度四：轨道特征、对称性与算符质量（Orbital Character, Symmetry & Operators）
1. **轨道特征投影保真度（Orbital Character Fidelity）**：
   对于每个目标参照态 $|\psi_{k,i}^{\text{ref}}\rangle = \sum_\mu C_{\mu i}(\mathbf{k}) |\phi_{\mu\mathbf{k}}\rangle$，记目标子空间投影算符 $\hat{P}_W(\mathbf{k}) = W_{\text{AO}}(\mathbf{k}) W_{\text{AO}}(\mathbf{k})^\dagger S(\mathbf{k})$，定义子空间投影泄漏与轨道壳层权重偏差：
   $$\epsilon_{\text{proj}}(k,i) = 1 - \|U(\mathbf{k})^\dagger C_{:,i}(\mathbf{k})\|_2^2, \qquad \Delta w_{\text{shell}} = \frac{1}{|T|} \sum_{(k,i)\in T} \| \mathbf{w}_{\text{AO}}^{\text{W}}(k,i) - \mathbf{w}_{\text{AO}}^{\text{ref}}(k,i) \|_1$$
   其中 $\mathbf{w}_{\text{AO}}$ 为 Löwdin 正交基 $|S(\mathbf{k})^{1/2} c|^2$ 按角动量壳层汇总的权重。确保最终 Wannier 模型不仅能带对齐，还保持真实的物理轨道特征。
2. **自旋与时间反演对称性（Spin & TRS Audit）**：
   对 `noncollinear`（非磁 SOC）体系审计 TRIM 点 Kramers 简并劈裂 `kramers_trim_max_splitting_meV` 与离网格 $\mathbf{k} \leftrightarrow -\mathbf{k}$ 本征值差 `trs_k_minus_k_offgrid_max_diff_meV`；对 `noncollinear_magnetic` 审计占据态自旋磁矩矢量 $\mathbf{M}$。
3. **`hr.dat` 往返一致与位置算符质量门控**：
   - `hr_roundtrip_max_diff_eV`（要求 $< 10^{-8}\text{ eV}$）：验证 `wannier90_hr.dat` 傅里叶反演能谱与内存中 $H_W(\mathbf{k}) = U(\mathbf{k})^\dagger \operatorname{diag}(E(\mathbf{k})) U(\mathbf{k})$ 一致。
   - **位置算符适用域门控（`position_operator_quality`）**：
     - **完整生产蓝图目标**：将位置算符来源显式分级为 `exact_ao_position_matrix`（DeepH v1 `position_matrix.h5`）、`exact_pao`（OpenMX PAO 积分）与 `finite_difference_approx_only`（有限差分重叠联络），并在下游物理检查与报告中强制附带结构化适用域字段 `applicability_scope = ["bands", "dos", "fermi_surface"]`（缺失精确位置矩阵时禁止静默声明 Berry 曲率或光学响应为已认证结果）。
     - **当前 `aw_next` 原型落点（`aw_next/wannier/export.py`、`aw_next/pipeline.py:598-618`）**：原型当前在 `report["position_operator_quality"]` 与 `metrics.json` 中记录 `"exact"`（存在 `R_pos`）或 `"finite_diff_fallback"`（回退至有限差分重叠联络）；上述 `exact_ao_position_matrix` / `finite_difference_approx_only` 命名细化与 `applicability_scope` 门控字段规划在完整生产演进阶段落地。

#### 维度五：下游物理适用性门控（Downstream Physical Applicability）
将 `tools/physics_check.py` 升级为结构化物理门控：
- **半导体/绝缘体**：带隙 $E_g$、直接/间接判定、VBM/CBM 位置、有效质量张量 $m^*/m_0$；2D 体系附加 $K/K'$ 谷 Berry 曲率 $\Omega_z$（同时输出完整 TB 项与仅 $\partial H$ 项以显式暴露近似误差）、FHS Chern 数与 Wilson loop $Z_2$。
- **金属/莫尔平带**：无公度随机蒙特卡洛采样（避免与训练网格共振：完整生产路线使用 `4000` 点，当前 `aw_next/metrics.py:636` 的 `run_physics_check` 原型采用 `n_mc = 2000` 点）计算 DOS $N(E_F)$、Drude 等离子体频率 $\hbar\omega_p$、共线铁磁净磁矩 $\mu_B$ 与莫尔平带带宽。
- **原型现状与完整门控演进区分**：
  - **当前 `aw_next` 原型（`aw_next/metrics.py:509-667`、`aw_next/pipeline.py:711-725`）**：`run_physics_check` 已实现上述下游物性计算并回读 `report.json` 中的 `position_operator_quality`，执行成功写入 `physics_check.json` 并返回退出码 `0`（而主构建流程 `build` 在 `REQUIRED_FILES` 缺失时返回退出码 `4`）。
  - **完整生产蓝图目标**：在存在 `--reference-dft` 或参考物理量时执行数值对比；无外部参照时进一步校验物理不变量（TRS 下的 $\Omega_z(-\mathbf{k}) + \Omega_z(\mathbf{k}) \approx 0$、Chern/$Z_2$ 整数化偏差、`hr_realspace_decay` 阈值、位置算符适用域），并生成结构化的 `pass` / `warn` / `fail` 分级门控字段 `checks`。

---

### 1.3 三重验证集严格隔离原则

为彻底杜绝“在测试集上调参”与“筛选泄漏”，工程上强制三条铁律：

| 阶段 | 点集构造 | 允许用途 | 禁止用途 |
|---|---|---|---|
| **Training Mesh** | $\Gamma$ 中心均匀网格（如 $6\times 6\times 1$） | 求解 Bloch 态、SCDM/PDWF 初始化、$\Omega$ 最小化、$H_W(\mathbf{R})$ 变换 | 禁止用于估计泛化误差 |
| **Selection Set** | 无理偏移密网格（如 `shift = sqrt(2)/100`），与训练网格和后续精化网格严格不相交 | `SuccessiveHalvingScheduler` 剪枝、$n_w$ 与截断窗口对比、调优器反馈、网格精化收敛判据 | 禁止作为最终报告 `holdout_rmse` 发布 |
| **Holdout Set** | 独立无理偏移密网格（`HOLDOUT_SHIFT = (sqrt(5)-1)/100`），与 Selection Set 无理不可通约 | **仅在最终胜出模型锁定后求解一次**，决定 `report.json` 验收状态与退出码（`0` vs `3`） | 严禁被任何候选循环、早停逻辑或调优器读取 |

---

## 第二部分：求解器与优化器重构

### 2.1 消除 MKL Pardiso 硬锁定：可插拔 `EigensolverBackend`

针对 `workflow/inertia.jl:25` 与 `jobs/near_fermi.jl:34` 对 `MKLPardisoSolver()` 的强绑定，设计面向协议的抽象层 `EigensolverBackend`，将“特征对求解”与“Sylvester 惯性计数”从特定商业闭源库中解耦：

1. **`DenseScipyBackend`（便携精确参考后端，$n \le n_{\text{dense}}$，默认 $n_{\text{dense}} = 512$）**：
   - 广义本征问题 $H(\mathbf{k}) C = S(\mathbf{k}) C \operatorname{diag}(E)$ 使用 LAPACK/SciPy `scipy.linalg.eigh(H, S)` 全谱求解，按 $|E - \sigma|$ 选取近费米能级窗口或指定索引。
   - **精确惯性计数（无 MKL）**：对厄米不定矩阵 $A = H(\mathbf{k}) - \sigma S(\mathbf{k})$，利用 Bunch-Kaufman $LDL^T$ 分解（`scipy.linalg.ldl(A, hermitian=True)`）或小尺度 `scipy.linalg.eigvalsh(H, S)` 直接统计严格负特征值个数 $\nu_-(A)$（即 $E < \sigma$ 的占据态数），在 macOS Apple Silicon / Linux ARM / 任意标准 CPU 环境中实现 **100% 等价且零外部闭源依赖**的惯性计数。
2. **`SparseShiftInvertBackend`（便携稀疏内点后端，$n > n_{\text{dense}}$）**：
   - **可移植稀疏分解**：用 `scipy.sparse.linalg.splu`（SuperLU）或可选 `scikit-umfpack`（SuiteSparse）构建 $(H(\mathbf{k}) - \sigma S(\mathbf{k}))^{-1}$ 线性算子，配合 `scipy.sparse.linalg.eigsh(..., which='LM', sigma=sigma)`（Shift-Invert Lanczos/Arnoldi）提取靠近 $\sigma = E_F$ 的内部本征对，并执行 $S$-正交规范化（Cholesky-QR2 / Löwdin $M^{-1/2}$）与残差检验 $\max_i \|H c_i - \lambda_i S c_i\|_2 / \|S c_i\|_2 < 10^{-7}$。
   - **自适应能窗包络扩展（Adaptive Spectral Bracketing）**：针对能量窗口目标 $[w_{\text{lo}}, w_{\text{hi}}]$，由于 `splu` 不直接暴露 Sylvester 惯性，后端采用**自适应 `num_band` 倍增包络**：初始请求 `nb` 个近 $\sigma$ 特征对，若 $\min(E) \ge w_{\text{lo}}$ 或 $\max(E) \le w_{\text{hi}}$ 则自动按 $2\times$ 扩增 `nb` 重新求解直至严格包络 $\min(E) < w_{\text{lo}}$ 且 $\max(E) > w_{\text{hi}}$（或达到上限）。
   - **显式能力边界（Capability Error）**：若用户在大体系（$n > n_{\text{dense}}$）请求了需要全局绝对能带序号的 `count:N` 目标且缺乏电子数/能窗锚点（必须依赖稀疏 Sylvester 惯性），`SparseShiftInvertBackend` 拒绝静默回退或猜测，显式抛出结构化错误 `ERR_INERTIA_UNAVAILABLE` 并提示改用能窗目标、`petsc_slepc` 后端或 MKL/MUMPS 惯性后端。
3. **`ExternalSubprocessBackend`（兼容 `petsc_slepc_solver.py` 与未来常驻进程池）**：
   - 保持与 `workflow/petsc_slepc_solver.py` 兼容的 HDF5/NPZ 传输协议（`H_indptr/indices/data`, `S_indptr/indices/data`, `n`, `ef`, `nb` → `energy`, `vectors`），并在目标软件架构中规划**常驻 MPI Worker 池**（Persistent Worker Pool via ZMQ/Unix Socket/MPI Spawn），将多个 $\mathbf{k}$ 点的稀疏求解批处理发送，消除当前每次调用都重新初始化 `PETSc`/`SLEPc` 与读写磁盘的 I/O 开销。

---

### 2.2 统一 `CandidateGenerator` + `SuccessiveHalvingScheduler`（取代 Phase 1–3 级联）

彻底拆除 `workflow/fewband.jl:1655-2217` 的八阶段硬编码 `if/else` 级联与 `agent_tuner.py` 的 5 分支状态机，改用**声明式候选空间 + 多保真度逐次减半调度**：

```
  TargetSpec (多假设目标提案)
       │
       ▼
  CandidateGenerator
   ├── 维度轴 1: 初始化方法 {SCDM(erfc), SCDM(gaussian), PDWF(完整壳层), QO}
   ├── 维度轴 2: Wannier 维度 n_w (隔离前缀 + 对称壳层序列 + 容差自适应余量)
   ├── 维度轴 3: 外窗截断策略 {完整窗口(精确重叠时), 范数峭壁截断序列, 收缩钳位}
   └── 维度轴 4: 优化模式 {isolated_mlwf, damped_smv, joint_manifold, split_joint_manifold}
       │
       ▼
  SuccessiveHalvingScheduler (Rung 0 -> Rung 1 -> Rung 2 -> Mesh Refine)
   ├── Rung 0 (低预算快筛): 粗网格 + 短迭代预算 -> 在 Selection Set 评估 -> 淘汰后 50%~67%
   ├── Rung 1 (中/全预算精修): 保留高潜力配置 -> 完整 Stiefel/SMV 预算 -> 淘汰未改善者
   └── Rung 2 (网格精化): 仅对 0-ghost 或低-ghost 领跑者执行各向异性 kmesh 加密，
                          通过同一 Selection Set 判定边际收益是否停滞
       │
       ▼
  search_log.jsonl (全量试验轨迹与剪枝原因溯源) -> Holdout Set 最终一次验收
```

**相比现有“专家级联”的本质优势**：
1. **无排他硬编码跳跃**：不再因 `is_soc_trs` 禁用恢复、不再因 `pd_strong` 或 `skip_bad_primary` 盲目跳过替代策略；所有合理物理先验（如 3D 小胞优先包含完整壳层 PDWF）仅表现为候选先验权重，而非死板控制流。
2. **多目标与不确定度处理**：`_auto_select_target` 的硬阈值树升级为带置信度评分的目标提案器——当体系接近金属/窄隙半导体边界或 `n_valence` 缺失导致能带计数歧义时，生成主/备两个 `TargetHypothesis` 并在 `report.json` 中显式记录歧义度而非静默翻转。
3. **跨平台确定性预算**：用基于真实计算量 $\text{FLOPs}(n_k, n_b, n_w)$ 与相对收敛容差（`grad_tol`, 相对目标函数下降率）的迭代调度取代 `DETERMINISTIC_BUDGET_MODELS` 的 `w003` 硬编码秒数常数。

---

### 2.3 初始化连续化、流形优化与物理正则化

1. **光滑化与秩亏鲁棒初始化**：
   - **SCDM**：在低权重或宽隙体系导致 $Q^\dagger X$ 秩亏时（`scdm_entanglement.jl:176`），使用完整 SVD 极因子 $U V^\dagger$ 做正交完备化，消除刚性报错。
   - **对称性保持 PDWF**：从 `TightBindingIR.orbital_shells` 自动构建不破坏 $(species, shell, l)$ 多重态的完整投影子组，按低能/目标态 Löwdin 权重排序并逐壳层累积生成可行 $n_w$ 序列（取代盲目整数加减 `nw + 2`）。
   - **QO / 连续规范统一接口**：将 `origin/agy/qo-proto` 的准原子轨道投影与 `continuous_gauge.jl` 的共动 Löwdin 参考锚定 $L_\gamma[G] = \Omega_{\text{log}}[G] + \frac{\gamma}{N_k} \sum_k \|\tilde{W}(\mathbf{k}) - W_{\text{ref}}(\mathbf{k})\|_F^2$ 纳入统一的 `Initializer` 接口，为构型空间平滑插值与 ML 势/哈密顿量工作流提供连续规范。
2. **Cauchy-Schwarz 重叠收缩钳位与精确 PAO 接口**：
   - 对非正交基下的中点重叠矩阵 $M(\mathbf{k}, \mathbf{b})$，在初始化与优化前统一审计 $\sigma_{\max}(M(\mathbf{k}, \mathbf{b}))$。当缺少精确 PAO 积分且 $\sigma_{\max} > 1 + 10^{-9}$ 时，执行互易保真 SVD 奇异值压缩（将 $\sigma_i > 1$ 钳位至 $1.0$ 并同步更新逆边 $M(\mathbf{k}+\mathbf{b}, -\mathbf{b}) = M_{\text{clamped}}^\dagger$），从数学上严格保证 $\Omega_I \ge 0$ 与 $\Omega_{\text{log}} \ge 0$。
3. **Stiefel / Grassmann 流形解析梯度优化**：
   - 统一封装标准与对数展宽泛函 $\Omega(U) = \Omega_I + \tilde{\Omega}$ 及其精确欧氏梯度（与有限差分梯度误差 $< 10^{-5}$），结合 Stiefel 切空间投影 $G_{\text{tan}} = G - U \operatorname{sym}(U^\dagger G)$ 与 Cholesky/SVD 极因子回缩实现黎曼共轭梯度（CG）与 L-BFGS 优化。
   - **非磁 SOC Kramers 配对辛流形路线**：在原型中提供 TRIM 点 Kramers 劈裂与 $\mathbf{k}\leftrightarrow -\mathbf{k}$ TRS 审计；在长期高性能内核中保留并规范化 `maximally_localized.jl` 的 `FastTRSSymplecticPowerManifold`（$J = I_{n_w/2} \otimes \begin{pmatrix}0 & -1\\ 1 & 0\end{pmatrix}$ 与 $G(-\mathbf{k}) = B_{\text{trs}}(\mathbf{k}) G^*(\mathbf{k}) J^T$），消除当前 `fewband.jl:1143` 因缺乏可靠 SOC 联合解纠缠而退回 `subspace_opt_mode = "none"` 的妥协。
4. **实空间 $H_W(\mathbf{R})$ 尾部正则目标修复路线**：
   - 针对 `origin/agy/tail-objective` 中 `test_tail_grad.jl` 第 137 行相对梯度误差 `1.182734e-6 > 1e-6` 的问题，蓝图规划在实空间惩罚项
     $$\mathcal{L}_{\text{tail}}(U) = \sum_{\mathbf{R}} \frac{\phi(\|\mathbf{R}\|)}{w_{\text{WS}}(\mathbf{R})^2} \|H_W(\mathbf{R})\|_F^2$$
     中通过逆傅里叶链式法则严格推导关于 $U(\mathbf{k})$ 的 Wirtinger 梯度（注意包含 Wigner-Seitz 简并度 $w_{\text{WS}}(\mathbf{R})$ 与共轭对称配对的 $1/2$ 因子），确保有限差分验证通过 $< 10^{-8}$ 后再作为可选正则项合入 `joint_manifold` 目标函数（而非像现状那样孤立于未合入分支）。
