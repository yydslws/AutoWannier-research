# Wannier 化相关文献原创性核查与算法创新边界报告

本文面向正式论文投稿与答辩审稿需求，系统梳理 1997–2024 年 Wannier 函数自动化构造、解纠缠流形优化、对数展宽泛函与局域原子轨道（PAO/DeepH）紧束缚化领域的 23 篇核心文献，逐模块界定 **AutoWannier（L1–L7）** 中“继承自先验文献的部分”、“面向局域轨道问题域的工程融合改进”与“可严格主张的算法原创贡献”，确保论文创新点声明经得起领域专家逐条审查。

---

## 一、领域文献谱系与最接近竞品对照

| 研究脉络 | 代表文献 | 核心机制 | 与本工作（AutoWannier L1–L7）的关键差异 |
|---|---|---|---|
| **经典 MV / SMV 框架** | Marzari & Vanderbilt (PRB 1997); Souza, Marzari & Vanderbilt (PRB 2001); Marzari et al. (RMP 2012); Pizzi et al. (`Wannier90` v3, JPCM 2020) | 两阶段分裂：先最小化规范不变展宽 $\Omega_I$ 选子空间（含冻结窗约束），再固定子空间最小化 $\tilde{\Omega}$；传统需人工选初猜与窗口。 | 本工作在 L7 中打破两阶段分离，以冻结硬约束下的 **Grassmann $\times$ Unitary 乘积流形联合优化**直接耦合 $\Omega_I$ 与 $\tilde{\Omega}$，并附带目标带保真惩罚防止丢弃高能未冻结目标态。 |
| **对数展宽离散化谱系** | Resta (PRL 1998); Silvestrelli (PRB 1999); Berghold et al. (PRB 2000); Stengel & Spaldin (PRB 2006) | Silvestrelli/Berghold 提出超胞 $\Gamma$ 点下的 $-\ln|M_{nn}|$ 局域化泛函；Stengel & Spaldin 将布里渊区 $k$ 平均置于对数**内部**（$\operatorname{Im}\ln(\frac{1}{N_k}\sum_k M_{ii})$）以保证尺寸一致性与极化精度。 | 本工作 `spread_form="log"` 采用**逐 $k$ 点径向对数项** $-\ln|M_{nn}^{(\mathbf{k},\mathbf{b})}|^2 + (\operatorname{Im}\ln M_{nn}^{(\mathbf{k},\mathbf{b})})^2$ 替代标准 MV 的 $1 - |M_{nn}|^2$。该形式属于对数展宽谱系的直接数值实例化（**不主张为新数学泛函发明**），但本工作首次在 26 材料纠缠子空间流形中通过单变量消融（L3→L4）定量证实其可将严格收敛率由 `55%`（`15/26`）跃升至 `100%`（`26/26`）。 |
| **自动化 SCDM / OPF / PDWF / MRWF** | Mustafa et al. (OPF, PRB 2015); Damle, Lin & Ying (SCDM, JCTC 2015; SCDM-k, JCP 2017); Vitale et al. (SCDM-HT, npj Comput. Mater. 2020); Qiao, Pizzi & Marzari (PDWF & MRWF, npj Comput. Mater. 2023); Marrazzo et al. (RMP 2024) | Vitale 以平面波 SCDM + 启发式 $(\mu,\sigma)$ 实现高通量自动化；Qiao 等（PDWF）利用赝势原子轨道投影度自动决定冻结/外窗态，并用 MRWF 将满流形重混为目标子流形。 | 上述工作均基于平面波 DFT + `Wannier90`；本工作面向 **OpenMX/DeepH 局域非正交 PAO 哈密顿量**直接构造 Wannier 模型，采用 **Löwdin 正交化加权 SCDM + 冻结态精确补全**，并将投影度思想转化为面向目标带最高能级的**自适应容量门控**（`extra ∈ {0,1,2,4,6}`）与后续联合子空间优化。 |
| **流形变分解纠缠与黎曼优化** | Cancès, Levitt, Panati & Stoltz (PRB 2017); Damle, Levitt & Lin (MMS 2019); `Wannier.jl` (Qiao et al., 2023–2024) | Damle–Levitt–Lin (2019) 将纠缠带 Wannier 化严格表述为 Stiefel/Grassmann 流形上的约束非线性优化，证明 SMV 是其分裂近似；`Wannier.jl` 在 Julia 中实现基于流形优化与平行传输的现代 Wannier 引擎。 | Damle–Levitt–Lin (2019) 针对一般无冻结窗或固定维数变分问题；本工作在其变分思想基础上，针对**同时含精确冻结窗硬约束（含额外容量时目标带全冻结）与活跃外窗截断**的场景，显式构造了**活跃带物理压缩 + Grassmann 水平投影消冗（消除 $Q_k/W_k$ 间 $U(n_r)$ 规范零空间）+ 目标带保真惩罚 + 近端稳定项 + 切空间保形块对角 SPD 预处理**的实用求解器，并配备双条件自动门控防止简单体系退化。 |
| **局域原子轨道（PAO/LCAO/DeepH）紧束缚化** | Ozaki (OpenMX PAO, PRB 2003); Weng, Ozaki & Terakura (PRB 2009); Buongiorno Nardelli et al. (`PAOFLOW`, CMS 2018); Li et al. (`DeepH`, Nat. Comput. Sci. 2022); Gong et al. (`DeepH-E3`, Nat. Commun. 2023); Ozaki (CWF, PRB 2024) | `PAOFLOW` 与 Ozaki (2024) 的 Closest Wannier Functions (CWF) 通过直接投影/极分解非迭代构造紧束缚模型；`DeepH`/`DeepH-E3` 用等变神经网络直接预测 OpenMX PAO 哈密顿量。 | `DeepH`/`OpenMX` 输出的是维度庞大的非正交 PAO 哈密顿量（数十至上百轨道/原胞），而 CWF 放弃展宽最小化以换取非迭代速度。本工作直接衔接 DeepH/OpenMX 的 PAO $(H(\mathbf{R}), S(\mathbf{R}))$ 输出，全自动压缩为极简正交 Wannier 紧束缚模型（10–22 轨道），在 26 种二维材料上将新留出离网格误差压至全目标均值 `0.272 meV`、$E_F\pm 2$ 均值 `0.063 meV`。 |

---

## 二、逐模块原创性分级与创新边界表

为防止论文审稿中被质疑“过度宣称原创”，下表将 AutoWannier 全部 7 层组件划分为三个严格级别：

| 层级 / 组件 | 原创性分级 | 应客观归属的先验文献 | 本工作的真实贡献与可主张创新边界 |
|---|---|---|---|
| **L1→L2（数值缺陷修复）** | 工程修正（非算法创新） | 仓库历史原型 `1278e092` | 修复矩阵复共轭梯度错误与 Gram 数值舍入崩溃（3/26 失败清零），为后续消融建立可信基线。 |
| **L3（Löwdin 加权 SCDM + 冻结态精确补全）** | **问题域适配与组合改进** | Damle–Lin–Ying (2015, 2017); SMV (2001); Vitale et al. (2020) | 将 SCDM 适配至非正交 PAO 体系（Löwdin 正交基 + `erfc` 权重 + 最优锚点），并通过冻结态先验子空间精确补全保障目标能带低能区精确保留，使纠缠体系均值骤降 `~37×`。 |
| **L4（逐 $k$ 点径向对数展宽 `log-spread`）** | **先验谱系的实证突破（非泛函首创）** | Silvestrelli (1999); Berghold et al. (2000); Stengel & Spaldin (2006) | **明确不主张首创对数展宽**；可主张的贡献是在纠缠冻结子空间 MLWF 优化中，单变量实证揭示逐 $k$ 点 $-\ln|M_{nn}|^2$ 径向项（相比 MV $1-|M_{nn}|^2$）可将严格 $g_\infty \le 10^{-6}$ 收敛率由 `55%` 提升至 `100%` 并消除病态平坦区。 |
| **L5（投影度触发的自适应容量扫描）** | **工程方法创新（借鉴 PDWF 思想）** | Qiao, Pizzi & Marzari (PDWF, 2023) | 将原子轨道投影度判据用于判断最高目标带的 PAO 完备性（$<0.25$ 触发 `extra ∈ {0,1,2,4,6}` 扫描），在无人工调窗下为强纠缠体系自动补充必要缓冲自由度，使全量均值再降 `~4.6×`。 |
| **L6（`16×16 → 24×24` 多尺度 Wannier 逐级初始化）** | **方法创新（面向 MLWF 局部极小陷阱）** | 多尺度预条件/粗细网格延续思想（数值优化通识） | 在固定冻结子空间内，通过将粗网格收敛的实空间 Wannier 轨道 $W_{\mathrm{AO}}$ 投影回细网格子空间作为确定性规范初值（审计 `subspace_change < 1e-8`），系统性破解周期规范局域极小陷阱（如 `MoTe2` 由 `30.45 → 0.035 meV` 降 `867×`）。 |
| **L7-A（压缩 Grassmann $\times$ Unitary 约束联合流形求解器）** | **核心算法原创** | 理论框架承接 Damle–Levitt–Lin (MMS 2019) 与 SMV (2001) | **四重协同机制属本工作原创实现**：(1) 冻结态硬约束下将互补自由子空间 $Q_k$ 显式投影至 **Grassmann 水平切空间**，精确消除 $Q_k$ 与局域化规范 $W_k$ 之间的 $n_k n_r^2$ 维 $U(n_r)$ 规范零空间；(2) **活跃能带物理压缩**消除外窗外零填充冗余计算；(3) **目标带保真惩罚 + 近端项 + 切空间保形块对角 SPD 预处理（`JointBlockPrecond`）**平衡不同罚系数下的 $Q/W$ 曲率条件数；(4) 零分配 Cholesky 回缩与 Grassmann-CG/post-MLWF 两阶段诚实收敛审计。 |
| **L7-B（双条件自动门控 + 端到端容量重选模块）** | **核心算法原创** | 无直接等同先验 | 提出基于**自由度存在性（`nw > n_target`）与规范不变展宽密度（$\Omega_I/n_w \ge 0.60\ \text{\AA}^2$）的双条件自动门控**，耦合端到端容量重选：17/26 无需优化体系在数值精度范围内无退化，9/9 触发强纠缠体系全胜（新留出全目标降 `48.6%–94.2%`，$E_F\pm 2$ 降 `93.2%`）。 |

---

## 三、论文写作中必须恪守的表述红线（审稿防雷清单）

1. **绝不将 `log-spread` 宣称为本工作发明**：准确表述为“采用受 Silvestrelli/Berghold/Stengel–Spaldin 启发的逐 $k$ 点径向对数展宽离散化，并首次在纠缠冻结子空间体系中通过单变量消融证实其对流形收敛性的决定性作用”。
2. **明确区分 L7-Pure（固定容量同初值单因素消融）与 L7-Full（完整自适应优化模块）**：诚实报告 L6→L7-Full 中 6 个材料发生了容量重选，并通过固定容量、相同 L6 收敛端点的 L7-Pure 对照表定量拆解两者的各自贡献。
3. **如实表述求解器基准**：表述为 `Grassmann-CG` 总体表现更优（严格收敛数 `5/9` 最高、重纠缠残差低 `2–10×`），同时坦诚列出 `GaN`/`hBN`/`GaS`/`InS` 上 `Alt_plus_CG` 耗时更短的实测数据。
4. **准确定义 `min_omega` 对照与留出验证边界**：`min_omega` 是“无能带误差参与的最终端点选择对照（上游候选容量仍由开发集筛选）”；全新 1000 点 Holdout 证明的是**同材料未见离网格 k 点的泛化能力**，跨未知新材料家族的泛化能力作为明确局限与后续工作写出。
5. **明确能力边界（诚实披露）**：当前 26 材料主验证集为非 SOC 二维材料；SOC 配对 SCDM 与 3D 完备性模板已在代码库中完成算法实现与单元测试/代表材料验收（见 Stage 2 `campaign-20261128`），但大规模 3D/SOC 高通量基准以及 TRS 约束流形优化留作后续工作。
