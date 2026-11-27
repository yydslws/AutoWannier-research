# 面向机器学习的构型空间连续 Wannier 规范构造（CRAC-Wannier）

本目录归档 **CRAC-Wannier**（*Co-moving Reference-Anchored Continuous Wannierization*）算法的设计实现与三场景第一性原理评测结果。该工作旨在解决原子位移、晶格应变与磁矩方向连续变化时，传统逐构型独立 Wannier 化因轨道置换、符号翻转、简并子空间旋转与多盆地跳跃导致实空间低能有效哈密顿量 $\tilde{H}^{(W)}(\mathbf{R}; \lambda)$ 出现人为不光滑、从而破坏下游机器学习（ML）可学习性的核心问题。

## 方法核心（已合入主仓库 `continuous_gauge.jl`、`spread_functional.jl`、`maximally_localized.jl`）

1. **共动 Löwdin 原子轨道参考标架**：在随原子位置和晶格形变自然共动的正交化原子轨道表示中定义 Wannier 标架
   $$\widetilde{W}(\mathbf{k}; \lambda) = S(\mathbf{k}; \lambda)^{1/2} C(\mathbf{k}; \lambda) U(\mathbf{k}; \lambda)$$
   使得任意构型与参考平衡构型 $\widetilde{W}_{\text{ref}}(\mathbf{k})$ 在大形变下仍保持 $O(1)$ 重叠；在非共线磁矩旋转下引入测地线 $SU(2)$ 自旋协变输运 $D_{\text{geo}}(\hat{\mathbf{m}}_0 \to \hat{\mathbf{m}})$（严格按 OpenMX 逐原子 `[up, down]` 旋量序作用）。
2. **构型空间光滑解纠缠子空间构造**：摒弃离散列主元切换（SCDM）与硬截断能窗跳变，提供三种参考引导光滑子空间模式：`ref_direct`、`ref_soft_weighted`（带静电零点平移不变 $C^\infty$ 软能窗 $\mu_{\text{eff}}(\lambda) = \overline{E}_{\text{target}}(\lambda) + \Delta\mu$）及 `ref_fixed_frozen`（严格冻结孤立/价带流形，并在未冻结正交补空间上通过参考投影 SVD 平滑选取高能纠缠维度）。
3. **参考锚定正则化展宽泛函与解析 $\gamma \to \infty$ 极限**：在 Stiefel 流形上联合最小化
   $$\mathcal{L}_\gamma[G; \lambda] = \Omega_{\log}[G; \lambda] + \frac{\gamma}{N_k} \sum_{\mathbf{k}} \bigl\|\widetilde{W}(\mathbf{k}; \lambda) - \widetilde{W}_{\text{ref}}(\mathbf{k})\bigr\|_F^2$$
   由 Parseval 恒等式该项精确等价于实空间 Wannier 标架距 $\sum_{\mathbf{R}}\|\widetilde{W}(\mathbf{R}; \lambda) - \widetilde{W}_{\text{ref}}(\mathbf{R})\|_F^2$，在 `spread_functional.jl` 中零堆分配实现（默认 `anchor_gamma = 0.0` 保持 100% 向后兼容）。同时支持 `gamma = Inf` 解析一步极分解投影极限（0 次迭代），全构型严格路径无关（闭合回路和乐 $\Delta_{\text{loop}} = 0$）且天然支持大规模 ML 数据集 100% 并行生成。

## 三场景第一性原理评测设计

- **数据隔离声明**：不修改任何已冻结留出验证集（包括 `final-hybrid-validation-20261126`）；全部 88 组新 DFT 构型及评测产物独立归档于服务器 `/home/public/dftcourse3/liwensheng/autowannier-data/continuous-gauge-20261127/`。
- **场景 1（高对称简并 TMD — WS₂，13 带 $d+sp$，44 组 OpenMX 3.9 实算构型，100% 收敛）**：±3% 连续双轴应变（11 点）、±0.15 Å 破缺对称性 S 原子位移（11 点）、半径 0.05 Å 2D 闭合回路（8+1 点）及 $\sigma = 0.05$ Å 3D 高斯随机热微扰（15 点，用于 Leave-One-Out KRR 下游 ML 评测）。
- **场景 2（强纠缠主族 — AlN，$N=8 \to n_w=12$，44 组 OpenMX 3.9 实算构型，100% 收敛）**：与 WS₂ 相同的四类轨迹与 3D 热微扰 ML 基准，重点检验多盆地与解纠缠子空间跳跃下的鲁棒性。
- **场景 3（连续磁矩方向旋转 — MoTe₂-SOC，14 条孤立 SOC 价带流形 + $\Delta_{\text{ex}} = 0.25$ eV 连续旋转交换场）**：极角 $0^\circ \to 180^\circ$ 自旋翻转（13 点）与布洛赫球闭合回路 $\theta = \pi/4,\ \phi \in [0, 2\pi]$（9 点），全部 11 种方法在完全一致的 14 带孤立流形（~0.53 meV 能带精度）下公平对比。

## 核心发现与定量结论

![CRAC-Wannier 三场景定量评测总览](continuous-gauge-summary.png)

1. **发现临界锚定锁定相变（$\gamma_c \approx 0.1$）**：当 $\Omega_{\log}$ 存在平坦规范谷或竞争局域极小盆地（展宽差 $|\Delta\Omega|$、标架距 $\Delta d_{\text{frame}}^2$）时，在 $\gamma_c \approx |\Delta\Omega| / \Delta d_{\text{frame}}^2 \sim 0.1$ 处出现尖锐的规范锁定相变。超过 $\gamma_c$ 后，$C^2$ 粗糙度与下游 ML 端到端能带误差同步骤降 1–2 个数量级，同时因消除平坦曲率方向使 L-BFGS/CG 求解**额外加速 15–60×**。
2. **AlN（强纠缠，15 构型 LOO ML 端到端预测能带 RMS）**：
   - `M0_Indep`（独立 Wannier）：**5953.35 meV**（位移 $\Delta_2 = 80.89$ eV、多盆地跳跃致真实能带 RMS 劣化至 4.17 meV、耗时 34.4 s/构型）
   - `M1a_PostGlobal`（独立后全局幺正对齐）：**1129.63 meV**（因已跳入不同子空间/盆地，全局后对齐彻底失效）
   - `M1b_PostPerK`（独立后逐 $\mathbf{k}$ 极分解）：**1.745 meV**，但仍需 34.4 s/构型，且在坏子空间构型上发生 **+102% 展宽爆炸（$\Omega_{\max} = 15.60$ vs 正常 7.7）**、位移粗糙度 0.2059 eV
   - **`M4_CRAC_fixfz_g1e0`（$\gamma = 1.0$，推荐高局域化平衡点）**：**7.20 meV**，真实能带 RMS **0.451 meV**，展宽紧致无爆炸（$\Omega = 7.20/7.81$），闭合回路和乐 **$< 10^{-12}$ eV**，单构型仅 **0.96 s（提速 36×）**
   - **`M4_CRAC_fixfz_ginf`（$\gamma = \infty$，解析一步投影）**：**2.58 meV（较独立基线降 2306×）**，位移 $\Delta_2 = \mathbf{0.0466\text{ eV}}$（比 `PostPerK` 更光滑 **4.4×**），展宽保持 $\Omega = 7.32/8.22$（无爆炸），真实能带 RMS **0.441 meV**，MLWF 迭代耗时 **0.00 s**。
3. **WS₂（孤立简并流形）揭示精确解析恒等式**：
   - 在孤立带流形上，`M4_CRAC_fixfz_ginf`（0 次迭代、**0.00 s**）与先耗费 **53.92 s/构型** 独立 MLWF 再做逐 $\mathbf{k}$ 极分解的 `M1b_PostPerK` 给出**逐位完全一致**的结果（位移 $\Delta_2 = 0.0118$ eV、应变 $\Delta_2 = 0.0062$ eV、ML 能带 RMS **21.13 meV** vs 独立基线 **3407.75 meV**），证明孤立流形上后处理逐 $\mathbf{k}$ 对齐完全抵消了前置独立 MLWF 的全部迭代开销；而有限 $\gamma = 1.0$（`M4_CRAC_fixfz_g1e0`）仅需 **0.93 s（提速 58×）** 即可进一步将真实能带精度拉回 **0.175 meV**、紧致展宽至 `6.30/6.94`。
4. **顺序延续法（`M2_Seq`）的严重和乐累积**：在 0.05 Å 闭合原子位移回路上，`M2_Seq` 产生高达 **18.01 eV（WS₂）** 与 **6.93 eV（AlN）** 的闭合回路和乐误差；所有参考锚定 CRAC 方法严格保持 **$< 10^{-12}$ eV** 零和乐。
5. **MoTe₂-SOC 公平 14 带连续磁矩旋转**：全部方法均达 ~0.53 meV 真实能带精度。`M0_Indep`（极角 $\Delta_2 = 15.47$ eV，回路和乐 7.43 eV，42.2 s）与 `M1a_PostGlobal`（极角 $\Delta_2 = 4.10$ eV，$\rho = 21.6$）均严重跳变；`M2_Seq` 回路和乐 0.0387 eV；测地线 $SU(2)$ 协变 **`M4_SU2_CRAC`** 将总哈密顿量变幅 $\|H(\pi)-H(0)\|_F$ 较静态锚定再降 **22%**（1.86 → 1.44–1.46 eV），极角粗糙度压至 **0.049–0.050 eV**，布洛赫球闭合和乐压至 **$3.6\times 10^{-7}$ eV（$\gamma=0.1$，降 $10^5\times$）** 与 **$< 10^{-12}$ eV（$\gamma=\infty$）**，同时提速 **32× 至 0 迭代**。

## 文件清单与测试验证

- [完整三场景 18+11 方法定量评测表](RESULTS.md)
- [结构化 JSON 汇总](full_summary.json)
- [四联对比图 PNG](continuous-gauge-summary.png)
- 核心实现：[continuous_gauge.jl](../../../continuous_gauge.jl)、[spread_functional.jl](../../../spread_functional.jl)、[maximally_localized.jl](../../../maximally_localized.jl)
- 单元测试：[tests/release/continuous_gauge.jl](../../../tests/release/continuous_gauge.jl)（98 项新断言全部通过：锚定梯度有限差分 36 项、退化破缺与 $\gamma = \infty$ 一步极限 45 项、$SU(2)$ 测地线旋量协变与零和乐 17 项；主仓库全量 33 组 Julia 单测 + 12/12 物理回归 + 71/71 Python 测试全部通过）
- 服务器原始 DFT 输入、HDF5 实空间哈密顿量与日志归档：`/home/public/dftcourse3/liwensheng/autowannier-data/continuous-gauge-20261127/`
