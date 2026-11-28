# 任务 ③（带约束子空间优化）算法与工程设计书

- **作者**：Advisor（代理 Lead 同步签发）
- **实现人**：Reviewer（在 ① 接口冻结后，基于分支 `feat/subspace-opt` 开发）
- **审查人**：Advisor（物理、数值与防过拟合）+ Developer（代码质量与接口兼容）；Lead / 代理 Lead 最终把关（严格遵守作者 ≠ 审稿人）
- **验收标准（已锁定，仅在 26 材料开发集评估，严禁读取留出）**：
  1. 8 个 `> 1 meV` 材料中至少 **4/8** 的开发集全目标 RMS 相对下降 **≥ 30%** 或降至 **< 1.0 meV**；
  2. **BP、GaTe 的 `Ef±2` 开发 RMS 不比旧基线差**（BP ≤ 2.893 meV，GaTe ≤ 1.018 meV，争取进一步压低至 `< 1.0 / < 0.5 meV`）；
  3. 其余 **18 个材料不退化**：每个材料开发全目标 RMS 增量 $\le \max(+0.05\text{ meV},\ +5\%)$；
  4. **全部 26 个材料使用同一套全局超参数**，禁止逐材料调参；所有收敛与物理约束（正交误差 `< 1e-8`、冻结态投影误差 `< 1e-8`）全部通过。

---

## 1. 为什么必须设计“硬冻结 + 目标保真 + 近端锚定”的子空间优化

根据本次只读开发集诊断（见 `DIAGNOSTICS-8HIGH-DEV.md`）：
- **7/8 个高误差材料**（`hBN, BP, GaN, GaS, GaTe, InSe, GaSe`）的根因是**固定 SCDM 补空间在能带接触点处不光滑（高 $\Omega_I$）**，而非在格投影缺失（它们在 24×24 训练点上的 `train_RMS` 均 `< 0.44 meV`，其中 6 个 `≤ 0.018 meV`）。
- **历史 `SCDM → SMV` 失败的精确原因**：纯 SMV 只最小化 $\Omega_I$，对冻结窗之外（$E > E_F + 3.6\text{ eV}$）的高能目标带（如 GaS/GaSe/InSe/GaTe 的带 13–16、BP/hBN 的带 7–8）完全“失明”，为了降低 $\Omega_I$ 会主动抛弃高能目标态、换成平滑的非目标自由电子态，导致远 $E_F$ 误差崩坏。
- **破局核心**：把子空间变化严格限制在**冻结态正交补空间**内，并引入**未冻结目标态投影保真惩罚**（$\lambda$）与**定型 SCDM 近端信任域正则**（$\mu_{\text{prox}}$），先做**轻量对照（Phase A）**验证机制有效性与超参灵敏度，再做**完整流形联合优化（Phase B）**。

---

## 2. 数学参数化：冻结态精确不变（机器精度 $< 10^{-14}$）

在每个训练 $\mathbf{k}$ 点，输入本征态流形维数为 $n_b$，已冻结能带索引集为 $\mathcal{F}_{\mathbf{k}}$（大小 $n_f(\mathbf{k}) \le n_w$），未冻结能带索引集为 $\mathcal{U}_{\mathbf{k}} = \{1,\dots,n_b\} \setminus \mathcal{F}_{\mathbf{k}}$（大小 $n_u(\mathbf{k}) = n_b - n_f(\mathbf{k})$），需要由子空间优化确定的补空间自由维数为 $n_r(\mathbf{k}) = n_w - n_f(\mathbf{k}) \ge 0$。

设列选取算子 $F_{\mathbf{k}} \in \mathbb{C}^{n_b \times n_f(\mathbf{k})}$（冻结态标准基）和 $E_{\mathcal{U},\mathbf{k}} \in \mathbb{C}^{n_b \times n_u(\mathbf{k})}$（未冻结态标准基）。任何**严格包含全部冻结态**的 $n_w$ 维正交框架 $U(\mathbf{k}) \in \mathrm{St}(n_b, n_w)$ 都唯一等价于：
$$U(\mathbf{k}) = \underbrace{\begin{bmatrix} F_{\mathbf{k}} & E_{\mathcal{U},\mathbf{k}}\, Q_{\mathbf{k}} \end{bmatrix}}_{V(\mathbf{k}) \in \mathrm{St}(n_b, n_w)} W(\mathbf{k}), \qquad Q_{\mathbf{k}} \in \mathrm{St}(n_u(\mathbf{k}),\, n_r(\mathbf{k})),\quad W(\mathbf{k}) \in U(n_w)$$

- **精确冻结不变性**：只要 $Q_{\mathbf{k}}^\dagger Q_{\mathbf{k}} = I_{n_r(\mathbf{k})}$ 且 $W(\mathbf{k})^\dagger W(\mathbf{k}) = I_{n_w}$，则
  $$U(\mathbf{k}) U(\mathbf{k})^\dagger = F_{\mathbf{k}} F_{\mathbf{k}}^\dagger + E_{\mathcal{U},\mathbf{k}} Q_{\mathbf{k}} Q_{\mathbf{k}}^\dagger E_{\mathcal{U},\mathbf{k}}^\dagger$$
  于是 $(I - U(\mathbf{k})U(\mathbf{k})^\dagger) F_{\mathbf{k}} \equiv 0$ **在每一步迭代都精确成立（无需拉格朗日乘子或事后投影修复）**！
- **未冻结目标态指标**：记 $\mathcal{T}_{\text{ut}}(\mathbf{k}) = \{i \in \mathcal{U}_{\mathbf{k}} \mid i \text{ 属于目标带区间}\}$（大小 $n_{\text{ut}}(\mathbf{k})$），对应于未冻结空间内的对角投影矩阵 $\Pi_{\text{ut}}(\mathbf{k}) \in \mathbb{R}^{n_u(\mathbf{k}) \times n_u(\mathbf{k})}$（目标带位为 1，其余为 0）。
- **初猜热启动**：由现有定型流程（冻结 SCDM + log-MLWF）输出的 $U_{\text{init}}(\mathbf{k})$，立即提取：
  - 冻结分量 $A_F(\mathbf{k}) = F_{\mathbf{k}}^\dagger U_{\text{init}}(\mathbf{k}) \in \mathbb{C}^{n_f \times n_w}$；
  - 未冻结分量 $A_{\mathcal{U}}(\mathbf{k}) = E_{\mathcal{U},\mathbf{k}}^\dagger U_{\text{init}}(\mathbf{k}) \in \mathbb{C}^{n_u \times n_w}$；
  - 对 $A_{\mathcal{U}}(\mathbf{k})$ 做精简 SVD 取前 $n_r(\mathbf{k})$ 个左奇异向量得 $Q_{\mathbf{k}}^{(0)} \in \mathrm{St}(n_u, n_r)$；
  - 令 $W_{\mathbf{k}}^{(0)} = V^{(0)}(\mathbf{k})^\dagger U_{\text{init}}(\mathbf{k}) \in U(n_w)$（经极分解保证机器精度酉性），精确还原 $V^{(0)}(\mathbf{k}) W_{\mathbf{k}}^{(0)} = U_{\text{init}}(\mathbf{k})$！

---

## 3. 两阶段实现方案（先轻量对照，再完整版）

### Phase A：轻量对照（`subspace_opt_mode = "damped_smv"`）

**目的**：以最小工程复杂度检验“冻结硬约束 + 目标保真 + 近端锚定”能否立竿见影改善 7 个子空间受限材料与 BP/GaTe 的 `Ef±2`，作为 Phase B 的严格对照基线。

**迭代格式（仅更新 $Q_{\mathbf{k}}$，随后运行标准 log-MLWF）**：
对 $t = 0, 1, \dots, T_{\max}-1$，计算全投影算子 $P^{(t)}(\mathbf{k}) = F_{\mathbf{k}} F_{\mathbf{k}}^\dagger + E_{\mathcal{U},\mathbf{k}} Q_{\mathbf{k}}^{(t)} (Q_{\mathbf{k}}^{(t)})^\dagger E_{\mathcal{U},\mathbf{k}}^\dagger$，在每个 $\mathbf{k}$ 点（仅当 $n_r(\mathbf{k}) > 0$ 时）构造未冻结子空间内的厄米算子：
$$Z_{\mathbf{k}}^{(t)} = \sum_{\mathbf{b}} w_b\, M_{\mathcal{U}}^{(\mathbf{k},\mathbf{b})}\, P^{(t)}(\mathbf{k}+\mathbf{b})\, \big(M_{\mathcal{U}}^{(\mathbf{k},\mathbf{b})}\big)^\dagger + \lambda\, \Pi_{\text{ut}}(\mathbf{k}) + \mu_{\text{prox}}\, P_{\text{free}}^{\text{init}}(\mathbf{k})$$
其中 $M_{\mathcal{U}}^{(\mathbf{k},\mathbf{b})} = E_{\mathcal{U},\mathbf{k}}^\dagger M^{(\mathbf{k},\mathbf{b})} \in \mathbb{C}^{n_u(\mathbf{k}) \times n_b}$，$P_{\text{free}}^{\text{init}}(\mathbf{k}) = Q_{\mathbf{k}}^{(0)} (Q_{\mathbf{k}}^{(0)})^\dagger$。

为避免未阻尼定点振荡并平滑演进，按阻尼系数 $\alpha \in (0, 1]$ 混合：
$$\tilde{Z}_{\mathbf{k}}^{(t)} = (1 - \alpha)\, Q_{\mathbf{k}}^{(t)} (Q_{\mathbf{k}}^{(t)})^\dagger + \alpha\, \frac{Z_{\mathbf{k}}^{(t)}}{\|Z_{\mathbf{k}}^{(t)}\|_2 \text{ 或固定尺度 } s_0}$$
> **注意尺度一致性**：由于 $\sum_{\mathbf{b}} w_b M P M^\dagger$ 的自然本征值量级为 $W_0 = \sum_{\mathbf{b}} w_b$（具有 $\text{Å}^2$ 量纲，与 $\Omega_I$ 匹配！），为了使 $\lambda, \mu_{\text{prox}}$ 在不同晶格常数与网格下保持无量纲可迁移，统一将保真与近端项乘以 $W_0 = \sum_{\mathbf{b}} w_b$，即：
> $$Z_{\mathbf{k}}^{(t)} = \sum_{\mathbf{b}} w_b\, M_{\mathcal{U}}^{(\mathbf{k},\mathbf{b})}\, P^{(t)}(\mathbf{k}+\mathbf{b})\, \big(M_{\mathcal{U}}^{(\mathbf{k},\mathbf{b})}\big)^\dagger + \lambda W_0\, \Pi_{\text{ut}}(\mathbf{k}) + \mu_{\text{prox}} W_0\, P_{\text{free}}^{\text{init}}(\mathbf{k})$$
> 这样 $\tilde{Z}_{\mathbf{k}}^{(t)} = (1 - \alpha) W_0 Q_{\mathbf{k}}^{(t)} (Q_{\mathbf{k}}^{(t)})^\dagger + \alpha Z_{\mathbf{k}}^{(t)}$ 直接取前 $n_r(\mathbf{k})$ 个最大本征向量构成 $Q_{\mathbf{k}}^{(t+1)}$，**严格无尺度漂移且单调降低带正则 $\Omega_I$ 代理目标**！

- **停止判据**：$\max_{\mathbf{k}} \|Q_{\mathbf{k}}^{(t+1)}(Q_{\mathbf{k}}^{(t+1)})^\dagger - Q_{\mathbf{k}}^{(t)}(Q_{\mathbf{k}}^{(t)})^\dagger\|_F < 10^{-6}$ 或达到 `subspace_opt_iters`（默认 `50`）。
- **后接规范优化**：将更新后的子空间 $V_{\text{new}}(\mathbf{k}) = [F_{\mathbf{k}}, E_{\mathcal{U},\mathbf{k}} Q_{\mathbf{k}}^{\text{final}}]$ 按极分解对齐到 $U_{\text{init}}(\mathbf{k})$ 得到热启动规范，随后运行现有固定子空间 `log-MLWF`（复现全套 `FastPowerStiefel` 加速内核）。

---

### Phase B：完整版——冻结硬约束下的联合流形优化（`subspace_opt_mode = "joint_manifold"`）

**目标函数（与定型 log-spread 完全一致，避免两阶段目标错配）**：
$$\mathcal{J}\big(\{Q_{\mathbf{k}}, W_{\mathbf{k}}\}\big) = \Omega_{\log}(U) + \frac{\lambda\, W_0}{N_k} \sum_{\mathbf{k}} \Big( n_{\text{ut}}(\mathbf{k}) - \big\|\Pi_{\text{ut}}(\mathbf{k})\, Q_{\mathbf{k}}\big\|_F^2 \Big) + \frac{\mu_{\text{prox}}\, W_0}{N_k} \sum_{\mathbf{k}} \Big( n_r(\mathbf{k}) - \big\|(Q_{\mathbf{k}}^{(0)})^\dagger Q_{\mathbf{k}}\big\|_F^2 \Big)$$
其中 $U(\mathbf{k}) = [F_{\mathbf{k}},\, E_{\mathcal{U},\mathbf{k}} Q_{\mathbf{k}}]\, W(\mathbf{k})$。

**关键优势（与现有 Julia 代码无缝融合）**：
1. **复用零分配 `SpreadWorkspace`**：`spread_functional.jl` 中的 `omega_and_grad!(ws, F, G, U_array; spread_form="log")` 原本就支持矩形 $U \in \mathbb{C}^{n_b \times n_w}$！只需用全输入流形 `K`（维度 `nb × nb` 的 $M^{(\mathbf{k},\mathbf{b})}$，而非压缩后的 `KK`）构建一次 `SpreadWorkspace(K, nb, nw)`，即可直接得到 $\Omega_{\log}(U)$ 和欧氏梯度 $G_U(\mathbf{k}) \in \mathbb{C}^{n_b \times n_w}$。
2. **解析拉回梯度（2 行矩阵乘，严格可微）**：
   将 $W(\mathbf{k})$ 按行分块为 $W(\mathbf{k}) = \begin{bmatrix} W_F(\mathbf{k}) \\ W_Q(\mathbf{k}) \end{bmatrix}$（$W_F \in \mathbb{C}^{n_f \times n_w}$，$W_Q \in \mathbb{C}^{n_r \times n_w}$），则：
   - 对 $W(\mathbf{k}) \in U(n_w)$ 的欧氏梯度：
     $$G_W(\mathbf{k}) = V(\mathbf{k})^\dagger G_U(\mathbf{k})$$
   - 对 $Q_{\mathbf{k}} \in \mathrm{St}(n_u(\mathbf{k}), n_r(\mathbf{k}))$ 的欧氏梯度：
     $$G_Q(\mathbf{k}) = E_{\mathcal{U},\mathbf{k}}^\dagger G_U(\mathbf{k}) W_Q(\mathbf{k})^\dagger - \frac{2\lambda W_0}{N_k}\, \Pi_{\text{ut}}(\mathbf{k}) Q_{\mathbf{k}} - \frac{2\mu_{\text{prox}} W_0}{N_k}\, Q_{\mathbf{k}}^{(0)} \big((Q_{\mathbf{k}}^{(0)})^\dagger Q_{\mathbf{k}}\big)$$
   - **流形切空间投影与回缩**：
     - $W(\mathbf{k})$：反厄米切空间投影 $G_W^{\text{tan}} = G_W - W \frac{W^\dagger G_W + G_W^\dagger W}{2}$，Cholesky/极分解回缩；
     - $Q_{\mathbf{k}}$：逐 $\mathbf{k}$ 变维 Stiefel 切空间投影 $G_Q^{\text{tan}} = G_Q - Q \frac{Q^\dagger G_Q + G_Q^\dagger Q}{2}$，Cholesky/极分解回缩（与 `FastPowerStiefel` 完全一致！注意不同 $\mathbf{k}$ 点的 $n_u(\mathbf{k}), n_r(\mathbf{k})$ 可能不同，将全部 $\{Q_{\mathbf{k}}, W_{\mathbf{k}}\}$ 打包为一维复向量视图传给 `Optim.LBFGS` 即可复用 `Optim.jl` 线搜索与 L-BFGS 历史，无需额外第三方依赖）。
3. **热启动与退化保障**：
   - 从已收敛的定型 `log-MLWF` 端点热启动（因此初始 $\mathcal{J} = \Omega_{\log}(U_{\text{init}}) + \lambda \mathcal{L}_{\text{ut}}(U_{\text{init}})$），单调下降保证不会劣化目标函数；
   - 当某材料所有 $\mathbf{k}$ 点均有 $n_r(\mathbf{k}) = 0$（全冻结）时自动跳过 $Q$ 更新，退化为纯 $W$ 优化。
   - **自动安全门禁（无需人工调参）**：对于 `nw = N` 且无带顶接触的材料，未冻结目标态数 $n_{\text{ut}}(\mathbf{k}) = n_r(\mathbf{k})$，只要 $\lambda$ 足够大（如 $\lambda \in [2.0, 10.0]$），$\mathcal{L}_{\text{ut}}$ 将把 $Q_{\mathbf{k}}$ 牢牢钉在目标子空间内，保证 18 个低误差材料几乎零漂移。

---

## 4. 防过拟合与超参数锁定实验规程

为了严格满足“**26 个材料用同一套超参数**”且避免过拟合：
1. **阶段 1（8 高误差材料 + 2 低误差哨兵材料轻量消融）**：
   - 在 8 个高误差材料（`hBN, BP, GaN, GaS, HfS2, GaTe, InSe, GaSe`）加 2 个低误差哨兵（`MoTe2`, `ZrS2`）上，先跑 **Phase A (`damped_smv`)** 的小网格消融：
     - 候选超参组合固定不超过 6 组：$\lambda \in \{2.0, 5.0, 10.0\} \times \mu_{\text{prox}} \in \{0.1, 0.5\}$（固定 $\alpha = 0.2, T_{\max} = 50$）。
   - 在同一 10 材料开发子集上，用其中最优 2 组 $(\lambda, \mu_{\text{prox}})$ 跑 **Phase B (`joint_manifold`)**，与 Phase A 直接对比（全目标 RMS、BP/GaTe `Ef±2`、哨兵退化、墙钟耗时）。
2. **阶段 2（锁定单一超参数跑全 26 材料开发集）**：
   - 选出胜出模式（若 Phase A 已全面达标且更稳更快，可报告对照结论并以最优方案定型；若 Phase B 显著更优则选 Phase B）与**唯一一组全局 $(\lambda, \mu_{\text{prox}})$**，写入 `task3-subspace/registration.json`，**一次性在全部 26 个材料开发集上运行**（严格禁止看到 26 材料结果后再回头微调超参！）。
   - 特别检查 BP 与 GaTe 在新子空间优化下，是否仍沿用 `final` 筛选出的 `extra`（或在同一筛选规则下重跑 `extra` 扫描的对比，须在登记方案中写明口径——**默认优先叠在已选定型配置之上**，避免改变上游容量规则导致对比混杂；若需同时在筛选层启用，须作为单独登记的对照臂报告）。

---

## 5. 必过单元测试（`tests/release/subspace_opt.jl`）

Reviewer 在提交 PR 前必须通过以下 4 项确定性单测：
1. **有限差分梯度检验**：在随机非正交 2D/3D 合成模型（含变维 $n_f(\mathbf{k})$）上，验证 Phase B 解析拉回梯度 $(G_Q^{\text{tan}}, G_W^{\text{tan}})$ 与中心有限差分相对误差 `< 1e-7`。
2. **冻结态机器精度不变性**：验证 Phase A 与 Phase B 在任意步数后满足 $\max_{\mathbf{k}} \|(I - U(\mathbf{k})U(\mathbf{k})^\dagger)F_{\mathbf{k}}\|_F < 10^{-12}$ 且 $\max_{\mathbf{k}} \|U(\mathbf{k})^\dagger U(\mathbf{k}) - I\|_F < 10^{-12}$。
3. **极限退化一致性**：当 $\mu_{\text{prox}} \to 10^6$ 时，验证 Phase A 与 Phase B 输出的子空间投影算子与定型 SCDM 初猜差 `< 1e-5`；当 `subspace_opt_mode = "none"` 时与当前代码逐位一致。
4. **单调性验证**：验证 Phase B 目标函数 $\mathcal{J}$ 与 Phase A 代理目标在测试体系上单调非增，且 $\Omega_I$ 严格下降同时未冻结目标投影保真损失受 $\lambda$ 控制。
