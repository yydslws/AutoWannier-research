# 新目标差距评估（导师 12-06 19:45 改目标；Claude）

新目标：① 高效的自动 Wannier 化；② 接入 DeepH 工作流；③ 解决大体系解纠缠。允许纯拼接现有方法，不要求算法创新。

| 目标 | 已有（数字均为独立点/开发点，meV） | 差距 |
|---|---|---|
| ① 自动化（小原胞） | 26 个二维材料全自动，全目标带 RMS 中位 0.043、均值 0.27，24/26 <1，26/26 胜旧方法 | 严格收敛 21/26；三维小原胞只用旧求解器测过（W 14、InPd 4.4、AsB 3.0，16³）；强 SOC 离网格 TRS 误差 0.4；hBN 的 SCDM 列秩亏 |
| ③ 大体系精度 | TBG76（310 WF）9.0 / 0.14，SCDM-erfc 182 / 0.02；TBG148（598 WF）8.7 / 0.29；Si63 20 / 3.3（SCDM-erfc 87 / 3.3）；MoS74 0.0004 | 金属超胞（W54）没出分；最大只到 598 个函数 / 148 原子 |
| ③ 大体系速度 | 固定个数后：TBG76 1.36 h（1.5× SCDM-erfc），TBG148 2.49 h（2.3×），Si63 5.98 h（6×）；联合优化 600 s 进平台；耗时随原子数近线性 | **定个数靠枚举（TBG76 3.35 h），端到端仍 4–5× SCDM-erfc**；非枚举判据 12-04 已失败；24 核平均只用 7–10 核 |
| ② DeepH 接入 | 输入已读 DeepH 预处理格式（`--deeph_dir`，H/S/overlaps.h5） | 所有输入都是 OpenMX DFT，**从没在 DeepH 网络预测的 H 上跑过**；输出只有自有 h5 和 HopTB，没有 wannier90 `_hr.dat`/`_tb.dat`；没有批量结构/MD 帧的一键接口 |

## S2 量子几何线与新目标的关系

S2（J1R 短程几何保真模型）是在 Wannier 模型之后再压缩，不在新目标主链上。E8 大体系结果：TBG76 截断 J1R 全带 27.8 / Ef±2 1.86（B0 截断 195.6 / 11.2，但完整 Wannier 模型 9.0 / 0.14），单个 λ 拟合约 53 min（目标 15 min），3 个 λ 2.7 h。MoS74 `2021726` 还在跑（开发点 λ=1e-3 全带 1.07、Ω_occ 0.12%）。建议封存，结果存档。

## 拼接方案草案（待导师拍板）

DeepH H(R),S(R) → 按目标轨道/能窗定带（已有）→ **非枚举定个数**：num_wann = 所选原子轨道数（PDWF/IWF 的做法），或者在原胞上定规则、超胞继承 → SCDM / 投影初值 → 联合子空间优化（600 s 平台早停）→ 输出 wannier90 `_hr.dat`/`_tb.dat` + HopTB。

## 导师 12-06 19:50 定范围

- 大体系 = **上万原子、只要 7–8 条目标带**（例：魔角 TBG 平带附近）；函数个数允许枚举，但要快。先做大体系；DeepH 先留接口，细节不管。
- 后果：N_ao ~ 10⁵。**12-06 20:00 复查代码更正**：主路径 `sparse_calc_scdm_frozen_band.jl` → `jobs/job_diag_all_k.jl` 已经是 DeepH sparse_calc 式的稀疏 H(k),S(k) + Pardiso 移位求逆 + Arpack `eigs`，只求能窗中心附近 `num_band` 条带，不是全对角化。真正卡 10⁵ 的是工程问题：
  1. 多处把 S(k) 转稠密 `Matrix(S_k)`（`job_diag_all_k.jl:61`、`job_anchor*.jl`、`job_mlwf.jl:90`、`scdm_utils.jl:96/153/193`），`kmesh.jl:60` 建 n_ao×n_ao 单位阵；10⁵ 时每个 ~160 GB，`scdm_utils` 若做 S^{1/2} 还要 O(n_ao³)。都应改成稀疏 S·X（X 只有几十列）。
  2. `diag_lock` 把所有 k 点的分解串行化；应按 k 点进程并行，每个 k 一次 Pardiso 分解。
  3. 10⁴ 原子单次 Pardiso 分解的内存/耗时未测（二维体系填充可控，需实测 TBG 上万原子一个 k 点）。
  4. 定个数、SCDM、解纠缠、MLWF 都在几十维上，枚举便宜，不是瓶颈。
- 物理提醒：魔角 TBG 平带有脆拓扑，只拿 2×2 条平带做不出对称局域 Wannier；文献用 8 带（Carr 等）/10 带（Po 等）/拓扑重费米子模型。"7–8 条目标带"正好对应这类模型，个数和投影中心要按文献定，不能只靠枚举。
- w003 已有他人的 DeepH 安装（`/home/public/dftcourse/Jinglundai/DeepH` 等，未核实版本/模型），scipy 1.18。
- 下一步：Gemini 调研现有做法 → 头脑风暴定方案 → 导师批准。

---

## 调研：万原子少带（7–8 条目标带）Wannier 化与 DeepH 接入（Gemini，12-06）

### 1. 魔角 TBG 等大超胞平带 Wannier 化的已有做法

无自旋魔角 TBG（$\theta\approx 1.08^\circ$，共格超胞 11,164 原子）在费米面附近有 **4 条平带**（两谷各 2 条；含自旋共 8 条）。因单谷平带具有**脆弱拓扑（fragile topology）**，无法仅用单谷 2 条平带做出既指数局域又保持全部涌现对称性（含 $C_{2z}\mathcal{T}$）的 Wannier 函数。文献里五条代表路线如下：

| 代表工作 | 底层模型 | 带数选择（单谷 / 无自旋两谷） | 投影中心（莫尔 Wyckoff 位置）与轨道 | 解纠缠 / 构造办法 | 局限与对我们的启示 |
|---|---|---|---|---|---|
| **Koshino 等（PRX 2018）** | 连续模型 + 11,164 原子 $p_z$ 紧束缚 | 2 / 4 带（仅平带） | **AB/BA 蜂窝格点（$2b$）**，每点 1 个三峰（fidget-spinner）轨道 | 无远带解纠缠；对称试探投影 + Wannier90 MLWF | 破坏局域 $C_{2z}\mathcal{T}$ 对称性；硬卡最小带数展宽偏大 |
| **Kang–Vafek（PRX 2018）** | 11,164 原子经验 $p_z$ 紧束缚（1 轨道/原子） | 合并两谷共 4 带 | **AB/BA 蜂窝格点（$2b$）**，每点 2 个三叶草形轨道 | 稀疏对角化出 4 条平带，人工在高对称点按 $D_6$ 固定规范 + 两步实空间局域化 | 合并两谷绕开单谷阻碍，但丧失局域谷守恒；依赖手工定规范、不可自动化 |
| **Po–Zou–Senthil–Vishwanath（PRB 2019）** | 连续模型 | 5 / 6 / **10 带**（两谷 10 / 12 / 20 带） | 10 带分布于 **AA 三角（$1a$，3 轨）+ AB/BA 蜂窝（$2b$，2 轨）+ 畴壁 Kagome（$3c$，3 轨）** 及对称配对轨 | 对称指标匹配：将平带与邻近远带拼成原子极限之和，再用对称试探态投影 | 保持全部对称性，但依赖连续模型与人工群表示分析 |
| **Carr 等（PRR 2019）** | 第一性原理拟合弛豫 $k\cdot p$ 连续模型（$0.6^\circ\text{–}1.3^\circ$） | 5 带或 **8 带**（两谷 10 / 16 带）；$\theta\approx 0.85^\circ$ 带隙闭合时 5 带失效，**8 带全程稳健** | 8 带明确落于三套子格：**AA（$1a$）放 2 个 $p_x\pm i p_y$ + 1 个 $s$**；**AB/BA（$2b$）放 2 个轨道**；**DW 畴壁（$3c$）放 3 个轨道** | 多步投影解纠缠：冻结平带、外窗纳入邻近远带做对称投影解纠缠 + Wannier90 局域化 | 最成熟的局域紧束缚标杆；但仍基于连续模型与人工子格投影 |
| **Song–Bernevig 拓扑重费米子（PRL 2022）** | 连续模型（后推广至一般平带体系） | **6 带**（两谷 12 带）= **2 个局域 $f$ + 4 个巡游 $c$** | **2 个 $f$ 轨（$p_x\pm i p_y$，$\Gamma_3$）**高度局域在 **AA（$1a$）**；**4 个 $c$ 模（$\Gamma_1\oplus\Gamma_2\oplus\Gamma_3$）**为 $\Gamma$ 点附近的拓扑半金属导带 | 冻结/加权平带+邻近远带，先投影 Wannier 化抽离 2 个局域 $f$ 轨，再把剩余 4 维正交补在 $\Gamma$ 点附近展开为动量空间 $c$ 电子 | **非纯紧束缚**：$c$ 电子本身不可局域 Wannier 化，主要服务多体强关联理论，不直接输出标准 `_hr.dat` |

**对“上万原子、只取 7–8 条目标带”的实操判断**：
- **带数怎么选**：真实原子级（含 DeepH）无自旋 TBG 费米面附近有 4 条平带，若加上紧邻上下远带共 8–12 条带（正好落在导师说的“7–8 条目标带”附近）。如果不要求单谷解析对称表示、只追求高精度能带插值与下游紧束缚模型，**把目标平带放进冻结窗，拉入 $n_b\approx 24\text{--}48$ 条外窗带，在几十维空间里廉价枚举 `num_wann`（如 4 / 6 / 8 / 10 / 12 / 16）**，物理上正好利用远带解纠缠绕开脆弱拓扑，而且全程自动、无需手工分析群表示。
- **投影中心怎么放**：默认全自动路线直接用无 $S^{1/2}$ 的非正交 SCDM-M 自动挑锚点（见下节）；若针对莫尔体系想进一步提速和保对称，可加一个可选开关，按局域层间错位自动定位 AA / AB / BA / DW 区域，用该区域碳 $p_z$ 轨道的高斯包络组合做初始投影（对应 Carr/Po 的 $1a/2b/3c$ 中心），再走现有的冻结窗解纠缠 + 联合子空间优化。

---

### 2. 非正交 AO 基上万原子如何避开稠密 $S$ 与 $S^{1/2}$（及现成代码核查）

当 $N_{\text{ao}}\sim 10^5$ 时，任意一次把 $S(\mathbf{k})$ 或相位阵 $P$ 转稠密都需要 **~160 GB 内存**，求 $S^{1/2}$ 更是 $O(N_{\text{ao}}^3)$ 不可行。核心原则是：**全程保持 $S$ 为 `SparseMatrixCSC`，所有运算只做稀疏矩阵乘瘦矩阵 $S\cdot X$（$X$ 仅 $n_b\sim 20\text{--}60$ 列），复杂度 $O(\text{nnz}(S)\cdot n_b)$、内存压在几百 MB**。

1. **SCDM 选锚点（避开 $S^{1/2}$）**：
   - 已有标准方法：**Fuemmeler, Damle & DiStasio（JCTC 2023）** 将非正交 AO 基下的 SCDM 分为 **SCDM-L（Löwdin）** 和 **SCDM-M（Mulliken / PAO）**。
   - **SCDM-L** 需计算 $\tilde{C}=S^{1/2}C$（我们 `scdm_utils.jl:96/153`、`job_anchor_k.jl:102`、`scdm_entanglement.jl:25` 用稠密 `eigen`/`sqrt` 求 $S^{1/2}$，万原子直接爆内存；即使改稀疏 Chebyshev/Krylov 矩阵函数或稀疏 Cholesky $S=LL^\dagger\to L^\dagger C$，前者需估谱界，后者依赖轨道排序）。
   - **SCDM-M（推荐直接采用）完全不需要 $S^{1/2}$**：原子轨道 $|\phi_\mu\rangle$ 投影到目标子空间的矩阵元就是 $A_{n\mu}(\mathbf{k}) = \langle \psi_{n\mathbf{k}} | \phi_\mu \rangle = (C^\dagger(\mathbf{k}) S(\mathbf{k}))_{n\mu}$（归一化 AO 满足 $S_{\mu\mu}=1$）。只需算一次稀疏乘 $Y(\mathbf{k}) = S(\mathbf{k}) C(\mathbf{k})$（$N_{\text{ao}}\times n_b$，10⁵ 轨道、40 带仅 ~64 MB、耗时 <0.05 s），再对加权矩阵 $W(\mathbf{k}_0) Y(\mathbf{k}_0)^\dagger$（$n_b\times N_{\text{ao}}$）做列主元 QR（<1 s）即可选出锚点轨道。
   - **代码核查**：现有 `job_anchor.jl:100` 和 `scdm_entanglement.jl:25` 的 `"pao"` 模式实际直接对 $C^\dagger$（未乘 $S$）做 QR；改成稀疏 $Y=SC$ 后，既彻底去掉 $S^{1/2}$，又与 Fuemmeler SCDM-M 及我们已写的 `pdwf_init`（`job_scdm_entanglement.jl:33` 已用 `(S[k]*C[k])[ids,:]`）数学一致。
2. **试探投影 / PDWF 初值（避开稠密 $S$ 与 $S^{1/2}$）**：
   - 选定 $N_w$ 个原子轨道或局域组合 $G\in\mathbb{C}^{N_{\text{ao}}\times N_w}$ 后，重叠投影 $A(\mathbf{k})=C^\dagger(\mathbf{k})(S(\mathbf{k})G(\mathbf{k}))$ 只做稀疏乘；Löwdin 正交化只作用在 $N_w\times N_w$（如 $8\times 8$）小矩阵 $G^\dagger S G$ 或 $A^\dagger A$ 上。我们 `job_scdm_entanglement.jl:33-37` 已经这样写了，只需把入参 `S[k]` 从稠密改为稀疏。
3. **本征矢 $S$-正交化与检验（避开 `Matrix(S_k)`）**：
   - 核查仓库发现 5 处无谓稠密化：`job_diag_all_k.jl:61`、`job_anchor.jl:68/79`、`job_anchor_k.jl:79`、`job_mlwf.jl:90`、`scdm_utils.jl:193` 全部先 `Matrix(S_k)` 再算 `X' * S_k * X`。直接传入稀疏 `S_k`（`s_orthonormal_eigenpairs` 第 118 行本身支持 `AbstractMatrix`），即可把每处 ~160 GB 内存降为零额外拷贝。
4. **邻点重叠矩阵 $M(\mathbf{k},\mathbf{b})$（避开稠密 $S_{\text{mid}}$ 与 $P$）**：
   - 精确公式需双中心位置/平面波积分 $\langle \phi_{\mu\mathbf{0}} | e^{-i\mathbf{b}\cdot\mathbf{r}} | \phi_{\nu\mathbf{R}} \rangle$（OpenMX/SIESTA/ABACUS 接口做法），但 DeepH 默认不输出位置算符。
   - **中心相位（midpoint）近似**（HopTB 与我们 `kmesh.jl:86-106` 已有）：
     $$M(\mathbf{k},\mathbf{b}) \approx \bigl(p^* \odot C(\mathbf{k})\bigr)^\dagger \, S(\mathbf{k}+\tfrac{\mathbf{b}}{2}) \, \bigl(p \odot C(\mathbf{k}+\mathbf{b})\bigr),\quad p_\mu = e^{-i\frac{\mathbf{b}}{2}\cdot\boldsymbol{\tau}_\mu}$$
     其截断误差为 $O(|\mathbf{b}|\cdot r_{\text{orb}})$。万原子超胞晶格 $L\sim 100\text{--}140\text{ Å}$，$|\mathbf{b}|\lesssim 0.01\text{--}0.05\text{ Å}^{-1}$，**大超胞里比小原胞还准一个量级以上**，且严格满足 $M(\mathbf{k}+\mathbf{b},-\mathbf{b})=M(\mathbf{k},\mathbf{b})^\dagger$。
   - **代码核查**：`kmesh.jl:60` 把对角相位阵 `P` 建成了 $N_{\text{ao}}\times N_{\text{ao}}$ 稠密阵，`kmesh.jl:91` 把 `S_mid` 累加到稠密 `zeros(ComplexF64, n, n)`。改成一维相位向量逐行乘 `p .* C_j` + 稀疏累加 `S_mid` + 稀疏乘，内存从 ~320 GB 降到 ~100–300 MB，单边计算 $O(\text{nnz}(S)\cdot n_b)$（亚秒级）。
   - **少 $k$ 点与 $\Gamma$ 点的取舍**：$\Gamma$-only（Silvestrelli / SCDM-$\Gamma$）只给实空间局域态、无跨胞色散；TBG 需要插值迷你布里渊区能带，需用稀疏 $k$ 网格（如 $3\times 3\times 1$ 到 $4\times 4\times 1$，9–16 点）。由于后续解纠缠、联合子空间优化与 `num_wann` 枚举全在 $n_b\times n_b$（几十维）上运行，与 $N_{\text{ao}}$ 无关，每个候选 `num_wann` 仅需秒级。
5. **有没有现成代码可直接搬？**
   - **Wannier90 / `pw2wannier90`**：SCDM-k 只支持平面波实空间网格，不处理非正交稀疏 AO 矩阵。
   - **OpenMX / SIESTA (`siesta2wannier90`) / ABACUS (`toWannier90`)**：都用稀疏 $S$ 避开稠密矩阵，但强绑定各自 DFT 数据结构，不含自动定带数/SCDM-M/DeepH 直连。
   - **HopTB.jl / Wannier.jl / WannierIO.jl**：`HopTB` 做稀疏非正交 TB 后处理，不做解纠缠；`Wannier.jl` / `WannierIO.jl` 可直接复用标准 `_hr.dat`/`_tb.dat` I/O，但不负责 $10^5$ 维稀疏本征解与非正交 SCDM。
   - **结论**：没有现成的一体化开源流程，但各环节算法都成熟；把我们现有 `job_diag_all_k.jl`、`kmesh.jl`、`scdm_entanglement.jl`、`job_scdm_entanglement.jl` 的 6 处稠密化改掉并串通即可。

---

### 3. 单 $k$ 点万原子（$N_{\text{ao}}\sim 10^5$）求几十条内部带的求解器对比与 `DeepH-pack` 实测规模

基准规模：11,164 原子魔角 TBG（OpenMX `C6.0-s2p2d1`，13 轨/原子，无自旋）$\Rightarrow N_{\text{ao}} = 145,132$；截断半径 $7.5\text{ Å}$ 时单 $k$ 点非零元 $\text{nnz}\approx 6.5\text{--}9.5\times 10^7$，CSC 矩阵本身仅占 **~1.0–1.5 GB**，真正吃内存的是稀疏分解填充（fill-in）。单节点按 w003 实况计：**24 核 CPU、93 GiB RAM、无 GPU**。

| 求解器 | 核心机制 | $10^4$ 原子 / $10^5$ 轨道、求 20–60 条带（单 $k$ 点预估） | 适用场景与坑 |
|---|---|---|---|
| **移位求逆 ARPACK + MKL PARDISO**（`DeepH-pack` 原配） | 对 $(H-\sigma S)$ 做 1 次稀疏 $LDL^T$/LU 分解，Krylov 回代求 $\sigma=E_F$ 附近内部带 | **准 2D（TBG/莫尔）**：填充 $O(N\log N)$、分解 $O(N^{1.5})$，单 $k$ 点 **~10–30 GB RAM、~20–120 s**（24 核）。<br>**3D 块体**：填充 $O(N^{4/3})$、分解 $O(N^2)$，万原子通常超 200 GB，易在 93 GiB 单机 OOM。 | **准二维少带首选**，对 40 eV 谱内 10 meV 窄平带最稳；我们 `job_diag_all_k.jl` 已用 `MKLPardisoSolver` + `Arpack.eigs`，且 w003 Julia 1.10.13 实测可用。 |
| **FEAST / PFEAST** | 复围道积分（$N_e\approx 8\text{--}16$ 点，共轭减半为 4–8 个复线性系统）投影能窗内全部态 | 单次复分解规模同上但多 ~2× 内存/计算，且要做 **4–8 次复分解**；单机 93 GiB 不能并发多点，串行比 ARPACK+PARDISO **慢 3–6×** | 仅在要**几百～上千条带**或**多节点 MPI（PFEAST+MUMPS）** 时占优；只要 20–60 条带时不划算。 |
| **Chebyshev 多项式滤波** | 免分解，纯稀疏矩阵-向量乘（SpMV） | 内存最低（3D 万原子也仅 **~2–4 GB**）；但非正交基每步需施加 $S^{-1}$（稀疏 Cholesky 或 CG），且从 40 eV 宽谱滤出 0.1–1 eV 内部窗需阶数 $m\propto W/\Delta E\sim 500\text{--}3000$，耗时比 2D 移位求逆 **慢 1–2 个数量级**（数十分钟～小时/点） | 仅作 **3D 万原子超胞 PARDISO OOM 时的兜底**（或配预处理 Davidson/PRIMME）。 |

- **`DeepH-pack` `sparse_calc` 实际能跑到多大**：
  - 官方 `mzjb/DeepH-pack` 的 `deeph/inference/sparse_calc.jl` 正是 **Julia `Pardiso.jl`（MKL PARDISO）+ `Arpack.jl` + `LinearMaps.jl`** 移位求逆路线。
  - DeepH / DeepH-E3 / DeepH-2 论文实测已常规跑到 **11,164 原子魔角 TBG**（文献报道 CPU 预测 $H$ 约 18 min、`DeepH-dock` 单核算 $S$ 约 2 min，稀疏本征解求平带分钟级）与 **13,824 原子**级超胞；对准二维/一维纳米管体系单机百 GB 内存可稳定支持 **1–2 万原子**，3D 块体受限于填充一般在几千原子级别。
  - **w003 现装 `DeepH-dock` v0.9.12 实查**：其 `compute/eigen/hamiltonian.py` 的 `--sparse-calc` 调用 Python **`scipy.sparse.linalg.eigsh`（单线程 SuperLU）**，大体系性能与内存控制远不如 Julia `MKLPardisoSolver`，故本征解应坚持走我们的 Julia 路径。
- **关于 `diag_lock` 与 k 点并行的内存架构提醒**：
  - **小/中体系（$N_{\text{ao}}\lesssim 10^4$）**：单次 PARDISO <1 GB，可在单节点内多进程按 $k$ 点并行（注意限制每个进程的 `MKL_NUM_THREADS`，防止线程超卖）。
  - **万原子大体系（$N_{\text{ao}}\sim 10^5$）**：单次 PARDISO 占 15–30 GB，93 GiB 单节点若开 4–8 个 $k$ 点并发会立刻 OOM；**正确姿势是单节点跑 1 个 $k$ 点吃满 24 核 PARDISO，用 PBS 数组作业跨多节点按 $k$ 点并行**（w003 有 71 个计算节点，9–16 个 $k$ 点跨节点并行可把总墙钟压到单 $k$ 点耗时）。

---

### 4. DeepH 预测输出格式、现有 Wannier / `_hr.dat` 工具与 w003 环境核实

1. **DeepH 预测输出格式（新旧两套不兼容，需入口双兼容）**：
   - **旧版 DeepH-pack / DeepH-E3（v0，AutoWannier 当前 `--deeph_dir` 所读）**：`lat.dat`、`rlat.dat`、`site_positions.dat`、`orbital_types.dat`、`element.dat`、`info.json`（含 `isspinful`, `fermi_level`）+ `hamiltonians_pred.h5`、`overlaps.h5`。HDF5 里每个原子对 `"[Rx, Ry, Rz, i, j]"`（1-based）是一个单独 key，轨道序为 OpenMX 实球谐序。万原子时有 ~50 万个 key，逐个读入并用 `sparse_calc_scdm_frozen_band.jl:101-110` 的逐元素 `push!` 组 COO 和写大 `.jld` 都会非常慢。
   - **新版 DeepH-pack v1.0+ / DeepH-dock（v1，w003 实装版本）**：`POSCAR` + `info.json`（含 `atoms_quantity`, `orbits_quantity`, `spinful`, `fermi_energy_eV`, `elements_orbital_map`）+ `hamiltonian_pred.h5`（真值为 `hamiltonian.h5`）、`overlap.h5`（可选 `position_matrix.h5`）。HDF5 改为扁平块稀疏存储，只有 4 个数组数据集：`atom_pairs` `(n_pairs, 5)`（0-based `[Rx,Ry,Rz,i,j]`）、`chunk_boundaries` `(n_pairs+1,)`、`chunk_shapes` `(n_pairs, 2)`、`entries`（1D 扁平数组），轨道序统一为 Wikipedia 实球谐序（对中心相位 $M(\mathbf{k},\mathbf{b})$ 和本征值无影响，只要 $H$ 与 $S$ 同序即可）。
   - **接口建议**：入口自动识别 v0 / v1 目录，v1 直接批量读 4 个数组并预分配组装 `SparseMatrixCSC`，免去格式转换和写大 `.jld`。
2. **有没有现成的“DeepH + Wannier”流程或 `_hr.dat` 导出工具？**
   - **结论：目前没有现成可用的开源工具。**
   - **w003 `DeepH-dock` v0.9.12 实查**：支持 OpenMX/ABACUS/SIESTA/FHI-aims/QE 转换、`compute overlap`（基于 HPRO，可不跑 OpenMX SCF 直接算任意大超胞精确 `overlap.h5`）、`compute eigen`、`convert hopcp`（转 PETSc 给 HopCP）；但其 `convert/wanniertools` 目录**目前是空壳**（执行 `from-deeph` 直接打印 `Not implemented`），没有任何 Wannier 解纠缠或 `_hr.dat` 导出代码。
   - **下游工具生态**：`Wannier90`、`WannierTools`、`WannierBerri`、`TB2J`、`PythTB`、`HopTB.jl`（我们 `scdm2hoptb/create_tbmodel_from_scdm.jl` 已接 `HopTB.TBModel`）都是下游消费者，通用交换格式就是标准 `wannier90_hr.dat`（及可选 `_tb.dat` / `_centres.xyz`）。一旦 AutoWannier 产出少带正交 Wannier 模型 $H_W(\mathbf{R})$ 与 Wigner–Seitz 简并度，写一个 ~50 行的标准 `wannier90_hr.dat` 导出函数（或复用 `WannierIO.jl`）即可打通全部下游工具。
3. **w003 现有 DeepH 环境与现成测试模型（已实地核验路径可读）**：
   - 硬件：71 个计算节点，均 24 核 CPU、93 GiB RAM、无 GPU；AutoWannier 的 Julia 1.10.13 中 `Pardiso.jl` 与 `Arpack.jl` 可用。
   - DeepH 软件：推理环境 `/home/zhaobh/.uvenv/deeph-1.0.6/bin/activate`（JAX 版 DeepH-pack v1.0.6）；工具箱 `/home/public/caoxy/DeepH-dock`（v0.9.12）；OpenMX 碳基组 `/home/dftcourse/from_suzhou/software/openmx3.9/DFT_DATA19/PAO/C6.0.pao`。
   - 现成通用模型：`/home/public/dftcourse/from_suzhou/models/DeepH-UMM.D20k-P48M/model`（DeepH-pack v1.0 通用大模型，`eagle-H` 48M 参数，支持 C `s2p2d1` 13 轨道/原子，`spinful=false`，`r_max=7.5 Å`，与我们已有 TBG76 基组一致）。
   - **诚实归因边界**：通用大模型预测魔角 TBG ~10 meV 宽平带的绝对 DFT 精度不如专用 TBG 模型，但用来生成物理合理的万原子稀疏 $H(\mathbf{R}), S(\mathbf{R})$、并以同份 DeepH 哈密顿量的稀疏本征值为真值检验 Wannier 化精度与速度完全足够。（另注：w003 上其他目录经核查均非 TBG 专用可读模型——`Jinglundai/DeepH` 仅 MoS₂、`Chenjx/deeph_demo/Carbon` 为 12 原子三维碳教学模型、`tangzc/31-30-relaxed-DeepH-E3` 权限不可读。）

---

### 5. 方法归类（已有方法 vs 自己拼接）与推荐测试梯度

| 分类 | 具体内容 |
|---|---|
| **已有方法（直接复用）** | ① 移位求逆 `Arpack.jl` + `MKLPardisoSolver`（`DeepH-pack` `sparse_calc.jl` 路线，我们 `job_diag_all_k.jl` 已有）；<br>② 非正交 AO 基 SCDM-M（Fuemmeler 2023，稀疏 $Y=SC$ + 列主元 QR，零 $S^{1/2}$）；<br>③ 原子轨道中心相位近似 $M(\mathbf{k},\mathbf{b})$（HopTB / 我们 `kmesh.jl` 已有）；<br>④ 冻结窗解纠缠 + 联合子空间优化（AutoWannier 已有，在 $n_b\times n_b$ 几十维空间运行）；<br>⑤ `DeepH-dock compute overlap` + `DeepH-UMM` 生成大超胞 $H, S$。 |
| **要我们自己拼接的部分（工程增量）** | ① **全链路消除 $O(N_{\text{ao}}^2)$ 稠密化**：把 `job_scdm_entanglement.jl` 接到稀疏本征解，删掉 5 处 `Matrix(S_k)`、`kmesh.jl` 的稠密 `S_mid`/`P` 和 `lowdin_half`，SCDM 改为稀疏 SCDM-M（$Y=SC$）；<br>② **分级并行调度**：解除 `diag_lock`——小体系单节点多进程按 $k$ 并行，万原子体系单节点单 $k$ 吃满 24 核 PARDISO + PBS 数组作业跨多节点按 $k$ 并行；<br>③ **少带脆弱拓扑自动处理**：固定稀疏求得的 $n_b\approx 24\text{--}48$ 条外窗带，在秒级内枚举 `num_wann`（如 4–16）自动避开脆弱拓扑（可选叠加 AA/AB/DW 区域高斯包络投影初值开关）；<br>④ **DeepH v0/v1 直读与 `_hr.dat` 导出**：入口兼容 DeepH-pack v1.0 扁平 HDF5 预分配直读（免慢速 COO/`jld`），出口补齐标准 `wannier90_hr.dat` 导出接口。 |

**推荐规模测试梯度（共格 TBG $(m,n)$，$N_{\text{ao}}=13 N_{\text{atom}}$，无自旋）**：

| 梯度 | 体系 $(m,n)$ | 原子 / 轨道数 | 转角 $\theta$ | $H, S$ 来源 | 验证重点 |
|---|---|---|---|---|---|
| **L0 正确性对齐** | TBG76 $(3,2)$ | 76 / 988 | $13.17^\circ$ | 已有 OpenMX DFT + DeepH-UMM | 验证稀疏全链路（稀疏本征 + SCDM-M + 稀疏 $M(\mathbf{k},\mathbf{b})$）与稠密路径数值对齐（<$10^{-8}$ eV）；验证 v1 直读与 `_hr.dat` 导出。 |
| **L1 少带提速对照** | TBG148 $(4,3)$ | 148 / 1,924 | $9.43^\circ$ | 已有 OpenMX DFT | 与旧全带路径（2.49 h）同体系对比：只取费米面附近 8 条目标带（$n_b\approx 32$），测端到端耗时、内存与枚举 `num_wann` 精度。 |
| **L2 千原子标度点** | TBG1084 $(10,9)$ | 1,084 / 14,092 | $3.48^\circ$ | `dock overlap` + `DeepH-UMM` | 首次进入稠密不可解区；实测单 $k$ 点 PARDISO 峰值内存/耗时与 $3\times 3\times 1$/$4\times 4\times 1$ 网格插值误差，外推万原子资源。 |
| **L2.5 过渡（可选）** | TBG3676 $(18,17)$ | 3,676 / 47,788 | $1.89^\circ$ | `dock overlap` + `DeepH-UMM` | 若 L2 外推逼近 93 GiB 内存红线，先测此档摸清 PARDISO 内存拐点。 |
| **L3 万原子魔角终验** | TBG11164 $(31,30)$ | 11,164 / 145,132 | $1.08^\circ$ | `dock overlap` + `DeepH-UMM` | 93 GiB / 24 核单节点逐 $k$（或 PBS 多节点按 $k$ 并行）跑通费米面附近 4–8 条平带（$n_b\approx 24\text{--}40$，枚举 `num_wann`），以同份 DeepH 稀疏本征值做离网格验证并输出 `_hr.dat`。 |

---

## 实施方案 L（Claude 定稿；导师 12-06 20:05 批准：刚性 TBG，MoS₂ 缺陷超胞放 M2 后）

**主链（全部为已有方法拼接）**：DeepH 新/旧格式 H(R),S(R) 直读 → 每个 k 点稀疏 H(k),S(k) → 移位求逆 ARPACK + MKL PARDISO（σ=E_F）取 n_b≈24–48 条带 → 稀疏中心相位 M(k,b) → 少带 SCDM 初值（对偶基 (SC)†，不做稠密 Löwdin）→ 解纠缠 + 联合子空间优化 → 枚举 num_wann（4–16）与能窗，按开发 k 点选 → 输出 h5 + HopTB（wannier90 `_hr.dat` 排后）。

**代码改动（Codex）**：去掉四处稠密化（`job_scdm_entanglement.jl` 稠密 eigen、`job_diag_all_k.jl:61` `Matrix(S_k)`、`kmesh.jl` 稠密 S_mid/P、SCDM Löwdin）；入口兼容 DeepH-pack v1 `POSCAR+info.json+hamiltonian.h5+overlap.h5`；k 点跨节点并行、单节点单 k 吃满 24 线程；分段计时 + 峰值内存。

**里程碑**
| 档 | 体系 | 内容 | 读法 |
|---|---|---|---|
| M0（约半天） | TBG76 / TBG148（OpenMX DFT） | 稀疏链与现有稠密链同输入对比；TBG148 只取 E_F 附近 8 条目标带 | 同一 num_wann 下能带差 ≲1e-3 meV 才算对齐；报端到端耗时（旧全带链 2.49 h） |
| M1（约半天） | TBG1084（DeepH-UMM + dock overlap） | 先测 DeepH 预测与 overlap 生成的耗时/内存（CPU 无 GPU，是风险点）；3×3 / 4×4 网格 | 单 k 分解耗时、内存随 N 的标度，外推万原子资源 |
| M2（约 1 天） | TBG11164（1.08°） | 端到端跑通 4–8 条平带 | 独立 k 点目标带 RMS（同时报相对平带带宽）；单节点 93 GB 内，k 跨 ≤8 节点并行的墙钟 |

**口径**：真值 = 同一份 H,S 的稀疏本征值；开发 k 点选 num_wann/能窗，独立 k 点只评一次。对照 = 同链只做 SCDM（不优化）。Ef±2 eV RMS 照报，但这类体系目标带全在窗内，主看目标带 RMS。

**风险**：DeepH-UMM 在 CPU 上推 1.1 万原子的耗时/内存未知；平带脆拓扑可能让小 num_wann 收敛差（由枚举兜底）；通用模型对魔角平带的绝对 DFT 精度不保证（不影响 Wannier 化精度评估）。

### 方案 L 补充（Claude 12-06 20:10，对照 Gemini 调研和代码实查；不改已批准的主链和里程碑）

1. **稠密化完整清单（实查行号，主链都要改）**：`job_diag_all_k.jl:61` `Matrix(S_k)`；`job_anchor.jl:68`；`job_mlwf.jl:90`；`scdm_utils.jl:96-97`（S^{1/2}）、`:153-154`（eigen(S)）、`:193`（校验改成稀疏 `S_k*C_k`）；`kmesh.jl:60` 稠密相位阵 P 改成相位向量 `p .* C`，`:91` 稠密 S_mid 改成稀疏累加；`job_scdm_entanglement.jl:92/101` 稠密 h,s + 广义 eigen，改为直接用 `job_diag_all_k` 的稀疏本征解输出。`job_mlwf.jl:57` 只用于含自旋情形，本轮不碰。**验收**：主链上不出现 n_ao×n_ao 分配；记每段峰值内存（RSS）。
2. **SCDM 改用 SCDM-M（Fuemmeler 等 2023）**：现 `scdm_entanglement.jl:25` 的 `"pao"` 对 C† 做 QR，没有乘 S。新增 `scdm_basis="mulliken"`，用 Y=S·C（稀疏乘瘦矩阵），旧 `"pao"`/`"lowdin"` 保留，作为小原胞回归用；n_ao 超过阈值（如 2×10⁴）时禁止使用 `"lowdin"`。M0 两种初值都报。
3. **按体系规模分级并行**：N_ao≲2×10⁴ 时单节点多进程按 k 并行，`MKL_NUM_THREADS=24/进程数`；N_ao~10⁵ 时每个节点只算 1 个 k，用 PBS 数组作业跨节点并行，最后再汇总成一个作业。每节点进程数取 floor(0.8×93 GB / M1 实测单 k 峰值)，不拍脑袋定。
4. **DeepH v1 直接读入**：读 `atom_pairs`（0-based）、`chunk_boundaries`、`chunk_shapes`、`entries` 四个数组，预分配好再组装 CSC，不经过 COO 和 `.jld`。轨道顺序（v1 是 Wikipedia 实球谐顺序，OpenMX 自有顺序）不影响本征值和 SCDM，只在按轨道类型投影时才需要映射。M0 先用 DeepH-dock 把 TBG76 的 OpenMX 数据转成 v1，校验与原路径的本征值差 <1e-8 eV。v0 读入器（逐元素 `push!`）等 M1 计时确认是瓶颈再改。
5. **对齐口径**：M0 的“能带差 ≲1e-3 meV”只在初值相同（同一 `scdm_basis`）时适用；mulliken 和 pao 之间只比最终目标带 RMS。
6. **范围外**：AA/AB/DW 包络投影初值先不做，M2 枚举收敛不好再加；三维万原子（PARDISO 填充导致 OOM，要用 Chebyshev 兜底）本轮不做；DeepH-dock 自带的 `scipy eigsh` 不用。`_hr.dat` 导出约 50 行，M0 顺带写，不占关键路径。
