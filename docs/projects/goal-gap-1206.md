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

## 万原子少带（7–8 条目标带）高效 Wannier 化调研（Gemini，12-06）

### 1. 魔角 TBG 平带 Wannier 化的已有做法与局限

| 工作 | 体系规模与底层模型 | 求解器 / Wannier 做法 | 目标带数与局限 |
|---|---|---|---|
| **Koshino 等（PRX 2018）** | 连续模型（单谷约百余平面波），对比 11,164 原子（1.08°）Slater–Koster $p_z$ 紧束缚 | 对称投影 + MLWF（Wannier90 路线），得到 AB/BA 蜂窝格点中心的三峰（fidget-spinner）轨道 | 单谷 2 带（无自旋共 4 带）。受平带**脆弱拓扑（fragile topology）**阻碍，单谷 2 带 Wannier 基无法局域保持全部涌现对称性（破坏局域 $C_{2z}\mathcal{T}$）。 |
| **Kang–Vafek（PRX 2018）** | 原子级 $p_z$ 紧束缚（每原子 1 轨道，11,164 原子，$1.08^\circ$） | 稀疏对角化求费米面附近 4 条窄带 + 手工高对称点规范固定 + 两步实空间局域化 | 两谷合并做 4 条无自旋 Wannier 态以抵消单谷拓扑阻碍。局限：仅为单轨道经验 $p_z$ 模型（非第一性原理非正交 AO）；手工按 $D_6$ 对称固定规范、不可自动化；谷自由度不再局域守恒。 |
| **Po 等（PRB 2019） / Carr 等（PRR 2019）** | 第一性原理拟合的弛豫 $k\cdot p$ 连续模型（对应 $\theta\in[0.6^\circ,1.3^\circ]$，约 8k–35k 原子尺度） | 通过能带表示匹配引入邻近远带，构造单谷 **5 带 / 8 带 / 10 带**（无自旋两谷 10–20 带）解纠缠 + 投影 MLWF | 绕开了脆弱拓扑阻碍并保留全部局域对称性，但依赖连续模型与谷解耦假设（抓不到原子级缺陷/应变/衬底耦合），且需要人工分析对称表示，不能自动化。 |

**对本课题的关键启示**：真实原子级（含 DeepH）无自旋 TBG 费米面附近有 4 条平带（含自旋 8 条），因脆弱拓扑，硬卡在最小带数（如 4 个 WF）容易出现展宽发散或收敛困难；**允许枚举函数个数（如 4/6/8/10/12/16）并把邻近远带拉进来解纠缠**，物理上正好对应 Carr/Po 的多带破除脆弱拓扑思路，且全程可自动化，无需手工分析对称群。

---

### 2. 非正交大稀疏广义本征问题（$N_\text{ao}\sim 10^5$，只要 20–60 条内部带）

目标方程：$H(\mathbf{k}) c = \varepsilon S(\mathbf{k}) c$（$H, S$ 稀疏，$N_\text{ao}\sim 1.45\times 10^5$ 对 11,164 原子 OpenMX `C6.0-s2p2d1` 13 轨道/C）。

| 求解器 | 核心机制 | 内存与计算标度（2D 准二维 vs 3D 块体） | 适合场景与坑 |
|---|---|---|---|
| **移位求逆 Lanczos / Arnoldi（ARPACK + MKL PARDISO / MUMPS）** | 对 $(H-\sigma S)$ 做一次稀疏 $LDL^T$/LU 分解，Krylov 迭代求最靠近 $\sigma=E_F$ 的几十条带 | **2D（TBG/莫尔双层）**：嵌套剖分分隔符 $O(N^{1/2})$，填充内存 **$O(N\log N)$**、分解计算 **$O(N^{1.5})$**；1.1 万原子 TBG 单 $k$ 点约几 GB–25 GB 内存、秒级到 1–2 分钟（24 核）。<br>**3D 块体**：分隔符 $O(N^{2/3})$，填充 **$O(N^{4/3})$**、分解 **$O(N^2)$**，万原子容易爆单机 93 GB 内存。 | **DeepH 论文（Li 2022, Gong 2023）算 11,164 原子魔角 TBG 的原配方案**（`sparse_calc.jl` 用 `Arpack.jl` + `MKLPardisoSolver`）。对窄窗口平带（~10 meV 宽嵌在 ~40 eV 谱内）最稳、单次分解即可；缺点是 3D 万原子吃内存、MKL PARDISO 限单节点。 |
| **FEAST / PFEAST** | 复平面围道积分（$N_e\approx 8\text{--}16$ 个求积点）把指定能窗 $[E_{\min},E_{\max}]$ 内的态投影出来，需解 $N_e/2$ 个复偏移线性方程组 | 单个分解标度同上（2D $O(N^{1.5})$，3D $O(N^2)$），但要 **4–8 次复分解**（符号分析可复用）；天然三层并行（围道点 × 右端项 × 稀疏求解器）。 | 只有在要 **几百到上千条带** 或跨多节点 MPI（PFEAST+MUMPS）时才优于 ARPACK；**单节点只要 20–60 条带时比 ARPACK+PARDISO 慢 3–6 倍且更费内存**。 |
| **Chebyshev 多项式滤波** | 无分解（matrix-free），仅做稀疏矩阵-向量乘 | 内存最低 $O(\text{nnz}+N n_b)$（万原子 3D 也仅 ~1–2 GB）；但非正交基每步都要施加 $S^{-1}$（需对 $S$ 做稀疏 Cholesky 或 CG），且在 40 eV 宽谱中滤出 0.1–1 eV 内部窄窗需要多项式阶数 $m\propto W/\Delta E \sim 500\text{--}3000$。 | 仅适合 3D 极大体系（直接分解 OOM 时）或求底部占据态；**做准二维内部窄窗比移位求逆慢 1–2 个数量级**。 |
| **PRIMME（GD+k / JDQMR）** | 预处理 Davidson / Jacobi–Davidson | 配精确移位求逆时成本接近 ARPACK；配 ILU/AMG 预处理时可避开 3D 精确分解的内存墙。 | 若后续推广到 **3D 万原子超胞** 或平带高度简并导致 ARPACK 重启慢，可作为第二候选。 |

**结论**：对于准二维万原子体系只要几十条内部带，**移位求逆 ARPACK + MKL PARDISO 是首选且已在 DeepH 11,164 原子 TBG 上实战验证**。此外核查发现：**AutoWannier 仓库里的 `job_diag_all_k.jl` + `scdm_utils.jl` 已经写好了 `MKLPardisoSolver` + `Arpack.eigs`，且 w003 的 Julia 1.10.13 环境中实测可用**；只是当前主入口 `job_scdm_entanglement.jl` 没走稀疏路径，而是退回全稠密 `eigen`，而且 `job_diag_all_k.jl` 第 61 行残留了一个 `Matrix(S_k)` 稠密化调用（改成稀疏 `S_k` 即可消除 $O(N_\text{ao}^2)$ 内存）。

---

### 3. 原子轨道基下的 $M(\mathbf{k},\mathbf{b})$ 与少 $k$ 点 / $\Gamma$ 点 SCDM + MLWF

1. **$M_{mn}(\mathbf{k},\mathbf{b})$ 的计算**：
   - 精确公式需额外计算双中心位置/平面波积分 $\langle \phi_{\mu\mathbf{0}} | e^{-i\mathbf{b}\cdot\mathbf{r}} | \phi_{\nu\mathbf{R}} \rangle$（OpenMX/SIESTA/ABACUS 接口做法），但 DeepH/DeepH-dock 目前只输出 $H(\mathbf{R})$ 和 $S(\mathbf{R})$，不输出位置算符矩阵。
   - **中心相位（midpoint）近似**（AutoWannier `kmesh.jl` 与 HopTB 已有做法）：
     $$M_{mn}(\mathbf{k},\mathbf{b}) \approx C^\dagger(\mathbf{k})\, P(\tfrac{\mathbf{b}}{2})\, S(\mathbf{k}+\tfrac{\mathbf{b}}{2})\, P(\tfrac{\mathbf{b}}{2})\, C(\mathbf{k}+\mathbf{b}),\quad P_{\mu\mu}(\tfrac{\mathbf{b}}{2})=e^{-i\frac{\mathbf{b}}{2}\cdot\boldsymbol{\tau}_\mu}$$
     其误差量级为 $O(|\mathbf{b}|\cdot r_\text{orb})$。在万原子超胞中晶格常数 $L\sim 100\text{--}140\text{ Å}$，$|\mathbf{b}|\sim \frac{2\pi}{N_k L} \lesssim 0.01\text{--}0.05\text{ Å}^{-1}$，**比小原胞小一个数量级以上，因此中心相位近似在大超胞里反而更准**，且严格保持 $M(\mathbf{k}+\mathbf{b},-\mathbf{b}) = M(\mathbf{k},\mathbf{b})^\dagger$，无需额外积分接口。
   - **工程改造点**：当前 `kmesh.jl:get_overlap()` 把 `S_mid` 和 `P` 都转成了 $N_\text{ao}\times N_\text{ao}$ 稠密矩阵；改成稀疏 `S_mid` + 向量相位缩放后，内存从 TB 级降到百 MB 级，单边计算 $O(\text{nnz}(S)\cdot n_b)$（万原子下秒级完成）。

2. **少 $k$ 点 vs $\Gamma$ 点（SCDM & MLWF）**：
   - **$\Gamma$-only（Silvestrelli 1999 / Berghold 2000 / Wannier90 `gamma_only` / SCDM-$\Gamma$）**：适合无序/缺陷/液体等不关心能带色散的超大超胞（只输出实空间局域轨道，$H(\mathbf{R}=0)$）。但对魔角 TBG 这类**需要插值迷你布里渊区能带色散**的体系，仅用 $\Gamma$ 点无法得到跨胞跃迁（且单胞尺度下 $|\mathbf{b}|r_W\sim 2\pi$ 存在相位卷绕），必须用**稀疏 $k$ 网格（如 $3\times 3\times 1$ 到 $6\times 6\times 1$，9–36 个 $k$ 点）**。
   - **SCDM 与枚举在万原子少带下的成本骤降**：
     - 选出 $n_b\approx 20\text{--}60$ 条带后，SCDM 锚点矩阵 $X(k_0)=\text{diag}(w)C(k_0)^\dagger$（或对偶基 $(S C)^\dagger$，稀疏乘只需毫秒，且避免 `lowdin` 的稠密 $\sqrt{S}$）维度仅 $n_b \times N_\text{ao}$（如 $40\times 1.45\times 10^5$，不足 100 MB），列主元 QR 仅需 <1 s。
     - 后续解纠缠、联合子空间优化、以及**对 `num_wann` 枚举**全部只在 $n_b\times n_b$（几十维）矩阵上进行，与 $N_\text{ao}$ 完全无关，每个候选 `num_wann` 只需秒级！全流程耗时将几乎 100% 集中在第 1 步稀疏本征求解。

---

### 4. w003 现有 DeepH 环境、模型与硬件核实

- **计算节点硬件**：w003 共 71 个计算节点，均为 **24 核 CPU、93 GiB RAM、无 GPU**；AutoWannier 的 Julia 1.10.13 环境中 `Pardiso.jl`（`MKLPardisoSolver`）与 `Arpack.jl` 已安装并实测可用。
- **DeepH 软件栈（均可读可执行）**：
  - 推理环境：`/home/zhaobh/.uvenv/deeph-1.0.6/bin/activate`（JAX 版 **DeepH-pack v1.0.6**）。
  - 配套工具：`/home/public/caoxy/DeepH-dock`（**DeepH-dock v0.9.12**），内置 `dock compute overlap <POSCAR> <PAO_dir> openmx`（基于 HPRO），配 OpenMX 基组 `/home/dftcourse/from_suzhou/software/openmx3.9/DFT_DATA19/PAO/C6.0.pao` 可**不跑 OpenMX SCF 直接算任意规模碳超胞的精确 `overlap.h5`**（注：`DeepH-dock` 自带能带稀疏对角化用的是 `scipy.sparse.linalg.eigsh` / 单线程 SuperLU，大体系不如 Julia `MKLPardiso`）。
  - 其余目录核实：
    - `/home/public/dftcourse/Jinglundai/DeepH`：MoS₂ 自动化流程与 7 个 MoS₂ 专用模型（无石墨烯/TBG）。
    - `/home/public/dftcourse3/Chenjx/deeph_demo/Carbon`：12 原子三维碳同素异形体（`406_uc_bm`）教学模型，非双层石墨烯。
    - `/home/public/tangzc/31-30-relaxed-DeepH-E3`：权限 `drwx------`，不可读。
- **可直接用于万原子 TBG 基准的现成模型**：
  - `/home/public/dftcourse/from_suzhou/models/DeepH-UMM.D20k-P48M/model`：DeepH-pack v1.0 通用大模型（`eagle-H` 架构，48M 参数，20K OpenMX 数据训练，支持 64 元素含 C `s2p2d1` 13 轨道/原子，`spinful=false`，`r_max=7.5 Å`），与我们已有 TBG76 的 OpenMX 基组 `C6.0-s2p2d1` 完全一致。
  - **用途边界（诚实归因）**：通用模型预测魔角 TBG ~10 meV 宽平带的绝对 DFT 精度不如专用 TBG 模型，但**用来生成物理合理的万原子级稀疏 $H(\mathbf{R}), S(\mathbf{R})$，并以同一份 DeepH 哈密顿量的稀疏本征值作为基准检验 Wannier 化精度与速度**完全足够且开箱即用。
  - **接口差异**：新版 DeepH-pack / DeepH-dock 输出为 `POSCAR + info.json + hamiltonian.h5 + overlap.h5`（我们 `tbg-13p17-20261201/deeph-new` 已用过转换脚本），而 AutoWannier 主脚本读旧版 `rlat.dat + site_positions.dat + orbital_types.dat + hamiltonians_pred.h5 + overlaps.h5`，需在入口直接兼容新版格式（无需转写大 `.jld` 或重复拷贝）。

---

### 5. 方法归类（已有方法 vs 工程拼接）与推荐测试梯度

**归类**：
- **已有方法（直接复用）**：
  1. 移位求逆 Lanczos/Arnoldi（DeepH `sparse_calc.jl` 的 `Arpack.jl` + `MKLPardisoSolver` 路线）；
  2. 原子轨道中心相位近似 $M(\mathbf{k},\mathbf{b})$（HopTB / AutoWannier `kmesh.jl`）；
  3. SCDM-$k$ 初值 + 解纠缠 + 联合子空间优化（AutoWannier 已有，在 $n_b\times n_b$ 空间运行）；
  4. DeepH-dock `compute overlap` + `DeepH-UMM.D20k-P48M` 生成大超胞 $H, S$。
- **工程拼接（本课题要做的增量）**：
  1. 打通**全链路无 $O(N_\text{ao}^2)$ 稠密矩阵**：`job_scdm_entanglement.jl` 接入稀疏本征解、消除 `Matrix(S_k)` 与 `kmesh.jl` 稠密 `S_mid`/`P`、SCDM 改用 PAO 或稀疏对偶基 $(SC)^\dagger$、输入直读 DeepH-pack v1.0 `h5` 并免去慢速逐元素 COO/JLD 组装；
  2. 面向"少带大体系"的**便宜枚举策略**：固定稀疏求得的 $n_b$（如 24–48 条带），在几秒内枚举 `num_wann`（如 4–16）自动绕开脆弱拓扑并选出最优 Wannier 模型；
  3. 内存与并行调度：单节点 93 GB 内控制 PARDISO 并发数（大体系用单 $k$ 点吃满 24 核 MKL 线程，避免多 $k$ 点并发把内存乘爆），并在后续补上 DeepH 新格式直读接口与 wannier90 `_hr.dat` 输出。

**推荐测试梯度（均按共格 TBG $(m,n)$，$N_\text{ao}=13 N_\text{atom}$，无自旋）**：

| 梯度 | 体系 $(m,n)$ | 原子数 / 轨道数 | 转角 $\theta$ | $H,S$ 来源 | 测试目标与验证项 |
|---|---|---|---|---|---|
| **L0 正确性对齐** | TBG76 $(3,2)$ | 76 / 988 | $13.17^\circ$ | 已有 OpenMX DFT + DeepH-UMM | 验证稀疏路径（本征解 + 稀疏 $M(\mathbf{k},\mathbf{b})$ + 少带 SCDM）与稠密路径结果一致（< $10^{-8}$ eV）；对比 OpenMX 与 DeepH-UMM 的 H/S 接口。 |
| **L1 小规模提速对照** | TBG148 $(4,3)$ | 148 / 1,924 | $9.43^\circ$ | 已有 OpenMX DFT | 与旧全带路径（2.49 h）同体系对比：只取费米面附近 8 条目标带（$n_b\approx 32$），测端到端耗时、内存与枚举 `num_wann` 精度。 |
| **L2 千原子标度与内存检验** | TBG1084 $(10,9)$ | 1,084 / 14,092 | $3.48^\circ$ | `dock overlap` + `DeepH-UMM` | 首次进入稠密不可解区；实测单 $k$ 点 PARDISO 分解耗时/峰值内存、$3\times 3\times 1$ 与 $4\times 4\times 1$ $k$ 网格插值误差，外推万原子资源需求。 |
| **L2.5 过渡（可选）** | TBG3676 $(18,17)$ | 3,676 / 47,788 | $1.89^\circ$ | `dock overlap` + `DeepH-UMM` | 若 L2 外推显示万原子逼近 93 GB 内存红线，先测此档摸清 PARDISO 内存拐点与截断策略。 |
| **L3 万原子魔角终验** | TBG11164 $(31,30)$ | 11,164 / 145,132 | $1.08^\circ$ | `dock overlap` + `DeepH-UMM` | 93 GB/24 核单节点端到端跑通费米面附近 4–8 条平带（$n_b\approx 24\text{--}40$，$3\times 3\times 1$ 或 $4\times 4\times 1$ 网格，枚举 `num_wann`），以同份 DeepH 稀疏本征值离网格验证插值 RMS 与端到端时间。 |

---

## 实施方案 L（Claude 定稿，12-06 20:10，待导师批准）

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
