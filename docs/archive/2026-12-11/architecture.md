> **历史快照** · 取自 00210093，原文中的计划、强结论、状态与分母仅供追溯。解释与更正见[研究历程](../../progress-history.md)，当前入口见[项目首页](../../../README.md)。

# AutoWannier 总体架构（项目总纲之一）

2026-12-08，Claude 起草，依据导师 12-08 14:26《研究目标重定与新一轮开发指令》。
配套：`docs/roadmap.md`（分阶段路线与验收）、`docs/capability-matrix.md`（能力现状）、`docs/research/prior-art-and-reuse.md`（Gemini 调研，外部复用结论以它为准；本文标 *[待调研确认]* 的复用判断在它交付后更新）。

## 0. 目标与边界

**一句话**：DeepH 用户给出 H(R)/S(R) 目录 + 想要的物理空间 + 精度需求，程序自动给出经过质量验证的 Wannier 模型；做不到时明确说明原因。

```
autowannier ./deeph_prediction --target window:-0.5,0.5 --tolerance-meV 1 -o ./wannier
```

- 用户只指定**物理需求**：目标空间（能窗 / 费米能附近 N 条带 / 指定轨道如 `C:pz`、`Mo:d`）、精度、需要的输出（仅能带 / 需要位置算符 / 需要自旋算符）。
- 程序自动决定**数值参数**：k 网格、外窗、候选态数、Wannier 个数 nw、初值方法、优化预算、求解后端。
- **自动选目标带 ≠ 自动选数值参数**。前者是物理决定，默认必须由用户给出或由用户明确允许的规则给出（如“费米能附近最孤立的一组带”），且在报告里写明；后者程序全权负责。
- 不做：替用户决定研究什么物理；针对单个材料的补丁；重复实现已有软件（Wannier90、WannierTools、WannierBerri、DeepH-dock 等能做的事）。

## 1. 设计原则

1. **统一接口、可换后端**：小原胞和万原子体系走同一套模块接口，后端按规模自动选（稠密 LAPACK / 稀疏移位求逆 / 分布式 PETSc-SLEPc）。
2. **按物理分支，不一刀切**：孤立能带走快速路径，不跑联合解纠缠；SOC、磁性、拓扑、空间对称性各自按其物理约束处理（§4）。
3. **能谱 vs 物性分开**：只有 H/S 时只承诺能带、DOS、费米面这类能谱量；Berry 曲率、光学、自旋纹理等需要位置/自旋算符，没有这些输入时输出须标“近似/不可用”，不能默默给数。
4. **能带 RMS 低 ≠ 模型正确**：质量评价同时检查目标态保留、假带、能隙、局域性、对称性；拓扑/物性另需专门检查（§3 模块 9）。
5. **一次求解、多次复用**：本征态与重叠矩阵落盘缓存，参数枚举只读缓存。
6. **失败要可诊断**：每个模块有错误码和可读原因，质量报告写清每个结果由哪条路径产生。

## 2. 数据流

```
 [1 输入校验] ─► [2 本征求解] ─► [3 费米能 & 目标空间] ─► [4 投影 & 重叠 M(k,b)]
                     ▲                                        │
                     │ 缓存（E,C,S·C,M）                      ▼
                     │                       ┌── 孤立 ──► [5 快速 Wannier 化] ──┐
                     │                       └── 纠缠 ──► [6 自动解纠缠]   ─────┤
                     │                                                          ▼
              [7 参数自动选择：外窗 / nw / k 网格] ◄──────────────── [8 局域化 & 规范优化]
                     │                                                          │
                     └──────────── 需要重试 ◄── [9 质量评价 / 诊断 / 恢复] ◄────┘
                                                        │ 通过
                                                        ▼
                                             [10 标准输出 & 下游]
```

模块 7 是控制器：它读取 2–4 的缓存，驱动 5/6/8 在候选参数上短跑，用模块 9 的独立点评分选优；不自己做数值计算。

## 3. 模块定义

每个模块：职责 / 输入→输出 / 后端 / 仓库现状 / 外部复用候选 / 缺口。
现状标记：✅ 已验证、🟡 已实现未充分验证、🔴 未做。详细证据在 `capability-matrix.md`。

### 模块 1　DeepH 标准输入与数据校验
- 职责：读 DeepH v0（`hamiltonians*.h5`/`overlaps.h5`/`*.dat`）与 v1（`POSCAR`/`info.json`/`hamiltonian*.h5`/`overlap.h5`）；统一成内部对象 `AOModel{H(R),S(R),lattice,orbitals,spin_mode,Ef?,n_elec?,dim}`；校验厄米性 H(−R)=H(R)†、S 正定（抽样 k 点最小本征值）、单位、轨道序、周期维度。
- 现状：v0 ✅；v1 无自旋 🟡（TBG76 读通）；v1 的 5 处格式差异 🔴（`split_hkb`、spinful overlap 两种格式、自旋分块序、Ef/正交性字段、v0→v1 轨道序）。共线磁性输入格式 🔴（需先查 DeepH 如何存上下自旋两套 H）。
- 复用：DeepH-dock `convert deeph upgrade`（v0→v1）通过子进程调用，不 import（GPL，见 deeph-fewband.md §D）。
- 缺口：输入校验器和错误码；`dim`（1D/2D/3D）从晶格/真空自动判定。

### 模块 2　稠密及稀疏广义本征求解
- 职责：给定 k 点列表与能量区间/中心+条数，返回 E、C（S 正交归一）；可选惯性计数（区间内本征值个数）。
- 统一接口：`solve(model, ks, request) -> Cache`，`request ∈ {all, window(a,b), nearest(E0,n)}`。
- 后端：`dense`（N_ao ≲ 3000，LAPACK `eigen(H,S)`）；`shift_invert`（Pardiso + Arpack，单节点，已到 TBG11164：145k 轨道、每点 3.3 h、45.5 GiB）；`petsc`（DeepH-dock 的 PETSc/SLEPc，多节点，作备选与交叉核验）。
- 现状：shift_invert 🟡（TBG76–11164 跑通，无统一接口）；dense ✅（小原胞主链）；petsc 🔴（只做过单点对照脚本）；惯性计数 🟡（`workflow/inertia.jl`）。
- 复用 *[待调研确认]*：谱切片/FEAST/Chebyshev 过滤是否有可直接调的成熟库（Gemini 调研项“大规模稀疏广义本征”）。
- 缺口：统一后端接口；按 k 点多进程并行（去掉 `diag_lock` 串行）；`Matrix(S)` 稠密化 3 处（`scdm_utils.jl:96/153`、`job_scdm_entanglement.jl:37`）。

### 模块 3　费米能级与目标物理空间确定
- 职责：(a) 费米能：有 `Ef` 则校验，无则由电子数 + 惯性计数二分求（大体系不需全谱）；金属用 k 网格上的惯性计数积分。(b) 把用户的物理需求翻译成每个 k 点的**目标态集合**（冻结子空间）：
  - `window:a,b`（相对 Ef）→ 每个 k 点落在窗内的态；
  - `bands:N`（费米能附近 N 条）→ 按占据数定位；
  - `orbitals:C:pz,...` → 投影度 ≥ 阈值的态 + 对应 nw 下限；
  - `isolated:auto` → 仅在用户允许时，找费米能附近最孤立的一组带（现 `fewband.jl` 的“边界能隙最大”规则）。
- 输出：目标态索引（逐 k）、是否孤立（全网格上与外部带的最小直接能隙）、诊断（窗口为空、窗口切穿简并等）。
- 现状：电子数/惯性定 Ef 🟡；孤立判据（0.3 eV 能隙）✅（小原胞）；按轨道定目标 ✅（小原胞，人工给轨道表）；窗口切穿简并检测 🔴。
- 关键约束：本模块只决定“要准什么”，不决定 nw/外窗。

### 模块 4　原子轨道投影与相邻 k 点重叠
- 职责：A(k)=C(k)†S(k)P（AO 投影，非正交基用 S 加权，即 SCDM-M 的 Y=S·C）；M(k,b)=⟨u_mk|u_nk+b⟩（非正交 AO 基下用 S 与位置相位，当前 midpoint 近似）；b 向量与权重按 Wannier90 B1 条件（1D/2D/3D、斜晶格）。
- 现状：midpoint 重叠 ✅；3D 斜晶格 b 向量 ✅（有测试）；稀疏 S·X 🟡（部分路径仍稠密）。
- 复用：b 向量生成可对照 Wannier90 `kmesh` 结果做回归测试；不移植。
- 缺口：midpoint 近似在大 b/长键时的误差未量化（需一次与精确 Bloch 重叠的对照）。

### 模块 5　孤立能带快速 Wannier 化
- 职责：目标带与外部带全网格有能隙时，nw=N，不解纠缠：SCDM-k（或原子投影）初值 → 固定子空间 MLWF（log-spread 可选）。
- 现状：✅（26 个二维材料中 12 个孤立带体系，0.001–0.04 meV；MoS74 0.0004 meV）。
- 要求：默认**不**进入联合子空间优化；只有用户要求更局域或质量检查不过时才升级。
- 复用 *[待调研确认]*：Wannier90 library mode / Wannier.jl 的 MLWF 作为参考实现或替换内核。

### 模块 6　纠缠能带自动解纠缠
- 职责：冻结目标态，在外窗候选态里补齐 nw−N 维。候选路径（都已有或可调用）：SCDM-erfc/gaussian（加权 SCDM）、PDWF（投影 + 冻结 + 投影度窗）、SMV（Souza–Marzari–Vanderbilt）、Grassmann×Unitary 联合优化（L7）。
- 现状：SCDM 系 ✅、PDWF 🟡（我们自实现的近似版本）、SMV 🟡、联合优化 ✅（小原胞）/🟡（大体系 0/16 收敛，三处问题已修未全面复验）。
- 复用 *[待调研确认]*：PDWF 原版（Wannier90 + aiida-wannier90-workflows）、Wannier.jl 的解纠缠。原则：外部有成熟实现的，优先当后端或作对照基线，不再继续打磨自实现。

### 模块 7　能窗、Wannier 容量与 k 网格自动选择（控制器）
- 职责：在缓存上枚举 {外窗/候选态数, nw, 初值方法} 短跑 → 用独立验证点 + 质量门选优；k 网格按“加密一级误差是否仍显著下降”收敛判定。
- 现状：小原胞 5 档枚举 + 方案 A 短跑筛选 🟡（5 材料回放）；孤立/纠缠分支 ✅；大体系 nw 枚举（TBG1084 缓存）进行中；k 网格自动收敛 🔴（三维的 2048 点上限问题见 `bulk-3d.md`）。
- 约束：只用训练点/独立开发点，不碰最终测试点；不调目标带。

### 模块 8　局域化与规范优化
- 职责：MLWF（standard/log spread）、固定子空间或联合子空间；可选约束：Kramers/TRS（SOC 非磁）、选定中心、对称性适配（SAWF）。
- 现状：MLWF log/standard ✅；联合优化 ✅（小原胞 21/26 严格收敛）；TRS 约束 🟡（只做 Kramers 配对初值，离网 TRS 误差强 SOC 下 0.4 meV）；SAWF 🔴。
- 复用 *[待调研确认]*：Wannier90 SAWF / site-symmetry、Wannier.jl 的约束优化。

### 模块 9　自动质量评价、异常诊断及恢复
- 必检项（每个模型都出）：独立 k 点目标带 RMS / 最大误差；目标态保留度（冻结子空间投影 ≥ 1−ε）；目标窗内假带数（独立点，须为 0）；能隙/带宽误差；spread 与 H(R) 衰减；收敛状态；耗时、峰值内存；人工参数个数；输出格式自检（用 Wannier90 格式再读回插值一致）。
- 按需检查：SOC → 离网 TRS/Kramers 简并；磁性 → 自旋分辨能带；拓扑 → Wilson loop / Z₂ 与参考一致（WannierTools/Z2Pack，不自写）；物性 → 只在有位置/自旋算符时检查。
- 诊断→恢复表（初版）：假带 → 缩外窗或减 nw；目标态漏出 → 加 nw/放宽候选；离网误差大而训练点小 → 加密 k 网格；优化不收敛 → 换初值/放预算；S 非正定 → 报输入错误停止。每次恢复写进报告。
- 现状：RMS/最大误差/假带数/耗时/内存 🟡（`fewband_score.py`、`report.json`）；诊断→恢复 🔴。

### 模块 10　标准模型输出和下游计算
- 输出：`wannier90_hr.dat`（含 WS 简并权重）、`wannier90_tb.dat`、`_centres.xyz`、`_wsvec.dat`、`report.json`、`band.h5`（兼容 `dock compute eigen plot-band`）、HopTB。
- 位置算符：有 DeepH-dock `position_matrix.h5` 时由 AO 位置矩阵变换得到；否则用有限差分 Berry 联络（Marzari–Vanderbilt 近似），报告标注“近似，仅对 Wannier 中心/弱物性可用”。
- 下游：交给 WannierTools、WannierBerri、PythTB/HopTB，不自写物性代码；我们只保证格式兼容（用它们读回做回归）。
- 现状：`_hr.dat` ✅；`_tb.dat` 🟡（今天 `fewband.jl` 写出，未经 WannierBerri 读回验证）；WS 简并/MDRS 🔴（三维斜晶胞需要）；`_centres.xyz`、`band.h5` 🔴。

## 4. 自旋与对称性：分开处理，不统一约束

| 自旋类型 | 处理方式 | 约束 |
|---|---|---|
| 无自旋 | 单通道 | 实空间实数 H(R) 可选（有 TRS） |
| 共线磁性 | 上/下自旋两套独立无自旋问题（Wannier90 惯例），各自选 nw，共享 k 网格与缓存格式 | 不加 TRS；两通道目标空间可不同 |
| SOC 非磁 | 旋量单通道，nw 偶数，Kramers 成对冻结 | TRS（k↔−k）约束；建议后续上辛约束 |
| 非共线磁性 / SOC 磁性 | 旋量单通道 | **不能**加 TRS；只用磁空间群允许的对称性 |

空间对称性只作为可选约束（SAWF），默认关闭；拓扑性质只做检查，不在优化里强加。

## 5. 规模分层与后端选择（规则，非参数）

| 规模（N_ao） | 本征求解 | 重叠/投影 | 优化 | 典型 |
|---|---|---|---|---|
| ≲ 3×10³ | dense，全带 | 稠密可 | 全带或少带均可 | 小原胞、普通超胞 |
| 3×10³ – 3×10⁴ | shift_invert，近窗 O(10²) 条 | 稀疏 S·X | 少带 | TBG1084/3676、缺陷超胞 |
| ≳ 3×10⁴ | shift_invert 按 k 点多节点；petsc 备选；H 可由 DeepH 切块拼接 | 稀疏，缓存落盘 | 少带 | TBG11164 |

全带模型（nw ≈ N_ao 的目标轨道数）在 ≳ 3×10³ 时只作为可选项，不作默认。

## 6. 缓存格式（模块 2/4 与 5–9 的契约）

每个体系一个 `cache/`：`meta.json`（输入哈希、k 网格、能量请求、后端、版本）、逐 k 文件 `k{i}.h5`（E, C, S·C）、`overlap_b.h5`（M(k,b)）、`projection.h5`（A(k)）、`reference/`（独立验证点谱）。缓存键 = 输入哈希 + k 网格 + 能量请求；请求被已有缓存覆盖时直接复用。

## 7. 依赖与并行开发

```
1 ─► 2 ─► 3 ─► 4 ─► {5,6} ─► 8 ─► 9 ─► 10
           └──────────► 7 (控制器，依赖 2/4 缓存与 9 评分)
```
- 1、2、10 不依赖技术选型，Codex 现在就做（导师指令 §五）。
- 5、6、8 的“内核替换还是保留”等 `prior-art-and-reuse.md` 定。
- 9 的必检项与 1/2/10 同步做（没有质量报告就不算交付）。

## 8. 与旧成果的关系

L1–L7（论文原方案 → 联合子空间优化）、S2/J2（几何保真位置算符拟合）、CRAC（构型连续规范）、方案 A 短跑筛选都保留为**可调用模块**，不预设为默认。默认路径由回归测试矩阵（`roadmap.md` §3）在同口径下选出。

---

## 9. Gemini 独立复核意见（2026-12-08）

依据 `docs/research/prior-art-and-reuse.md` 源码级调研，对本文的模块划分、复用判断与自旋/对称性设计逐项复核如下。总体架构（10 模块分层、物理需求与数值参数分离、缓存解耦、能谱与物性边界）合理，以下 4 类具体问题建议修订：

### 9.1 模块划分与接口边界
1. **模块 1 必须补上“自旋态自动判别”**：本文 §3 标注“需先查 DeepH 如何存共线磁性”。源码核查 `DeepH-dock@60ad934`（OpenMX/ABACUS/FHI-aims 转换器）确认：**DeepH v1 没有单独 `collinear` 字段，`info.json` 仅存 `spinful: true`，共线磁性是把 $H_{\uparrow\uparrow}, H_{\downarrow\downarrow}$ 拼成 $2N\times 2N$ 块对角矩阵 `[[H_uu, 0], [0, H_dd]]`**。模块 1 需在读取 `spinful=true` 后自动检查：① 非对角自旋块 $\|H_{\uparrow\downarrow}\|_\infty$（为零且 $H_{\uparrow\uparrow}\neq H_{\downarrow\downarrow}$ → 共线磁性，拆成两套 $N\times N$ 矩阵）；② 实空间 TRS 残差 $\delta_{\text{TRS}}=\max_{\mathbf{R}}\|\sigma_y H^*(\mathbf{R})\sigma_y - H(\mathbf{R})\|_\infty$（小 → SOC 非磁；大 → 非共线/SOC 磁性）。同时提供 `--spin-mode` 显式覆盖，防止真实 DeepH 预测噪声导致误判。
2. **模块 6 与模块 8 需支持“两段式”和“联合式”两种契约**：数据流画成 `6 ─► 8` 串行，但联合子空间优化（L7）、`Wannier.jl` 的 `disentangle` 和 `Wannier90 v4` 库接口都是一次性输出最终规范矩阵。建议接口同时允许两段式（`6` 产 $U_{\text{opt}}$ → `8` 产 $U$）与联合式（直接产 $U_{\text{tot}}$），不要强行拆成不匹配的两次调用。
3. **模块 9 与模块 10 的闭环顺序**：模块 9 必检项含“Wannier90 格式读回插值一致”，实际执行顺序应明确为 `10 写出 → 9 读回自检 → 签发 report.json`。

### 9.2 复用判断修正（对照源码审计）
1. **`WannierIO.jl` 与 `Wannier.jl`（均 MIT）可直接接管多处模块**：AutoWannier 的 `Project.toml` 已依赖 `Wannier v0.3.6` / `WannierIO v0.1.0`。升级至 `Wannier v0.4.0` + `WannierIO v0.3.0` 后，可直接复用 `WignerSeitzRspace`/`MDRSRspace`（直接补齐模块 10 的 WS/MDRS 缺口，不必自写）、`KspaceStencil`（模块 4）、全套 `_hr.dat`/`_tb.dat`/`_wsvec.dat` 写出（模块 10）与 `max_localize`/`parallel_transport`（模块 5/8）。**避坑提示**：源码审出 `Wannier.jl v0.4.0` 的 `get_frozen_proj` 存在 `BitVector` 引用别名 bug（全 k 点被最后一点覆盖），`set_frozen_degen!` 未定义 `degen`，不可盲目调用其 PDWF 冻结函数。
2. **`Wannier90 v4.0.4` 已重许可为 LGPL-2.1**：其无状态 C/Fortran Library API (`src/wannier90.h`) 动态链接不传染 MIT 核心，建议明确列为模块 5/6/8 的一等外部后端（覆盖 SMV、原版 PDWF `dis_proj_min/max`、SAWF、SLWF）。
3. **模块 2 多节点求解优先直调 `PETSc/SLEPc`（BSD-2）而非绑定 `DeepH-dock`（GPL-3）**：`DeepH-dock` 为 GPL-3，但底层 `PETSc/SLEPc` 是 BSD-2，且原生包含移位求逆、SIPs 谱切片和 CISS 围道积分（可替代单独引入 FEAST）。建议阶段 2 直接通过 `petsc4py`/`slepc4py` 封装多节点后端，保持 MIT 许可干净。
4. **模块 6 原版 PDWF 不可调用 `aiida-wannier90-workflows`**：该库强绑定 QE + AiiDA 且为 **Non-Commercial 限制许可**。正确复用路径是：移植其 2023/2025 规则（AO 项目度 $p_{n\mathbf{k}}$、共线拆通道、非共线去 TRS、spread imbalance 诊断），底层解纠缠调用 `Wannier90 v4` 库。
5. **模块 8 增补轻量化移植项**：从 ASE (`ase/dft/wannier.py`) 移植 Spread-balanced 方差惩罚公式（~40 行）进 `spread_functional.jl`，用于抑制大 $n_w$ 或缺陷超胞中的个别离群弥散 WF。

### 9.3 自旋与对称性处理（§4 需补严 3 处）
1. **共线磁性不能各自独立定费米能 $E_F$**：上下自旋虽然拆成两套独立 Wannier 化，但**必须先按总电子数 $N_e = N_{e\uparrow}+N_{e\downarrow}$ 联合求得唯一公共 $E_F$**，否则相对 $E_F$ 的 `--target window:a,b` 在自旋劈裂金属（如 bcc Fe）中会错位。
2. **SOC 非磁的冻结窗与 TRS 封闭性**：在反演破缺体系（如单层 $\text{WSe}_2$）的一般 $k$ 点上，能带并非逐点二重简并；`nw` 为偶数在全 BZ 成立，但按能量窗冻结时需确保网格包含 $\mathbf{k}\leftrightarrow -\mathbf{k}$ 配对且对称选窗，才能维持整个子空间的 TRS 封闭性。同时，真实 DeepH 预测 $H_{\text{pred}}$ 可能存在 $10^{-4}\text{–}10^{-3}\text{ eV}$ 的数值 TRS 破缺，模块 1 须区分数值噪声与真实磁性破缺。
3. **非共线 / SOC 磁性**：明确默认关闭空间/磁对称性约束、**严禁开启 TRS/Kramers 约束**，且 `nw` 不要求为偶数。

### 9.4 缓存格式（§6）小修建议
- `meta.json` 建议增加 `spin_mode`、`orbital_order`（`atom_major` vs `spin_block`）与 `trs_residual` 字段，防止不同自旋分块序缓存误复用；`S·C` 落盘在小原胞全带下可设为按需开启（大体系稀疏路径必存）。
