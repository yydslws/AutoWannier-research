# 任务 ②（SOC 支持）算法与工程设计书

- **作者**：Advisor（代理 Lead 同步签发）
- **实现人**：Developer（在 ① `feat/cli-final-policy` 接口冻结并合入后，基于分支 `feat/soc-support` 开发）
- **审查人**：Reviewer + Advisor
- **适用范围**：非磁 SOC 体系（保持时间反演对称性 TRS）；磁性/自旋极化体系明确属本轮范围外。
- **验收标准（已锁定）**：
  1. `MoTe2_soc` 开发集全目标 RMS **≤ 0.15 meV**；
  2. 另补 **1 个强 SOC、有明显能带纠缠的二维材料**（推荐单层 **1T'-WTe2** 或 **Bi2Se3 五原子层 QL**，OpenMX 现场跑 SOC），开发集全目标 RMS **< 1.0 meV**；
  3. 全部 TRIM 点 Kramers 简并劈裂 **< 0.1 meV**（模型插值能带与输入 PAO 能带均检验）；
  4. 原有全部 Python/Julia 回归测试通过 + 新增 SOC 单元测试全过。

---

## 1. 现状代码审计与必须打通的 6 个阻塞点

已对 `tests/MoTe2_soc/preprocessed` 实测校验：
- `info.json`: `{"fermi_level": -4.110486376960414, "isspinful": true}`
- `element.dat`: `[42, 52, 52]`（1 Mo + 2 Te），`orbital_types.dat`: 每原子 `0 0 0 1 1 2 2`（19 条空间轨道）
- `hamiltonians_pred.h5`: 每块 `(38, 38) complex128`（`max_imag = 0.0417`，复矩阵！）；`overlaps.h5`: 每块 `(19, 19) float64`
- 排列约定：**per-atom `[up, down]` 块排列**（每原子前 19 行/列为 $\uparrow$，后 19 行/列为 $\downarrow$）
- 实测 `MoTe2_soc` 本征值：$\Gamma, M_1, M_2, M_3$ 全部 114 条能带 Kramers 简并差 `0.000000 meV`；$E(\mathbf{k}) = E(-\mathbf{k})$ 差 `0.000000 meV`；`Mo:d,Te:s,Te:p` 对应 `offset = 28, count = 26`，最高目标带平均 Löwdin 投影度 `0.713`（$\gg 0.25$），对内最大 SOC 劈裂 `412.67 meV`。
- **关键坑点**：仓库里 `tests/MoTe2`（非 SOC）的 Mo 基组为 14 条空间轨道，与 `tests/MoTe2_soc`（19 条）不同！因此 ② **绝不能依赖外部匹配的旧非 SOC `W_AO.h5` 文件**，必须能够在纯 spinful 输入上独立运行。

现有代码需改造的 6 处确切位置：
1. `workflow/prepare.py` L323：`if ao.spinful: raise ValueError(...)` —— 放开限制，改造 `column_pool`、容量步长与偶数冻结容量检查。
2. `workflow/targets.py`：`orbital_indices(...)` —— 增加 `spinful=False` 参数，当 `spinful=True` 时按 per-atom `[up, down]` 规则同时返回每个目标轨道的自旋上与自旋下索引（总目标数自动为偶数 $2N_{\text{spatial}}$）。
3. `workflow/solver.jl` L8–16：硬编码 `spinful=false` 且未对 `S_R` 做 `block_diag(S_ij, S_ij)` 扩倍、未将 `counts` 乘 2 —— 按 `sparse_calc_scdm_frozen_band.jl` 的逻辑修复 `spinful` 读取、`counts`、`orbital_positions` 与 `S_R` 块对角装配，全程保持 `ComplexF64`。
4. `jobs/job_scdm_entanglement.jl` L233：`spinful && error(...)` —— 放开限制，并在 `run(...)` 中接入旋量 SCDM 构造、偶数防切裂冻结窗与 Kramers 劈裂审计。
5. `scdm_entanglement.jl`：`construct(...)` 与 `select_columns(...)` —— 新增旋量成对选列（`paired_qr` 与 `spin_avg_lift` 两种模式）及简并保护冻结（接入 `spinor_rules.jl`）。
6. `workflow/selection.py`：`capacity(...)` 与 `EXTRAS` —— SOC 下 `EXTRAS_SOC = (0, 2, 4, 8, 12)`（全偶数），且 `capacity(...)` 与 `scdm_entanglement.frozen_indices(...)` 保持完全一致的简并保护与偶数约束。

---

## 2. 核心数学规约与防踩坑设计

### 2.1 旋量 Löwdin 投影度（保持 `0.25` 阈值同量纲）

设 $S(\mathbf{k}) = \bigoplus_{a} (S_{\text{orb}}(\mathbf{k}) \otimes I_2)$ 为全空间正定厄米交叠矩阵（在 per-atom `[up, down]` 排列下等价于块对角 $S_{\text{orb}}$ 重复两次），本征态满足 $H(\mathbf{k}) C(\mathbf{k}) = S(\mathbf{k}) C(\mathbf{k}) E(\mathbf{k})$ 与 $C(\mathbf{k})^\dagger S(\mathbf{k}) C(\mathbf{k}) = I$。

对于给定目标空间轨道集合 $\mathcal{A}$，按 per-atom `[up, down]` 展开为旋量索引集 $\mathcal{A}_{\text{spin}} = \{(\alpha, \uparrow), (\alpha, \downarrow) \mid \alpha \in \mathcal{A}\}$。第 $n$ 条能带在 $\mathbf{k}$ 点的旋量 Löwdin 投影度定义为：
$$p_{n\mathbf{k}} = \sum_{\mu \in \mathcal{A}_{\text{spin}}} \left| \left(S(\mathbf{k})^{1/2} C(\mathbf{k})\right)_{\mu, n} \right|^2 \in [0, 1]$$
- **自洽性验证**：当无 SOC 时，每条空间带简并为 2 条旋量带，$p_{n\mathbf{k}}$ 精确等于无 SOC 投影度（同样落在 $[0, 1]$），因此容量扫描阈值 `< 0.25` 无需更改。
- **最高目标带判定**：取目标区间 $[o, o+N-1]$ 中最后一对（第 $o+N-2$ 与 $o+N-1$ 条，或在 SOC 劈裂下直接取最高条 $o+N-1$，二者在 `MoTe2_soc` 上实测为 `0.712` 与 `0.713`）在训练网格上的等权均值，统一取最高两条均值 $\frac{1}{2}(\bar{p}_{o+N-2} + \bar{p}_{o+N-1})$ 以保持对 Kramers 对的对称性。
- **`column_pool` 排芯规则**：按空间径向壳层成对处理（将同一 `(Z, l, radial)` 壳层的 $\uparrow$ 与 $\downarrow$ 索引合并为一个原子壳层组），当该壳层组在排芯区 `[:offset]` 的权重占比 $> 0.5$ 时成对移除，严格保证 `column_pool` 中每个保留空间轨道的 $\uparrow/\downarrow$ 成对存在、长度为偶数。

### 2.2 偶数 WF 数与 Kramers 成对 SCDM 构造

**规则 A（强制偶数维度）**：
- 非磁 SOC 下，目标带数 $N$ 必为偶数；候选额外 WF 数为 `EXTRAS_SOC = (0, 2, 4, 8, 12)`，保证 $n_w = N + \text{extra}$ 恒为偶数，记 $n_{\text{pair}} = n_w / 2$。

**规则 B（旋量成对选列，避免普通列主元 QR 破坏 TRS）**：
在 `scdm_entanglement.jl` 中支持两种确定性成对选列模式（均在 Löwdin 加权矩阵 $X(\mathbf{k}) = \mathrm{diag}(w(E(\mathbf{k}))) C(\mathbf{k})^\dagger S(\mathbf{k})^{1/2} \in \mathbb{C}^{n_b \times 2 N_{\text{orb}}}$ 上操作）：

1. **`soc_scdm_mode = "paired_qr"`（默认主模式，纯旋量无需外部文件）**：
   - 将 `column_pool` 按同一空间轨道的 $(\alpha\uparrow, \alpha\downarrow)$ 打包成 $M_{\text{pool}} = |\text{pool}|/2$ 个 2 列块 $B_j(\mathbf{k}) \in \mathbb{C}^{n_b \times 2}$。
   - **块列主元 QR（Block-2 Pivoted QR）**：在锚点 $\mathbf{k}_a$ 上做 $n_{\text{pair}}$ 步块 Householder / 块 Gram-Schmidt 主元消元：每一步选择剩余块中 Frobenius 范数 $\|B_j\|_F^2$（即两自旋分量投影和）最大的空间轨道 $j^*$，**同时选入 $(\alpha_{j^*}\uparrow, \alpha_{j^*}\downarrow)$ 两列**，并对这两列做正交化后更新剩余列。
   - 锚点选择（`scdm_anchor = "optimal"`）：对所有候选锚点 $\mathbf{k}_a$ 得到的成对列集合 $C_a$（长度 $2 n_{\text{pair}} = n_w$），按全训练网格最小 Gram 本征值 $\min_{\mathbf{k}} \lambda_{\min}(X(\mathbf{k})[:, C_a]^\dagger X(\mathbf{k})[:, C_a])$ 选最优锚点；随后在每个 $\mathbf{k}$ 点对 $X(\mathbf{k})[:, C_{\text{best}}]$ 做极分解 $U_0(\mathbf{k}) = P_{\text{polar}}(X(\mathbf{k})[:, C_{\text{best}}])$。
   - **物理保证**：由于 $(\alpha\uparrow, \alpha\downarrow)$ 在时间反演 $\mathcal{T} = i\sigma_y \mathcal{K}$ 下互为伙伴，选列集合在 $\mathcal{T}$ 下严格封闭；且在 TRIM 点处只要权重 $w(E)$ 对 Kramers 对相等，得到的初猜子空间严格保持 TRS。

2. **`soc_scdm_mode = "spin_avg_lift"`（对照/兜底模式，从输入 $H_R$ 内生构造）**：
   - 直接从 spinful `H_R` 的每个原子对块提取自旋平均实/复空间块 $H_{\text{avg}} = \frac{1}{2}(H_{\uparrow\uparrow} + H_{\downarrow\downarrow})$，配合原始 `S_R` 求得无 SOC 本征态并运行标准无 SOC SCDM 选出 $n_{\text{pair}}$ 个空间锚点轨道；再成对展开为 $2 n_{\text{pair}}$ 个旋量列，或经 `spinor_rules.spin_double` + `lifted_gauge` 映射到旋量本征态空间。
   - 优点：天然继承无 SOC 下的最优化学轨道直觉；缺点：在 SOC 导致的强能带反转（如 1T'-WTe2、Bi2Se3）处可能不如 `paired_qr` 贴合实际旋量态。设计中保留为可切换对照模式。

### 2.3 不切开 Kramers / 近简并对的偶数冻结窗

现有 `workflow/selection.py` 的 `capacity()` 仅按标量能量阈值 `E <= Ef + upper` 截断，容易在能量差 `< 5 meV` 的 Kramers 简并对或微劈裂对中间切开，破坏 TRS！

**冻结窗保护规约（Python `capacity()` 与 Julia `scdm_entanglement.frozen_indices()` 必须逐位一致）**：
1. 对每个 $\mathbf{k}$ 点的能级 $E(\mathbf{k})$，先用 `spinor_rules.degeneracy_groups(E[:, k]; tolerance = soc_degeneracy_tol_eV)`（默认 `5 meV = 0.005 eV`）将相邻能距 `< 5 meV` 的能带聚为不可分割的简并团（multiplet）。
2. 对给定窗口 `[lower, ef + upper]`：
   - 初始选中所有满足 `lower <= e <= ef + upper` 的能带；
   - **不切开简并团规则**：若任一简并团被上界切开（部分在窗内、部分在窗外），将**整个简并团移出冻结窗**（与 `spinor_rules.protect_frozen!` 一致）；若被下界切开（仅可能出现在无下带隙的投影目标），则将下界下扩以完整包含或整团排除（遵循 `lower = L - 0.1 eV` 保障目标底全冻）。
   - **强制偶数冻结数规则**：在 TRIM 点及一般 $\mathbf{k}$ 点，若整团保护后某 $\mathbf{k}$ 点冻结态数 $n_f(\mathbf{k})$ 为**奇数**，则将窗内最高能量的一条单态（及其若存在的近邻简并团）退至未冻结区，使 $n_f(\mathbf{k})$ 严格为**偶数**且 $\le n_w$。
3. **容量回退**：上界 `upper` 仍按 `3.6, 3.4, ..., step = -0.2 eV` 递减，直到所有训练 $\mathbf{k}$ 点在经过上述简并团+偶数规则后均满足 $n_f(\mathbf{k}) \le n_w$。
4. **验证**：在 `disentangle-report.json` 中强制写入 `frozen_counts_all_even: true`，若任何 $\mathbf{k}$ 点为奇数直接报错失败。

### 2.4 MLWF 阶段的时间反演对称性保护与随机初始化

- **复数与 TRS 风险**：在 `job_scdm_entanglement.jl` 中，目前随机初始化用 `svd(randn(ComplexF64, nw, nw))` 生成全局随机酉矩阵 $R \in U(n_w)$。对于非磁 SOC，若 $U_0(\mathbf{k})$ 保持 Kramers 成对，任意全局固定矩阵 $R$ 乘在右侧不改变子空间 $P(\mathbf{k})$ 且保持 $H_W(\mathbf{k})$ 本征值不变；但为了使 MLWF 迭代收敛到 Kramers 成对的 Wannier 函数并避免数值噪声在 TRIM 点诱发虚假劈裂：
  1. 在 `spinful = true` 时，4 个随机种子生成的全局初猜矩阵采用**辛酉矩阵（Symplectic / Time-Reversal-Symmetric Unitary）**：随机生成 $n_{\text{pair}} \times n_{\text{pair}}$ 复矩阵并构造满足 $J R^* J^{-1} = R$（四元数/辛群 $\mathrm{Sp}(n_{\text{pair}})$）的 $2 n_{\text{pair}} \times 2 n_{\text{pair}}$ 酉初猜，或至少保留第 1 个种子为无随机旋转的 `paired_qr` 确定性初猜（对比验证 TRS 保持）。
  2. **Kramers 劈裂在线审计**：求解完成后，在 `H_k_wann.h5` 傅里叶插值得到的模型上，计算所有 TRIM 点（2D：$\Gamma(0,0,0), M_1(0.5,0,0), M_2(0,0.5,0), M_3(0.5,0.5,0)$；3D：8 个 TRIM 点）上全部 $N$ 条目标带的成对劈裂：
     $$\Delta_{\text{Kramers}} = \max_{\mathbf{k} \in \text{TRIM}} \max_{m = 1, \dots, N/2} \left| E^{\text{Wann}}_{2m}(\mathbf{k}) - E^{\text{Wann}}_{2m-1}(\mathbf{k}) \right|$$
     以及一般开发 $\mathbf{k}$ 点对 $(\mathbf{k}, -\mathbf{k})$ 的时间反演对称差 $\max_{\mathbf{k}} \|E^{\text{Wann}}(\mathbf{k}) - E^{\text{Wann}}(-\mathbf{k})\|_\infty$。验收红线：$\Delta_{\text{Kramers}} < 0.1\text{ meV}$。

### 2.5 复数 $H(\mathbf{R})$ 全链路核查清单

Developer 在实现 ② 时须逐一检查并添加单测覆盖：
- `workflow/solver.jl`：`H` 使用 `ComplexF64`，`S` 块对角扩倍后 `ComplexF64`；
- `tools/evaluation.py`：`AO` 与 `Model` 全程 `complex`（已核实 `read_complex` 支持 `r`/`i` 复合 dtype 及 `complex128`）；
- `tools/ao_bloch_seed.py`：`W_AO` 读写及傅里叶变换全程复数，且注意 `source_mesh` 与 `target_mesh` 的 spinful 维度 `2 N_orb` 一致；
- `wannier_interp.py` 与 `scdm2hoptb/ft_transform.jl`：检查无隐含 `real(...)` 截断实空间 $H(\mathbf{R})$ 虚部！

---

## 3. 第二个强 SOC 纠缠二维材料推荐与实验流程

- **首选推荐**：**单层 1T'-WTe2**（或 **单层/1-QL Bi2Se3**）：
  - **推荐 1T'-WTe2 的理由**：W ($Z=74$) 与 Te ($Z=52$) 均为重元素、强 SOC（$\sim 0.3\text{–}0.5\text{ eV}$），存在著名的 W-$d$ / Te-$p$ 拓扑能带反转与强纠缠，且为二维单层（6 原子/胞，2 W + 4 Te，计算量适中），`w003` 的 `DFT_DATA19` 已确认具备 W/Te PAO 与 VPS。
  - **备选推荐 1-QL Bi2Se3**：5 原子/胞（2 Bi + 3 Se），$p$-轨道拓扑反转、典型强 SOC 纠缠，`DFT_DATA19` 已确认含 `Bi8.0/10.0.pao` 与 `Se7.0/8.0.pao`（极易收敛、OpenMX 耗时短，若 1T'-WTe2 的 DFT 排队或收敛偏慢可立即切 1-QL Bi2Se3）。
- **验证流水线**：
  1. 先在仓库现成的 `tests/MoTe2_soc/preprocessed` 上跑通 `select --capacity-policy final`（`24×24×1`，224 个新种子离网格开发点），检查开发全目标 RMS `≤ 0.15 meV` 且 TRIM Kramers 劈裂 `< 0.1 meV`。
  2. 在 `w003` 上用 OpenMX (`scf.SpinPolarization NC` + `scf.SpinOrbit.Switch on`) 计算第 2 个强 SOC 纠缠二维材料并预处理为 DeepH 格式，存入 `campaign-20261128/task2-soc/dft/<mat>/preprocessed`，跑 `select --capacity-policy final`，验证开发全目标 RMS `< 1.0 meV` 且 TRIM Kramers 劈裂 `< 0.1 meV`。
  3. 补充 Julia 单元测试 `tests/release/soc_scdm.jl`（验证块列主元成对选列、偶数冻结窗不切简并对、复数 $H(\mathbf{R})$ 保虚部、TRIM 点 Kramers 劈裂 `< 1e-6 eV`）。

> **TRS 约束范围修正（2026-11-29 审计）**：SOC 分支在随机初猜阶段采用辛酉矩阵 $R \in \mathrm{Sp}(n_w/2)$，但随后的 MLWF 迭代仍在普通幺正流形 $U(n_w)$ 上进行（非辛流形约束）。因此不能仅凭成对初猜声称全流程严格保持 TRS；实测显示强 SOC 体系 `1-QL Bi2Se3` 即使在网内 TRIM 点 Kramers 劈裂仅 $7.33\times 10^{-8}\,\mathrm{meV}$，离网格 $(k,-k)$ 插值仍可出现 $0.44\,\mathrm{meV}$（最优种子）至 $43.6\,\mathrm{meV}$（劣局部极小）的 TRS 破缺。现已在 `disentangle-report.json`、`workflow/run.py` 与 `tools/final/evaluate.py` 中强制显式记录 `trs_optimization_constrained: false` 及离网格 $(k,-k)$ 最大本征值差 `trs_k_minus_k_offgrid_max_diff_meV`。
