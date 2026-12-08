# DeepH 大体系少带 Wannier 化：主线实验计划（12-07，Claude 起草，导师 18:20 批准，两项拍板均选 A）

依据：导师 12-07 17:45 认可的重定目标（继承 XRJ 论文，服务徐勇组 DeepH 工作流）。
取代 `goal-gap-1206.md` 里的“方案 L / M0–M2”排法；goal-gap 的稀疏移位求逆路线和已有代码全部沿用。

## 0. 目标与不做的事

- 做：从 DeepH v0/v1 稀疏非正交 H(R)、S(R) 出发，对上万原子体系自动造少带 Wannier 模型，标准格式输出，能被 DeepH 用户直接调用。
- 暂缓：Meta-learning、S2 几何保真压缩、小原胞精度竞赛。已有算法（SCDM-M/erfc、SMV、PDWF、Grassmann×Unitary 联合优化、S2）都留作可调用模块。
- 三个量分开：**目标带**（要准的低能带，冻结）、**外窗候选态**（帮助解纠缠，数十条）、**Wannier 个数 nw**（目标带 + 辅助局域化自由度）。少带模型不再要求复现 Ef±2 eV 内所有态。
- 数据口径：TBG76 13.2°、TBG148 9.4°、TBG1084 3.48°、TBG3676 1.89°、TBG11164 1.08°（魔角）。前四个没有孤立平带，只做数值正确性和标度测试；**少带平带模型的物理检验只在 TBG11164 上做**，不要求小体系用同样的 nw 达到同样精度。

## 1. 评价体系（替代“全部目标带 RMS + Ef±2 eV RMS”，需导师同意后改 workflow）

| 维度 | 指标 |
|---|---|
| 物理精度 | 独立 k 点上目标带 RMS、最大误差；魔角体系另报平带带宽误差、平带–远带能隙误差 |
| 误差归因 | ΔE_DeepH = E_DeepH − E_DFT（有 DFT 的体系）与 ΔE_Wannier = E_Wannier − E_DeepH 分开报；本项目只对后者负责 |
| 降维 | N_ao → 候选态数 → nw（例：145132 → 48 → 8） |
| 效率 | 端到端耗时、各阶段耗时（DeepH 推理 / 稀疏本征 / 重叠 / 解纠缠+优化 / 参考谱）、峰值内存 |
| 自动化 | 需人工指定的参数个数 |
| 可靠性 | 成功率、目标态保留度（冻结子空间投影 ≥ 1−ε）、**目标窗/能隙内多余假带数（独立 k 点，须为 0）**、失败时给出原因 |
| 可用性 | DeepH 输入 → `_hr.dat`/`_tb.dat`/HopTB → 能带/DOS 是否跑通 |

小原胞全带模型（26 个二维材料那条线）仍保留旧口径，便于和历史结果比。

## 2. 实验（按顺序；每项写清解决什么问题）

### E0 工程前提：共享缓存 + 去稠密化（Codex，约 1 天）
- 问题：计算成本。TBG1084 4.2 h 里 3.8 h 耗在参考谱；每换一次窗/nw/初值都重算本征态。
- 做法：每个体系只算一次训练网格的 E(k)、C(k)、S·C、M(k,b) 和独立点参考谱（**只算目标带 + 少量余量**，不再覆盖 Ef±2 eV），落盘；窗、nw、初值、优化器的枚举全部读缓存。去掉 `Matrix(S_k)`、稠密相位阵等 6 处稠密化（清单见 goal-gap §调研 2），SCDM 改用 SCDM-M（Y=S·C，无 S^{1/2}）。
- 验收：TBG1084 上一次枚举（12 档 nw）在缓存命中后 < 15 min；结果与现有流程逐位一致或差 < 0.01 meV。

### A 小体系算法闭环（TBG76、TBG148；有 OpenMX DFT）
- A1 稀疏 vs 稠密一致性：同一目标空间、同一候选谱，稀疏链路和稠密链路的模型差应在数值噪声级（< 0.01 meV）。解决：稀疏实现是否正确。
- A2 固定候选谱比较初值与优化：SCDM-M / SMV / PDWF / 联合优化（含 L7）组合，报精度–耗时曲线和多种子成功率，定默认流程。解决：最省时的可靠求解器。
- A3 误差归因：TBG76/148 用 DeepH 预测 H 重做一遍，分开报 ΔE_DeepH 和 ΔE_Wannier。解决：DeepH 误差不能算到 Wannier 头上。

### B 千原子 DeepH 少带模型（TBG1084、TBG3676）
- B1 TBG1084 误差来源：**12-07 18:15 收尾，不再调参**（TBG1084 无孤立平带，±0.5 eV 目标窗是旧定义，不属新目标）。保留三条通用结论并入 E0/A2/C1：① 联合优化在通用路径上未收敛（近邻罚项 0.5、目标上升早停、300 步上限），E0 把 p_z 三处修复改成默认并在 A2 验证；② k 网格 3×3→4×4 误差 13.4→5.5 meV，C1 要报网格收敛；③ 外窗保留带数要明显多于 nw（外窗 ±1.5 eV、81 条带时 nw 32 为 8.4 meV，32 条带时为 39.4）。TBG1084 只留作 B3 标度点。 **12-07 19:40 B1 补测（Gemini 复核）**：同 6 个开发点、nw 23，网格 3/4/6 离网 RMS 19.4/5.5/3.9 meV（训练点均 1e-12，只说明冻结约束生效）；单加密网格不优化无用（SCDM 初值 4×4/6×6 仍 22.8/23.0），收益来自优化后 H(R) 拖尾变短；近邻罚项权重随 N_k² 加重（4×4 占目标 16%，6×6 24%），6×6 欠收敛（梯度是 4×4 的 14 倍），网格与优化两因素待 E0 上 prox=0 + 严格收敛分清。外窗 ±1.5 eV + nw 32（4×4）7.0 meV 反而更差：spread 更小，但 Ef±0.5 eV 内多出 9–13 条假带、填掉费米面能隙 → 评价加“假带数”。3×3 三次重复 13.4/16.7/19.4 meV 都是目标上升早停的半途快照，不可作基线。
- B2 TBG3676（18 Å 缓冲拼接 H，已验证收敛）：按 B1 的最佳配置造少带模型，目标带 = 费米能附近最近的若干条（由谱自动定），报全部指标。解决：真实 DeepH 千原子输入的完整实例。
- B3 标度：TBG76→148→1084→3676→11164 各阶段耗时与峰值内存随 N_ao 的曲线。解决：链路能否推到万原子。

### C 万原子标志案例（TBG11164，DeepH 拼接今晚约 20:15–20:45 完成）
- C0 谱检查（便宜，先做）：Γ_M、K_M、M_M 三点各求 Ef 附近约 60 条带，看 4 条平带（无自旋）的带宽、是否与远带有能隙。解决：目标带该怎么定。注意：现在用的是**刚性结构**，文献普遍认为平带–远带能隙主要来自晶格弛豫，刚性结构下平带可能与远带相连（待 Gemini 核实）。
- C1 少带模型：冻结平带，外窗纳入相邻远带（数十条），nw 在 {8, 10, 12, 16} 上用缓存枚举，按“目标带精度 + 局域性（spread）+ 对称性”自动选；8 不够就报 12。可选开关：按 AA/AB/DW 区域放初始投影中心（对应 Carr 8 带 / Po 10 带的 Wyckoff 位置）。报：平带 RMS/最大误差、带宽与能隙误差、各阶段耗时、峰值内存、145132→nw 降维比。
- 解决：DeepH → 万原子低能 Wannier 模型的完整闭环。

- **C0 结果（12-08 07:27 完成，`diagA-1207/c0-ooc/summary.json`，14:00 核实）**：刚性 TBG11164，Γ/K/M 三点 60 条带；4 条平带各宽 17.8–18.0 meV（三点估计，是下界），合计 35.9 meV；下方间隙 0.009 meV（与远带基本相连），上方 4.6 meV。符合“刚性结构无隔离平带”的文献预期 → C1 走“冻结平带 + 外窗纳入相连远带”解纠缠；弛豫结构待导师定。

### D 软件接口（与 C 并行；12-07 导师定由本组按开源 DeepH-dock 自行对接，Gemini 已核源码 v0.9.12）
- **D1 第一版（基础物性）**：独立 CLI `autowannier <deeph_dir> -o <out_dir>`（支持 `wannier.toml`），吃 DeepH 目录自动完成稀疏求解、选窗、选维、解纠缠、优化与诊断，输出 `wannier90_hr.dat`、`_tb.dat`、HopTB、`report.json`（误差/假带数/降维比/耗时/峰值内存/失败原因）及可选 `band.h5`（兼容 `dock compute eigen plot-band`）。`write_wannier_hr` 已有，需补 `_tb.dat`、报告和 CLI。
- **D2 第二版（量子几何，后做）**：HopTB 导出目前把位置矩阵与 Wannier 中心置零（`scdm2hoptb/create_tbmodel_from_scdm.jl:68,81`），能带/DOS 可用而 Berry 曲率/光学不可信；DeepH-dock 已可通过 HPRO 生成标准 `position_matrix.h5`（`entries` 形状 `(3, M)`，Å），D2 可直接读入补齐位置算符并结合 S2 验证。
- **DeepH-dock 数据格式核对（v1 vs `workflow/solver_inputs.jl`、`deeph_v1.jl`）**：
  - 无自旋 v1 主体一致：`POSCAR` + `info.json` + `overlap.h5` + `hamiltonian.h5`（推理产物为 `hamiltonian_pred.h5`），HDF5 四键（`atom_pairs`、`chunk_boundaries`、`chunk_shapes`、`entries`）与行优先展平完全对齐。
  - 五处差异待补：① `info.json["split_hkb"]=true` 时 $H=I_2\otimes H_0+H_{\mathrm{KB}}$ 分存 `hamiltonian.h5` 与 `hkb.h5`，`deeph_v1.jl` 未支持；② spinful `overlap.h5` 在 dock 兼容标量与 $2n_i\times 2n_j$ 展开两种（`dock compute overlap -s` 写展开格式），`deeph_v1.jl` 写死标量块会报错；③ spinful 全局基序 dock 为自旋分块 `[all_up; all_dn]`，我们为原子分块 `[a1_u, a1_d, ...]`（算本征值等价，交换波函数/位置算符需置换）；④ `deeph_v1.jl` 未返回 `fermi_energy_eV` 与 `orthogonal_basis`，`solver_inputs.jl` 的 v0 写死 `hamiltonians_pred.h5` 不回退 `hamiltonians.h5`；⑤ v0（OpenMX 球谐序）→v1（Wiki 序）由 `dock convert deeph upgrade` 转换，硬编码轨道下标在两者间不同。
- **CLI 注册与插件机制**：`deepx_dock/_cli/__init__.py` 只扫描包内 `{analyze,compute,convert,design}/**/*_cli.py` 用 `@register` 挂到 Click，**尚无外部插件 / `entry_points` 机制**（仅列在 `design/architecture.md` 远期计划）。要挂 `dock compute wannier` 必须改 dock 源码（自有 fork 或上游 PR）。
- **已有功能盘点（可复用 vs 空白）**：
  - 已有：`compute eigen` 的 `calc-band`/`plot-band`/`calc-dos`/`find-fermi`（`HamiltonianObj` 存稠密 `(NR,Nb,Nb)`，即使 `--sparse-calc` 也扛不住万原子）、`calc-band-petsc`/`calc-dos-petsc`（真稀疏 CSR + MPI PETSc/SLEPc 移位求逆，支持 `bands_only=False` 取分布式本征矢，可作万原子多节点参考谱/备选后端）、`convert deeph upgrade`、`compute overlap`（含 `position_matrix.h5`）。
  - 空白：**零 Wannier 化功能**，无 `_hr.dat`/`_tb.dat`/HopTB 导出，`convert/wanniertools/_cli.py` 是打印 `"Not implemented"` 的空壳；我们的少带 Wannier 化与 dock 零重复、直接补齐下游。
- **GPL v3 约束**：AutoWannier 现为 MIT，DeepH-dock 为 `GPL-3.0-or-later`。代码合入 dock 或在同进程 `import deepx_dock` 分发插件会触发 GPL 传染（整体分发需按 GPL-3.0 开源）；独立工具仅通过磁盘数据格式或子进程 CLI 交互不触发传染，核心可保持 MIT。
- **建议做法（两层解耦）**：核心做成独立 MIT 工具 `autowannier`（直接读写 DeepH v1/v0 目录）；若需 `dock compute wannier <dir>` 入口，则在自有 fork（或上游 PR）放极薄 `deepx_dock/compute/wannier/_cli.py` 以 `subprocess` 调用核心。主要参数：`--h-file`（默认自动选 `hamiltonian_pred.h5` > `hamiltonian.h5`）、`--target-window`/`--target-bands`（相对 `fermi_energy_eV`）、`--outer-window`/`--n-candidates`、`--nw`（单值或列表如 `8,10,12,16`）、`--kmesh`、`--solver {julia-ooc,petsc}`、`--cache-dir`、`--format {hr,tb,hoptb,all}`、`--config wannier.toml`。

### E 通用性（C、D 完成后）
MoS₂ 缺陷超胞、其他莫尔体系，再到 SOC、三维。

## 版本交付（12-08 00:20 导师定三版；每版都要“有精度、有效率、综合现有全部方法”；12-08 00:30 导师批准：验收线按草稿，先做 E0 → V1（约 12-11），V2 并行（约 12-14–16））

总原则：不押单一算法。每版都把已有方法做成**候选组合**，在缓存（E0）上用短跑筛选 + 独立检验 k 点自动选优；因为最好的单一方法本身在候选里，精度不会比它差，代价靠缓存和短跑压住。报告里写清每个结果是哪个组合选出来的。

| 版本 | 范围 | 综合哪些已有方法 | 精度验收 | 效率验收 |
|---|---|---|---|---|
| V1 基础后处理（近期优先） | 真实 DeepH 预测目录，二维非磁小原胞 | 初值 SCDM-erfc/SCDM-M、SMV、PDWF、原子投影；自动选窗选维（5 档）；Grassmann×Unitary 联合优化；平台早停；方案 A 短跑筛选（50 步留 2、100 步留 1） | 26 个二维材料：目标带 RMS 中位 ≤ 0.05 meV、≥ 24/26 < 1 meV（现状 0.043 / 24）；每个材料不劣于候选里最好单一方法的 max(1.2×, +0.1 meV)；独立点假带数 0；ΔE_DeepH 与 ΔE_Wannier 分开报；18 材料前瞻集只测一次 | 单材料总耗时 ≤ 1.6× 一次完整优化、≤ 0.4× 5 档全枚举（方案 A 实测 0.33–0.49×）；单节点；一条命令出 `_hr.dat`/`_tb.dat`/能带/报告 |
| V2 大体系少带（核心科研） | 千–万原子，TBG1084/3676/11164 | 稀疏移位求逆（Pardiso 磁盘分解）、18 Å 切块拼接、E0 缓存 + 去稠密化、SCDM-M、p_z 三处修复、nw 缓存枚举、AA/AB/DW 区域初值、按 k 点多节点并行；PETSc 多节点求解器作备选 | 稀疏 vs 稠密 < 0.01 meV（A1）；TBG11164 平带 RMS ≤ 平带带宽的 10%，平带–远带能隙误差 ≤ 10%，报最大误差；独立点假带数 0；k 网格收敛要报 | TBG1084 缓存后一次枚举 < 15 min；TBG11164 端到端 ≤ 24 h（≤ 16 节点并行），单节点峰值内存 ≤ 80 GB；报 B3 标度曲线 |
| V3 完整物理（长期） | SOC、磁性、三维、位置算符/Berry/光学、批量构型 | S2/J2 位置算符拟合（已测 Ω_occ、\|v_cv\|² 误差 0.0x–0.4%，单带 Ω 2.5–8%）；dock `position_matrix.h5`；`split_hkb`/自旋格式；三维 16³ 网格 + WS 折回；批量构型用相邻构型热启动 + 规范对齐 | 光学 \|v_cv\|² ≤ 1%、单带 Ω ≤ 10%（对稠密参考）；SOC/磁性能带同 V1 口径；三维 W/InPd/AsB 不劣于现有最好值；批量构型间规范连续（相邻构型 H(R) 差平滑） | 批量构型除第一个外每个 ≤ 0.3× 首个耗时 |

V1 拆两层验收（12-08 00:35，Codex 核实：26 个中 21 个的 `hamiltonians_pred.h5` 与 DFT `hamiltonians.h5` 逐字节相同，GaS/MoS₂/MoTe₂/SnSe₂/ZrS₂ 来源待查；已有碳权重不覆盖这 26 个）：
- **V1a DFT 插值基线**（现在就跑）：输入 DFT H(R)，验收上表精度/效率线，只衡量 Wannier 化本身（ΔE_Wannier）。现状 0.043 meV 属于这一层。
- **V1b 真实 DeepH 预测验收**（输入依赖：匹配这些材料的 DeepH 权重或推理产物）：同一套指标，另报 ΔE_DeepH 和总误差；材料清单以有权重的为准。依赖未到位前不出 V1b 结论。12-08 00:45 导师定：暂无 DeepH 模型，V1 先用同格式 DFT 数据验收（即 V1a），V1b 等有模型再做。

依赖：V1、V2 共用 E0（缓存 + 候选组合框架），E0 先做；V2 的 C0/C1 作业照常并行。V1 缺“二维材料真实 DeepH 预测目录”，需核实现有 26 个材料的 `hamiltonians_pred.h5` 是否真为 DeepH 推理产物。

## 3. 排期（粗估）

| 时间 | 内容 |
|---|---|
| 12-07 晚 | E0 开工（缓存 + 优化器修复默认化）；TBG11164 拼接完成后跑 C0 |
| 12-08 | E0 去稠密化收尾；A1 |
| 12-09 | A2、A3；B2 |
| 12-10 起 | C1、B3、D1 |
