# 路线图与验收（项目总纲之二）

2026-12-08 Claude 起草，依据导师 12-08 指令。架构见 `architecture.md`，现状见 `capability-matrix.md`。
**进度指标 = 消除了哪个实际计算障碍、交付了什么能用的东西**；不以实验数、代码行数、RMS 小数位为指标。

## 1. 旧课题的处理

- 旧课题卡（`restart*`、`entangled-auto*`、`large-system-*`、`bulk-3d`、`goal-gap-1206*`、`novelty-survey`、`deeph-fewband`）移入 `docs/projects/archive/`，只作历史证据，不再驱动开发。
- 继续执行的部分已并入本路线：大体系缓存与 TBG1084/11164（原 deeph-fewband E0/B/C）→ 阶段 1；DeepH v1 格式差异与 GPL 解耦方案（原 deeph-fewband §D）→ 阶段 0；三维 k 网格/WS 折回线索（原 bulk-3d）→ 阶段 3。
- L1–L7、S2/J2、CRAC、方案 A 保留为可选模块；进不进默认路径由 §3 回归矩阵同口径决定。

## 2. 分阶段

### 阶段 0　软件骨架（不依赖技术选型；Codex 主力，现在开始）
消除的障碍：**组里的人拿到 DeepH 目录没法一条命令出模型。**

| 交付 | 验收 |
|---|---|
| 统一 CLI `autowannier <dir> --target … --tolerance-meV … -o <out>`；旧 `autowannier.py` 子命令并入或标为 legacy | hBN、MoS₂、TBG76 各一条命令跑通，零手改配置 |
| 输入层：v0/v1 统一 + 5 处 v1 差异 + 校验器 + 错误码 | 对每种格式各 1 个夹具的单元测试；坏输入（非厄米、S 非正定、缺 Ef 且缺电子数）给出明确错误码 |
| 求解后端接口 `dense / shift_invert`（`petsc` 留槽位）+ 去掉 3 处 `Matrix(S)` | 同一 k 点两后端本征值差 < 1e-8 eV；TBG1084 单点峰值内存不升 |
| 缓存（E、C、S·C、M、参考谱）+ 缓存命中复用 | TBG1084：第二次枚举不再调用求解器；结果与无缓存逐位一致或差 < 0.01 meV |
| 输出：`_hr.dat`（含 WS 简并）、`_tb.dat`、`_centres.xyz`、`report.json`（必检项全齐） | WannierBerri 或 WannierTools 读回 `_hr.dat` 插值能带与我们自己插值差 < 1e-6 eV |
| 端到端回归脚本（hBN / MoS₂ / TBG76 三个，单节点 ≤ 1 h） | 一个命令跑完并对比存档数值；作为后续每次合并的门槛 |

### 阶段 1　大体系主线（已有作业继续，按资源预算）
消除的障碍：**千–万原子 DeepH 体系还没有一个完整的 Wannier 模型。**

| 交付 | 验收 |
|---|---|
| TBG1084 端到端（缓存 → nw 枚举 → 模型 + 报告） | 一条命令；缓存后一次枚举 < 15 min；独立点假带数 0；报告全项 |
| TBG11164 少带模型（冻结 4 条平带 + 外窗相连远带） | 平带 RMS ≤ 平带带宽（~18 meV）的 10%，最大误差、能隙误差、k 网格收敛（4×4 vs 加密一级）都报；端到端 ≤ 24 h、单节点峰值 ≤ 80 GB |
| 标度曲线 TBG76→148→1084→3676→11164 | 各阶段耗时、峰值内存 vs N_ao |

资源：长作业逐 k 点落盘作检查点。（原“≥ 75% 可用节点给本阶段”已于 2026-12-10 撤销：TBG1084、TBG11164 端到端已过验收。）

### 阶段 2　接入外部成熟实现（依赖 Gemini `prior-art-and-reuse.md`）
消除的障碍：**自实现的初值/解纠缠/输出没有和成熟实现对过账，也在重复造轮子。**
- 按选型表“直接调用”项逐个接入（预期：Wannier90 library 或 Wannier.jl 作 MLWF/解纠缠后端或对照；原版 PDWF 作基线；WannierTools/WannierBerri 作下游；dock PETSc 作多节点求解后端）。
- 每接入一项：在回归矩阵上同口径对比自实现，赢的或打平且更省事的成为默认，另一方保留为可选；没有回归对比不删旧代码。

### 阶段 3　通用性扩展
消除的障碍：**三维、SOC、磁性体系不能用或结果不可信。**
- 三维：WS/MDRS 折回、k 网格自动收敛（去掉 2048 点上限的硬截断）。
- SOC：离网 TRS 检查进质量报告；强 SOC 体系 TRS 约束（辛流形或对称化）。
- 共线磁性：两自旋通道独立 Wannier 化；非共线：旋量、不加 TRS。
- 缺陷超胞：MoS₂ 缺陷，检验目标空间里局域缺陷态的处理。

### 阶段 4　物性所需算符
消除的障碍：**只有 H/S 时 Berry 曲率、光学、自旋纹理不可信。**
- 读 dock `position_matrix.h5` 得到严格位置算符；自旋算符由 AO 自旋结构直接变换。
- 下游物性只调 WannierBerri/WannierTools；我们验证“同一物性在 AO 参考与 Wannier 模型上一致”。

## 3. 代表性回归矩阵

原则：每个体系只验证一项通用能力，不做同类材料精度竞赛；先用现有数据。

| 场景 | 体系 | 验证的通用能力 | 现有数据 | 阶段 |
|---|---|---|---|---|
| 二维孤立带 | hBN（价带） | 孤立判据 → 快速路径不跑解纠缠；SCDM 列秩亏处理 | 有 | 0 |
| 二维纠缠带 | MoS₂（d+p）；Graphene（p_z/sp²） | 自动外窗/nw；解纠缠 | MoS₂ 有；单层石墨烯有（restart E1 用过，需核路径） | 0 |
| 三维半导体 | Si（sp³ 8 带） | 三维 b 向量、k 网格自动收敛 | 有 | 3 |
| 三维金属 | W（已有）；Cu（缺） | 金属费米能、纠缠 d 带、WS 折回 | W 有；Cu 需算 | 3 |
| 强 SOC | WSe₂-SOC；Bi₂Se₃ | Kramers、离网 TRS、拓扑检查（Z₂ 交 WannierTools） | MoTe₂-SOC 有；WSe₂-SOC、Bi₂Se₃ 待核 | 3 |
| 共线磁性 | Fe（bcc） | 两自旋通道独立 Wannier 化 | 缺 | 3 |
| 非共线磁性 | 待定（候选：Mn₃Sn 太大，倾向小原胞如 CrI₃ 单层 SOC 磁） | 不加 TRS 的旋量路径 | 缺 | 3 |
| 千原子 | TBG1084 | 稀疏求解 + 缓存 + 少带解纠缠 | 有 | 1 |
| 万原子 | TBG11164 | 多节点按 k 并行、内存上限、切块拼接 H | 有（刚性结构） | 1 |
| 缺陷超胞 | MoS₂ 缺陷 | 局域缺陷态进目标空间；超胞 + 稀疏 | 缺 | 3 |

所有模型统一报（写进 `report.json`）：独立 k 点目标带 RMS / 最大误差；目标态保留度；目标窗假带数；能隙与关键物理量；spread 与 H(R) 衰减；耗时、峰值内存；人工干预次数；标准输出读回一致性。各场景的精度要求按物理任务分别定，不强求统一参数。

## 4. 执行纪律（导师 12-08，12-10 修订）

- 每个作业提交前写明它消除哪个障碍、检验哪项能力；答不出不提交。
- 只报核实过的进展，不用预计时间代替。
- 多 AI 群协作时的复核与分工纪律（原“Gemini 独立复核 Codex”“Claude 不自开研究支线”）已移到 [multi-agent](multi-agent/README.md)。
- 2026-12-10 撤销：“≥ 75% 可用节点给大体系”“暂停小材料批量实验 / 小材料批量对照不占集群”“V1a 小材料支线暂停”。理由：阶段 1 大体系验收已达成，当前主要缺口（复杂金属、未见过体系的通用性）都在小原胞上，需要盲测和批量对照。

---

## 5. Gemini 独立复核意见（2026-12-08）

对照 `docs/research/prior-art-and-reuse.md` 与当前仓库实际状态，对分阶段路线与回归矩阵提出 4 条修正建议：

1. **阶段 0 避免重复造轮子（直接用 `WannierIO.jl` / `Wannier.jl` 补齐标准输出与 WS 折回）**：
   - 阶段 0 验收已要求 `_hr.dat` 含 WS 简并且写出 `_tb.dat`/`_centres.xyz`，但阶段 3 又单列“WS/MDRS 折回”。由于 `WannierIO.jl v0.3` 与 `Wannier.jl v0.4`（MIT、原生 Julia）已经现成实现全套 W90 I/O 和 `WignerSeitzRspace`/`MDRSRspace`，建议 Codex 在阶段 0 直接升级并调用它们，避免阶段 0 手写一版、阶段 2/3 再重构；同时在阶段 0 读回验收中除 `_hr.dat` 外一并检查 `_tb.dat` 格式可被 WannierBerri 正常解析。
2. **阶段 1（TBG11164）验收口径的两处澄清**：
   - C0 实测单点 3.3 h / 45.5 GiB，4×4 网格（16 k 点）单节点串行约 53 h，端到端 `≤ 24 h` 应明确写作“**多节点按 k 点并行（如 4–8 节点）**”，避免与单节点指标混淆。
   - 刚性 TBG11164 平带下方间隙仅 `0.009 meV`，能隙相对误差（%）分母过小会严重失真，建议验收明确要求**同时报绝对能隙误差（meV）**。
3. **阶段 2 建议拆成 2a / 2b 渐进接入**：
   - **2a（零编译成本，MIT 原生 Julia）**：升级 `Wannier.jl v0.4` + `WannierIO.jl v0.3`，接入 `KspaceStencil`/`max_localize`/`MDRSRspace`/I/O 并同口径对照 `disentangle`（绕开其有 bug 的 `get_frozen_proj`）；同步移植 ASE spread-balanced 方差项（~40 行）。
   - **2b（外部编译库，LGPL-2.1 / BSD-2）**：动态链接 `Wannier90 v4.0.4` C Library API 作 SMV/PDWF/SAWF 后端与黄金基线；封装 `petsc4py`/`slepc4py`（BSD-2，含 SIPs/CISS）作多节点稀疏求解后端，避免绑定 GPL-3 的 `DeepH-dock`。
4. **回归测试矩阵（§3）需补齐 3 处缺口**：
   - **补 1D 体系**：总纲 §一要求覆盖 1D/2D/3D，目前 §3 矩阵漏了 1D。建议增补一个小原胞 1D 体系（如聚乙炔或窄碳纳米管），验收 `dim=1` 自动判定与 1D B1 壳层/k 网格。
   - **修正非共线磁性候选**：单层 $\text{CrI}_3$ 基态是**共线铁磁 + SOC**（适合检验 SOC 破缺 TRS，但并非真正非共线磁构型）；真正非共线磁体系建议选 4 原子原胞的 **$\text{L1}_2\text{-IrMn}_3$**（2025 PDWF 论文已验证，原胞极小，DFT 成本很低）或 8 原子 $\text{Mn}_3\text{Sn}$。
   - **标明真实 DeepH 预测 $H_{\text{pred}}$ 验收项**：矩阵中应明确区分哪些体系用 DFT $H$（测 $\Delta E_{\text{Wannier}}$），哪些体系用真实 DeepH 推理 $H_{\text{pred}}$（如已有碳权重的 TBG76/1084/11164，分开报 $\Delta E_{\text{DeepH}}$ 与 $\Delta E_{\text{Wannier}}$），并把 `DeepH-dock` 的共线磁性（`spinful=true` 块对角 $H$）测试列入阶段 3 夹具。
