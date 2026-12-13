# 研究路线图与优先级

2026-12-13（组会反馈后更新）。已完成工作见[进展](STATUS.md)，历史阶段目标与原验收矩阵见[12 月路线图快照](archive/2026-12-11/roadmap.md)，万原子级 TBG 原始稀疏能带叠加核验见[TBG 原始 AO 能带叠加与误差源诊断](research/tbg_original_ao_verification.md)。

> **核心定位**：面向 **DeepH-pack 大规模非正交原子轨道（AO）哈密顿量**，准确、可靠地自动构造低能 Wannier 有效模型，并直接对接成熟外部物性计算软件。数值正确性与物理可信度优先于功能数量或单一汇总数字。

## 优先级总览

| 优先级 | 任务 | 具体目的 | 当前状态 |
|---|---|---|---|
| **P0** | **TBG 系列原始能带与 Wannier 直接叠加** | 使用原始稀疏 $H(\mathbf{k}),S(\mathbf{k})$ 在相同高对称路径 $\Gamma\text{–}M\text{–}K\text{–}\Gamma$ 逐点求解，回应能带正确性核验需求 | TBG76/148/1084/3676/11164（最高 145,132 AO）已完成首次全路径实算叠加，见[核验记录](research/tbg_original_ao_verification.md)；`TBG3676 6×6` 与 `TBG148` 自动恢复实验中 |
| **P0** | **大体系计算中的数值问题排查** | 确保稀疏求解残差、$S$-正交性、跨 $k$ 点重叠 $M(\mathbf{k},\mathbf{b})$、六角网格 $K$ 点相称性、实空间衰减与内存安全全部受控 | 已定位三大误差源（$\sigma_{\min}(M)\to 0$ 子空间跳变、六角 $4\times 4$ 漏 $K$ 点劈裂、硬带数切开近简并簇）；已为 `physics/model.py` 加上大体系稠密矩阵 OOM 保护与 `tools/verify_large_ao_kpath.jl` |
| **P1** | **DeepH-pack 新版统一入口完善** | 直接服务组内最新 DeepH-pack 数据格式，旧版 DeepH-E3 统一经官方 `dock convert deeph upgrade` 转换 | `workflow/solver_inputs.jl` 已切换为 DeepH-pack 原生单主线并通过契约测试与 `hBN` / `TBG76` 实测 |
| **P1** | **真实 DeepH 预测大体系计算** | 在实际 DeepH / DeepH-UMM 神经网络预测的哈密顿量上验证低能有效模型构造与物理量保真度 | `TBG76 (DeepH-UMM)` 与拼接莫尔 `TBG3676`/`TBG11164` 已完成原始 $H,S$ 叠图验证，持续扩展更多真实 DeepH-pack 预测体系 |
| **P1** | **HopTB、WannierTools、postw90 接口完善** | 以成熟外部软件作为下游物性计算主路径，内置计算器保留作辅助对照 | `postw90.x`（DOS 相关系数 `0.99999998`）与 `WannierTools wt.x`（全路径能带差 `5.3×10⁻⁹ eV`）已实测打通并设为 `--backend auto` 外部优先；`HopTB.jl` / `WannierBerri` 已备好导出脚本待集群环境安装后联调 |
| **按需** | **自动化方法优化** | 遇到具体不稳定、需人工干预或计算效率瓶颈时针对性修复，不为方法创新刻意重构 | 已落地 $\sigma_{\min}(M)$ 子空间跳变自动告警与六角 `refine_kmesh` 6 倍数对齐；后续按实测瓶颈推进近简并簇吸附等局部改进 |

---

## P0 · 超大体系正确性核验与数值误差排查

1. **原始稀疏 $H(\mathbf{k}),S(\mathbf{k})$ 高对称路径叠加**：大体系严禁使用 Python 稠密矩阵读取（例如 `TBG11164` 单张 $145132\times 145132$ 复双精度矩阵需约 337 GB 内存），统一使用 Julia 稀疏位移求逆求解器 `tools/verify_large_ao_kpath.jl`（复用 `eigen_cache`），直接在 $\Gamma\text{–}M\text{–}K\text{–}\Gamma$ 叠加原能带与 Wannier 能带，以平带带宽、上下远带隙、$\Gamma/M/K$ 简并度与最大单点偏差为核心物理判据。
2. **大体系误差源闭环修复**：
   - `TBG3676`（47,788 AO）：在 `w003` 上多节点并行构建 $6\times 6$ 网格模型，验证是否彻底消除 $4\times 4$ 网格遗漏 $K$ 点导致的 `4.64 meV` 狄拉克劈裂。
   - `TBG148`（1,924 AO）：验证以 $\sigma_{\min}(M(\mathbf{k},\mathbf{b}))$ 子空间平滑度与物理目标带组替代跨带冻结窗口后，能否消除 `297 meV` 振荡失真。
   - `TBG11164`（145,132 AO）：核查 `+22.6 meV` 处四重近简并远带簇的边界保护（对比 4 平带孤立流形与完整 12 带簇）。

## P1 · DeepH-pack 生态与外部物性软件工作流

1. **DeepH-pack 主线与真实预测体系**：保持 `POSCAR` + `info.json` + `hamiltonian*.h5` + `overlap.h5`（可选 `position_matrix.h5`）作为唯一原生格式；在真实 DeepH-UMM / DeepH 预测的大超胞上检验 Wannier 化对神经网络预测误差的敏感度与保真度。
2. **成熟外部物性软件优先**：`./autowannier property` 默认 `--backend auto` 优先调用本机已安装的 `postw90.x`、`WannierTools (wt.x)`、`WannierBerri`、`HopTB.jl`、`Z2Pack`，并验证 `wannier90_hr.dat` / `wannier90_tb.dat` / `.chk` / `.spn` 导出约定；内置 Python 计算器保留用于轻量校验、解析模型回归与缺失外部软件时的回退。

## 按需保留的历史研究条目（低优先级，不删除）

以下原 12 月阶段任务予以保留，仅在服务上述 P0/P1 具体问题时按需推进，不再作为主线验收门槛：

- **小材料严格容差诊断与控制器轨迹复盘**：如 W、AsB 等特定小体系在 1 meV 下的误差归因、候选轨迹与效率优化；不再围绕单一固定 RMS 阈值或机器学习式留出划分堆叠规则。
- **X1 / X2 / X3 算法探索与旧分支对照**：仅在真实大体系或特定材料遇到明确瓶颈（如初始化秩亏、长程截断尾、自旋/非共线体系）时，择优吸收经同口径验证的有效机制。
- **扩展物理覆盖**：非共线反铁磁、精确位置/自旋算符导出与独立程序读回验证（与外部后端接口同步核验）。

## 协作约定

提交集群任务前写明待解决的物理问题、资源和停止条件；所有代码开发、测试与提交均直接在 `w003` 工作树进行，结束后将可核查的实测数据与失败记录同步写入[实验索引](experiment-index.md)与对应专题记录，原始大文件留在集群目录。
