# 领域源码级调研与技术选型清单（Prior Art & Reuse）

> 调研日期：2026-12-08｜执行：Gemini｜依据：导师 2026-12-08《AutoWannier 研究目标重定与新一轮开发指令》§三
> 审计方式：对全部开源上游仓库执行浅克隆与源码级核查（核对版本、commit、LICENSE、关键文件与函数实现），并与原始论文原文、AutoWannier 当前 `dev-lws@ee53f1a` 源码逐项比对。凡未经本组运行验证的外部代码，统一标注“未在本组实测”。

---

## 0. 核心结论（先答 4 个总问题）

1. **不存在能直接替代 AutoWannier 的完整外部方案。** 整个学界目前没有任何工具能同时满足“直读 DeepH 非正交原子轨道 $H(\mathbf{R})/S(\mathbf{R})$ + 千至万原子稀疏广义本征求解 + 少带/全带自动解纠缠与选参 + 标准 Wannier90/下游输出 + MIT 兼容许可”。现有生态呈现明显断层：
   - **DeepH 生态（DeepH-pack / DeepH-dock）**：能算 DFT 转换、大体系 PETSc/SLEPc 本征与 DOS，但 **Wannier 化完全空白**（`convert/wanniertools/_cli.py` 仍是空壳）。
   - **平面波 Wannier 生态（Wannier90 / Wannier.jl / AiiDA-Wannier90-Workflows / PDWF / metaWann / WannierBerri）**：局域化、解纠缠、WS/MDRS 插值、SAWF、物性计算高度成熟，但**一律假定输入已是正交 Bloch 态上的 `.mmn/.amn/.eig`**，不含非正交 AO 矩阵处理和万原子稀疏求解。
   - **LCAO 下折生态（LaWaF / HamiltonIO / PAOFLOW）**：能读非正交 LCAO（SIESTA/OpenMX/ABACUS），但底层都是**稠密 `(nR, norb, norb)` + `eigh(H, S)`**，扛不住千/万原子，且不支持 DeepH HDF5 格式。
2. **最值得“直接调用”的四大外部资产（能立刻消除大量重复开发）**：
   - **`WannierIO.jl` (MIT, v0.3.0) + `Wannier.jl` (MIT, v0.4.0)**：与 AutoWannier 同为原生 Julia 且已在 `Project.toml` 依赖里（当前锁在旧版 `Wannier 0.3.6` / `WannierIO 0.1.0`）。可直接复用 `WannierIO.jl` 的全套 `_hr.dat`/`_tb.dat`/`_wsvec.dat`/`.chk`/`.mmn`/`.amn`/`.spn` 读写，以及 `Wannier.jl` 的 `WignerSeitzRspace`/`MDRSRspace`（补齐三维 WS/MDRS 折回缺口）、`KspaceStencil`（B1 壳层）、`max_localize` 和 `parallel_transport`；**但源码审出 `Wannier.jl` 的 `get_frozen_proj` 存在向量引用别名 bug（全 k 点被最后一点覆盖），`set_frozen_degen!` 未完工，不可盲调。**
   - **`Wannier90` v4.0.4 (`develop@96e8ac7`, LGPL-2.1)**：v4 已从 GPL-2 重许可为 **LGPL-2.1**，动态链接 C/Fortran Library API (`libwannier.so`, `src/wannier90.h`) 不触发 MIT 传染！可直接作为 SMV/PDWF/SAWF/SLWF 的工业级外部求解后端与黄金对照基线。
   - **PETSc / SLEPc (`slepc@870dd27`, BSD-2)**：直接通过 `petsc4py`/`slepc4py`（或子进程调 DeepH-dock）提供多节点分布式稀疏移位求逆（MUMPS/SuperLU_DIST）、谱切片（SIPs）与围道积分（CISS），BSD-2 许可无 GPL 风险。
   - **WannierTools (GPL-3) & WannierBerri (v26.11, GPL-2)**：通过标准 `_hr.dat`/`_tb.dat`/`_wsvec.dat` 文件对接，零代码耦合；下游物性（拓扑、Berry 曲率、光学、输运）全权交由它们，同时用作输出读回回归测试的独立真值器。
3. **当前 AutoWannier 确实已经重复开发、后续应停止继续自造的部分**：
   - 自己手写的 `_hr.dat`/`_tb.dat` 写出（`jobs/wannier_hr.jl`、`workflow/fewband.jl`）→ `WannierIO.jl` 已有完整规范实现且带 WS/MDRS；
   - 自己手写的 B1 k 网格近邻壳层（`kmesh.jl`）→ `Wannier.jl` 的 `KspaceStencil` 与 `Wannier90` 已有；
   - 自己维护的固定子空间 MLWF 标准 spread 路径与自写近似 PDWF（`jobs/job_scdm_entanglement.jl`）→ `Wannier.jl` 与 `Wannier90 v4` 库接口更成熟，应同口径对照后收口。
4. **必须保留自研或补齐的真正空白（学界尚未针对 DeepH 解决）**：
   - DeepH v0/v1 统一读取、输入校验（厄米性、$S$ 正定性、自动判定 1D/2D/3D 与自旋/TRS 态）及共线磁性自动拆通道（**本次源码核查确认：DeepH v1 没有单独 `collinear` 字段，而是把共线磁性存成 `spinful=true` 且 $H_{\uparrow\downarrow}=H_{\downarrow\uparrow}=0$ 的块对角矩阵**）；
   - 千–万原子非正交 AO 稀疏广义本征求解的统一调度与盘上缓存（Pardiso-OOC + ARPACK 单节点与 SLEPc 多节点统一契约，消除 `Matrix(S)` 稠密化）；
   - 非正交 AO 基的稀疏 $M_{mn}(\mathbf{k},\mathbf{b})$、$S$-加权原子轨道投影/项目度 $p_{n\mathbf{k}}$ 与 k 空间稀疏 SCDM-M（$Y=S\cdot C$）；
   - 面向 DeepH 少带/全带的缓存驱动自动选参控制器（外窗/$n_w$/k 网格收敛 + 假带检测 + 失败诊断与自动恢复）以及强 SOC 下的 TRS/辛约束与 AO `position_matrix.h5` 精确变换。

---

## 1. 技术选型总表（直接调用 / 移植 / 保留自研 / 尚未解决）

| 架构模块（对应 `architecture.md`） | 选型分类 | 具体方案 / 上游来源 | 许可证与边界 | 说明与前提 |
|---|---|---|---|---|
| **M1 输入与校验**：DeepH v0/v1 读写与校验 | **保留自研 + 间接调用** | 自研统一 `AOModel` 读取器与校验器；v0→v1 升级与多 DFT 转换通过子进程调用 `DeepH-dock` | 自研 MIT；`DeepH-dock` GPL-3（仅子进程/文件） | 补齐 v1 5 处差异及共线磁性自动识别（检查 $H_{\uparrow\downarrow}=0$）；不 import `deepx_dock` |
| **M2 本征求解**：小体系稠密 | **直接调用** | Julia `LinearAlgebra.eigen(Hermitian(H), Hermitian(S))` (LAPACK) | MIT / BSD | $N_{\text{ao}} \lesssim 3000$ 默认后端 |
| **M2 本征求解**：单节点稀疏移位求逆 | **保留自研（封装）** | `Pardiso.jl` (MKL Pardiso OOC) + `Arpack.jl` 统一后端接口 | MIT 包装 + MKL 运行时 | 已在 TBG11164 实测（145k 轨道）；需去掉 3 处 `Matrix(S)` 与 `diag_lock` |
| **M2 本征求解**：多节点稀疏 / 谱切片 / 围道积分 | **直接调用** | **PETSc / SLEPc**（`slepc4py` 直接调用或子进程调 `DeepH-dock` PETSc）；大区间可选 SLEPc-SIPs / SLEPc-CISS | **BSD-2**（直调 SLEPc 无 GPL 传染） | 替代自写 MPI 求解器；**不采用** PEXSI/NTPoly（无本征矢）与 ChASE（主攻标准本征极值态） |
| **M3 费米能与目标物理空间** | **保留自研 + 移植** | 电子数 + 惯性计数二分定 $E_F$ 保留自研；窗口切穿简并检测、AO 项目度定义移植自 PDWF | MIT | 目标带由用户指定，模块 3 不自动替用户定物理 |
| **M4 AO 投影与 $M(\mathbf{k},\mathbf{b})$** | **保留自研 + 直接调用** | 非正交稀疏 $A(\mathbf{k})$ / $M(\mathbf{k},\mathbf{b})$ 保留自研；B1 壳层 $b$ 向量直接调用 `Wannier.jl` `KspaceStencil`（并与 W90 回归核对） | MIT | 需一次量化 midpoint 近似相对精确 Bloch 重叠的误差 |
| **M5 孤立带快速 Wannier 化** | **直接调用 + 保留自研** | 稀疏 k-SCDM-M 初值保留自研；固定子空间 MLWF 默认与 `Wannier.jl` (`max_localize`) / `Wannier90 v4` 库接口同口径对照择优 | MIT / LGPL-2.1 | 孤立带严禁默认跑联合解纠缠；`Wannier.jl` 已在依赖中 |
| **M6 纠缠带自动解纠缠** | **直接调用 + 移植 + 保留自研** | ① **直接调用**：`Wannier90 v4` C/Fortran 库接口（标准 SMV + 原版 PDWF `dis_proj_min/max` + SAWF）；② **移植**：2023/2025 PDWF 的 AO 项目度计算、共线拆通道、非共线去 TRS 规则与氢轨道补充策略；③ **保留自研**：稀疏 k-SCDM-M-erfc 与 Grassmann×Unitary 联合优化（L7，作纠缠强场景可选后端） | W90 v4 **LGPL-2.1**（动态链接安全）；自研 MIT | 不直接调用 `Wannier.jl` 的 `set_frozen_proj!`（源码有 bug）和 `aiida-wannier90-workflows`（强绑 QE+AiiDA 且非商用许可） |
| **M7 自动选窗 / $n_w$ / k 网格控制器** | **保留自研 + 移植思路** | 缓存驱动多保真度短跑筛选（方案 A）保留自研；吸收 `aiida-w90` `Wannier90OptimizeWorkChain`（spread imbalance 检查）与 `metaWann`（多目标惩罚损失）思路；k 网格自动加密收敛自研 | MIT | **尚未解决（部分）**：三维自动 k 网格收敛与千/万原子自动外窗/$n_w$ 尚待实测闭环 |
| **M8 局域化与规范优化** | **直接调用 + 移植 + 保留自研** | 标准 MLWF/SLWF/SAWF 可直接调用 `Wannier90 v4` 库或 `Wannier.jl`；**移植** ASE Spread-balanced 方差惩罚项（~40 行）进 `spread_functional.jl`；log-spread 与联合优化保留自研 | MIT / LGPL-2.1（算法数学公式移植不带代码） | **尚未解决**：强 SOC 非磁的严格 TRS/辛流形约束（外部所有主流库均未内置通用辛约束 MLWF） |
| **M9 自动质量评价、诊断与恢复** | **保留自研 + 移植思路** | 独立 k 点误差、目标态保留度、假带检测、输出读回自检、错误码与诊断→恢复状态机自研；移植 PDWF/aiida-w90 的 spread imbalance 与自动降级重跑逻辑 | MIT | 拓扑/物性诊断不自写，调用外部 WannierTools/WannierBerri 验证 |
| **M10 标准输出与下游物性** | **直接调用** | 文件写出直接调用 **`WannierIO.jl`** + **`Wannier.jl`** (`WignerSeitzRspace`/`MDRSRspace`) 产出 `_hr.dat`/`_tb.dat`/`_wsvec.dat`/`_centres.xyz`；下游物性全部交给 **WannierBerri** / **WannierTools**（`HopTB.jl` 仅留作可选轻量 Julia 导出） | `WannierIO/Wannier.jl` MIT；WB GPL-2 / WT GPL-3（纯文件接口） | **尚未解决（阶段 4）**：由 `DeepH-dock` `position_matrix.h5` 到严格 Wannier 位置算符 $\mathbf{r}_W(\mathbf{R})$ 与自旋算符 $\mathbf{S}_W(\mathbf{R})$ 的全链路变换与验证 |

---

## 2. 逐项源码级调研详情

> 以下每个项目严格按导师指定的 8 个问题作答，并单列 **元数据** 与 **论文宣称 vs 源码实现 vs 实测状态**。

---

### 2.1 DeepH-pack（旧 PyTorch 版 & 新 JAX 版）与 DeepH-dock

- **论文与代码**：
  - 旧版 DeepH-pack：Li et al., *Nature Computational Science* 2, 367 (2022)｜[`mzjb/DeepH-pack`](https://github.com/mzjb/DeepH-pack) (`main@141faaa`, 2024-10-07, LICENSE 为 LGPL-3.0 而 `setup.py` 写 MIT，已停止维护)。
  - 新版 DeepH-pack (JAX)：*DeepH-pack: A general-purpose neural network package for deep-learning electronic structure calculations*, [arXiv:2601.02938](https://arxiv.org/abs/2601.02938)｜文档仓库 [`kYangLi/DeepH-pack-docs`](https://github.com/kYangLi/DeepH-pack-docs) (`main@516aba1`, 2026-11-02)｜PyPI `deepx-pack v1.0.6.post3`。
  - DeepH-dock：[`kYangLi/DeepH-dock`](https://github.com/kYangLi/DeepH-dock) (`main@60ad934`, v0.9.12, 2026-11-02, `GPL-3.0-or-later`)。
- **论文宣称 vs 源码实现 vs 实测状态**：
  - **DeepH-pack 新版**：论文和文档宣称完全用 JAX 重写、支持通用材料大模型和万原子推理；**源码核查发现 PyPI `deepx-pack v1.0.6.post3` 依赖 `pyarmor==9.1.9`（源码混淆闭源）**，`DeepH-pack-docs/docs/getting_the_code.md` 明确写明“proprietary software”，需官网申请下载授权；`DeepH-pack-docs` 仅含文档（其 `LICENSE` 文件为 AGPL-3.0，`pyproject.toml` 写 GPL-3.0-or-later）。
  - **DeepH-dock v0.9.12**：源码完全开源。核查 `deepx_dock/` 目录确认已实现：`convert/{openmx,siesta,abacus,fhi_aims,qe,deeph}`、`compute/{eigen,overlap,polarization,pyscf}`、`analyze/`。**但 `convert/wanniertools/_cli.py` 源码仅为打印 `"Not implemented"` 的空壳，零 Wannier 化功能**。
  - **实测状态**：本组已验证 `DeepH-dock` 的 PETSc 稀疏本征单 k 点脚本对照（`experiments/sparse-m0/compare_single_k_petsc.py`，12 月 12 日核对仅在旧工作区备份找到，当前分支不含此脚本）和 DeepH v1 无自旋读取（TBG76）；`position_matrix.h5` 与共线磁性转换尚未在本组端到端实测。
- **8 问逐答**：
  1. **已实现功能**：DeepH-pack 负责 $E(3)$ 等变图网络预测 DFT 哈密顿量 $H(\mathbf{R})$（旧版还带 `deeph/inference/sparse_calc.jl` Pardiso+Arpack 能带脚本）；DeepH-dock 负责多 DFT 软件到 DeepH v1 格式双向转换、HPRO 计算 `overlap.h5` 与 `position_matrix.h5`、稠密/稀疏 PETSc-SLEPc 能带/DOS/费米能/波函数/极化计算。
  2. **输入、规模、维度、自旋**：
     - 输入：OpenMX、SIESTA、ABACUS、FHI-aims、QE、PySCF 及旧版 DeepH v0 → 统一 v1（`POSCAR` + `info.json` + `overlap.h5` + `hamiltonian.h5` [+ `hkb.h5`, `position_matrix.h5`]）。
     - 规模：`compute/eigen/hamiltonian.py` 的 `HamiltonianObj` 存稠密 `(NR, Nb, Nb)`，只适用小/中体系；`hamiltonian_petsc.py` 的 `PETScHamiltonianObj` 用真 CSR + MPI PETSc/SLEPc 可到万原子。
     - 维度：1D/2D/3D 周期超胞均支持。
     - **自旋（重要源码发现）**：检查 `translate_openmx_to_deeph.py:349-353`、`translate_abacus_to_deeph.py:298-325`、`aims_to_deeph.py:131,933`，**DeepH v1 没有单独的 `collinear` 字段**！`info.json` 只有 `"spinful": bool`。共线磁性（OpenMX `SpinP_switch=1`、ABACUS `nspin=2`、FHI-aims `spin collinear`）均存为 `spinful=true` 的 $2N\times 2N$ 块对角矩阵 `[[H_uu, 0], [0, H_dd]]`，而 `overlap.h5` 为标量块或 $I_2\otimes S$；SIESTA 转换器 `aodata.py` 明确 `assert not self.magnetic`（暂不支持磁性）；FHI-aims 转换器尚未支持非共线/SOC（`# TODO`）。
  3. **是否支持非正交 AO 基**：是，原生为非正交 AO $H(\mathbf{R}), S(\mathbf{R})$ 设计。
  4. **自动化 vs 人工输入**：DFT 格式转换与 PETSc 本征高度自动化；能带路径、能量窗、移位中心仍需用户配置；无 Wannier 化模块。
  5. **直接调用 vs 移植**：通过子进程调用 `dock convert`（多 DFT 转换 & v0→v1 升级）、`dock compute overlap`（生成 `overlap.h5`/`position_matrix.h5`）及可选 `PETScHamiltonianObj`；不移植代码。
  6. **限制**：`DeepH-dock` 为 **GPL-3.0-or-later**，且 `_cli/__init__.py` 尚无外部 `entry_points` 插件机制；同进程 `import deepx_dock` 会触发 GPL 传染，必须坚持文件/子进程解耦。新版 `DeepH-pack` 为闭源混淆分发。
  7. **与 AutoWannier 的重复**：AutoWannier 的 `sparse_calc_scdm_frozen_band.jl` 与 `jobs/near_fermi.jl` 脱胎于旧版 `mzjb/DeepH-pack/deeph/inference/sparse_calc.jl`；与 `DeepH-dock` 的 Wannier 化部分**零重复**，仅在稀疏本征求解上存在与 `hamiltonian_petsc.py` 的功能重叠（二者可互补：单节点 Pardiso-OOC vs 多节点 PETSc/SLEPc）。
  8. **能否替代 AutoWannier**：**否**。DeepH-pack 和 DeepH-dock 均完全没有 Wannier 化、解纠缠、局域化或 `_hr.dat`/`_tb.dat` 导出功能。

---

### 2.2 LaWaF 与 HamiltonIO

- **论文与代码**：
  - 论文：Xu He et al., *Lattice Wannier Functions* (Phys. Rev. B / Comput. Phys. Commun., [arXiv:2102.07860](https://arxiv.org/abs/2102.07860) 等系列工作，聚焦声子/电子/磁振子广义 Wannier 下折)。
  - 代码：[`mailhexu/lawaf`](https://github.com/mailhexu/lawaf) (`main@47f3c34`, v0.2.5, 2026-09-21) 与 [`mailhexu/HamiltonIO`](https://github.com/mailhexu/HamiltonIO) (`main@0e71cfc`, v0.3.8, 2026-11-24)。
- **论文宣称 vs 源码实现 vs 实测状态**：
  - 源码审计显示 **LaWaF 在 2026 年 8–9 月进行了大幅重构**，新增了完整的 `lawaf/wannierization/` 目录：`scdmk.py`（SCDM-k）、`projectedWF.py`、`mlwf.py`（507 行，基于 Mmn 形式 Marzari–Vanderbilt 局域化）、`disentangle.py`（654 行，窗口+重叠不动点解纠缠）、`nonorthogonal_gauge.py`（381 行，GL(nw) 非正交局域化规范）。
  - `HamiltonIO` 实现了统一的 `LCAOHamiltonian`（`HamiltonIO/lcao_hamiltonian.py`）和 SIESTA（via sisl）、OpenMX（`.scfout`）、ABACUS、GPAW、VASP、Abinit、EPW、Wannier90 (`_hr.dat`/`_tb.dat`/`_wsvec.dat`) 解析器。
  - **源码发现的关键局限**：① `HamiltonIO/lcao_hamiltonian.py` 全部基于**稠密 numpy 数组 + `scipy.linalg.eigh(H, S)`**，无稀疏广义本征求解；② `HamiltonIO/lawaf/electron_wannier.py` 构造器中硬编码 `nspin=1`；③ **许可证冲突**：`lawaf/pyproject.toml` 标注 `BSD-2`，但仓库根目录 `LICENSE` 文件实为 **GPL-2.0**！`HamiltonIO` 确认是 `BSD-2`。
  - **实测状态**：未在本组运行测试（本组仅做了源码审计）。
- **8 问逐答**：
  1. **已实现功能**：广义 Wannier 下折（电子、声子、磁振子），含 SCDM-k、投影 WF、重叠不动点解纠缠、MLWF、非正交 GL 规范优化；`HamiltonIO` 提供多 DFT/W90 哈密顿量 I/O 与能带/费米能工具。
  2. **输入、规模、维度、自旋**：支持 SIESTA/OpenMX/ABACUS/GPAW/Wannier90/Phonopy；**仅限小原胞稠密规模**（实空间稠密 `(nR, norb, norb)`）；支持 1D/2D/3D；`OpenmxWrapper` 支持无自旋/共线（分通道）/非共线（$2N_{\text{orb}}$），但电子 Wannier 接口主要面向单通道/共线。
  3. **是否支持非正交 AO 基**：**是**（通过 `HamiltonIO.LCAOHamiltonian` 读 $H(R), S(R)$，广义本征 `eigh(H, S)` + Löwdin 正交化 `mathutils/lowdin.py`）。
  4. **自动化 vs 人工输入**：SCDM-k 选列与轨道过滤（`filter_orbs`）可半自动；能窗、anchor、Wannier 数、k 网格仍需人工指定，无自动选窗/选维/假带恢复控制器。
  5. **直接调用 vs 移植**：**不建议直接调用**（纯 Python 稠密数组、无 DeepH 格式、与我们 Julia 核心跨语言且 `lawaf` 存在 GPL-2 许可风险）；可**参考/移植** `nonorthogonal_gauge.py` 的思路（若将来研究非正交紧束缚基）与 `HamiltonIO` 的 OpenMX/ABACUS 解析细节。
  6. **限制**：纯 Python NumPy/SciPy 串行稠密实现，内存 $O(N_R N_{\text{ao}}^2)$、求解 $O(N_{\text{ao}}^3)$，无法用于千/万原子；`lawaf` 的 `LICENSE` (GPL-2) 与 `pyproject.toml` (BSD-2) 冲突。
  7. **与 AutoWannier 的重复**：SCDM-k、重叠不动点解纠缠、MLWF、W90 `_hr`/`_tb` 解析与 AutoWannier 高度重叠，但 AutoWannier 的优势在 Julia 高性能稀疏管线与 DeepH 对接。
  8. **能否替代 AutoWannier**：**否**。无法处理千–万原子稀疏 DeepH 矩阵，且缺乏自动选参/质量门/恢复机制。

---

### 2.3 Wannier90 最新版本及 Library API

- **论文与代码**：
  - 论文：Pizzi et al., *J. Phys.: Condens. Matter* 32, 165902 (2020) ([DOI:10.1088/1361-648X/ab51ff](https://doi.org/10.1088/1361-648X/ab51ff))；Qiao et al. (PDWF 集成进 W90 v3.1+/v4)。
  - 代码：[`wannier-developers/wannier90`](https://github.com/wannier-developers/wannier90)（最新正式版 **`v4.0.4`** 2026-11-26；`develop@96e8ac7` 2026-12-07；**已由 GPL-2 重许可为 `LGPL-2.1`**，见仓库根目录 `LICENSE` 与 `test-suite/library/C-interface/wannier.cc` 版权头）。
- **论文宣称 vs 源码实现 vs 实测状态**：
  - 源码核查 `src/wannier90.h`、`src/c_interface.F90`、`src/library_interface.F90`、`src/wannier90.c` 及 `test-suite/library/{C-interface,fortran,py-f90wrap}`，确认 **v4 的现代无状态 Library API 已完全落地**：通过句柄 `w90_data`（`w90_create`/`w90_delete`）、`w90_set_option_*`、`w90_input_setopt`、内存传入 $M_{mn}(\mathbf{k},\mathbf{b})$/$A_{mn}(\mathbf{k})$/$E_{n\mathbf{k}}$、执行 `w90_run`、取回 `w90_get_centres`/`w90_get_spreads`/`u_matrix`，且支持传入 MPI 通信子（`w90_set_comm`），无需写中间文本文件。
  - `src/disentangle.F90` 完整实现了原版 SMV 与 **PDWF 项目度冻结**（`dis_proj_min` / `dis_proj_max` → `dis_proj_froz`）；`src/sitesym.F90` 实现 SAWF；`src/wannierise.F90` 实现 MLWF 与 SLWF（`selective_loc`/`slwf_constrain`）；`src/ws_distance.F90` 实现 MDRS（`use_ws_distance`）。
  - **源码确认未实现的功能**：无 log-spread、无 spread-balanced 方差惩罚、无 Grassmann×Unitary 联合优化、无显式 SOC Kramers/辛流形 TRS 约束（仅靠初值或外部 `sitesym`）、无 SCDM（SCDM 在 QE `pw2wannier90.f90` 中，不在 W90 本身）。
  - **实测状态**：Wannier90 v4 Library API 尚未在 AutoWannier 中编译/调用实测（计划在阶段 2 接入并与自研内核同口径对照）。
- **8 问逐答**：
  1. **已实现功能**：B1 壳层自动搜索（`kmesh.F90`）、SMV 解纠缠、PDWF 项目度解纠缠、MLWF、SLWF（选择性局域化/固定中心）、SAWF（位点对称性适配）、MDRS 折回、`_hr.dat`/`_tb.dat`/`_wsvec.dat`/`_centres.xyz` 输出、`postw90`（Berry/DOS/BoltzWann/spin/gyrotropic）。
  2. **输入、规模、维度、自旋**：输入为内存数组或 `.mmn/.amn/.eig/.spn/.win`（已正交化的 Bloch 态）；规模上 $M_{mn}$ 维度为 $(N_b, N_b, N_b^{\text{shell}}, N_k)$，当 $N_b \sim O(10\text{–}200)$ 时即使原体系是万原子少带也极轻量，但全带万原子不可行；支持 1D/2D/3D（通过 `mp_grid`）；支持无自旋、共线（分两套独立运行）、SOC/非共线（`spinors = .true.`，统一按旋量通道处理）。
  3. **是否支持非正交 AO 基**：**否**（但只要 AutoWannier 模块 2–4 从非正交 AO 算出 $E_{n\mathbf{k}}, M_{mn}(\mathbf{k},\mathbf{b}), A_{mn}(\mathbf{k})$，即可无缝喂入 W90 Library API）。
  4. **自动化 vs 人工输入**：k 壳层与 MDRS 自动；能窗（或 `dis_proj_min/max`）、$n_w$、初始投影、k 网格密度、失败恢复均需外部或人工提供。
  5. **直接调用 vs 移植**：**强烈推荐直接调用**（通过 Julia `ccall` 动态链接 `libwannier.so` 的 C API `src/wannier90.h`），作为工业级 SMV/PDWF/MLWF/SAWF 后端与黄金基线。
  6. **限制**：需要 Fortran 2008/2018 编译器（gfortran/ifx + CMake）编译共享库；**LGPL-2.1 许可动态链接完全兼容 MIT**；内部为经典 CG/SD，在病态解纠缠或大 $n_w$ 下可能陷入局域极小（这也是 L7/Wannier.jl L-BFGS 存在的意义）。
  7. **与 AutoWannier 的重复**：`kmesh.jl`、`jobs/job_scdm_entanglement.jl` 里的 SMV 与近似 PDWF、`maximally_localized.jl` 的标准 spread MLWF、`jobs/wannier_hr.jl` 的输出均与 W90 功能重叠。
  8. **能否替代 AutoWannier**：**否**。W90 只是从 $(E, M, A)$ 到 $U(\mathbf{k})$ 的核心引擎，没有 DeepH 输入、非正交 AO 稀疏求解、SCDM-M、自动选窗选维与质量诊断恢复。

---

### 2.4 Wannier.jl 与 WannierIO.jl

- **论文与代码**：
  - 论文：Junfeng Qiao et al.（EPFL Marzari/Pizzi 组生态，与 PDWF/MRWF 配套，[Wannier.jl 文档](https://www.wannierjl.org/)）。
  - 代码：[`qiaojunfeng/Wannier.jl`](https://github.com/qiaojunfeng/Wannier.jl) (`main@ae4368a`, **`v0.4.0`**, 2026-04-10, **MIT**)；[`qiaojunfeng/WannierIO.jl`](https://github.com/qiaojunfeng/WannierIO.jl) (`main@f5ea629`, **`v0.3.0`**, 2026-11-12, **MIT**)。
- **论文宣称 vs 源码实现 vs 实测状态**：
  - **重大现状发现**：AutoWannier 的 `Project.toml`/`Manifest.toml` **已经依赖 `Wannier v0.3.6` 和 `WannierIO v0.1.0`**，但目前只在 `mlwf_backend.jl` 中调了 `Wannier.omega` 和 `Wannier.omega_grad` 作为固定子空间 MLWF 的备选后端！
  - 源码核查 `Wannier.jl v0.4.0` 已实现：
    - `src/kpoints/kstencil.jl` & `kstencil_shell.jl`：完整 Wannier90 B1 壳层生成；
    - `src/localization/max_localize.jl`：Stiefel/Unitary 流形 L-BFGS MLWF；
    - `src/localization/disentangle.jl`：**基于 `ProductManifold(Stiefel_SVD, Stiefel_SVD)` 的联合子空间+规范 L-BFGS 优化**（与 Damle–Levitt–Lin 2019 及 AutoWannier `subspace_opt.jl` 属同一类流形联合优化！），含冻结窗 `set_frozen_win!` 与项目度冻结 `set_frozen_proj!`；
    - `src/localization/parallel_transport/parallel_transport.jl`：平行输运规范（PTG）；
    - `src/localization/split.jl` & `src/tools/mrwf.jl`：价/导带分离与流形重混（MRWF）；
    - `src/localization/coopt.jl`：`MagModel`（共线磁性上下自旋最大重叠协同优化，使 $\uparrow/\downarrow$ WF 一一对应）；
    - `src/localization/constrain_center/coopt.jl`：中心约束优化；
    - `src/interpolation/Rspace.jl`：**`WignerSeitzRspace` 与 `MDRSRspace`**（正是 AutoWannier 三维斜晶胞目前缺失的核心功能！），以及 `hamiltonian.jl`、`position.jl`、`berry_curvature.jl`、`spin.jl`、`fermi_energy.jl`；
    - `WannierIO.jl v0.3.0`：完整的 `_hr.dat`、`_tb.dat`、`_wsvec.dat`、`.chk`、`.mmn`、`.amn`、`.eig`、`.spn`、`.uHu`、`.uIu`、`.win`、`.wout` 读写。
  - **源码审出的真实 Bug（必须避坑）**：
    1. `Wannier.jl/src/localization/disentangle.jl` 的 `get_frozen_proj` 在循环外分配 `frozen_k = falses(nbands)`，循环内 `fill!(frozen_k, false)` 后直接 `frozen_bands[ik] = frozen_k`（未 `copy`），导致**所有 k 点共享同一个 `BitVector`（全部被最后一个 k 点覆盖）**！
    2. 同文件 `set_frozen_degen!` 源码自带注释 `#TODO I don't think this works; degen not defined`（调用会直接 `UndefVarError`）。
  - **实测状态**：AutoWannier 已在 `mlwf_backend.jl` 实测过 `Wannier.omega`/`omega_grad`（v0.3.6，与原生 spread 差 $<10^{-8}$）；`v0.4.0` 的 `disentangle`、`MDRSRspace` 与 `WannierIO v0.3.0` 尚未升级实测。
- **8 问逐答**：
  1. **已实现功能**：B1 壳层、MLWF、流形联合解纠缠、PTG、MRWF、价导分离、共线自旋协同优化、中心约束、WS/MDRS 傅里叶插值、能带/位置/Berry 曲率/自旋插值、全套 W90 文件 I/O。
  2. **输入、规模、维度、自旋**：输入为 W90 风格 `(E, M, A)`（正交 Bloch 态）；小原胞或大体系的少带子空间（仅与 $N_b, n_w, N_k$ 有关）；支持 1D/2D/3D；支持无自旋、共线（含 `MagModel` 协同优化）、旋量（通过 `M`/`A`/`spn` 输入，无内置 TRS 辛约束）。
  3. **是否支持非正交 AO 基**：**否**。
  4. **自动化 vs 人工输入**：仅实现算法层；无 SCDM、无自动选窗/选维/选 k 网格、无诊断恢复。
  5. **直接调用 vs 移植**：**最高优先级直接调用**（升级至 `Wannier v0.4` + `WannierIO v0.3`）：直接调用 `WannierIO.jl` 做全部标准输出、调用 `Wannier.jl` 的 `WignerSeitzRspace`/`MDRSRspace`/`KspaceStencil`/`max_localize`/`parallel_transport`；`disentangle` 可作阶段 2 与我们 L7 同口径对照对象（调用前须绕过其有 bug 的 `get_frozen_proj`）。
  6. **限制**：纯 Julia 单节点多线程，**MIT 许可零冲突**；局部函数质量参差（如上述 `get_frozen_proj` bug），接入前必须逐函数写单元测试核验。
  7. **与 AutoWannier 的重复**：`jobs/wannier_hr.jl`、`workflow/fewband.jl` 的 `_tb.dat` 写出、`kmesh.jl`、`maximally_localized.jl`（标准 spread）、`subspace_opt.jl`（与 `disentangle.jl` 的 Stiefel×Stiefel L-BFGS 高度重叠，但 AutoWannier 额外有 log-spread、CG/交替优化与冻结态特殊处理）。
  8. **能否替代 AutoWannier**：**否**。无 DeepH 接口、无非正交 AO 与稀疏本征求解、无 SCDM-M、无自动化控制器。

---

### 2.5 AiiDA-Wannier90-Workflows 与 PDWF（2023 原版 & 2025 磁性/SOC 扩展）

- **论文与代码**：
  - 2023 PDWF 原版：J. Qiao, G. Pizzi, N. Marzari, *Projectability disentanglement for accurate and automated electronic-structure Hamiltonians*, *npj Comput. Mater.* 9, 208 (2023), [arXiv:2303.07877](https://arxiv.org/abs/2303.07877)。
  - 2025 磁性/SOC 扩展：Y. Jiang, J. Qiao, N. Paulish, W. Zhao, N. Marzari, G. Pizzi, *Robust Wannierization including magnetization and spin-orbit coupling via projectability disentanglement*, [arXiv:2507.06840](https://arxiv.org/abs/2507.06840) (2025-07)。
  - 代码：[`aiidateam/aiida-wannier90-workflows`](https://github.com/aiidateam/aiida-wannier90-workflows) (`main@1c0115c`, 2026-09-22, **Non-Commercial End-User Software License Agreement**，见 `LICENSE.txt`)；底层投影代码在 QE `pw2wannier90.x` 与 Wannier90 `dis_proj_froz`。
- **论文宣称 vs 源码实现 vs 实测状态**：
  - **2023 PDWF 核心机制**：用赝势自带 PAO 算每个 Bloch 态的项目度 $p_{n\mathbf{k}} = \sum_\mu |\langle \phi_\mu^{\text{PAO}} | \psi_{n\mathbf{k}} \rangle|^2$；丢弃 $p_{n\mathbf{k}} < p_{\min}$（默认 `0.01`）的自由电子态，冻结 $p_{n\mathbf{k}} \ge p_{\max}$（默认 `0.95`）的态，无需手动调内外能窗；再配 `Wannier90OptimizeWorkChain`（`workflows/optimize.py`）监控能带距离与 `get_spreads_imbalence`（spread 不均衡度），失败时自动调整参数重试。在 200 种非磁体材料上宣称 97.5% 自动成功且 $E_F+2\text{ eV}$ 内能带距离中位约 1–2 meV。
  - **2025 扩展（`arXiv:2507.06840` + `1c0115c` 源码核查）**：
    - **SOC**：采用全相对论赝势的 $j$-依赖旋量 PAO（PseudoDojo 0.4 / modified-pslibrary），对应 `workflows/wannier90.py` 与 `bands.py`；当赝势缺高角动量轨道（导致导带投影不足）时，自动**补充氢原子轨道投影子（hydrogenic projectors）**提高稳健性。
    - **共线磁性**：在无 SOC 时将自旋向上/向下**彻底拆成两套独立无自旋计算**，分别 Wannier 化后再合并能带（`utils/collinear.py`、`utils/bands/collinear.py`）。
    - **非共线磁性**：采用与 SOC 相同的二分量旋量工作流，**不强加 TRS 约束**，通过新增 `MagneticStructureData`（`data/structure.py`）传入磁矩配置。在 16 个磁性体系（含 bcc Fe、AFM $\text{Mn}_2\text{F}_4$、非共线 AFM $\text{IrMn}_3$）与 161 个 SOC 体系上验证。
  - **源码实现关键事实**：整套工作流**强绑定 AiiDA 数据库 + Quantum ESPRESSO (`pw.x`, `projwfc.x`, `pw2wannier90.x`) + Wannier90**；`utils/scdm.py` 还包含 Vitale 2020 的 `fit_scdm_mu_sigma` 拟合。
  - **实测状态**：未在本组运行（需整套 AiiDA+QE 基础设施）；本组在 `jobs/job_scdm_entanglement.jl` 中曾写过简化版 AO 项目度冻结近似，但未与原版 Wannier90 `dis_proj_froz` 对账。
- **8 问逐答**：
  1. **已实现功能**：全自动高通量 DFT→Wannier90 流水线（协议化 SCF/NSCF/open_grid/projwfc/pw2wannier90/wannier90）、SCDM 自动定参、PDWF（非磁/SOC/共线磁/非共线磁）、自动优化与失败重试（`Wannier90OptimizeWorkChain`）、能带距离评估。
  2. **输入、规模、维度、自旋**：输入仅为晶体结构 + QE 赝势（UPF）；小原胞高通量规模（平面波 DFT 瓶颈）；1D/2D/3D（以 3D 体相为主）；覆盖非磁、SOC、共线磁、非共线磁。
  3. **是否支持非正交 AO 基**：**否**（基于平面波 QE + 赝势 PAO）。
  4. **自动化 vs 人工输入**：在“全价带+低导带（PAO 空间）”任务上高度自动化；但**不支持用户任意指定紧凑少带子空间**（如只要平带或特定 4–12 带低能模型，PDWF 天生绑定全部赝势 PAO 维数！）。
  5. **直接调用 vs 移植**：**不能直接调用**（绑定 QE+AiiDA + 非商用限制许可）；**高度值得移植算法思想**到 AutoWannier：① 在非正交 AO 基下直接用 $S$-正交化（Löwdin）AO 子集定义精确项目度 $p_{n\mathbf{k}}$（比平面波还自然，DeepH 天然就有 AO 基）；② 2025 版的共线拆通道 / 非共线去 TRS 架构；③ `optimize.py` 的 spread imbalance 检测与自动回退逻辑；④ 底层解纠缠直接调 Wannier90 v4 的 `dis_proj_min/max`。
  6. **限制**：**Non-Commercial 限制性许可**（禁止直接复制代码进 MIT 开源包）；重依赖 AiiDA/PostgreSQL/RabbitMQ/QE；只能做全 PAO 维数模型，无法直接给出万原子少带模型。
  7. **与 AutoWannier 的重复**：AutoWannier 的 `jobs/job_scdm_entanglement.jl` 近似实现了 `dis_proj_froz`，`workflow/selection.py` 近似对标 `Wannier90OptimizeWorkChain`。
  8. **能否替代 AutoWannier**：**否**。面向 QE 平面波全 PAO 高通量，完全不处理 DeepH 稀疏 AO 哈密顿量，也不支持紧凑少带建模。

---

### 2.6 SCDM-k 与 SCDM-M

- **论文与代码**：
  - **SCDM-k**：A. Damle, L. Lin, L. Ying, *J. Chem. Theory Comput.* 11, 1463 (2015) & *Multiscale Model. Simul.* 15, 1179 (2017) ([arXiv:1703.06958](https://arxiv.org/abs/1703.06958))；V. Vitale, G. Pizzi, A. Marrazzo, J. R. Yates, N. Marzari, A. A. Mostofi, *npj Comput. Mater.* 6, 66 (2020) ([arXiv:1909.00433](https://arxiv.org/abs/1909.00433))。代码：[`asdamle/SCDM`](https://github.com/asdamle/SCDM) (`master@c9c5793`, 2018-12-07, MIT, MATLAB 参考脚本)；生产级平面波实现在 Quantum ESPRESSO `PP/src/pw2wannier90.f90` (GPL-2) + `aiida-wannier90-workflows/utils/scdm.py`。
  - **SCDM-M**：E. G. Fuemmeler, A. Damle, R. A. DiStasio Jr., *Selected Columns of the Density Matrix in an Atomic Orbital Basis I: An Intrinsic and Non-Iterative Orbital Localization Scheme for the Occupied Space*, *J. Chem. Theory Comput.* 18, 2862 (2022) ([arXiv:2108.06399](https://arxiv.org/abs/2108.06399))。无官方独立开源包（论文在量子化学软件 Q-Chem 内部实现）。
- **论文宣称 vs 源码实现 vs 实测状态**：
  - **SCDM-k**：对实空间网格波函数 $\Psi_{\mathbf{k}_0}^\dagger$（纠缠时乘权重 $f(\varepsilon) = \frac{1}{2}\operatorname{erfc}((\varepsilon-\mu)/\sigma)$）做列主元 QR（QRCP）选锚点列，再向全 BZ 传播并做 Löwdin 正交化。无迭代、无初始投影猜测，但纠缠带对 $(\mu,\sigma)$ 敏感（Vitale 2020 用项目度拟合自动定 $(\mu,\sigma)$）。
  - **SCDM-M（源码与理论精确核对）**：在非正交 AO 基下，投影密度矩阵不是 $P=CC^\dagger$，而是带度规的 Mulliken 密度矩阵 $\bar{P} = P S = C C^\dagger S$（满足 $\bar{P}^2 = \bar{P}$）。Fuemmeler et al. 区分三种变体：**SCDM-G**（对 $C^\dagger$ 做 QRCP，忽略非正交性）、**SCDM-L**（对 $C^\dagger S^{1/2}$ 做 QRCP，需昂贵 $S^{1/2}$）、**SCDM-M**（对 $\bar{P} = PS$ 等价即对 $(S C)^\dagger$ 做 QRCP，避免 $S^{1/2}$ 而保留非正交度规，随后对选中列做 $S$-加权对称正交化）。原论文仅做分子 Γ 点占据态；AutoWannier 将其自然推广到周期 k 空间加权版（$Y_{\mathbf{k}} = S(\mathbf{k}) C(\mathbf{k})$，稀疏矩阵乘只需 $O(\text{nnz}(S)\cdot n_b)$）。
  - **实测状态**：本组已在 26 个二维材料与 MoS74/TBG76/148/1084 上广泛实测自研 k-SCDM-erfc 与 k-SCDM-M（MoS74 0.0004 meV，TBG76 0.14 meV，TBG148 0.29 meV）。
- **8 问逐答**：
  1. **已实现功能**：无迭代自动初值与单步 Wannier 化（孤立带直接高质量，纠缠带配 erfc/gaussian 权重作初值）。
  2. **输入、规模、维度、自旋**：SCDM-k 需实空间网格波函数（小原胞平面波）；SCDM-M 只需 AO 系数 $C(\mathbf{k})$ 与稀疏 $S(\mathbf{k})$，可无缝扩展到万原子少带（矩阵维度 $N_{\text{ao}} \times n_b$）；1D/2D/3D 通用；SOC 需旋量成对处理（防破坏 Kramers 简并，见 AutoWannier `spinor_rules.jl`）。
  3. **是否支持非正交 AO 基**：SCDM-k 原版不支持；**SCDM-M 专门为非正交 AO 基设计**。
  4. **自动化 vs 人工输入**：孤立带全自动；纠缠带仍需定 $(\mu, \sigma)$ 或外窗与 $n_w$（可由 Vitale 项目度拟合或 AutoWannier 模块 7 自动选）。
  5. **直接调用 vs 移植**：无现成可直调的周期稀疏 SCDM-M 库；**保留 AutoWannier 自研的 Julia 稀疏 k-SCDM-M**，同时确保全部路径统一用 `Y = S * C`（消除旧小原胞路径里忽略 $S$ 的 SCDM-G 残留与 3 处 `Matrix(S)` 稠密化）。
  6. **限制**：全带时对 $N_{\text{ao}} \times N_b$ 做 QRCP 内存和耗时随 $N_{\text{ao}} N_b^2$ 增长，因此大体系必须走少带（$n_b \sim O(10\text{–}10^2)$）；强纠缠或拓扑阻碍下仅靠单步 SCDM 精度不足，必须接解纠缠/MLWF。
  7. **与 AutoWannier 的重复**：AutoWannier 本身已实现 k-SCDM、erfc/gaussian 权重与 SCDM-M，无需外部再引入。
  8. **能否替代 AutoWannier**：**否**。SCDM-M 只是初始化/单步构造算法，不是完整工具包。

---

### 2.7 Spread-balanced Wannier Functions（ASE 实现）

- **论文与代码**：
  - 论文：P. F. Fontana, A. H. Larsen, T. Olsen, K. S. Thygesen, *Spread-balanced Wannier functions: Robust and automatable orbital localization*, *Phys. Rev. B* 104, 125140 (2021), [arXiv:2107.01722](https://arxiv.org/abs/2107.01722)。
  - 代码：Atomic Simulation Environment (ASE) [`ase/dft/wannier.py`](https://gitlab.com/ase/ase/-/blob/master/ase/dft/wannier.py) & `ase/dft/wannier_state.py` (`master@1132f4f7`, v3.30.0, 2026-12-05, **LGPL-2.1-or-later**)。
- **论文宣称 vs 源码实现 vs 实测状态**：
  - **论文 vs 源码差异核查**：论文探讨了两类抑制“离群弥散 Wannier 函数”的泛函——① 非线性函数 $f(|Z_{\alpha,nn}|^2)$（$\sqrt{x}$、erf、sigmoid）和 ② 方差惩罚项。**但核查 ASE 最新 `ase/dft/wannier.py` 源码（`get_functional_value`）确认：ASE 仅实现了 `functional='std'` 与 `functional='var'`（即 $\sum_w a_w - N_w \operatorname{Var}(a_w)$，其中 $a_w = \sum_I w_I |Z_{I,ww}|^2$）**，并未合并论文中的 sigmoid/erf 非线性泛函。
  - 源码确认 ASE 的 `Wannier` 类还内置了自动选 $n_w$ 与部分占据 Wannier（POWF，`fixedenergy`/`fixedstates`）流程，但优化器仅为 Python 循环的 `steepest_descent` / `md_min`，接口紧耦合 ASE `calc` 对象（主要是 GPAW）。
  - **实测状态**：未在本组实测。
- **8 问逐答**：
  1. **已实现功能**：部分占据/全占据 Wannier 局域化、`std` 与 `var`（spread-balanced）泛函及解析梯度、简单 SCDM/原子轨道初值。
  2. **输入、规模、维度、自旋**：输入为 ASE `calc`（GPAW 等提供 `get_wannier_localization_matrix`）；仅限小原胞；1D/2D/3D；源码 `spin=0` 仅支持无自旋或共线单通道，**不支持 SOC 与非共线旋量**。
  3. **是否支持非正交 AO 基**：**否**（依赖 DFT `calc` 输出正交 Bloch 重叠 $Z$）。
  4. **自动化 vs 人工输入**：有自动选 $n_w$ 启发式（按最大单轨道 spread 阈值迭代增加 $n_w$），但需用户指定 `fixedenergy`/`fixedstates`；无独立 k 点误差验收或假带检测。
  5. **直接调用 vs 移植**：**不直接调用**（GPAW 绑定、Python 慢优化器、无 SOC）；**非常容易移植其方差惩罚项**（约 40 行解析泛函+梯度）到 AutoWannier `spread_functional.jl`，作为 `spread_form="balanced"` 可选形式，专门用于抑制大 $n_w$（$>50$）或缺陷超胞中个别 WF 过度弥散的问题。
  6. **限制**：LGPL-2.1 许可（移植纯数学公式无许可传染）；Python 串行实现慢；不支持非共线/SOC 与稀疏大体系。
  7. **与 AutoWannier 的重复**：基础 MLWF 与 SCDM 重叠；**方差均衡泛函（`var`）是 AutoWannier 目前没有的增量特性**（AutoWannier 现有 `standard` 和 `log`，没有显式方差项）。
  8. **能否替代 AutoWannier**：**否**。

---

### 2.8 metaWann

- **论文与代码**：
  - 论文：S. Tiwari, B. Cucco, V.-A. Ha, F. Giustino, *Meta-optimization of maximally-localized Wannier functions*, *npj Comput. Mater.* (May 2026), [arXiv:2604.02576v2](https://arxiv.org/abs/2604.02576) (2026-04-08)。
  - 代码：无 GitHub/GitLab/PyPI 公开包，仅随论文提供 **Code Ocean 复现胶囊** [`codeocean.com/capsule/2837024/tree`](https://codeocean.com/capsule/2837024/tree)（无法通过常规 git/pip 依赖）。
- **论文宣称 vs 源码实现 vs 实测状态**：
  - 核查 `arXiv:2604.02576v2` 原文 Methods 与 Results：把 Wannier90 视为黑箱映射 $\mathcal{W}: U^0 \mapsto \arg\min_U \Omega(U)$，外层用无梯度全局优化器——**差分进化（DE）或贝叶斯优化（BO）**——在 5 维左右超参空间（内/外解纠缠能窗 + 离散初始投影类型）上最小化带约束惩罚的复合损失（能带插值 RMS + spread + 超界惩罚 $\lambda_j \theta(\eta_j - N_j)$）。
  - 论文在 3D Si（6×6×6 粗网达亚 meV 导带精度，发现 $sp^3d^2$ 优于常规 $s+d$）、2D 单层 $\text{MoS}_2$、1D 碳纳米管上展示了高精度与加速 EPW/aiBTE 输运计算。
  - **关键限制**：每次目标评估都要完整跑一次 Wannier90（数十至数百次内层评估），论文虽宣称“普适元优化层”，但**仅验证小原胞非磁无 SOC 平面波体系（Si/$\text{MoS}_2$/CNT）**，未验证大超胞、SOC、磁性或非正交 AO。
  - **实测状态**：未下载 Code Ocean 胶囊实测。
- **8 问逐答**：
  1. **已实现功能**：Wannier90 外层的 DE/BO 超参搜索脚本（优化能窗与初始投影），计算能带 RMS + spread 约束损失。
  2. **输入、规模、维度、自旋**：输入为 QE + Wannier90 文件；仅小原胞；测试了 1D/2D/3D；正文基准为无自旋/非磁。
  3. **是否支持非正交 AO 基**：**否**。
  4. **自动化 vs 人工输入**：自动搜索内外能窗与初始投影；仍需人工给定目标能带范围、k 网格、候选投影词典、损失权重与评估预算。
  5. **直接调用 vs 移植**：**不调用也不移植代码**（无正式开源包、黑箱反复调用 W90 对大体系太贵）；仅**借鉴其带惩罚项的复合损失函数形式**（把 spread、假带、最大误差作为硬/软约束写进模块 7/9 的评分函数）。
  6. **限制**：分发渠道仅为 Code Ocean 胶囊，缺乏标准包维护与许可证声明；黑箱全局搜索样本复杂度高，不适合千–万原子体系（AutoWannier 的缓存 + 多保真度短跑筛选更省算力）。
  7. **与 AutoWannier 的重复**：定位与 AutoWannier 模块 7（外窗/$n_w$/初值自动选择，如“方案 A 短跑筛选”）直接对标。
  8. **能否替代 AutoWannier**：**否**。只是 Wannier90 的外层超参搜索器，没有非正交 AO、稀疏求解或大体系能力。

---

### 2.9 PAOFLOW、HopTB.jl、WannierTools、WannierBerri

这一组四个项目均为**紧束缚/Wannier 下游或替代建模拟合工具**，逐项核查源码如下：

#### (A) PAOFLOW
- **论文与代码**：M. Buongiorno Nardelli et al., *Comput. Mater. Sci.* 143, 462 (2018); F. T. Cerasoli et al., *Comput. Mater. Sci.* 200, 110828 (2021)｜[`marcobn/PAOFLOW`](https://github.com/marcobn/PAOFLOW) (`master@df6d02d`, v3.0.1, 2026-11-14, **GPL-3.0-or-later**)。
- **源码实况**：并非 Wannier90 MLWF，而是把平面波 DFT（QE `projwfc` / VASP）直接投影到赝原子轨道（PAO）并做平滑截断构造紧凑 TB（ACBN0 路线）。**2026 年新增 `SparsePAOFLOW.py`（880 行）**，支持在稠密小原胞建好 PAO 哈密顿量后做稀疏超胞扩胞（`doubling_Hamiltonian`）与稀疏内窗求解，MPI 并行，含输运、光学、电声、磁性质、SOC/磁性。
- **8 问要点**：(1) PAO 投影建 TB + 大量物性后处理；(2) 输入强绑定 QE/VASP（**不读 DeepH 格式**），稀疏模式仅从稠密原胞扩胞而来，1D/2D/3D，支持 SOC/共线/非共线；(3) **不直接处理 DeepH 非正交 $H/S$**（自己从平面波投影构造正交 PAO 哈密顿量）；(4) `projectability` 截断阈值等需设定；(5) **不调用也不移植**（DeepH 本身已在 AO 基下，走 PAO 平面波投影完全绕远路，且 GPL-3）；(6) GPL-3、绑 QE/VASP；(7) 与 AutoWannier 物性下游重叠、建模路径不同；(8) **不能替代 AutoWannier**。

#### (B) HopTB.jl
- **论文与代码**：徐勇组自研，[`HopTB/HopTB.jl`](https://github.com/HopTB/HopTB.jl) (`main@23cfe67`, v0.8.2, **最后提交 2023-11-18，已实质停更**，**MIT**)。
- **源码实况**：原生 Julia 紧束缚计算库，`TBModel` 原生支持**正交与非正交**模型（存 `hoppings`, `overlaps`, `positions` 三套实空间字典），有 `src/interface.jl`（读 OpenMX/Wannier90/FHI-aims）与能带、DOS、费米面、光学（shift current）、反常霍尔、拓扑、Floquet 模块。AutoWannier 已在 `scdm2hoptb/` 中使用它（但目前把位置矩阵置零，只能算能带/DOS）。
- **8 问要点**：(1) 紧束缚能带/DOS/Berry/光学/拓扑计算；(2) 输入为 W90/OpenMX/内存 `TBModel`，小/中规模稠密，1D/2D/3D，支持自旋（用户构造）；(3) **支持非正交模型**；(4) 纯后处理库，**无任何 Wannier 化功能**；(5) 仅保留为模块 10 的**可选 Julia 导出格式**，不作为主下游（已停更 3 年，社区标准与性能均不如 WannierBerri/WannierTools）；(6) MIT 许可无冲突，但长期未维护；(7) 零重复（下游工具）；(8) **不能替代 AutoWannier**。

#### (C) WannierTools
- **论文与代码**：Q. Wu, S. Zhang, H.-F. Song, M. Troyer, A. A. Soluyanov, *Comput. Phys. Commun.* 224, 405 (2018)｜[`quanshengwu/wannier_tools`](https://github.com/quanshengwu/wannier_tools) (`master@362171c`, 2025-06-09, **GPL-3.0**)。
- **源码实况**：Fortran + MPI 拓扑物性计算事实标准，核查 `src/` 确认涵盖 Wilson loop / Wannier 电荷中心（`wanniercenter.f90`, `wanniercenter_adaptive.f90`）、$Z_2$/Chern 数、外尔/狄拉克节点搜索（`findnodes.f90`）、半无限表面格林函数与费米弧（`surfgreen.f90`, `fermiarc.f90`）、反常霍尔/轨道霍尔/磁电阻、以及稀疏 HR Lanczos 求解大条带/厚板（`sparse.f90`, `lanczos_sparse.f90`）。
- **8 问要点**：(1) 拓扑不变量、表面态、能带、输运、朗道能级；(2) 输入为 `wannier90_hr.dat` 或稀疏 HR，体相/板层/纳米带（1D/2D/3D），支持无自旋/SOC/磁性；(3) **不支持非正交 $S(R)$**（假定正交 Wannier 基）；(4) 纯后处理，需人工写 `wt.in`（含 `NumOccupied`、k 路径、表面方向）；(5) **直接通过标准 `_hr.dat` 文件调用为拓扑下游与回归验证器**（阶段 0/3 验收读回一致性与 $Z_2$）；(6) **GPL-3.0**，仅走文件/外部进程；(7) 零重复（AutoWannier 不应自写拓扑不变量）；(8) **不能替代 AutoWannier**。

#### (D) WannierBerri
- **论文与代码**：S. S. Tsirkin, *npj Comput. Mater.* 7, 33 (2021); D. Destraz / S. Tsirkin et al. (2024–2026 SAWF/Wannierisation 扩展)｜[`wannier-berri/wannier-berri`](https://github.com/wannier-berri/wannier-berri) (`master@6e70854`, **v26.11**, 2026-12-04, **GPL-2.0**)。
- **源码实况（重要新发现）**：WannierBerri 已不只是插值后处理器！核查最新 `v26.11` 源码发现其新增了：
  - `wannierberri/wannierisation/`（`wannierise.py` 442 行）：完整的 SMV 解纠缠 + MLWF + **不可约布里渊区对称性适配 Wannier 化（`SymmetrizerSAWF` in `symmetry/sawf.py` 1039 行）**；
  - `wannierberri/symmetry/projections_searcher.py`（`EBRsearcher` 461 行）：基于基本能带表示（EBR）自动搜索与晶体对称性兼容的初始投影组合！
  - `wannierberri/system/`：支持 `_hr.dat`、`system_tb.py`（`_tb.dat`）、`system_w90.py`（`.chk`+`.mmn`+`.spn`+`.uHu`）、`system_sparse.py`、MDRS、自适应 k 网格加密、Berry 曲率/AHC/SHC/光学/轨道磁化/旋光/对称化 `sym_wann_2.py`。
- **8 问要点**：(1) 高性能 Wannier 插值与量子几何/光学/输运计算 + 新版内置 SAWF/EBR 自动投影搜索与解纠缠；(2) 输入为 W90 文件（`_hr.dat`, `_tb.dat`, `_wsvec.dat`, `.chk`, `.mmn`, `.amn`）或 DFT 不可约波函数，小/中模型规模，1D/2D/3D，全自旋类型；(3) **不支持非正交 AO 基 $H/S$ 与稀疏大体系求解**；(4) `EBRsearcher` 能自动寻找对称性兼容的投影组合（小原胞非常有用），但仍需 DFT 不可约表示输入；(5) **直接通过标准 `_hr.dat`/`_tb.dat`/`_wsvec.dat` 文件调用作量子几何/光学主下游与阶段 0 输出校验真值器**；其 `EBRsearcher` 可在阶段 3 视需求通过外部脚本参考，**不 import 进 MIT 核心**；(6) **GPL-2.0**，仅走文件/外部进程；(7) 其 `wannierisation/` 仅面向小原胞正交 Bloch 输入，与 AutoWannier 的 DeepH 非正交+大体系管线互补；(8) **不能替代 AutoWannier**。

---

### 2.10 大规模稀疏广义本征求解与谱投影方法

针对 DeepH 非正交体系 $H(\mathbf{k}) C = S(\mathbf{k}) C E$（维度 $N_{\text{ao}} = 10^3 \text{–} 10^5+$，稀疏度 $<1\%$，仅需费米能附近 $O(10\text{–}200)$ 条内部本征态），核查了 5 类主流库源码：

| 方法 / 软件 | 版本 / Commit | 许可证 | 支持广义 $(H,S)$ 内部窗？ | 返回 Bloch 本征矢 $C$？ | 并行与规模 | 对 AutoWannier 的结论 |
|---|---|---|---|---|---|---|
| **MKL Pardiso (OOC) + ARPACK**（当前 AutoWannier & 旧 DeepH-pack `sparse_calc.jl`） | `Pardiso.jl 1.0.1`, `Arpack.jl 0.5.4` | MIT 包装 + MKL 免费运行时 | **是**（移位求逆 + 惯性计数） | **是** | 单节点多线程 + 盘上分解（OOC）；**已实测 TBG11164 (145k, 3.3 h/k, 45.5 GiB)** | **保留作单节点默认稀疏后端**；修掉 `diag_lock` 与 `Matrix(S)`，支持多节点按 k 点并行 |
| **PETSc / SLEPc**（Krylov-Schur + MUMPS/SuperLU_DIST；**SIPs 谱切片**；**CISS 围道积分**） | `slepc@870dd27` (2026-12-06)；亦被 `DeepH-dock` `hamiltonian_petsc.py` 封装 | **BSD-2**（直调 SLEPc）；`DeepH-dock` 封装为 GPL-3 | **是**（原生支持复埃尔米特广义本征、移位求逆、SIPs 精确区间切片与 CISS） | **是**（分布式向量，可收集） | **多节点 MPI**，跨节点分担分解内存；单 k 点已在 AutoWannier 对照通过 | **直接调用作多节点稀疏后端**（优先直接封装 `petsc4py`/`slepc4py` 保持 BSD-2/MIT 兼容，也可子进程调 `DeepH-dock`）；大区间优先开 SLEPc-SIPs 或 CISS |
| **FEAST / PFEAST** | v4.0 (`arXiv:2002.04807`, Polizzi 2020) | **BSD-3** | **是**（复平面围道积分谱投影，直接求 $[E_{\min}, E_{\max}]$ 内全部态） | **是** | 3 级 MPI 并行（区间 × 围道点 × 线性求解器）；v4.0 支持残差逆迭代与低精度加速 | **暂不单独引入**。原因：每个围道点仍需解复移位稀疏线性方程 $(z_j S - H)^{-1}$，单点内存与移位求逆相当；而 **SLEPc 已内置同算法 `EPS_CISS`**（`src/eps/impls/ciss/ciss.c`），统一走 SLEPc 即可，不增加 Fortran 编译栈 |
| **ELSI**（含 **ELPA / PEXSI / NTPoly / SLEPc-SIPs**） | `elsi_interface@4ef5ddb` (2026-11-23) | **BSD-3**（ELPA 为 LGPL-3） | ELPA 稠密全谱；PEXSI/NTPoly 仅求密度矩阵/绿函数 | **PEXSI/NTPoly 不返回本征矢**；ELPA 稠密可返回 | 大规模 MPI；ELPA 稠密可扩展至 $N\sim 5\times 10^4$ 但通信/内存仍 $O(N^2)$ | **不采用 PEXSI/NTPoly**（无法提供 Bloch 态 $C_{n\mathbf{k}}$ 做 $M_{mn}$ 与 Wannier 化）；**ELPA 仅在 $N_{\text{ao}} \in [3000, 15000]$ 且用户明确要全带模型时有参考价值**，少带主线远不如稀疏移位求逆/SLEPc |
| **ChASE**（Chebyshev 滤波子空间迭代） | `ChASE@bab36f9` (2026-11-26) | **BSD-3** | **不适合内部窗广义本征**（源码 `chase_cpu.hpp` 主攻标准埃尔米特极值态；广义问题需先稠密 Cholesky 化简 $S=LL^\dagger$ 破坏稀疏性，且 Chebyshev 多项式对 145k 维谱中间 4 条窄平带阶数爆炸） | 是（极值态） | MPI + GPU | **不采用**。物理场景不匹配（我们要谱中间极窄能量窗的稀疏广义本征，不是谱底端 10% 稠密标准本征） |

- **关于“免对角化谱投影（实空间直接下折）”的诚实评估**：
  - PEXSI、NTPoly 或多项式谱滤波投影到 AO 子集（如归档记录中的 S5 构想）在**有大能隙孤立价带**时能做到 $O(N)$ 构造密度矩阵，但对于**纠缠能带、金属、或极窄间隙的莫尔平带**（如 TBG11164 平带下方间隙仅 0.009 meV），多项式滤波阶数 $d \propto \Delta E_{\text{full}}/\Delta E_{\text{gap}} \sim 10^6$，完全不可行；且构造精确 $M_{mn}(\mathbf{k},\mathbf{b})$ 与验证单带误差仍需目标态本征矢。因此，**千–万原子主线应坚定走“稀疏移位求逆 / SLEPc（含 SIPs/CISS）+ 盘上缓存”**，不要在现阶段重开实空间免对角化研究支线。

---

## 3. 回答第一轮汇报所需的核心调研结论（对应指令 §八 问题 1、3、4）

1. **哪些问题学界已经解决，我们不必重做？**
   - 标准 Wannier90 文件格式 I/O（`_hr.dat`/`_tb.dat`/`_wsvec.dat`/`.chk`/`.spn`）与三维 Wigner–Seitz / MDRS 折回（`WannierIO.jl` + `Wannier.jl`，MIT）；
   - 给定 $(E, M, A)$ 后的标准 SMV 解纠缠、PDWF 项目度冻结、MLWF、SLWF、SAWF（`Wannier90 v4` LGPL-2.1 库接口；`Wannier.jl` MIT）；
   - 多 DFT 软件到 DeepH v1 格式转换、AO 位置矩阵 `position_matrix.h5` 计算（`DeepH-dock`，子进程调用）；
   - 多节点分布式稀疏广义本征求解与谱切片/围道积分（`PETSc/SLEPc`，BSD-2）；
   - 全部下游拓扑与量子几何物性计算（`WannierTools`、`WannierBerri`，标准文件对接）。
2. **哪些功能可以直接复用外部项目？**
   - **立即可接（同语言 MIT / 零编译障碍）**：升级 `Wannier.jl` 至 `v0.4.0` + `WannierIO.jl` 至 `v0.3.0`，接管标准输出、WS/MDRS 折回、B1 壳层与固定子空间 MLWF 对照；
   - **阶段 2 接入（动态链接 LGPL-2.1 / BSD-2）**：`Wannier90 v4` C/Fortran 库（`libwannier.so`）作 SMV/PDWF/SAWF 后端；`petsc4py`/`slepc4py`（或子进程 `DeepH-dock`）作多节点稀疏求解后端；`WannierBerri`/`WannierTools` 作输出读回校验与下游；
   - **少量公式移植**：ASE `spread-balanced` 方差惩罚项（~40 行）、PDWF 2025 的 AO 项目度计算与磁性/SOC 分支策略。
3. **哪些问题确实需要我们自己解决？**
   - **DeepH 非正交 AO → Wannier 核心桥梁**：v0/v1 全格式统一与校验（含共线磁性自动拆通道与 TRS 残差检测）、无稠密化稀疏 $S\cdot C$ / $M_{mn}(\mathbf{k},\mathbf{b})$ / AO 项目度 / 稀疏 k-SCDM-M；
   - **千–万原子稀疏求解调度与共享缓存契约**：单节点 Pardiso-OOC 与多节点 SLEPc 统一后端接口、逐 k 点检查点与跨枚举缓存复用；
   - **自动数值选参、诊断与恢复控制器（模块 7 & 9）**：三维自动 k 网格收敛、少带外窗/$n_w$ 缓存短跑筛选、假带与目标态漏出检测及自动恢复策略；
   - **强 SOC 非磁体系的严格 TRS/辛流形约束**（外部库普遍缺失）与 **AO `position_matrix.h5` → 精确 Wannier 位置/自旋算符变换**（阶段 4）。
