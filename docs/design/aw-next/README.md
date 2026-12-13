# AutoWannier 架构诊断、软件化蓝图与原型设计文档

本文档集针对 [`AutoWannier-research`](../../../README.md)（分支 `dev-lws`，基线提交 `a681d6a`）开展源码级技术剖析，系统回答以下三个核心问题：

1. **为什么当前系统更像“规则驱动的专家系统”而非通用软件？**（见 [01_current_diagnosis.md](01_current_diagnosis.md)）
2. **如何从评价指标、求解器与优化器层面重构数学与算法底座？**（见 [02_evaluation_and_solver_redesign.md](02_evaluation_and_solver_redesign.md)）
3. **如何面向真实可用软件（并完整覆盖 `deeph` 生态）设计目标架构与迁移路线？**（见 [03_software_architecture_and_deeph.md](03_software_architecture_and_deeph.md) 与 [04_verification_checklist.md](04_verification_checklist.md)）

---

## 执行摘要（Executive Summary）

### 1. 当前核心症结
`AutoWannier-research` 已经在多个特定体系（二维材料、三维金属/半导体、缺陷超胞、TBG1084/11164 莫尔超胞、非磁 SOC 与倾斜铁磁金属）上验证了“DeepH 原子轨道哈密顿量 → 自动 Wannier 紧束缚模型”的可行性，但其工程形态本质上仍是**经验阈值驱动的科研脚本集合**：

- **控制流专家化**：主控脚本 `workflow/fewband.jl`（2385 行）通过 8 个硬编码阶段（PDWF-first → Phase 1 → Phase 2a/2a-bis/2b/2c/2d/2e → Polish → Phase 3）和大量经验门控（如 `sparse_frozen`、`is_soc_trs`、`pd_strong`、`skip_bad_primary`、`_auto_select_target` 阈值树）驱动计算；外围调优器 `workflow/agent_tuner.py` 的 `propose_rules_action` 则是 5 分支 `if/elif` 状态机。
- **平台与求解器锁死**：惯性计数与稀疏内点求解（`workflow/inertia.jl:25`、`jobs/near_fermi.jl:34`）强绑定 `MKLPardisoSolver()`，导致在 Apple Silicon、ARM 节点或无 Intel MKL 的标准环境中直接失效。
- **评价口径狭窄且脱节**：主验收函数 `judge_quality`（`workflow/fewband_lib.jl:602-614`）仅检查 `target_rms_meV`、`unmatched_targets` 和 `ghosts_total` 三项能带指标，既忽略轨道特征保真度、展宽 $\Omega_n$、实空间衰减 $H_W(\mathbf{R})$ 和位置算符质量（缺失 `position_matrix.h5` 时有限差分近似在 hBN 上导致 25–43% Berry 曲率误差仍返回退出码 `0`），又与独立后处理 `tools/physics_check.py` 脱节。
- **DeepH 生态与入口分裂**：`./autowannier`（fewband 主线）与 `autowannier.py`（Route A 历史入口）并存；`tools/evaluation.py` 仅支持 DeepH v0，而 `workflow/deeph_v1.jl` 遇 `split_hkb` 分片直接报错，`workflow/dock_bridge.jl:8` 硬编码个人集群路径。

### 2. 软件化转型总览

为在不破坏原始仓库（受 `w003` 断联回退策略 R3 约束，**严格保持 `AutoWannier-research/` 只读**）的前提下提供可落地、可验证的软件方案，我们在 `/Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace` 下构建了“**蓝图文档 + 可运行 Python 软件原型**”双轨交付：

| 维度 | 当前状态（`AutoWannier-research` @ `a681d6a`） | 目标软件架构（蓝图 + `autowannier_prototype`） |
|---|---|---|
| **包形态与入口** | `./autowannier`（sh+Julia）与 `autowannier.py`（Python+Julia）双入口；无 `pyproject.toml` | 统一安装型 Python 包 `aw_next`（`python3 -m aw_next {validate,build,check}`），显式 TOML 配置契约与退出码 `0..4` |
| **输入抽象（R2）** | `solver_inputs.jl` / `deeph_v1.jl` / `tools/evaluation.py` 各自解析，缺统一 IR | 统一 `DeepHAdapter` → 规范 `TightBindingIR`，原生覆盖 DeepH v0（含 `{'r','i'}` 复合类型）、DeepH v1（含 `position_matrix.h5` 与 spinful 重叠变体）、`split_hkb` 检测及 `DeepH-dock` 桥接 |
| **本征求解器** | `MKLPardisoSolver` 硬耦合，无便携稀疏回退 | 可插拔 `EigensolverBackend`：`DenseScipyBackend`（`eigvalsh`/`ldl` 精确惯性）、`SparseShiftInvertBackend`（`splu`+`eigsh` 自适应包络）、`ExternalSubprocessBackend`（PETSc/SLEPc 协议） |
| **搜索与优化** | Phase 1–3 硬编码级联 + `propose_rules_action` | 统一 `CandidateGenerator` + 多保真度 `SuccessiveHalvingScheduler` + `search_log.jsonl` 溯源 + Stiefel CG/L-BFGS 与 Cauchy-Schwarz 重叠压缩 |
| **评价与物理门控** | 仅 3 项能带阈值；`check` 与主验收割裂 | 五维 `Evaluator`（谱保真/Fermi 加权 $\eta_2$、距离受限匹配、展宽与 $H_W(\mathbf{R})$ 衰减、轨道特征与 TRS/位置算符门控、下游物理检查）与 Selection/Holdout 严格隔离 |

---

## 文档导航

| 文档 | 核心主题 | 关键内容 |
|---|---|---|
| [01_current_diagnosis.md](01_current_diagnosis.md) | 现状深度诊断 | 代码库解剖（双入口与分支盘点）、逐行源码实证“专家系统”症结、指标/求解器/DeepH/工程化四维瓶颈 |
| [02_evaluation_and_solver_redesign.md](02_evaluation_and_solver_redesign.md) | 评价指标与求解器重构 | 五维评价与门控分离设计、去 MKL 化 `EigensolverBackend` 体系、多保真度调度器、连续化初始化与实空间正则 |
| [03_software_architecture_and_deeph.md](03_software_architecture_and_deeph.md) | 软件架构与 DeepH 生态 | `aw_next` 分层模块架构、`TightBindingIR` 与 DeepH v0/v1/`split_hkb`/`DeepH-dock`/xDeepH-UMM 适配、阶段迁移路线与契约对齐 |
| [04_verification_checklist.md](04_verification_checklist.md) | 逐项对照检查与验证清单 | R1/R2/R3 及全部缺陷点 → 设计章节 → 原型/未来模块 → 可执行命令与通过判据的完整追踪表 |
| [VERIFICATION_REPORT.md](VERIFICATION_REPORT.md) | 独立验证报告 | 原仓库基线校验、文档引证核验、原型自动化测试与黑盒 CLI 契约测试结果汇总 |
| [REAL_MATERIAL_BENCHMARK.md](REAL_MATERIAL_BENCHMARK.md) | 真实材料本机实测对比 | `MoTe2` 与 `MoTe2_soc` 9 组算例修复前后对比、6 项实测缺陷定位修复、与 `openmx.Band` 对照及 `feat/six-metrics-1212` 融合记录 |

---

## 快速指向：原型软件 `autowannier_prototype/`

与本蓝图配套的可运行软件原型位于仓库根目录 [`autowannier_prototype/`](../../../autowannier_prototype/README.md)（包名 `aw_next`），通过 `uv` 管理独立虚拟环境 `.venv`，支持纯 Python/NumPy/SciPy/HDF5 跨平台运行（无 Julia/MKL 亦可完整执行并在缺 `h5py` 时自动支持 `.npz`/JSON 回退）：

```sh
# 1. 进入原型目录、同步依赖并运行完整自动化测试
cd autowannier_prototype
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest -v tests

# 2. 统一 CLI 三大子命令（与原 ./autowannier 退出码 0/1/2/3/4 契约对齐）
.venv/bin/python -m aw_next validate <deeph_dir> [--config wannier.toml] [--out validate.json]
.venv/bin/python -m aw_next build <deeph_dir> -o <out_dir> --target auto --tolerance-meV 5
.venv/bin/python -m aw_next check <out_dir> [--spin-down <dn_dir>] [--kgrid 24] [--out physics_check.json]
```

关于原型模块与蓝图设计、CLI 参数、TOML 字段及错误码的逐项映射，请参阅 [03_software_architecture_and_deeph.md](03_software_architecture_and_deeph.md) 第 4 节及 [04_verification_checklist.md](04_verification_checklist.md)。
