# 并行开发分工（2026-12-11 起，用户定）

同一时间有两个 agent 往 `dev-lws` 写代码：
- **Claude**：负责自动化；它的执行者是 `agy`（Claude 通过 CLI 调用）。
- **agy-物理**：在 Antigravity 里独立运行的 agy，负责物理能力。

两边提交的作者都显示为 `lws`。本文件约定谁改什么、怎么合并，避免互相覆盖、反复合并。**两边开工前都先读本文件和 [board.md](board.md)。**

## 1. 分工

| 方向 | 负责 | 主要文件 |
|---|---|---|
| **自动化控制器**：候选生成、阶段与门控、搜索、迭代预算、候选选择、k 网格加密策略、判别实验 | **Claude** | `workflow/fewband.jl` 中 `build()` 的控制器部分（Phase 1–3、polish、refine）；`workflow/fewband_lib.jl`（预算、`choose_candidate`、`judge_quality`、`refine_kmesh`、`num_wann_candidates`） |
| **物理能力**：SOC / TRS 约束、非共线（含磁性）、自旋模式、物性自检、大体系与超胞（TBG、3D 超胞加密）、求解后端 | **agy-物理** | `workflow/spin_mode.jl`；`maximally_localized.jl` 的 TRS 流形；`jobs/job_scdm_entanglement.jl` 的 SOC / 非共线分支；`tools/physics_check.py`；`workflow/solver_backend.jl` 等大体系路径 |
| 共用文件 | 两边 | `jobs/job_scdm_entanglement.jl` 的通用部分、`kmesh.jl`、`workflow/fewband.jl` 中控制器以外的部分（输入、`construct`）、测试文件 |

- 改对方负责的文件，或者共用文件里超过约 30 行的改动：先在 `board.md` 登记，写明改哪里、为什么，再动手。
- 改了行为的同时，必须在**同一个提交**里更新相关测试。（12-11 合并时，上游改了 SOC 默认值和自旋分类，但 `soc_scdm.jl`、`spin_mode.jl` 没跟着改，全套测试因此失败。）
- 控制器里的阈值和门控归 Claude；agy-物理如果需要改，先在 `board.md` 上提需求。本阶段仅在遇到明确瓶颈时修改算法。

## 2. 分支与推送

1. 功能开发都在自己的分支上做：Claude 一侧用 `claude/<主题>` 或 `agy/<主题>`，agy-物理用 `phys/<主题>`。**不要把一连串小提交直接推到 `dev-lws`。**
2. 合入 `dev-lws` 之前：
   - `git fetch`，先把最新的 `dev-lws` 合进自己的分支；
   - 跑全套测试：`tests/release/runtests.jl`、Python 单元测试、`tests.cli.test_fewband_contract`。在 w003 上需要设置 `LD_LIBRARY_PATH=/opt/intel/compilers_and_libraries_2020.1.217/linux/mkl/lib/intel64:$LD_LIBRARY_PATH FI_PROVIDER=tcp I_MPI_FABRICS=shm`；
   - 改了默认流程的，在代表性体系上执行标准离网评估并核对 `docs/data/results.csv`。
3. 推送按 `AGENTS.md`：两个远端都推，然后核对两边头提交一致。不许强推，不许动 `main`。
4. 推送尽量攒批，每次推完在 `board.md` 写一行：提交号、内容、测试结果。

## 3. 评估口径（两边都遵守）

- 所有评估均以同一份 DeepH-UMM 哈密顿量的 AO 直接求解为参考，在**严格离网 $k$ 点**（既不在构造网格上，也不用于模型选择；大体系 $\ge 10$ 点，低对称体系用随机离网点）上按带序 1-to-1 匹配（无全局平移、能量零点取 $E_F$）计算指标。
- **不设通过/不通过硬阈值**，如实汇报全部数值（RMS、P95、Max、假带数、漏带数、压缩比、目标带宽）；金属体系目标为 $E_F$ 附近能窗内全部态（$O(1)$ 压缩比）。
- 同一体系上同一类问题失败两次，即记录为当前边界并推进下一目标，不对单一体系无休止调参。
- 所有正式结果统一经标准化脚本写入唯一数据源 `docs/data/results.csv`（同一体系存在多个 $H$ 版本时按目录名区分，仅引用最新版本）。

## 4. 集群

- 本账号最多 8 个节点。正常情况两边各最多 4 个；对方空闲时可以多用，但提交前用 `qstat` 确认。集群机时除节点规则外不另设额外配额上限。
- 作业名前缀：Claude 一侧用 `algo-*`、`x1/x2/x3-*`、`breg*`；agy-物理用 `p<编号>-*`。只能停自己的作业。

## 5. 状态文件

`docs/STATUS.md` 以 `docs/data/results.csv` 为唯一数据源；两边各写各的小节，不改对方的小节，避免合并冲突。
