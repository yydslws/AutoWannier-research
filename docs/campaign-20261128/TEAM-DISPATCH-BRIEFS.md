# 团队分任务派发书（可直接转发给 Developer / Reviewer 执行）

> 所有任务均基于已冻结的 `STEP0-INTERFACE-FREEZE.md`，严禁读取任何 `holdout/` 数据，改代码前必须先按 `PREREGISTRATION-TEMPLATE.md` 登记方案，每项任务使用独立分支与 worktree，审过且用户同意后方可合入 `dev-lws`。

---

## 派发 1：任务 ① 命令行入口（指派：Developer）

- **分支 / Worktree**：`feat/cli-final-policy`（`/home/public/dftcourse3/liwensheng/AutoWannier-task1-cli`）
- **数据目录**：`/home/public/dftcourse3/liwensheng/autowannier-data/campaign-20261128/task1-cli/`
- **前置参考**：`docs/campaign-20261128/STEP0-INTERFACE-FREEZE.md`、`experiments/final-validation/final-hybrid-rule/README.md`、`tools/final_hybrid_validation.py`、`tools/wannier_mesh_bootstrap.py`
- **工作内容**：
  1. 在 `autowannier.py`、`workflow/prepare.py`、`workflow/selection.py`、`workflow/run.py` 中实现 `select --capacity-policy final`，完全从头生成全部候选（`24×24×1` 训练制备与 `< 0.25` 容量判定 → 扫描臂 600 s 筛选 → `24×24` 四种子各 3600 s → `16×16` 四种子各 3600 s 取最小有限 $\Omega$ → `ao_bloch_seed` 逐级初始化并优化一次 3600 s → 5 候选按开发 `all_target` RMS 选单端点，同时记录 `min_omega` 对照），严禁静默复用历史缓存。
  2. 按 Step 0 第 2.5 节同步把 `Model`、`ao_bloch_seed`、`prepare`、`evaluate` 的 `mesh` 参数泛化为 3 元组（标量向后兼容），为 ⑤ 铺路。
  3. 同步确保 `workflow/solver.jl` 与 `methods/switches.py` 兼容 Step 0 第 2.2/2.3 节的新字段契约。
- **验收标准**：
  - **Layer A（确定性等价）**：固定种子与有限迭代步数（非 wall-clock），新 `select --capacity-policy final` 与旧脚本在开发集误差差别 `< 1%`。
  - **Layer B（从头端到端）**：`MoTe2`、`ZrS2`、`hBN` 从头跑，开发集全目标 RMS 与冻结开发结果差值 $\le \max(0.05\text{ meV}, 10\%)$，3/3 收敛。
  - 1 个新材料一条命令跑通；原有全部 Python/Julia 测试全过。
- **完成后提交**：分支 commit + `task1-cli` 验收报告，交 **Reviewer** 审查。

---

## 派发 2：任务 ② SOC 支持（指派：Developer，在 ① 之后）

- **分支 / Worktree**：`feat/soc-support`（基于 ① 分支，`/home/public/dftcourse3/liwensheng/AutoWannier-task2-soc`）
- **数据目录**：`/home/public/dftcourse3/liwensheng/autowannier-data/campaign-20261128/task2-soc/`
- **设计书**：严格按 `docs/campaign-20261128/DESIGN-TASK2-SOC.md` 实现
- **工作内容**：
  1. 打通 `workflow/solver.jl`、`workflow/prepare.py`、`workflow/targets.py`、`jobs/job_scdm_entanglement.jl`、`scdm_entanglement.jl` 的 spinful 链路（per-atom `[up, down]` 块排列、`S_R` 块对角扩倍、复数 $H(\mathbf{R})$ 零实部截断、旋量 Löwdin 投影度）。
  2. 实现 `paired_qr`（块列主元成对选列）与 `spin_avg_lift` 对照、偶数 WF 数 `EXTRAS_SOC = (0, 2, 4, 8, 12)`、简并团保护的偶数冻结窗（`tolerance = 5 meV`，全 k 点偶数冻结校验）与 TRIM 点 Kramers 劈裂在线审计。
  3. 在 `tests/MoTe2_soc/preprocessed` 上端到端验证，并在 `w003` 用 OpenMX 跑通 1 个强 SOC 有纠缠的二维材料（首选单层 `1T'-WTe2`，备选 `1-QL Bi2Se3`）。
- **验收标准**：
  - `MoTe2_soc` 开发集全目标 RMS **≤ 0.15 meV**；
  - 新增强 SOC 纠缠二维材料开发集全目标 RMS **< 1.0 meV**；
  - 全部 TRIM 点 Kramers 劈裂 **< 0.1 meV**；
  - 新增 `tests/release/soc_scdm.jl` 及原有全套测试通过。

---

## 派发 3：任务 ③ 子空间优化（指派：Reviewer，在 ① 之后）

- **分支 / Worktree**：`feat/subspace-opt`（基于 ① 分支，`/home/public/dftcourse3/liwensheng/AutoWannier-task3-subspace`）
- **数据目录**：`/home/public/dftcourse3/liwensheng/autowannier-data/campaign-20261128/task3-subspace/`
- **前置参考**：`docs/campaign-20261128/DIAGNOSTICS-8HIGH-DEV.md`、`docs/campaign-20261128/DESIGN-TASK3-SUBSPACE-OPT.md`
- **工作内容**：
  1. 按设计书先实现轻量对照 **Phase A（`damped_smv`：冻结硬约束 + 目标保真 $\lambda$ + 近端锚定 $\mu_{\text{prox}}$ → log-MLWF）**，在 8 高误差材料 + 2 哨兵材料（`MoTe2, ZrS2`）开发集做小网格消融。
  2. 实现完整版 **Phase B（`joint_manifold`：复用 `SpreadWorkspace` 的冻结硬约束联合 log-spread 流形优化）**，与 Phase A 在相同 10 材料上对照。
  3. 锁定唯一一套全局超参数，一次性在全部 26 个材料开发集上回归（严禁读取任何留出点）。
- **验收标准**：
  - 8 个高误差材料中至少 **4/8** 开发全目标 RMS 下降 **≥ 30%** 或降至 **< 1.0 meV**；
  - **BP、GaTe 的 `Ef±2` 开发 RMS 不比旧基线差**（BP ≤ 2.893 meV，GaTe ≤ 1.018 meV）；
  - 其余 18 个材料不退化（增量 $\le \max(+0.05\text{ meV}, +5\%)$）；
  - 26 材料统一一套超参数；`tests/release/subspace_opt.jl` 梯度/冻结/正交单测全过。
- **审查机制**：由 **Advisor + Developer** 联合审查，代理 Lead 最终把关（Reviewer 严禁自审）。

---

## 派发 4：任务 ④ 自动定目标带（指派：Developer 或 Reviewer 谁先空出来谁做）

- **分支 / Worktree**：`feat/auto-target`（`/home/public/dftcourse3/liwensheng/AutoWannier-task4-autotarget`）
- **数据目录**：`/home/public/dftcourse3/liwensheng/autowannier-data/campaign-20261128/task4-autotarget/`
- **工作内容**：
  1. 在 `workflow/targets.py` 中实现不写 `target.orbitals`（或 `target: {"auto": true}`）时，按元素最小价基（如主族第一径向 `s,p`、过渡金属第一径向 `d` + 配体第一径向 `s,p`；结合 `element.dat` 与 `orbital_types.dat` 的周期表价壳层表，兼容非 SOC 与 spinful）自动推出目标轨道与连续目标带区间。
  2. 在全部 26 个 2D 材料（外加 `MoTe2_soc`）上与现有手工登记设定逐个核对。
- **验收标准**：
  - 26 材料中与现有设定完全一致的逐一确认；任何不一致的材料逐个列出（说明自动推导结果、手工设定与物理差异原因，例如 GaS 极化带、金属 $s/d$ 边界等）；
  - 单测覆盖全部元素族与 spinful 模式。

---

## 派发 5：任务 ⑤ 3D 验证（指派：Reviewer，在 ③ 之后）

- **分支 / Worktree**：`exp/3d-validation`（基于 ① + ③，`/home/public/dftcourse3/liwensheng/AutoWannier-task5-3d`）
- **数据目录**：`/home/public/dftcourse3/liwensheng/autowannier-data/campaign-20261128/task5-3d/`
- **前置参考**：`docs/campaign-20261128/STEP0-INTERFACE-FREEZE.md` 第 2.5 节与第 5 节（3D 网格策略）
- **工作内容**：
  1. 在 `w003` 上使用 OpenMX 跑通 **Si**（金刚石原胞 FCC）、**GaAs**（闪锌矿原胞 FCC）、**体相 2H-MoS2**（六方 6 原子原胞）三个非磁体相材料，预处理为 DeepH 输入格式，存入 `task5-3d/dft/{Si,GaAs,MoS2_bulk}/preprocessed/`。
  2. 按 Step 0 冻结的 `auto_dk` 网格策略（Si/GaAs：`8³→12³`；体相 MoS2：`10×10×4→16×16×4`）运行 `select --capacity-policy final`（256 个离网格 3D 开发点）。
- **验收标准**：
  - 3/3 全部跑通并收敛；
  - 开发集全目标 RMS：**Si < 0.2 meV**、**GaAs < 0.2 meV**、**体相 MoS2 < 1.0 meV**。
