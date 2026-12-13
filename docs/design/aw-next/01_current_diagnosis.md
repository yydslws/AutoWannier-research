# 01. AutoWannier-research 现状深度诊断：为何当前更像“专家系统”

> **基准快照**：本文所有文件路径、行号、符号名称与阈值均经实测核对自只读参考仓库 `AutoWannier-research` 的 `dev-lws` 分支（`HEAD = a681d6a`），并在相关小节对照已登记的实验分支快照（如 `origin/feat/six-metrics-1212` @ `cc63882`、`origin/agy/qo-proto` @ `1071a11`、`origin/agy/tail-objective` @ `ca3fa73`、`origin/agy/data-engine` @ `63d4b81`、`origin/exp/meta-agent` @ `da36458`）。

---

## 1. 代码库结构与双入口分裂解剖

### 1.1 两条互斥的 CLI 路线与模块布局

当前仓库在历史演化中叠加了两套不兼容的入口与配置体系：

1. **当前主线（Route B / Fewband CLI）：`./autowannier`**
   - `autowannier`（POSIX `sh`，L29-35）根据首参数分流：`autowannier check ...` 直接 `exec` 调用 `tools/physics_check.py`；其余所有构建请求直接 `exec` 调用 `workflow/fewband.jl`（2385 行），由 `workflow/fewband_lib.jl`（1004 行）承担参数解析、TOML 加载与三态输出判定（`EXIT_PASSED=0`、`EXIT_FAILED=1`、`EXIT_USAGE=2`、`EXIT_QUALITY_FAILED=3`、`EXIT_FILES_INCOMPLETE=4`）。
   - 注意一个直接的包装器契约缺陷：`autowannier:34-35` 仅校验参数个数 `[ "$#" -ge 3 ]` 后便直接 `exec julia`，若本机未安装 `julia`（如当前本地测试环境），连 `autowannier bad_dir -o out --unknown-flag` 也会返回 `127` 而非契约规定的 `EXIT_USAGE=2`（已在基线单测 `test_wrapper_forwards_flags_and_exit_code` 中复现失败）。
2. **历史路线（Route A）：`autowannier.py`**
   - `autowannier.py`（223 行）提供 `run`、`select`、`predict`、`bands`、`evaluate` 五个子命令：
     - `run`（L58-104）读取 JSON 配置并经 `methods/switches.py:normalize` 规范化后，逐阶段调用 Julia 驱动 `sparse_calc_scdm_frozen_band.jl`（孤立带：`diag_all_k -> find_valid_anchors -> anchor -> mlwf`；纠缠带：`scdm_entanglement`）。
     - `select`（L165-179, 216-218）调用 `workflow/prepare.py`、`workflow/selection.py`、`workflow/configuration.py`、`workflow/targets.py` 与 `workflow/run.py`，在显式传入的 224 个开发坐标上做 14 候选筛选与 4 种子确认。
     - `evaluate`（L130-151）调用 `tools/final/evaluate.py`（依赖 `tools/evaluation.py`）。
   - **入口漂移实证 Bug**：`sparse_calc_scdm_frozen_band.jl:37-39` 在检测到 DeepH v1（`POSCAR` + `overlap.h5`）时，尝试将 `deeph_v1_inputs(...)` 解包为 7 元组：
     ```julia
     spinful, site_norbits, norbits, H_R, S_R, rlat, orbital_positions = deeph_v1_inputs(parsed_args["deeph_dir"])
     ```
     但主线 `workflow/deeph_v1.jl:105-106` 实际返回的是 10 字段 `NamedTuple`（含 `fermi_energy_eV`, `orthogonal_basis`, `spinful`, `counts`, `n`, `H`, `S`, `B`, `pos`, `R_pos`），导致 Route A 对 DeepH v1 直接发生类型解包错误。

### 1.2 核心目录与职责矩阵

| 层次 | 关键文件 | 语言/核心依赖 | 职责与边界 |
|---|---|---|---|
| **入口层** | `autowannier`, `autowannier.py` | `sh`, Python 3 | 双轨入口；`autowannier` 强依赖外部 `julia` 可执行文件 |
| **工作流与控制器** | `workflow/fewband.jl` (2385L), `workflow/fewband_lib.jl` (1004L), `workflow/agent_tuner.py` (510L), `workflow/fewband_score.py` (200L) | Julia 1.10 (`TOML`/`JSON`/`HDF5`/`Optim`), Python (`numpy`/`scipy`) | 自动化选带、Phase 1–3 级联恢复、子进程评分、规则/LLM 外部调优 |
| **输入与物理预处理** | `workflow/solver_inputs.jl`, `workflow/deeph_v1.jl`, `workflow/dock_bridge.jl`, `workflow/input_validate.jl`, `workflow/spin_mode.jl`, `workflow/pdwf_shells.jl` | Julia + 外部 `dock` CLI | DeepH v0/v1 读取、厄米/正定/维度检查、自旋模式判别、PDWF 原子壳层解析 |
| **求解器与缓存** | `workflow/solver_backend.jl`, `workflow/inertia.jl`, `workflow/petsc_slepc_solver.py`, `jobs/near_fermi.jl`, `jobs/eigen_cache.jl`, `jobs/block_krylov_schur.jl` | Julia (`Pardiso`/`Arpack`/`LinearMaps`), Python (`petsc4py`/`slepc4py`) | `dense_interior` (LAPACK), `sparse_interior` (MKL Pardiso + Arpack/BKS), `petsc_slepc` (MPI 外部脚本) |
| **数值构造核心** | `scdm_entanglement.jl`, `scdm_utils.jl`, `kmesh.jl`, `spread_functional.jl`, `maximally_localized.jl`, `subspace_opt.jl`, `continuous_gauge.jl`, `tools/exact_overlaps.py` | Julia (`Optim`/`SpecialFunctions`), Python (`numpy`/`h5py`) | SCDM (`erfc`/`gaussian`/`isolated`)、PDWF、FastPowerStiefel、TRS 辛流形 `kramers_J`、`damped_smv`/`joint_manifold`、OpenMX PAO 透镜积分 |
| **评估与下游导出** | `workflow/w90_bridge.jl`, `tools/physics_check.py`, `tools/evaluation.py`, `tools/final/evaluate.py`, `scdm2hoptb/*.jl`, `wannier_interp.py` | Julia (`Wannier`/`WannierIO`/`HopTB`), Python (`numpy`/`scipy`) | 留出评分、W90 导出复核、带隙/有效质量/Berry/Chern/$Z_2$/Drude/衰减轻量检查 |

### 1.3 未合入实验分支的碎片化现状

根据 `docs/experiment-index.md` 及远端分支核查，多项关键能力散落在独立分支中尚未并入 `dev-lws`：
- `origin/feat/six-metrics-1212`（`cc63882`，基于 `a681d6a`）：补充了 `docs/six-metrics.md`、受限匹配 `match_states`、双谱 Fermi-Dirac 权重 `eta2_meV`、高斯/分窗加权 `weighted_rmse` 与逐轨道展宽 `spread_mean`/`spread_max`（修改 `spread_functional.jl`、`workflow/fewband_score.py`、`workflow/fewband.jl`、`workflow/agent_tuner.py`），并将默认容差由 `1.0` 调回 `5.0` meV；但仍未解决轨道特征保真度、对称性残差与实空间衰减门控问题。
- `origin/agy/qo-proto`（`1071a11`）：在 `experiments/qo/` 实现准原子轨道（QO）初始化原型（`test_qo_unit.jl` 50/50 通过），但与主线 `jobs/job_scdm_entanglement.jl` 存在合并冲突。
- `origin/agy/tail-objective`（`ca3fa73`）：在 `experiments/x2_tail/` 探索实空间 Wigner-Seitz $H(\mathbf{R})$ 尾部正则目标，但 `test_tail_grad.jl` 第 137 行有限差分相对误差为 `1.182734e-6 > 1e-6`（梯度未通过严格校验）。
- `origin/agy/data-engine`（`63d4b81`）与 `origin/exp/meta-agent`（`da36458`）：分别存放 25 例开发集脚本与 42 个提交的 SMV/窗口重启调度实验，均无法直接作为通用主线使用。

---

## 2. 为何表现为脆弱的“专家系统”

“专家系统”的核心特征是用**针对已知算例总结出的规则树、魔数阈值和特判分支**替代通用的数学建模与自适应算法。在 `AutoWannier-research` 中，这一倾向在以下四个层面表现得尤为突出：

### 2.1 硬编码八阶段恢复级联与脆弱门控（`workflow/fewband.jl`）

主构建函数 `build`（`workflow/fewband.jl:1036-2347`）将模型搜索固化为一条带有大量互斥开关的瀑布流（L1655–2217）：

1. **前置特判 `PDWF-first`（L1754）**：
   ```julia
   if can_auto_recover && d.n <= 512 && !is_soc_trs && count(p_axes_1) == 3 && get(opts, "pdwf_first", true) != false
   ```
   仅因开发集中 3D 小胞（Fe、W、CaO、InP、AsB）往往 PDWF 更优，便硬编码在 `d.n <= 512` 且 3D 非 SOC-TRS 时先跑 `_phase2a_pdwf!()`；一旦跨出三维小胞或开启 SOC，即完全切换控制流。
2. **Phase 1（`default` SCDM 扫描，L1765–1785）**：
   对 `d.n <= 512 && !is_soc_trs` 强制开启 `use_fast_screen`（将 `subspace_opt_iters` 截断为 `300`，`post_mlwf_iters` 截断为 `250`，`mlwf_iterations` 截断为 `400`），且仅当 `length(candidates) > 1` 时生效。
3. **Phase 2a / 2a-bis / 2b / 2c / 2d / 2e 恢复链（L1793–2092）**：
   - **Phase 2a（`recovery_pdwf`）与 2a-bis（`recovery_pdwf_joint`）**：在 `pdwf_sets`（`max_sets = tol_pd <= 1.5 ? 6 : 4`）上运行 `damped_smv`（固定 `alpha=0.5`, `iters=300`），若已有候选满足 `pd_ghosts == 0 && rms <= 2.5 * tol`（L1720–1723）则跳过 2a-bis。
   - **Phase 2b（`recovery_smv`）与 Phase 2c（`recovery_joint`）**：触发条件依赖两个相互冲突的启发式门槛——`pd_strong`（L1820–1823：`pd_ghosts == 0 && pd_rms <= 2.5 * tol` 或 PDWF 满足 `pd_ghosts <= 2 && pd_rms <= 2.5 * tol`）会跳过 2b/2c；而 `skip_bad_primary`（L1824：`d.n <= 512 && !isempty(alt_cuts) && (pd_ghosts > 2 || pd_rms > 15.0)`）又会因“主截断太差”跳过 2b/2c 直接进入 2d。
   - **Phase 2d（`recovery_multicut`）**：调用 `_propose_norm_cliff_cuts`（L446–492）围绕虚拟带波函数范数 $\|C_{:,b}\|_2^2$ 提议外窗截断，硬编码了 `tight`（`norm2_thr=18.0, min_margin_eV=3.5`）、`relaxed`（`norm2_thr=200.0, min_margin_eV=12.0`）、`cliff`（`n2[b] > 260.0` 或相对上一带 `> 2.5 * n2[b-1]` 且 `> 120.0`）以及 `step2`（`nb_cur + 2`），甚至在注释中直接写入针对 `AgSc`、`Fe_up`、`Cu4Sc2` 的调参经验（L454, L462, L480, L1950）。
   - **Phase 2e（`recovery_ao_feedback`）**：仅当 `d.n <= 512 && !is_soc_trs` 且误差满足 `g_2e > 0 || rms_2e > (tol_2e <= 1.5 ? tol_2e : 2.0 * tol_2e)` 时（L2009–2011），用 `_worst_band_ao_character`（L291–336）反查最差验证态的 Lowdin 壳层权重并补入一个缺失的 `(species, l)` 对称壳层。
4. **Polish 与 Phase 3（`refined_kmesh`，L2095–2217）**：
   - `polished_winner` 仅当 `d.n <= 512 && !is_soc_trs && best_ghosts == 0 && prev_rms_pre <= 1.5 * tol` 时触发（L2099）。
   - `Phase 3` 在 `d.n <= 256` 外仅对特定超胞网格做硬编码特判：`is_2d_supercell_ref` 要求 `mesh == [4, 4, 1]`，`is_3d_supercell_ref` 要求 `256 < d.n <= 2048` 且 `mesh == [4, 4, 4]`（L2119–2120）。
5. **静默覆盖用户模式开关的隐式规则**：
   - **`sparse_frozen`（L1418–1433）**：只要在能窗内存在任意 k 点没有冻结态（`empty_frozen_k > 0`），就强制把 `subspace_opt_mode` 改为 `"none"`、启用 `MLWF` 并切换为 `erfc`。
   - **`is_soc_trs`（L1143–1155, L1505）**：对于非磁 SOC，不仅强制将默认优化模式改为 `"none"` + `erfc`（`sigma=3.5`），还在 L1505 通过 `can_auto_recover = auto_esc && !is_soc_trs ...` **彻底禁用整个 Phase 2 自动恢复链**，使得无配套 PAO 的非磁 SOC 体系（如 MoTe$_2$ 在 1 meV 下）缺乏恢复手段。

### 2.2 `_auto_select_target` 的嵌套魔法阈值树（`workflow/fewband.jl:784-1034`）

自动选带函数 `_auto_select_target` 通过三层硬编码阈值直接决定数学问题定义（能带指标 vs 能量窗）：
- **超胞孤立平带/缺陷团簇扫描（L814–875, L911–924）**：要求 `d.n > 256`，局域带宽上限与间隙门槛高度依赖维度硬切换——常规需 `lo_gap >= 0.015` eV 且 `width <= 1.0`，而 `d.n > 2048` 时允许间接交叠负间隙 `lo_gap >= -0.015` 只要直接隙 `dir_lo >= 1e-4`、`k_cnt in (2, 4, 6, 8)` 且 `width <= 0.12`（专门适配 TBG11164 的 4 条平带）；缺陷态另外要求 `width <= 0.6 && min_g >= 0.15`。
- **金属与半导体能窗分流（L927–986）**：以 `fund_gap < 0.05 || occ_varies` 判别金属并给 `Ef ± 2.0` eV，但对 `d.n > 2048` 若 `nf_est > 12` 则突然放弃金属能窗（L934–939）回退至对称带数扫描；半导体则按 `pad = 0.5` 或 `0.15` 外扩 VBM/CBM。
- **价带/对称边界间隙扫描（L988–1033）**：仅在 `m in 1:8` 对称窗与 `k in 1:min(16, occ)` 孤立价带间比较最大边界隙（要求 `val_hi_gap > 0.15`）。
- **局限**：没有体系分类置信度、没有多假设靶标输出（例如半导体窄窗 vs 全价带两套候选），费米能或赝带隙的微小数值抖动（如 0.049 vs 0.051 eV）即可导致整个构造目标跳变。

### 2.3 外围规则调优器与硬件耦合预算模型

- **规则状态机（`workflow/agent_tuner.py:172-270`）**：`propose_rules_action` 仅基于 15 个白名单字段（`ALLOWED_PATCH_KEYS`，L36–52）执行 5 条固定 `if/elif` 规则：（1）`max_sv > 1.02 or virt_drop == 0` → `norm2_thr=18`；（2）`virt_drop > 0 or nb - nw <= 5` → `norm2_thr=80/200`；（3）`unconverged` → `lbfgs` + 2500 步；（4）`gh > 0 or mx/rms >= 5.0` → 邻近 `nw` + `erfc` + `damped_smv`；（5）`gh == 0 and rms > tol` → `kmesh + 2`。这种确定性启发式无法建模多参数交互，也无法跨体系积累先验。
- **集群特化成本模型（`workflow/fewband_lib.jl:760-813`）**：`DETERMINISTIC_BUDGET_MODELS` 把 2026-12-11 在 `w003`（`JULIA_NUM_THREADS=8`）上仅针对 6 个算例（`Cu4Sc2, W, Fe_up, AsB, O2Pb2, hBN`）NNLS 拟合出的耗时常数（`c0`, `c1`）硬编码进核心库，且在 `n_ao > 2048`（`DETERMINISTIC_BUDGET_MAX_N_AO`）时静默关闭并回退至非确定性的墙钟截断（`wall_clock`）。

---

## 3. 四大维度核心瓶颈总结

### 3.1 评价指标缺陷
1. **唯能带三指标验收（`workflow/fewband_lib.jl:602-614`）**：`judge_quality` 仅检验 `target_rms_meV <= tolerance_meV`、`unmatched_targets == 0`、`ghosts_total <= max_ghost_states`。`choose_candidate`（L591–596）仅按 `(unmatched + ghosts, target_rms_meV, num_wann)` 排序，完全不考虑轨道特征投影、Wannier 展宽 $\Omega_n$ 或实空间 $H_W(\mathbf{R})$ 衰减尾。
2. **匹配无上限与边界特判（`workflow/fewband_score.py:45, 84-91`）**：`linear_sum_assignment(np.abs(diff))` 不设最大允许能量差上限，当子空间缺失态时允许跨越数 eV 的非物理强行配对；窗口假带判定包含硬编码的 `0.05` eV（50 meV）边界穿越特例。
3. **算符与下游物理脱节**：
   - 当缺少 `position_matrix.h5` 和 OpenMX PAO 时，`write_tb`（`workflow/fewband.jl:94-104`）退化为有限差分重叠联络（注释 L1203 明确记录其在 hBN 谷 Berry 曲率上造成 25–43% 误差），但 `judge_quality` 仍给出 `passed`（退出码 `0`）。
   - `tools/physics_check.py` 只能作为事后独立命令 `./autowannier check` 运行，且只要不崩溃就恒返回 `0`（`docs/KNOWN-LIMITATIONS.md` 指出 P14 的 40/40 仅代表进程完成而非物理量对齐）。
   - Route A（`tools/final/evaluate.py`）与 Route B（`fewband_score.py`）在参考零点（VBM vs `true_ef`）、指标集（`Ef_pm2` vs `target_rms_meV`）上长期分裂。

### 3.2 求解器与数值瓶颈
1. **MKL Pardiso 强制锁死（`workflow/inertia.jl:25`、`jobs/near_fermi.jl:34`）**：`occupied_below` 与稀疏 `near_fermi` 无条件调用 `MKLPardisoSolver()`，没有 `SuiteSparse`/SciPy `splu` 或自适应稠密回退，Apple Silicon 与通用开源环境直接报错中止（`docs/testing.md:22` 记录 8 项 MKL 错误）。
2. **外部求解器无状态磁盘耦合（`workflow/petsc_slepc_solver.py`）**：通过临时 HDF5/NPZ 文件逐 k 点启动子进程，没有常驻 worker 或批量 k 点调度。
3. **离散跳变与非正交病态**：
   - SCDM 锚点 pivoted QR 与冻结完备化（`scdm_entanglement.jl:176`）在秩亏或跨能窗时发生列交换跳变（`continuous_gauge.jl` 在注释中明确指出该问题，但尚未并入主构建流程）。
   - 非正交 LCAO 高虚态导致中点重叠 $M(\mathbf{k}, \mathbf{b})$ 最大奇异值 $\sigma_{\max} \gg 1$（`fewband.jl:1190` 记录 Fe 达 2.6、CaO 达 157），破坏 Cauchy-Schwarz 界并引起 $\Omega_I < 0$；主线默认 `contract_overlaps=false`（L1410），仅靠事后 `subspace_opt.jl:126` 剪枝或外部 `tools/exact_overlaps.py` 补救。
   - 严格 1 meV 容差下 W、Nb、AsB、Pd 仍超差（`docs/STATUS.md:10`）；`agy/tail-objective` 的实空间尾部目标梯度测试尚有超差（`1.182734e-6 > 1e-6`）。

### 3.3 `deeph` 支持与物理泛化短板
1. **DeepH 格式解析碎片化**：`workflow/solver_inputs.jl`、`workflow/deeph_v1.jl`、Route A `tools/evaluation.py`（仅读 v0）、`tools/exact_overlaps.py` 各自实现一套读取逻辑；`deeph_v1.jl:96-97` 对 `split_hkb` `*_part*.h5` 直接硬报错；`dock_bridge.jl:8` 硬编码 `~/liwensheng/.../dock-venv/bin/dock`。
2. **基础物理覆盖不足（`docs/capability-matrix.md`、`docs/KNOWN-LIMITATIONS.md`）**：非共线反铁磁（AFM 磁空间群对称如 $\mathcal{T}\tau$ 无法用全局 `trs_breaking_norm > 1e-4` 刻画）、非共线绝缘体缺乏验证；无配套 OpenMX 输入或 `d.n > 256` 时（`fewband.jl:1193`）无法获取精确 PAO 重叠与位置矩阵（影响 UMM/xDeepH 等纯预测 H 输入的下游物理精度）。

### 3.4 软件工程与可用性短板
1. **缺统一打包与中间表示（IR）**：Python 侧无 `pyproject.toml`（依赖 `sys.path.insert` hack），跨模块直接传递非标准化字典与路径约定，依赖 9 个以上全局环境变量（`AW_CONFIG`、`AW_JULIA`、`AW_PYTHON`、`AW_DOCK`、`AW_PETSC_SOLVER`、`AW_EIGEN_CACHE`、`AW_WANNIER90`、`AW_TB_DERIVATIVE`、`AW_SPARSE_SOLVER`）以及隐式兄弟目录探测（`_openmx_input_for` L611–629）。
2. **缺结构化 Schema 与可复现溯源**：默认参数散落在 `FewbandLib.DEFAULTS`、`methods/switches.py` 与 `fewband.jl` 内联字典中；搜索过程仅在 `report["controller"]["results"]` 留下扁平列表，缺少结构化的配置校验、决策日志与面向用户的可读诊断报告（`report.md`）。
