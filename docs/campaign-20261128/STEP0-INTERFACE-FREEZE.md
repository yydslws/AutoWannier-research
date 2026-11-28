# Step 0：接口冻结、数据目录、登记规范与 3D 网格策略

- **基线仓库**：`/home/public/dftcourse3/liwensheng/AutoWannier`（分支 `dev-lws`，基线提交 `20d3a0d`）
- **生效日期**：2026-11-28
- **适用范围**：本轮 ① 命令行入口、② SOC、③ 子空间优化、④ 自动定目标带、⑤ 3D 验证及只读诊断
- **数据红线**：全程仅使用训练集与 224/3D 开发集；**严禁读取、重评或利用任何已开封留出点（`holdout/`）**。
- **合并红线**：改代码前必须先提交方案登记；每项任务独立开分支/worktree，经审查与用户确认后才合入 `dev-lws`，并按 `AGENTS.md` 双推 `origin` 与 `research`（不改 `main`）。

---

## 1. 范围边界与物理约定（Out of Scope & Conventions）

1. **本轮显式范围外（Out of Scope）**：
   - 自旋极化（collinear magnetic）与非共线磁性体系（含破缺时间反演对称的体系）不在本轮范围内；② 仅面向**非磁 SOC（保持时间反演对称 TRS）**体系。
   - 赝势更换与半芯重算（如 Hf 显式 4f 价态）不在本轮范围内。
2. **GaS 顶部极化带归属约定（为 ④ 消除歧义）**：
   - 保持现有 26 材料登记配置：`Ga:s,Ga:p,S:s,S:p`（`target_offset = 12, target_count = 16`），顶部极化带不额外并入目标带，由 `extra` 补空间承载。④ 自动定目标带以该 26 材料登记表（`experiments/final-validation/projectability-rule/projection-orbitals.json` 及 `final24-rule-validation-20261125/registration.json`）为对照基准，任何不一致逐个列出并说明物理原因。
3. **公共开发集与留出隔离**：
   - 26 个 2D 材料的 224 开发点沿用 `/home/public/dftcourse3/liwensheng/autowannier-data/final24-rule-validation-20261125/runs/<mat>/development-reference.npz`。
   - 新材料（含 ② 新增 SOC 材料与 ⑤ 3D 材料）的开发点必须通过独立随机种子生成、显式排除所有训练网格点（含粗/细网格），并登记种子与坐标 SHA256；禁止复用留出种子 `2026112619007319`。

---

## 2. 冻结接口契约（供 ①②③④⑤ 共同遵守）

### 2.1 CLI 接口（任务 ① 落地，②③④⑤ 复用）

`autowannier.py select` 新增 `--capacity-policy final`（保留原有 `legacy | auto | scan | none` 向后兼容）：

```bash
python3 autowannier.py select \
  --config cfg.json \
  --deeph_dir <preprocessed_dir> \
  --scdm_dir <new_output_dir> \
  --development-kpoints <dev_kpoints.json> \
  --capacity-policy final \
  [--workers 4] \
  [--julia <path>] \
  [--mesh-policy fixed24|auto_dk] \
  [--mlwf-seconds 3600] \
  [--mlwf-iterations 10000000]
```

**`--capacity-policy final` 冻结语义（与 `experiments/final-validation/final-hybrid-rule/README.md` 严格对齐）**：
1. **默认网格**：
   - 2D 默认：`fine_mesh = [24, 24, 1]`，`coarse_mesh = [16, 16, 1]`（当 `config` 未显式指定 `kmesh` 且 `--mesh-policy fixed24` 时）。
   - 3D / 自适应（`--mesh-policy auto_dk` 或 `config["kmesh"][2] > 1`）：按第 5 节 3D 网格策略解析 `fine_mesh` 与 `coarse_mesh`。
2. **训练准备与容量判定**：
   - 在完整 `fine_mesh` 上做训练对角化与 Löwdin 投影度计算（修复当前 `workflow/prepare.py` 写死 `TRAIN = 16×16×1` 的问题）。
   - 目标谱 `[L, U]`、带宽 `W = U - L`、`scdm_mu = U - 0.1*W`、`scdm_sigma = 0.2*W`。
   - 冻结下界 `L - 0.1 - Ef`；容量可行上界从 `Ef + 3.6 eV` 按 `-0.2 eV` 递减至每个训练 k 点冻结态数 `≤ nw`。
   - 最高目标带平均 Löwdin 投影度严格 `< 0.25` 时扫描容量（非 SOC：`extra ∈ {0, 1, 2, 4, 6}`；SOC：`extra ∈ {0, 2, 4, 8, 12}`），否则不扫描（`nw = N`）。
3. **筛选（仅扫描臂）**：
   - 固定种子 `SEARCH_SEED = 2026111921`，默认预算 `screen_seconds = 600`（可经配置/调试参数覆盖迭代上限以支持 Layer A 确定性验收），在 `fine_mesh` 上用开发集 `all_target` RMS 选出唯一配置（精确并列按候选顺序）。
4. **5 候选生成与单端点选择（全流程从头生成，严禁静默复用外部历史缓存）**：
   - 对已选配置在 `fine_mesh` 上运行 4 个独立随机种子 `SEEDS = [2026112211, 2026112212, 2026112213, 2026112314]`（各 `3600 s`）。
   - 对同一已选配置在 `coarse_mesh` 上运行相同 4 个随机种子（各 `3600 s`），在所有有限有效端点（含未收敛但约束满足 `< 1e-8` 的端点）中取最小 `Omega`（精确并列按种子顺序）作为源端点；经 `ao_bloch_seed` 反傅里叶并在 `fine_mesh` 做 Bloch 求和 + `S(k)` 投影极分解初始化（禁止随机旋转），再优化一次 `3600 s` 得到第 5 个候选（`bootstrap`）。
   - 合并 5 个候选（4 随机 + 1 `bootstrap`，若 `coarse` 全失败或 `bootstrap` 失败则不阻塞其余随机候选选择，并显式记录失败原因），主方法按开发集 `all_target` RMS 选单端点（并列顺序：4 种子序 → `bootstrap`），同时记录按最小有限 `Omega` 选出的对照端点 `selected["min_omega"]`。
5. **输出目录契约（`<scdm_dir>` 下）**：
   - `run.json`（含 `input_sha256`, `source_sha256`, `fine_mesh`, `coarse_mesh`, `capacity_policy`, `spinful`, `development_sha256`）
   - `capacity-decision.json`、`candidates.json`、`development-kpoints.json`、`choices.json`
   - `screen/`、`confirmation/`（4 随机）、`coarse/`（4 粗网格）、`bootstrap/`（`initial-AO.h5` + 第 5 候选）
   - `result.json`（包含全部 5 候选回执、`selected["all_target"]`、`selected["min_omega"]`、`development_only: true`）
   - 符号链接 `all_target -> <selected_model_dir>` 与 `min_omega -> <min_omega_model_dir>`（直接兼容 `bands` 和 `evaluate`）。
6. **确定性回归接口（供 ① Layer A 验收）**：
   - `config` 允许显式传入 `mlwf_iterations` 与 `mlwf_seconds`（及 `screen_mlwf_iterations`、`screen_mlwf_seconds` 覆盖），当 `mlwf_iterations` 为有限小值且 `mlwf_seconds` 充裕时，固定种子下新 CLI 与旧脚本（`tools/final_hybrid_validation.py`）须在 1% 以内等价。

### 2.2 配置 JSON 扩展契约（`workflow/configuration.py` & `methods/switches.py`）

新增可选顶层字段（所有字段均有向后兼容默认值，不破坏既有单测与旧配置）：

| 字段 | 归属 | 类型与合法值 | 默认值 | 说明 |
|---|---|---|---|---|
| `kmesh` | ①⑤ | `[nx, ny, nz]` 正整数 | 2D:`[24,24,1]`（`final`）；`[16,16,1]`（旧） | 细网格；`nz > 1` 触发 3D 路径 |
| `coarse_kmesh` | ①⑤ | `[nx, ny, nz]` 或 `null` | `null`（自动推导） | 显式覆盖逐级粗网格 |
| `mesh_policy` | ⑤ | `"fixed24" \| "auto_dk"` | `"fixed24"`（2D）；`"auto_dk"`（3D） | 3D 必须使用 `"auto_dk"` 或显式 `kmesh`/`coarse_kmesh` |
| `target` | ④ | `{"orbitals":...} \| {"offset":..,"count":..} \| {"energy":..} \| {"auto": true}` 或省略 | 省略时（④ 启用后）走最小价基自动推导 | 未开启 ④ 前仍需显式 `target` |
| `soc_scdm_mode` | ② | `"spin_avg_lift" \| "paired_qr"` | `"paired_qr"`（`spinful=true` 时） | SOC SCDM 成对构造策略 |
| `soc_degeneracy_tol_eV` | ② | `Float64 > 0` | `0.005`（5 meV） | 冻结窗保护近简并/Kramers 对的能距阈值 |
| `subspace_opt_mode` | ③ | `"none" \| "damped_smv" \| "joint_manifold"` | `"none"` | 子空间优化模式；默认关闭保持定型行为 |
| `subspace_opt_lambda` | ③ | `Float64 >= 0` | `10.0` | 未冻结目标态投影保真惩罚权重 |
| `subspace_opt_prox` | ③ | `Float64 >= 0` | `0.5` | 相对 SCDM/定型初猜的近端信任域正则权重 |
| `subspace_opt_alpha` | ③ | `Float64 in (0, 1]` | `0.2` | 轻量对照阻尼 SMV 步长 |
| `subspace_opt_iters` | ③ | `Int >= 0` | `50`（damped_smv）/ `2000`（joint_manifold） | 子空间优化最大迭代数 |
| `subspace_opt_seconds` | ③ | `Float64 > 0` | `1200.0` | 子空间优化墙钟上限 |

> **关键约束**：`methods/switches.py` 必须把上述 `scdm_entanglement` 扩展字段加入 `FIELDS["scdm_entanglement"]`，并保持对已删除旧 SMV 字段（`smv_*`, `window_search*`, `disentangle_*`）的显式拒绝，避免与旧代码混淆。新子空间优化统一使用 `subspace_opt_*` 前缀。

### 2.3 Julia 求解器进程协议（`workflow/solver.jl`）

`workflow/solver.jl` 负责一次加载 `H_R, S_R, B, pos` 并按 JSON-lines 协议服务多次请求。本轮冻结如下增强：
1. **启动读取 `info.json` 判定 `spinful`**（与 `sparse_calc_scdm_frozen_band.jl` 一致）：
   - `spinful = get(info, "isspinful", false)`。
   - `counts = [sum(2l+1 for l in t) * (1 + Int(spinful)) for t in types]`。
   - `S_R` 块在 `spinful == true` 时做原子内块对角扩倍 `blockdiag(S_ij, S_ij)`；`H_R` 直接读复数 `(2n_i, 2n_j)` 块（严禁取实部或截断虚部）。
   - `orbital_positions` 按 `counts` 自动对每原子自旋上/下赋予相同原子坐标。
2. **每条请求 JSON 格式**：
   ```json
   {
     "config": { "...完整单次配置..." },
     "out": "/abs/path/to/model_dir"
   }
   ```
   - 响应格式保持 `{"success": true, "report": {...}, "seconds": ...}` 或 `{"success": false, "error": "...", "seconds": ...}`。
   - 注意：`coarse_mesh` 与 `fine_mesh` 网格不同，各自使用独立的 `Server` 实例（`solver.jl` 仍校验 `c["kmesh"] == cfg["kmesh"]` 不变）。
3. **新增审计字段（写入 `disentangle-report.json`）**：
   - ② SOC 新增：`spinful`、`kramers_trim_max_splitting_meV`、`trs_k_minus_k_max_diff_meV`、`frozen_counts_all_even`、`frozen_multiplet_protected_count`、`soc_scdm_mode`。
   - ③ 子空间优化新增：`subspace_opt_mode`、`subspace_opt_performed`、`subspace_opt_seconds`、`subspace_opt_iterations`、`Omega_I_initial`、`Omega_I_final`、`Omega_before_subspace_opt`、`Omega_after_subspace_opt`、`subspace_projector_drift_max`、`target_fidelity_loss_final`、`final_frozen_projector_error`（仍须 `< 1e-8`）。
   - 保持 `subspace_change_after_MLWF` 语义清晰：当 `subspace_opt_mode == "none"` 时须 `< 1e-8`；当启用 ③ 时，固定子空间检查放宽为 `final_frozen_projector_error < 1e-8` 且 `orthonormality_error < 1e-8`，并单独记录 `subspace_projector_drift_max`。

### 2.4 旋量基组排序契约（② 核心红线）

全仓库（OpenMX / DeepH / `tools/evaluation.py` / `sparse_calc_scdm_frozen_band.jl` / `spinor_rules.jl` / `workflow/solver.jl` / `workflow/targets.py` / `workflow/prepare.py`）统一采用 **per-atom `[up, down]` 块排列**：
- 设原子 $a$ 的空间轨道数为 $n_a = \sum_{l \in \text{types}[a]} (2l+1)$，累计空间偏移 $o_a = \sum_{b < a} n_b$。
- 在 `spinful = true` 时的全局索引（0-based）：
  - 自旋上：$\alpha_\uparrow = 2 o_a + i_{\text{local}}$，其中 $i_{\text{local}} \in [0, n_a - 1]$
  - 自旋下：$\alpha_\downarrow = 2 o_a + n_a + i_{\text{local}}$
- **强制验证**：`tests/MoTe2_soc/preprocessed` 已实测确认 `counts = [38, 38, 38]`（每原子 `19 × 2`），`H` 块 `(38, 38) complex128`，`S` 块 `(19, 19) float64`，`Mo:d,Te:s,Te:p` 映射为 26 个轨道，解析得 `offset = 28, count = 26`，TRIM 点 Kramers 简并误差 `0.000000 meV`。

### 2.5 3D 插值、评估与逐级初始化契约（① 与 ⑤ 共享）

当前以下 4 处代码硬编码了 2D（`mesh` 为标量且 `z = 0`），需统一泛化为 3 元组 `mesh = (nx, ny, nz)`（传入标量 `m` 时自动视为 `(m, m, 1)` 以保持 100% 向后兼容）：
1. `tools/evaluation.py`：`Model(out, ..., mesh=(nx, ny, nz))`——网格点、实空间 $R$ 盒 `[-n_d//2, n_d - n_d//2 - 1]` 及偶数维 Nyquist 边界对称分裂覆盖所有 `d ∈ {0, 1, 2}` 中满足 `n_d > 1` 且 `n_d % 2 == 0` 的轴。
2. `tools/ao_bloch_seed.py`：`prepare(source, out, target_mesh, source_mesh)` 支持 3 元组，实现 3D 粗网格→细网格逐级 Bloch 初始化。
3. `workflow/prepare.py`：`prepare(...)` 接受一般 `q`（`shape == (N_dev, 3)`，2D 时 `N_dev = 224` 且 `q[:,2] == 0`；3D 时允许 `q[:,2] != 0`，默认 `N_dev = 256` 离网格 3D 均匀点，校验不与粗/细训练网格重合）。
4. `autowannier.py`：`evaluate` 与 `offgrid_kpoints` 移除 `mesh[0] != mesh[1] or mesh[2] != 1` 限制，当 `mesh[2] > 1` 时在 $[0, 1)^3$ 采样并排除全部 3D 训练网格点。

---

## 3. 数据目录规范与 Git 分支规范

### 3.1 `w003` 数据目录规范

所有本轮新实验统一放在 `/home/public/dftcourse3/liwensheng/autowannier-data/campaign-20261128/` 下（不修改任何历史目录，不触碰历史 `holdout/`）：

```text
/home/public/dftcourse3/liwensheng/autowannier-data/campaign-20261128/
├── step0/                  # 步骤 0 冻结规范、环境快照与校验日志
├── diag/                   # 只读诊断脚本与 CSV/JSON 输出（8 高误差材料 + BP/GaTe）
├── task1-cli/              # ① CLI 集成验证（Layer A 确定性对照 + Layer B MoTe2/ZrS2/hBN + 新材料）
│   ├── registration.json
│   ├── layerA-equiv/
│   ├── layerB-scratch/{MoTe2,ZrS2,hBN}/
│   └── new-material/
├── task2-soc/              # ② SOC 研发与验证
│   ├── registration.json
│   ├── dft/{MoTe2_soc,<strong_soc_mat>}/   # OpenMX SOC 计算与 preprocessed/
│   └── runs/{MoTe2_soc,<strong_soc_mat>}/
├── task3-subspace/         # ③ 子空间优化（仅开发集）
│   ├── registration.json
│   ├── pilot-8high/        # 轻量对照 vs 完整版在 8 材料 + BP/GaTe 消融
│   └── dev-26mat/          # 固定单套超参数跑全 26 材料开发集回归
├── task4-autotarget/       # ④ 自动定目标带（26 材料一致性对比表）
└── task5-3d/               # ⑤ 3D 验证
    ├── registration.json
    ├── dft/{Si,GaAs,MoS2_bulk}/            # OpenMX 3D DFT 与 preprocessed/
    └── runs/{Si,GaAs,MoS2_bulk}/
```

### 3.2 Git 分支与 Worktree 规范

主仓库 `/home/public/dftcourse3/liwensheng/AutoWannier` 保持干净的 `dev-lws`（基线 `20d3a0d`）；每项任务使用独立分支 + 独立 worktree，避免并发编辑冲突：

| 步骤 | 分支名 | 建议 Worktree 路径 | 合入前置条件 |
|---|---|---|---|
| 0 | `plan/step0-freeze-20261128` | `/home/public/dftcourse3/liwensheng/AutoWannier-step0` | 用户确认步骤 0 文档 |
| ① | `feat/cli-final-policy` | `/home/public/dftcourse3/liwensheng/AutoWannier-task1-cli` | Layer A/B 验收 + 旧测试全过 + Reviewer 审过 + 用户同意 |
| ② | `feat/soc-support` | `/home/public/dftcourse3/liwensheng/AutoWannier-task2-soc` | 基于 ① 合入后（或 rebase ①）+ MoTe2_soc & 强 SOC 验收 + 审查 + 用户同意 |
| ③ | `feat/subspace-opt` | `/home/public/dftcourse3/liwensheng/AutoWannier-task3-subspace` | 基于 ① 合入后 + 26 材料开发验收 + Advisor & Developer 审查 + Lead 把关 + 用户同意 |
| ④ | `feat/auto-target` | `/home/public/dftcourse3/liwensheng/AutoWannier-task4-autotarget` | 26 材料一致性核查表 + 审查 + 用户同意 |
| ⑤ | `exp/3d-validation` | `/home/public/dftcourse3/liwensheng/AutoWannier-task5-3d` | 基于 ①（及 ③ 若合入）+ Si/GaAs/体相 MoS2 验收 + 审查 + 用户同意 |

---

## 4. `w003` 运行环境冻结路径

已在 `w003` 上实测确认：
- **Julia**：`/home/public/dftcourse3/liwensheng/software/julia-1.10.13/bin/julia`（环境变量 `AW_JULIA` / `AUTOWANNIER_JULIA`）
- **Python**：`/home/public/dftcourse3/liwensheng/software/autowannier-research/python/bin/python3`
- **OpenMX**：`/home/dftcourse/from_suzhou/software/openmx3.9/bin/openmx`
- **OpenMX PAO/VPS 数据**：`/home/dftcourse/from_suzhou/software/openmx3.9/DFT_DATA19`（已确认含 `Si`, `Ga`, `As`, `Mo`, `S`, `Bi`, `Se`, `W`, `Te` PAO/VPS）
- **PBS 队列**：`cmt`（长任务，walltime 1680h）、`short`（≤10h）、`veryshort`（≤5min）；多 worker 并行时须显式设置 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1`。

---

## 5. 3D 网格策略（已通过 Julia `kmesh.jl` 实测校验）

### 5.1 标定依据（来自 26 个 2D 材料开发集）

实测 26 个 2D 材料的倒格矢长度 $|b_1|, |b_2| \in [1.660, 2.890]\,\text{Å}^{-1}$：
- 2D `16×16×1` 粗网格：$\Delta k_{16}$ 中位数 $= 0.1254\,\text{Å}^{-1}$（范围 `[0.1038, 0.1806]`）
- 2D `24×24×1` 细网格：$\Delta k_{24}$ 中位数 $= 0.0836\,\text{Å}^{-1}$（范围 `[0.0692, 0.1204]`）
- 若把 2D 的 `24` 硬套到 3D（$24^3 = 13824$ k 点，近邻数 $n_n = 8\text{–}14$），单次优化成本将是 2D 的 **32–56 倍**，内存与 3600 s 预算必然失控。

### 5.2 统一自适应网格公式（`mesh_policy = "auto_dk"`）

设倒格矢三列为 $\mathbf{b}_1, \mathbf{b}_2, \mathbf{b}_3$（单位 $\text{Å}^{-1}$，含 $2\pi$，与 `rlat.dat` 一致）：
- **维度判定**：若某轴 $d$ 对应真空层（`config["periodic"][d] == false`，或 2D 模式下 $d=3$），则固定 $N_d = 1$；否则为周期轴。
- **目标倒空间间距**：
  - 2D（2 条周期轴）：默认保持定型策略 `fine = [24, 24, 1]`、`coarse = [16, 16, 1]`（等价于 $\Delta k_{\text{fine}} \approx 0.084\,\text{Å}^{-1}$）。
  - 3D（3 条周期轴）：
    - 细网格目标间距：$\Delta k_{\text{fine}} = 0.16\,\text{Å}^{-1}$
    - 粗网格目标间距：$\Delta k_{\text{coarse}} = 0.24\,\text{Å}^{-1}$（与 2D `16/24 = 2/3` 同比例）
- **逐轴取整与总点数护栏**：
  $$N_d = \mathrm{round\_even}\!\left(\mathrm{clip}\!\left(\left\lceil \frac{|\mathbf{b}_d|}{\Delta k} \right\rceil,\ 4,\ 24\right)\right)$$
  其中 $\mathrm{round\_even}(x) = 2\lceil x/2 \rceil$（保证偶数网格，使 Nyquist 对称分裂与 $\Gamma$/TRIM 点包含一致）。若 $\prod_d N_d > N_{k,\max} = 2048$，按比例缩放 $\Delta k \leftarrow \Delta k \cdot (\prod_d N_d / 2048)^{1/3}$ 并重新逐轴 `round_even`（保持各向同性 $\Delta k_1 \approx \Delta k_2 \approx \Delta k_3$，确保 3D 正权重有限差分模板良态）。
- **网格合法性门禁（运行前自动校验）**：调用 `kmesh.get_w_b(mesh, B, type)`，要求全部权重 $w_b > 0$ 且完备性误差 $\|\sum_b w_b \mathbf{b}\mathbf{b}^T - I\|_F < 10^{-9}$。

### 5.3 ⑤ 三个 3D 验证材料的实测网格与预算表

以下 6 组网格已于 2026-11-28 在 `w003` 上通过 `kmesh.jl` 实际运行验证（全部一次通过，完备性误差 `< 8e-16`，权重严格为正）：

| 材料 | 原胞晶格（Å） | 目标带 $N$ | 粗网格 (`coarse`) | 细网格 (`fine`) | 细网格 $N_k$ | 3D 近邻数 $n_n$ | 细网格 $\Delta k$ ($\text{Å}^{-1}$) | 模板误差 | 相对 2D `InSe` 计算量比 | 单次 MLWF 预算 |
|---|---|---:|---|---|---:|---:|---|---:|---:|---:|
| **Si**（金刚石原胞 FCC） | $a = 5.431$ | 8（$sp^3$） | `8×8×8` (512) | `12×12×12` | 1728 | 8 | `[0.167, 0.167, 0.167]` | `7.58e-16` | ~0.53× | 3600 s |
| **GaAs**（闪锌矿原胞 FCC） | $a = 5.653$ | 8（$sp^3$） | `8×8×8` (512) | `12×12×12` | 1728 | 8 | `[0.160, 0.160, 0.160]` | `5.42e-16` | ~0.53× | 3600 s |
| **体相 2H-MoS2**（六方，6 原子/胞） | $a = 3.16, c = 12.29$ | 26（2×13） | `10×10×4` (400) | `16×16×4` | 1024 | 10 | `[0.144, 0.144, 0.128]` | `3.61e-16` | ~4.1× | 3600 s（若 1 次未完全收敛可扩展至 7200 s 并在方案中登记） |

> 注：计算量估算按 MLWF 核心步 $O(N_k \cdot n_n \cdot n_w^2)$ 相对 2D `InSe`（`576 × 6 × 22² = 1.67e6`）给出。Si/GaAs 的 `12×12×12` 比 2D `InSe` 更轻；体相 2H-MoS2 的 `16×16×4` 各向同性 $\Delta k$ 比值仅 1.12，兼顾层内精度与层间色散且 $N_k = 1024$ 内存可控。
> 若 Si/GaAs 仅取 4 条价带时（非纠缠），亦可同表比较；但本轮 ⑤ 验收主目标为含价带+低导带的 $sp^3$ 8 带纠缠模型（更充分检验纠缠解耦与 3D 网格策略），同时报告 4 价带误差作对照。
