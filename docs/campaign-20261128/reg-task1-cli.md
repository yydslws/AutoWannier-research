# 任务 ① 方案登记：`select --capacity-policy final` 命令行入口与 3D 网格泛化

- **任务编号**：`task1-cli`
- **分支与基线**：`feat/cli-final-policy`（基线 `dev-lws @ 20d3a0d`）
- **实施与审查**：Advisor（因 Developer 沙箱命令组件故障代理实施），完成后交 Reviewer / Developer 做纯文本 diff 独立交叉审查
- **数据输出目录**：`/home/public/dftcourse3/liwensheng/autowannier-data/campaign-20261128/task1-cli/`
- **登记日期**：2026-11-28
- **数据红线**：`development_only = true`，全程严禁打开任何 `holdout/` 路径或使用留出种子 `2026112619007319`。

## 改动清单
1. `autowannier.py`：`select` 新增 `--capacity-policy final` 与 `--mesh-policy` / 预算迭代覆盖选项；`evaluate` 与 `offgrid_kpoints` 支持 3D 网格同时保持 2D 非方阵拒绝行为。
2. `workflow/prepare.py`：实现 `resolve_meshes`（2D 默认 `24×24×1 / 16×16×1`，3D `auto_dk` 按 Step 0 策略）、完整细网格训练制备与 `<0.25` 容量判定、3D 开发点校验。
3. `workflow/selection.py`：新增 `EXTRAS_FINAL = (0, 1, 2, 4, 6)` 与 `candidates(..., kmesh, extras, mlwf_seconds, mlwf_iterations)` 向后兼容参数。
4. `workflow/run.py`：实现 `final` 全量从头 5 候选管线（扫描臂 600 s 筛选 → 细网格 4 种子 3600 s → 粗网格 4 种子 3600 s 取最小有限 `Omega` → `ao_bloch_seed` 逐级初始化并优化一次 3600 s → 5 候选按开发全目标 RMS 选单端点并记录 `min_omega` 对照），严禁复用历史缓存；`Model` 按 `cfg["kmesh"]` 插值。
5. `tools/evaluation.py`、`tools/ao_bloch_seed.py`：将 `mesh` 泛化为 3 元组（标量保持 100% 向后兼容）。
6. `methods/switches.py`、`workflow/solver.jl`：预留 Step 0 扩展字段与 `isspinful` 装配协议兼容。
7. `tests/cli/test_final_policy.py`：新增覆盖 `final` 策略、Layer A 参数、3D `Model`/`ao_bloch_seed`/`resolve_meshes` 的单元测试。

## 锁定验收标准
- **Layer A（确定性等价）**：固定种子与有限迭代步数（非 wall-clock），新入口 `select --capacity-policy final` 与旧脚本在开发集误差差别 `< 1%`。
- **Layer B（从头端到端）**：`MoTe2`、`ZrS2`、`hBN` 从头跑，开发集全目标 RMS 与冻结开发结果（`0.0258 / 0.0321 / 7.6785 meV`）差值不超过 `max(0.05 meV, 10%)`，3/3 收敛。
- **新材料闭环与全量回归**：1 个新材料一条命令跑通；原有全部 Python 与 Julia 测试及新增单测全过。
