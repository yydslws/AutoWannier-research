# Stage 2（P2）外部成熟实现同口径对照报告

生成时间：2026-12-09 17:14（合入 PR #2 修正 `workflow/w90_bridge.jl` 中 `aw.mmn` 的 b 矢量/k 点错位后于 `w003` 全量重跑；脚本：`tools/benchmark_p2.py`，数据目录：`~/liwensheng/autowannier-data/p2-benchmark-clean/p2_out/p2_summary.json`，同步验证 `tests/cli/test_fewband_contract.py` + 真实 `wannier90.x` **8/8 通过**）。

> [!NOTE]
> **关于 PR #2 修正前后的透明更正**：早期（2026-12-09 02:23）版本的外部对照结果受到 `w90_bridge.jl` 中 `aw.mmn` b 矢量序错位 bug 的污染（曾导致 `Wannier.jl` 在 `TBG76` 崩溃并放大了 `Wannier90 SMV` 在 `TBG76` 的误差）。合入 PR #2（`3371479` / `971f18c`）并清零重跑后，**`Wannier.jl` 与 `Wannier90` 的不变展宽 $\Omega_I$ 和初始总展宽 $\Omega_{\mathrm{MV}}$ 在三个体系上全部精确一致到 7–9 位有效数字**，以下数据为修正后的可信同口径结果。

## 1. 同口径对照结果（独立半格验证网 + 外部读回一致性）

所有后端共享完全一致的 `.win/.eig/.mmn/.amn`、同一组冻结窗/目标带与同一份独立半格验证参考谱（`reference.json`）。

| 体系 | AutoWannier 原生（不折 WS） | `Wannier90` 透传（复用 AutoWannier `U` + W90 WS） | `Wannier.jl v0.3.6` (`disentangle`) | `Wannier90 v3.1.0` (`SMV+MLWF`) | `WannierIO` `_tb.dat` 读回差 | `WannierTools 2.2.1` (`wt.x`) `_hr.dat` 读回差 | $\Omega_I$ 对账（`Wannier.jl` vs `Wannier90`） |
|---|---|---|---|---|---:|---:|---|
| **hBN**（16×16，`nw=4` 孤立价带） | **0.197 meV**（Max 0.854，**0 假带**） | **0.038 meV**（Max 0.163，0 假带） | 144.38 meV（Max 1591.8，0 假带，564.7 s） | 819.79 meV（Max 3223.0，0 假带，4.1 s，2D `z≈c/2` 真空壳陷阱） | **`0.0 eV`** | **`4.99e-10 eV`** | `1.4179257472` vs `1.417925747`（9 位一致） |
| **MoS₂**（12×12，`nw=11` d+p 流形） | **0.443 meV**（Max 4.138，**0 假带**） | **0.137 meV**（Max 0.800，0 假带） | 0.445 meV（Max 4.156，0 假带，10.8 s） | 177.57 meV（Max 827.2，0 假带，5.8 s，2D 真空壳陷阱） | **`0.0 eV`** | **`4.99e-10 eV`** | `7.03760729` vs `7.03760770`（7 位一致） |
| **TBG76**（6×6，`nw=40` 4 平带纠缠） | **3.717 meV**（Max 8.646，**0 假带**） | **2.591 meV**（Max 7.199，0 假带） | 6.905 meV（Max 17.61，**122 假带**，65.0 s） | **2.662 meV**（Max 7.467，**0 假带**，20.8 s） | **`0.0 eV`** | **`4.95e-10 eV`** | `225.730455` vs `225.730446`（7 位一致） |

（WS / MDRS 实空间胞数：`hBN` `271/271`、`MoS₂` `157/157`、`TBG76` `43/43`。）

## 2. 选型结论与关键技术发现（按 [历史路线图](../archive/2026-12-11/roadmap.md) Stage 2 裁决规则）

1. **导出链路已实现 7–9 位有效数字级严格对齐**：
   - 修复 `aw.mmn` b 矢量排序后，`Wannier.jl` 与 `Wannier90` 算出的 $\Omega_I$ 逐位吻合（hBN 9 位、MoS₂ 7 位、TBG76 7 位），`WannierIO.read_w90_tbdat` 读回差 **`0.0 eV`**，`WannierTools 2.2.1 (wt.x)` 读回体能带差 **`4.95–4.99e-10 eV`**（远优于 `1e-6 eV` 门槛），带真实 `wannier90.x` 的 `tests/cli/test_fewband_contract.py` **8/8 全绿**。
2. **默认解纠缠与局域化核心：保留 AutoWannier 原生 `SplitJointManifold` 为默认，并记录 2D WS 折叠增益**：
   - **稳健性优势**：在 2D 单层体系（hBN、MoS₂）上，`Wannier90 SMV` 即使在无 bug 的 `aw.mmn` 下仍因原子位于 `z≈c/2` 跨面外真空分支割线而劣化到 **819.8 / 177.6 meV**；`Wannier.jl disentangle` 在 `hBN`（144.4 meV）上慢且偏大，在 `TBG76` 上产生 **122 个跨带隙假带**。AutoWannier 原生 `SplitJointManifold` 在全部三个体系上保持 **0 假带** 且稳定达标（0.197 / 0.443 / 3.717 meV），并直接承载至 `TBG11164`（145,132 AO → 24 WF）。
   - **2D Wigner-Seitz 折叠已实装落地（`jobs/wannier_hr.jl`）**：基于上述“Wannier90 透传 WS”线索，现已将 `Wannier.get_Rvectors_ws` 推广至所有 1D/2D/3D 网格（`any(>(1), mesh)`），自动同步作用于 `_hr.dat` 与 `_tb.dat`。`workflow/regression_stage0.py` 实测（`2026754`，3/3 PASSED）：**`hBN` `0.197 → 0.0269 meV`（7.3×）、`MoS₂` `0.443 → 0.1387 meV`（3.2×）、`TBG76` `3.717 → 2.2924 meV`（1.62×，已全面反超 `Wannier90 SMV` 2.662 meV 与透传 2.591 meV，全 0 假带）**。
3. **直接采纳的外部成熟生态组件（`workflow/w90_bridge.jl`、`workflow/dock_bridge.jl`、`workflow/petsc_slepc_solver.py`）**：
   - **`WannierIO.jl`**：标准 `.win/.eig/.mmn/.amn` 导出 + `_tb.dat` 读回逐点对账；
   - **`Wannier.jl`**：提供 `get_Rvectors_ws` / `get_Rvectors_mdrs` 及可选外部对照；
   - **`WannierTools 2.2.1`（`wt.x`）**：下游体能带读回验收；
   - **`Wannier90 v3.1.0`（`wannier90.x`）**：保留为可选外部基线（`export_wannier90 = true`、`run_w90_smv = true`）；
   - **`DeepH-dock` + `PETSc/SLEPc`**：分别通过纯子进程桥接（MIT 核心与 GPL 工具零污染）。
