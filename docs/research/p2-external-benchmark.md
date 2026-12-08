# Stage 2（P2）外部成熟实现同口径对照报告

生成时间：2026-12-09 02:23（`w003` 实测，脚本：`tools/benchmark_p2.py`，数据目录：`~/liwensheng/autowannier-data/p2-benchmark-out`）。

## 1. 同口径对照结果（独立半格验证网 + 外部读回一致性）

所有后端共享完全一致的 `.win/.eig/.mmn/.amn`、同一组冻结窗/目标带与同一份独立半格验证参考谱（`reference.json`）。

| 体系 | AutoWannier 原生 (`SplitJointManifold`) | `Wannier.jl v0.3.6` (`disentangle`) | `Wannier90 v3.1.0` (`SMV+MLWF`) | `WannierIO.jl` `_tb.dat` 读回差 | `WannierTools 2.2.1` (`wt.x`) `_hr.dat` 读回差 | WS / MDRS 胞数 |
|---|---|---|---|---:|---:|---:|
| **hBN**（16×16，`nw=4` 孤立价带） | **0.197 meV**（Max 0.854，**0 假带**） | 0.197 meV（Max 0.854，0 假带，10.1 s） | 721.36 meV（2D 真空壳陷阱，4.2 s） | **`0.0 eV`** | **`4.99e-10 eV`** | 271 / 271 |
| **MoS₂**（12×12，`nw=11` d+p 流形） | **0.443 meV**（Max 4.138，**0 假带**） | 0.449 meV（Max 4.139，0 假带，47.6 s） | 2.114 meV（Max 24.92，0 假带，8.8 s） | **`0.0 eV`** | **`4.99e-10 eV`** | 157 / 157 |
| **TBG76**（6×6，`nw=40` 4 平带纠缠） | **3.804 meV**（Max 9.314，**0 假带**） | ❌ 上游 `orthonorm_freeze` 断言崩溃（`disentangle.jl:272`） | 37.338 meV（Max 203.82，**82 假带**，52.4 s） | **`0.0 eV`** | **`5.00e-10 eV`** | 43 / 43 |

## 2. 选型结论（按 `docs/roadmap.md` Stage 2 裁决规则）

1. **默认解纠缠与局域化核心：保留 AutoWannier 原生 `SplitJointManifold` 为默认**
   - 在孤立体系（hBN / MoS₂）上与 `Wannier.jl` 持平（0.197 / 0.443 meV），比 `Wannier90 v3.1.0`（2D 网格下受 `get_bvectors` 面外真空壳层干扰）精度高 **4.8×–3600×**；
   - 在少带纠缠魔角体系（TBG76）上比 `Wannier90 SMV+MLWF` 精度高 **9.8×** 且把 **82 个跨带隙假带降为 0**，同时绕开了 `Wannier.jl v0.3.6` 在冻结投影处（`orthonorm_freeze`）的上游崩溃缺陷。
2. **直接采纳的外部成熟生态组件（`workflow/w90_bridge.jl`）**：
   - **`WannierIO.jl`**：标准 `.win/.eig/.mmn/.amn` 导出 + `_tb.dat` 读回逐点对账（三体系最大特征值差均 **`0.0 eV`**）；
   - **`Wannier.jl`**：提供 `get_Rvectors_ws` / `get_Rvectors_mdrs`（Wigner-Seitz / MDRS 胞矢与简并度，为阶段 3 三维斜晶胞折回就绪）及可选 `max_localize` / `disentangle` 对照；
   - **`WannierTools 2.2.1`（`wt.x`）**：下游读取 `wannier90_hr.dat` 计算体能带，与 AutoWannier 自插值最大误差 **`5.0e-10 eV`（远优于 `1e-6 eV` 验收门槛）**；
   - **`Wannier90 v3.1.0`（`wannier90.x`）**：保留为可选外部基线（`export_wannier90 = true`、`run_w90_smv = true`）。
3. **求解后端槽位（`workflow/solver_backend.jl`）**：
   - 统一 `dense_interior` / `sparse_interior` / `petsc_slepc`（经 `AW_PETSC_SOLVER` 外部子进程协议，保持核心 MIT 与 GPL 工具解耦），单元测试 `tests/release/p2_bridge.jl` 9/9 通过。
