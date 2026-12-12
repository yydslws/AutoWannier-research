> **历史快照** · 取自 00210093，原文中的计划、强结论、状态与分母仅供追溯。解释与更正见[研究历程](../../progress-history.md)，当前入口见[项目首页](../../../README.md)。

# 已知限制（`./autowannier` 主线）

实测覆盖范围按[版本表](../../version-map.md)区分，未合入的探索性结果见[实验索引](../../experiment-index.md)。

2026-12-11 按 `c333eb7` 阶段的实测情况更新；逐项证据见 [capability-matrix](../../capability-matrix.md)，现状见 [STATUS](../../STATUS.md)。
11-30 版（路线 A 二维流程的限制）归档在 [archive/route-a](../../archive/route-a/KNOWN-LIMITATIONS-route-a.md)。

## 未实现

- **对称性适配 Wannier 函数（SAWF）**、**完整矩阵自旋算符导出（`wannier90.spn`）**、`band.h5` 输出（注：非共线磁性的占据态矢量自旋磁矩 `<σ_x, σ_y, σ_z>` 审计已实现并实测通过）。
- **HopTB 导出**的位置矩阵与中心被置零，只能算能带 / DOS。

## 已实现、验证不足

- **精确重叠矩阵的适用范围**：需要 AO 目录旁边（含符号链接逻辑父目录）有生成它的 OpenMX 输入（PAO 文件路径），且 `n_ao ≤ 256`；DeepH 网络预测的 H 若没有配套 OpenMX 输入，以及大超胞，仍用中点近似（高能带 M 不准，外窗只能切紧；如 `MoTe₂_SOC` 在无 PAO `midpoint` 交叠 + 严格 TRS 辛流形下 `tol=1.0` 停在 `16×16` `1.729 meV`，而 `exact_pao` 的 `Bi₂Se₃_SOC` 正常达 `0.953 meV PASSED`）。
- **1 meV 容差**：解锁 `14³/16³/20²` 加密及 `tol ≤ 1.5 meV` PDWF 壳层扩容后，已完成 17 体系 **13/17 通过**（含 3D 金属 `Al 0.388`、`Pt 0.535`、`Fe_dn 0.741`、`InPd 0.819`、`Fe_up 0.865 meV` 与严格 TRS-SOC `Bi₂Se₃ 0.953 meV`）；`W`（`1.098 meV`, `nw=9`）、`Nb`（`1.634 meV`）、`AsB`（`1.709 meV`）、`Pd`（`3.142 meV`）已证实属 `s+p+d` 原子壳层表示下界（`tol=5.0` 全过）。
- **非共线磁性覆盖范围**：`spin_mode = noncollinear_magnetic` 已在两套真实 OpenMX 铁磁倾角 + SOC 金属（`Fe_NC_111` `3.840 meV / 0g`、`Co_NC_101` `3.400 meV / 0g`，矢量磁矩与倾角误差 `< 2%` / `< 0.003°`）零调参验证通过；非共线反铁磁（如 Mn₃Sn）与非共线绝缘体待补充实测。
- **自动选外窗**、**SMV 解纠缠**：已进入恢复链，未做系统对照。
- **费米能**：缺 `n_valence` 且 $E_F$ 距最近带 < 10 meV 时只告警，不自动修正。

## 使用约定

- 共线磁性输入必须指定 `--spin-channel up|dn`，每个通道各跑一次。
- `--tolerance-meV` 默认 1；不给 `--target` 时报错，`--target auto` 由程序按体系自动选目标带，并写进 `report.json`。
- 配置有两套：fewband 用 `wannier.toml`，旧 `autowannier.py` 用 JSON。
- w003 上 `qsub -v` 传不进作业，参数需直接写进 PBS 脚本（见 `workflow/pbs/submit_fewband.sh`）。
