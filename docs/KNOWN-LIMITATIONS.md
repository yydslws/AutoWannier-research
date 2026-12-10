# 已知限制（`./autowannier` 主线）

2026-12-10 按 `dev-lws` 现状重写；逐项证据见 [capability-matrix](capability-matrix.md)，现状见 [STATUS](STATUS.md)。
11-30 版（路线 A 二维流程的限制）归档在 [archive/route-a](archive/route-a/KNOWN-LIMITATIONS-route-a.md)。

## 未实现

- **非共线磁性**：无代码、无数据。输入被识别为 `noncollinear` 时按 SOC 非磁路径处理（偶数 nw、Kramers 配对），对磁性体系是错的。
- **严格 TRS 约束的 SOC 优化**：只做 Kramers 配对初值，在普通幺正流形上优化；强 SOC 体系（如 Bi₂Se₃）离网 $(k,-k)$ TRS 误差可达约 0.4 meV。检查 `report.json` 中的离网 TRS 指标。
- **对称性适配 Wannier 函数（SAWF）**、**自旋算符**、`band.h5` 输出。
- **HopTB 导出**的位置矩阵与中心被置零，只能算能带 / DOS。

## 已实现、验证不足

- **精确重叠矩阵的适用范围**：需要 AO 目录旁边有生成它的 OpenMX 输入（PAO 文件路径），且 n_ao ≤ 256；DeepH 网络预测的 H 若没有配套 OpenMX 输入，以及大超胞，仍用中点近似（高能带 M 不准，外窗只能切紧）。
- **1 meV 容差**：`69a32c3` 解锁 `14³/16³/20²` 加密后，已完成 16 体系 **13/16 通过**（含 3D 金属 `Al 0.388`、`Pt 0.535`、`Fe_dn 0.741`、`InPd 0.819`、`Fe_up 0.865 meV` 与 SOC `MoTe₂ 0.616`、`Bi₂Se₃ 0.953 meV`）；`W`（`1.098 meV`, `nw=9`）、`AsB`（`1.707 meV`）、`Pd`（`3.142 meV`）仍触及基底壳层下限未过。
- **大体系与 3D 缺陷超胞零参数流程**：`TBG1084 --target auto`（`1.986 meV`, `4×4→6×6`）与万原子 `TBG11164 --target auto`（`[3,3,1]` 留出集 `0.107 meV`, `--kmesh 6,6,1`）已正式含留出集通关；3D 中等超胞（如 `Si63_defect`, `n=819`）Phase 3 尚未解锁 `4³→6³` 自动加密（默认 `[4,4,4]` 为 `6.626 meV / 0g`）。
- **自动选外窗**、**SMV 解纠缠**：已进入恢复链，未做系统对照。
- **费米能**：缺 `n_valence` 且 $E_F$ 距最近带 < 10 meV 时只告警，不自动修正。

## 使用约定

- 共线磁性输入必须指定 `--spin-channel up|dn`，每个通道各跑一次。
- `--tolerance-meV` 默认 1；不给 `--target` 时报错，`--target auto` 由程序按体系自动选目标带，并写进 `report.json`。
- 配置有两套：fewband 用 `wannier.toml`，旧 `autowannier.py` 用 JSON。
- w003 上 `qsub -v` 传不进作业，参数需直接写进 PBS 脚本（见 `workflow/pbs/submit_fewband.sh`）。
