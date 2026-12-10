# 已知限制（`./autowannier` 主线）

2026-12-10 按 `dev-lws` 现状重写；逐项证据见 [capability-matrix](capability-matrix.md)，现状见 [STATUS](STATUS.md)。
11-30 版（路线 A 二维流程的限制）归档在 [archive/route-a](archive/route-a/KNOWN-LIMITATIONS-route-a.md)。

## 未实现

- **非共线磁性**：无代码、无数据。输入被识别为 `noncollinear` 时按 SOC 非磁路径处理（偶数 nw、Kramers 配对），对磁性体系是错的。
- **严格 TRS 约束的 SOC 优化**：只做 Kramers 配对初值，在普通幺正流形上优化；强 SOC 体系（如 Bi₂Se₃）离网 $(k,-k)$ TRS 误差可达约 0.4 meV。检查 `report.json` 中的离网 TRS 指标。
- **对称性适配 Wannier 函数（SAWF）**、**自旋算符**、`band.h5` 输出。
- **HopTB 导出**的位置矩阵与中心被置零，只能算能带 / DOS。

## 已实现、验证不足

- **复杂多原子金属**：W、InPd、Fe（上 / 下自旋）零手工窗通过；AgSc、Cu4Sc2 尚未降到 5 meV 以下。默认流程对未见过金属的表现以 `blind-1210` 盲测为准。
- **大体系纯零参数流程**：TBG11164 正式通过用的是 `tbg-6.toml` 配置；TBG1084 4×4 纯默认为 5.24 meV。
- **自动选外窗**、**SMV 解纠缠**：已进入恢复链，未做系统对照。
- **费米能**：缺 `n_valence` 且 $E_F$ 距最近带 < 10 meV 时只告警，不自动修正。

## 使用约定

- 共线磁性输入必须指定 `--spin-channel up|dn`，每个通道各跑一次。
- `--tolerance-meV` 默认 1；不给 `--target` 时报错，`--target auto` 由程序按体系自动选目标带，并写进 `report.json`。
- 配置有两套：fewband 用 `wannier.toml`，旧 `autowannier.py` 用 JSON。
- w003 上 `qsub -v` 传不进作业，参数需直接写进 PBS 脚本（见 `workflow/pbs/submit_fewband.sh`）。
