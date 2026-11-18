# 原版复现

**结论：复现成功，信号强。** 用原作者代码（`original` = `1278e092`）和仓库自带的 MoTe2 数据，非 SOC 和 SOC 的论文数字都能逐位或在四舍五入精度内复现。

## 问题

原作者代码在原始数据上能否复现论文和图名里的数字？

## 设置

- 代码：原版 `1278e092`，算法一行不改。
- 数据：仓库自带的 `tests/MoTe2`（非 SOC，7 带）和 `tests/MoTe2_soc`（SOC，第 33–46 带，共 14 带），没有重算 DFT。
- 论文口径：原版 `wannier_interp.py` + `plot_openmx_openmx_band.py`，读 `openmx.Band` 的 Γ–M–K–Γ 路径（90 点）；非 SOC 用 [-7, 0] eV 能窗。

## 结果

| 体系 | 量 | 论文 / 图名 | 复现 |
|---|---|---:|---:|
| MoTe2 非 SOC | 最佳锚点 + MLWF 路径 RMS | 3.099 meV | 3.0987 meV（差 −8.5×10⁻¹¹ eV） |
| MoTe2 非 SOC | 最佳锚点 | k-index 47，(0.25, 5/6, 0) | 相同 |
| MoTe2 SOC 16² | 论文锚点 + SCDM η | 3.92 meV | 3.917687 meV |
| MoTe2 SOC 16² | 论文锚点 + MLWF η | 1.26 meV | 1.256970 meV |
| MoTe2 SOC 16² | Γ 锚点 + MLWF η | 18.2 meV | 18.201752 meV |
| MoTe2 SOC 16² | Ω（SCDM / MLWF） | 340 / 272 | 339.75 / 272.22 Å² |

非 SOC 的 MLWF 88 步收敛，HopTB 能带计算也成功跑通。

## 必须知道的两点

1. **SOC 必须用论文锚点 (1/12, 2/12, 0)。** 原仓库 `best_anchor.dat` 存的是 12² 网格的坐标，在 16² 网格上重新搜索会选到另一个锚点，结果是 66 meV 而不是 1.26 meV（见 [original-vs-fixed](../original-vs-fixed/)）。
2. **论文的 1.26 meV 是提前停止的结果。** 原版 MLWF 因函数值变化达到阈值而停止，投影梯度 g = 0.0102，并没有收敛。强制收敛（g ≤ 1e-5）后原版反而变差到 2.74 meV；修正版严格收敛是 0.149 meV。

## 重跑

状态：已试跑（2026-11-18，运行代码 `1a960aa`）。Γ 项按用户明确更新的标准验收通过：约 18.2 meV，不要求逐位一致；其余三项仍要求打印精度一致。

运行：设置 `AW_RUNS`（仓库外输出目录）、`AW_JULIA`、`AW_PYTHON`，执行 `bash experiments/reproduction/run.sh <配置名>`。脚本复制仓库测试输入到输出目录后运行，所有计算产物留在 `AW_RUNS`。评价使用导出的原版插值器和原版读带/RMS 函数。

| 项目 | 期望 meV | 实测 meV | 核验 |
|---|---:|---:|---|
| 非 SOC 路径 RMS | 3.0987 | 3.098659214480 | 打印精度一致；锚点 47，(0.25, 5/6, 0) |
| SOC 论文锚点 SCDM η | 3.917687 | 3.917686924232 | 打印精度一致 |
| SOC 论文锚点 MLWF η | 1.256970 | 1.256970114669 | 打印精度一致 |
| SOC Γ 锚点 MLWF η | 约 18.2，不要求逐位一致 | 18.199993438270 | 通过；未达到梯度收敛 |

Γ 组的九个输入文件 SHA256 全部与旧 `paper-compare/plan.json` 一致，所选 14 列也与旧结果相同。初始 Ω 为 385.9555923669069 Å²（旧值 385.95559236690747），均执行 92 步；最终 Ω 为 316.07872403044666 Å²（旧值 316.07350497334335）。函数/梯度调用为 351/264（旧值 369/282）。因此差异已出现在优化轨迹，不能只归因于打印或评价舍入。可能与重新对角化的细小差别、随机初值和线搜索敏感性有关，原因尚未认证。用户提供历史两次约 18.194 / 18.202 meV，明确放行本次约 18.200 meV，并将期望改为“约 18.2，不要求逐位一致”；未调参重跑。

| 配置 | 参照 | 数据 | 关键设置 | 期望 |
|---|---|---|---|---|
| `nonsoc.json` | `original` | `tests/MoTe2/preprocessed` | 沿用 `tests/MoTe2/scdm/scdm_config.json`，最佳锚点 + MLWF | 路径 RMS（[-7, 0] eV）3.0987 meV |
| `soc-paper-anchor.json` | `original` | `tests/MoTe2_soc/preprocessed` | 16×16，`anchor_point` = [1/12, 2/12, 0]，MLWF 500 步、g/f 阈值 1e-5 | SCDM η 3.917687，MLWF η 1.256970 meV |
| `soc-gamma.json` | `original` | 同上 | 同上，Γ 锚点 | MLWF η 约 18.2 meV，不要求逐位一致 |

η 用原版 `plot_openmx_openmx_band.py` 的读带和 RMS 函数，只取第 33–46 带、路径 90 点、不平移。精确配置可从旧仓库 `exp/paper-compare` 的 `experiments/paper-compare/plan.json`（A 组 `A-B0-16-paper-original`、`A-B0-16-gamma-original`）提取。

## 证据位置

- 非 SOC：旧仓库 [`cluster-reproduction@214fda1`](https://github.com/yydslws/AutoWannier-lws/tree/214fda179ed804d7944d2d87fcff84fc6dfb5030)（`report.md`、`logs/results.json`）
- SOC：旧仓库 [`exp/paper-compare@3f0fcec`](https://github.com/yydslws/AutoWannier-lws/tree/3f0fcec2d65e22d7c00dc135c51217e4352a45ba)（`RESULTS.md` A、D 节，`experiments/paper-compare/results.json`）
