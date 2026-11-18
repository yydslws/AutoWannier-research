# 修正基线的数值认证

`fixed` 基线 = 原版 + 五处数值修正 + Gram 稳定修正。这里记录 Gram 稳定修正的认证，以及待认证的本征配对修正。

## 一、Gram 稳定修正（已认证，已并入 `fixed`）

**结论：数值修正正确，信号强（属于数值正确性，不是科学改进）。**

### 问题

构造初始 U 的 Löwdin 式 `Ksi/sqrt(Ksi'Ksi)` 在 Gram 矩阵接近奇异时会失去酉性，hBN 上初始 Ω 出现负值。改用 SVD 极分解能否修好，同时不改变其他输入的结果？

### 设置

- 修法：最小本征值 < 1e-10 时改用 SVD 极分解（正好是代码原本打印 "very small eigenvalue" 警告的条件）；舍入误差级的负本征值（≥ −1e-12 × 谱尺度）不再报错。提交 `5c776489`。
- 认证（2026-11-13，当时这个补丁叫 B1.2）：13 组回归数据在固定迭代数、单线程下与只有五处修正的版本（`decf7dc`）逐数据集比较；hBN 九个候选初值单独检查。

### 结果

| 检查 | 结果 |
|---|---|
| 13 组回归（H/S/U 三个输出数据集） | 13/13 逐位相同，没有出现警告例外 |
| hBN 九候选初值最大 ‖U†U − I‖F | 修前最大约 1e44 → 修后 4.85e-12 |
| hBN 初始 Ω | 修前有 5 个负值 → 修后全部非负（80.3–111.8 Å²） |

13 组包括 SOC14 的 12²/16² × Γ/重新搜索的最佳锚点 × SCDM/MLWF 共 8 组，以及消融用的 MoTe2、MoTe2-SOC 等。论文锚点 (1/12, 2/12, 0) 的几组不在其中，[original-vs-fixed](../original-vs-fixed/) 重跑时一并确认。

### 注意

- **科学上没有救回 hBN。** 用修正后的代码重评 hBN 九个候选：科学成功 3/9，严格收敛 4/9；五条选列规则全部失败。见 [column-selection](../column-selection/)。
- 早期还有一个更窄的补丁（旧称 B1.1，只处理负本征值），已被这个修正取代。

## 二、本征配对修正（待认证，未并入 `fixed`）

### 问题

`jobs/job_diag_all_k.jl` 和 `jobs/job_anchor.jl` 对 Arpack 的 Ritz 向量做 S 正交化时，列被置换，`egval[i]` 不再对应第 i 列，SCDM 的展宽权重和 QR 选列用错了能量。修法：按能量排序，改用对称因子保持列序。开启方法时运行的当前代码已经带了这个修正（`scdm_utils.s_orthonormal_eigenpairs`）。

### 待做

用 `python baselines/materialize.py fixed-eigpair DEST` 导出候选源码，在同样的 13 组回归上与 `fixed` 比较：

- 逐位相同的组：说明这些输入上置换是平凡的，旧结论不受影响。
- 不同的组：报告 H/S/U 差异、Ω、梯度和离网格误差的变化，以及是否改变了选中的锚点和列。

通过标准由用户根据报告决定。通过后作为新提交并入 `fixed`，并更新本节。

## 重跑

状态：配置待补（`configs/`）。13 组回归的输入和配置见旧仓库 `exp/b1-2` 的 `experiments/b1-2/plan.json`；hBN 九候选见 `release/structured` 的 `experiments/task3a`。服务器上的认证脚本是 `tests/structured/regression.py`（SOC14 部分）。

## 证据位置

- 旧仓库 [`exp/b1-2@262ffab`](https://github.com/yydslws/AutoWannier-lws/tree/262ffabfd2f0f41d44b483b3938cec415d82ebc7)（`RESULTS.md`、13 组逐位比较 `regression.json`、`hbn-results.json`）
- 旧仓库 [`exp/b1-1@d223ea7`](https://github.com/yydslws/AutoWannier-lws/tree/d223ea70fb40157948f669827198400b0f81140e)
- 修正提交：本仓库 `5c776489`；候选补丁：`baselines/materialize.py` 的 `PATCHES['fixed-eigpair']`
