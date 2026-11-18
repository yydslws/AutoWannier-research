# 固定基线与原版参照

| 名字 | 提交 | 内容 | 分支 |
|---|---|---|---|
| `original` | `1278e092` | 原版参照：原作者代码，一行不改 | `reference/original` |
| `fixed` | `78fe95f` | 原版 + 五处数值修正 + Gram 稳定修正 + 本征配对修正。**唯一基线** | `baseline/fixed` |

`fixed` 是唯一基线；`original` 只作原版参照。二者都是本仓库历史里的真实提交，`git diff 1278e092 78fe95f` 就是全部修正。

**五处数值修正**（`decf7dc` 及之前五个提交）：k 点相位去掉多余的 2π；中点重叠对称化；spread 梯度对重叠两端都求导；偶数网格 Nyquist 端点权重；double-erfc 窗口边界。SCDM 选列和 MLWF 算法不变。

**Gram 稳定修正**（`5c776489`）：构造初始 U 的 `Ksi/sqrt(Ksi'Ksi)` 在 Gram 矩阵接近奇异时会失去酉性（hBN 上误差最大约 1e44，初始 Ω 出现负值）。最小本征值 < 1e-10 时改用 SVD 极分解；舍入误差级的负本征值不再报错。Gram 谱一直在 1e-10 以上的输入走原代码，结果逐位不变。认证见 [experiments/fixed-baseline-certification](../experiments/fixed-baseline-certification/)。

## 怎么选

配置里写 `"baseline": "fixed"`（默认，可省略）运行唯一基线。复现原版参照时兼容使用 `"baseline": "original"`；这里的配置字段名保留兼容性，不表示原版也是基线。所有 `methods` 都关闭时，入口把对应提交的源码导出到 `<scdm_dir>/.baseline-source/` 再运行。打开任意方法时运行的是当前代码，不经过基线。

旧值仍然能读：`"B1"`、`"B1.1"`、`"B1.2"` → `fixed`，`"B0"` → `original`，会打印弃用提示。这些旧名现在选择新版 fixed，包含本征配对修正，不再与旧 B1.2 逐位相同。复现旧结果须导出历史 `fixed-pre-eigpair`（`5c776489`），不能把历史结果当作新版 fixed 的验证结果。

## 已并入：本征配对修正

`jobs/job_diag_all_k.jl` 和 `jobs/job_anchor.jl` 用 `X*V*D^-1/2` 对 Arpack 的 Ritz 向量做 S 正交化。Arpack 返回的是欧氏单位范数向量，`X'SX` 的对角元不相等，按升序排列的 `V` 实际上是一个置换矩阵，于是 `egval[i]` 不再对应第 i 列，SCDM 的展宽权重和 QR 选列用错了能量。修法：按能量排序，改用对称因子 `X*V*D^-1/2*V'`。

2026-11-18，用户审阅 13 组严格等步数、单线程的端到端认证结果后，明确决定并入；新版 fixed 为 `78fe95f`。详见 [认证表](../experiments/fixed-baseline-certification/README.md)。结果不是一致改善：13/13 H/S/U 均非逐位相同，SOC16 最佳锚点 500 步的 Ef ± 2 RMS 从 8.8223 升至 10.4133 meV；认证的配置锚点和有序列均保持不变。

`materialize.py fixed-pre-eigpair DEST` 导出历史旧 fixed（`5c776489`）；`fixed-eigpair` 始终在该历史提交上加原认证补丁，其源码与新版 `fixed` 逐字节相同。这两个名字只供历史复现，不是额外基线，配置仍选 `fixed`。默认导出不加预算外壳；已缓存的旧 SHA 会在下次运行时重新导出。

## 工具

- `materialize.py LAYER DEST [--harness]`：用 `git show` 导出固定提交的 Julia/Python 源码和依赖声明，写 `source-manifest.json`（逐文件 SHA256）。不检出、不移动历史文件，不碰数据。
- `--harness`：给导出的源码加一个运行外壳，只让 Optim 的迭代上限、梯度/函数阈值和时间预算可以用环境变量 `AW_ITERATIONS`、`AW_G_TOL`、`AW_F_TOL`、`AW_SECONDS` 配置，并保留优化结果供审计。默认值与原配置相同，目标函数和梯度不变。SOC14 回归验证过有无外壳的 H/S/U 逐字节相同。
- `resolve.py`、`dispatch.jl`：公共入口的开关解析。全部关闭时导出并执行基线源码；开启方法时运行当前代码，归一化后的配置保存为 `structured-config.json`。

这个兼容入口只覆盖基线支持的几何和算法，不会偷偷用当前代码的三维 / 正交网格扩展去改变基线。
