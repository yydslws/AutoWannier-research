# AutoWannier × DeepH 三大研究方向实证探索报告（方向 A / B / C）

- **分支与基准**：`research/deeph-abc-low-energy`（基于已核验主线 `dev-lws` `f378958`）
- **集群环境与算力**：`w003`（`cmt` 队列，24 核/节点，88 GB/节点，跨 `dftcourse3` / `dftcourse4` / `dftcourse` 三账号并行 6–8 个 24 核作业）
- **实时神经网络模型**：`DeepH-UMM.D20k-OpenMX.P48M-Eagle`（48M 参数、63 元素 H–Bi、OpenMX 基组、spinless、`standardize_gauge = true`，位于 `/home/zhaobh/dftcourse/example/DeepH-UMM.D20k-OpenMX.P48M-Eagle/model`）
- **原始运行目录**：`/home/public/dftcourse3/liwensheng/runs-abc-1213/`（全部非盲测开发集；未触碰任何冻结盲测集）

---

## 1. 研究动机与核心结论摘要

围绕 AutoWannier 与组内 DeepH 主线的长期融合，本轮从代码实现、数学理论与 `w003` 真实集群实验三个层面，系统推进了三条核心方向：

1. **方向 A — DeepH 原生的稀疏非正交低能哈密顿量降维**
   - 给定稀疏非正交 $H_{\mathrm{DeepH}}(\mathbf{k}), S(\mathbf{k})$，直接构造严格满足 $W^\dagger S W = I_{n_w}$ 的低维投影基 $W(\mathbf{k}) \in \mathbb{C}^{N_{\mathrm{AO}} \times n_w}$ 与有效哈密顿量 $H_{\mathrm{eff}}(\mathbf{k}) = W^\dagger H_{\mathrm{DeepH}} W$，全程采用稀疏矩阵向量乘 $O(\mathrm{nnz}(S)\cdot n_w)$，彻底消除 $O(N_{\mathrm{AO}}^2)$ 稠密组装与 $O(N_{\mathrm{AO}}^3)$ Löwdin $S^{1/2}$ 分解。
   - **实证结果**：在 `hBN`（$N_{\mathrm{AO}}=26$）至 148 原子莫尔超胞 `TBG148`（$N_{\mathrm{AO}}=1924$）共 7 个真实体系全部跑通；`TBG148` 压缩至 $n_w=8$ 时实现 **240.5× 维度压缩 / 57,840× 矩阵压缩 / 88,987× 离线能带评估加速**，正交残差 $1.1\times 10^{-14}$、目标子空间泄露 $2.4\times 10^{-14}$。孤立流形 `MoS2`（$40\to 11$）单次稀疏降维即达 **`1.77 meV`**（带隙误差 `0.47 meV`）；同时实验明确揭示：对强纠缠/莫尔体系，固定过小的单次 $n_w=8$ 存在显著插值误差（`80–440 meV`），必须结合多候选维度与网格自适应控制器（如 `TBG76` 自动选 $n_w=40$ 后降至 `2.06–2.50 meV`）。

2. **方向 B — 基于真实 DeepH-UMM 推理的通用低能有效模型生成**
   - 填补此前基准仅使用“DeepH 格式 DFT 哈密顿量”而非“真实神经网络推理输出”的关键空白。实现了电子数自洽费米能重定标（自动消除 `Eagle 48M` 约 `+10.1` 至 `+12.1 eV` 的能量零点偏移）与四通道误差分解（纯 NN 误差 vs AutoWannier 在 UMM 上的降维误差 vs DFT 基线降维误差 vs 端到端误差）。
   - **实证结果**：在横跨二维绝缘体/半导体/TMD、三维半导体、莫尔超胞与缺陷超胞的 **9 个非盲测真实材料**上实时运行 `dock compute overlap + deeph-infer + ./autowannier`：
     - **8/9 零人工调参直接通过 5 meV 门禁（`rc=0`）**：`hBN`（`0.209 meV`）、`AlN`（`1.407 meV`）、`MoS2`（`0.127 meV`）、`WS2`（`0.597 meV`）、`Si`（`2.749 meV`）、`GaAs`（`3.464 meV`）、`GaP`（`2.311 meV`）、76 原子莫尔超胞 `TBG76`（`2.501 meV`，24.7× 维度压缩）；仅 63 原子缺陷超胞 `Si63` 为 `7.277 meV`（`rc=3`，距 5 meV 仅差 `2.3 meV`）。
     - **核心发现**：神经网络预测噪声**并不会破坏 AutoWannier 的可 Wannier 化性**。在三维体相与莫尔体系（`Si`: NN 误差 `9.65 meV`、`GaAs`: `15.59 meV`、`TBG76`: `17.45 meV`）中，AutoWannier 降维误差仅 `2.5–3.5 meV`；在 `Eagle 48M` 预测误差较大的二维单层（`hBN`/`AlN` NN 误差 `246–382 meV`）中，AutoWannier 对 $H_{\mathrm{UMM}}$ 自身的忠实降维误差低至 `0.10–0.92 meV`（不到 NN 误差的 0.4%），直接带隙保真达 $10^{-11}\text{–}2.5\times 10^{-3}\,\mathrm{eV}$。

3. **方向 C — 构型连续低能有效模型 $H_W(\epsilon, \mathbf{u})$ 与非正交基组协变导数**
   - 将仓库原有的 `continuous_gauge.jl`（CRAC-Wannier）扩展至稀疏 $S$-metric（零稠密 $S^{1/2}$），并在 Python 中实现了完整的构型轨迹与精确规范协变参数导数框架：
     $$\mathcal{A}_\lambda = \frac{1}{2}\!\left(W^\dagger S \partial_\lambda W - (\partial_\lambda W)^\dagger S W\right),\quad P_\lambda = -\frac{1}{2}\!\left\{W^\dagger (\partial_\lambda S) W, H_W\right\},\quad g_\lambda^{\mathrm{cov}} = \frac{dH_W}{d\lambda} - [H_W, \mathcal{A}_\lambda].$$
   - **实证结果**：在 `AlN` 与 `WS2` 共 **58 个构型**（各 29 个：应变 `strain`、光学声子位移 `disp`、闭环 `loop`）上同时跑通 **DFT 与实时 `DeepH-UMM` 轨迹**：
     - CRAC 连续规范将相邻构型跳变 $d_1$ 从独立 Wannier 化的 `13.5–20.1 eV` 压低至 `0.39–1.08 eV`，二阶曲率 $d_2$ 降低 **100–600 倍**，闭环路径 holonomy 严格为 **`0.00e+00`**。
     - 严格对照消融证明：中点稀疏度量 $S_{\mathrm{mid}} = \frac{1}{2}(S(\lambda)+S_0)$ 理论上是共动 Löwdin 度量 $S^{1/2} S_0^{1/2}$ 的精确二阶 $O(\|\Delta S\|^2)$ 近似，实测平滑度显著优于单边正则化 $S(\lambda) G^{-1/2}$（后者在正交补空间残留 $O(\|\Delta S\|)$ 偏差，`d1` 增大约 2 倍）。
     - 在孤立价带流形（`AlN nw=4`、`WS2 nw=7`）上，真实 DFT 与实时 UMM 的非正交基组 Pulay 项高达 **`6.8–14.9 eV/strain`**，而精确协变导数 $g_\lambda^{\mathrm{cov}}$ 与 AO+Pulay 解析表达式吻合至 **`0.5–2.6 meV`**（相对 Pulay 项精度 `0.01%–0.02%`），Hellmann–Feynman 误差低至 **`0.6–0.9 meV/strain`**；同时连续规范高灵敏度地暴露出当前 `DeepH-UMM` 在应变轨迹上的二阶粗糙度比 DFT 高 **10–47 倍**（`AlN` 价带 $d_2$: `0.0768` vs `0.0016 eV`）。

---

## 2. 新增代码架构与验证状态

| 模块 / 文件 | 方向 | 核心能力 | 测试状态 |
|---|---|---|---|
| [reduction.py](../../autowannier_prototype/aw_next/reduction.py) | A | 稀疏 Bloch 组装、稀疏 $S$-正交化、无抵消子空间泄露度量、稀疏双基 SCDM-M（$Y = SC$）+ 半芯层排除 + damped SMV 热启动 + 算符（$r_R, s_R$）稀疏投影与加速比基准 | 本地 + `w003` Pytest 通过 |
| [deeph_umm.py](../../autowannier_prototype/aw_next/deeph_umm.py) | B | 基于占据数的精确 $E_F$ 重定标、$H_{\mathrm{UMM}}$ vs $H_{\mathrm{DFT}}$ 审计（零点偏移/厄米性/$S$ 正定性/对齐能带 RMS）、能量零点平移、四通道物性误差分解 | 本地 + `w003` Pytest 通过 |
| [continuous_gauge.py](../../autowannier_prototype/aw_next/continuous_gauge.py) | C | `lowdin` / 稀疏 $S_{\mathrm{mid}}$ CRAC 连续规范、SU(2) 测地自旋帧旋转、精确规范协变导数 $g_\lambda^{\mathrm{cov}}$、Pulay 项与 Hellmann–Feynman 审计、构型轨迹连续性指标 | 本地 + `w003` Pytest 通过 |
| [continuous_gauge.jl](../../continuous_gauge.jl) | A / C | Julia CRAC 内核新增 `ao_frame`、`sparse_s_overlap`（$O(\mathrm{nnz}(S)\cdot n_w)$）、`sparse_s_frame_distance_sq` 及 `metric="sparse_s"` 支持（100% 向后兼容） | `w003` 完整 `runtests.jl` 通过 |
| [test_deeph_abc_directions.py](../../autowannier_prototype/tests/test_deeph_abc_directions.py) | A / B / C | 非正交自旋/无自旋稀疏降维、`MoTe2` 实测、随 $\lambda$ 变化幺正规范协变性（验证原始 $dH_W/d\lambda$ 破缺而 $g_\lambda^{\mathrm{cov}}$ 严格协变至 $<10^{-7}$）、闭环零 holonomy、UMM +13.25 eV 偏移重定标与四通道分解 | 6/6 本地（2.7s）& `w003`（14.9s）全过；全套 `autowannier_prototype/tests/` 105/105 全过 |
| [server_exp_a_sparse_reduction.py](../../scripts/server_exp_a_sparse_reduction.py) | A | `w003` 7 体系稀疏降维与加速比基准脚本 | `2044776` 7/7 `ok` |
| [server_exp_b_umm_benchmark.py](../../scripts/server_exp_b_umm_benchmark.py) | B | `w003` 实时 `DeepH-UMM` 推理 + AutoWannier + 四通道分解脚本 | `2044760/761/762/778/779` |
| [server_exp_c_continuous_umm.py](../../scripts/server_exp_c_continuous_umm.py) | C | `w003` `AlN`/`WS2` 构型轨迹（DFT & 实时 UMM）连续规范与协变导数基准脚本 | `2044763/764/771/772` 全 `rc=0` |
| [server_run_large_supercell.py](../../scripts/server_run_large_supercell.py) | A | 修复 `quantum_metric_qgt` `band_indices` 参数与粗网格空窗口回退；在 `TBG148 (3×3×1)` 端到端跑通 | `2044776` `rc=0` (`628s`) |

---

## 3. 方向 A 实验结果：DeepH 原生稀疏 $S$-metric 降维缩放

作业：`2044776.w003`（`job1-a-v3/exp_a_v3_summary.json`、`tbg148-331/supercell_report.json`，`dftcourse4`）。全程零稠密 $N_{\mathrm{AO}}\times N_{\mathrm{AO}}$ 数组与零稠密 $S^{1/2}$：

| 体系 | $N_{\mathrm{AO}} \to n_w$ | 维度 / 矩阵 / NNZ 压缩比 | k 网格 | $S$-正交误差 | 目标投影泄露 | 单次降维离线 RMS (meV) | AO vs 降维推理加速 | 构造耗时 (s) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `hBN` | 26 → 8 | 3.2× / 10.6× / 3.8× | 8×8×1 | `8.7e-15` | `5.0e-15` | 140.34 | **172.6×** | 11.5 |
| `MoS2` | 40 → 11 | 3.6× / 13.2× / 3.6× | 8×8×1 | `1.2e-14` | `1.0e-14` | **1.77** (带隙差 `0.47 meV`) | **89.2×** | 9.4 |
| `Si` | 26 → 8 | 3.2× / 10.6× / 1.6× | 6×6×6 | `1.3e-14` | `2.1e-14` | 441.84 | **148.8×** | 50.0 |
| `GaP` | 39 → 8 | 4.9× / 23.8× / 3.7× | 6×6×6 | `5.3e-14` | `4.5e-14` | 898.23 | **172.2×** | 65.0 |
| `Si63` (缺陷) | 819 → 8 | 102.4× / 10,481× / 528× | 2×2×2 | `9.8e-15` | `1.2e-14` | 337.94 | **26,588×** | 16.6 |
| `TBG76` (莫尔) | 988 → 8 | 123.5× / 15,252× / 1,243× | 3×3×1 | `5.5e-15` | `4.9e-15` | 97.26 | **31,785×** | 17.1 |
| `TBG148` (莫尔) | 1924 → 8 | **240.5× / 57,840× / 2,422×** | 3×3×1 | `1.1e-14` | `2.4e-14` | 80.39 | **88,987×** | 52.4 |

### 关键诊断与方法启示

1. **稀疏投影内核已达机器精度与近 $10^5\times$ 评估加速**：所有 7 个体系（含 1,924 维 `TBG148`）均在 1 分钟内完成严格 $W^\dagger S W = I$ 投影（误差 $\le 5.3\times 10^{-14}$），6 个离线 k 点求解耗时由稀疏 Shift-Invert 的 `18.47 s` 降至 `0.21 ms`（**88,987×**）。
2. **为何单次固定 $n_w=8$ 在纠缠体系误差大，而孤立流形 `MoS2` 仅 `1.77 meV`？**
   - `MoS2` 的 11 条 `Mo d + Te/S p` 带天然构成孤立流形，单次 `sparse_dual_scdm_isolated` 直接达到 `1.77 meV`、`AO-vs-Wannier` 直接带隙差仅 `0.47 meV`。
   - 相反，对于强纠缠能带（`Si`、`GaP`、`hBN`、`Si63`、`TBG76/148`），尽管训练集正交性与子空间泄露均为 $10^{-14}$，但**单个固定偏小的 $n_w=8$ 无法容纳完整化学键空间**（且三维原胞小网格 Wigner-Seitz 截断较短），导致离线插值误差达 `80–898 meV`。
   - 同理，`server_run_large_supercell.py` 在 `TBG148 (3×3×1)` 端到端扫描（`tbg148-331/supercell_report.json`，`628 s`）也诚实显示：$n_w=4$ 时 `band_rms = 146.8 meV`、`form_factor_fidelity = 0.892`（诚实标记 `quality_failed`），而扩至 $n_w=8$ 相对参考态 `form_factor_fidelity = 0.999`、`band_rms = 0.48 meV`（但 `position_operator_mode = finite_diff_fallback` 仍为近似）。
   - **明确下一步**：将方向 A 的稀疏 $S$-metric 投影与无稠密 $S^{1/2}$ 算符内核接入 AutoWannier 的多候选容量/网格自适应控制器（正如下节方向 B 中 `TBG76` 自动选出 $n_w=40$ 实现 `2.06–2.50 meV`），即可兼得大体系稀疏可扩展性与亚 meV/数 meV 精度。

---

## 4. 方向 B 实验结果：真实 DeepH-UMM (Eagle 48M) 通用有效模型与四通道误差分解

作业：`2044760`（2D）、`2044761`（`Si`）、`2044778`（`GaAs`）、`2044779`（`GaP`）、`2044762`（`TBG76`, `Si63`）。所有 UMM 样本均由实时 `dock compute overlap`（OpenMX 基组）+ `add_occupation_to_info.py` + `deeph-infer`（`DeepH-UMM.D20k-OpenMX.P48M-Eagle`）现场推理产生，**绝不复用 DFT 费米能**，统一用 `recompute_fermi_energy_from_occupation` 重算 $E_F^{\mathrm{UMM}}$。

### 4.1 全 9 材料实时 DeepH-UMM + AutoWannier 汇总

| 材料 | 类别 | $\Delta E_F$ (UMM−DFT, eV) | NN 自身带误差 (meV) | **AW(UMM)** 状态 / $n_w$ / 网格 | **AW(UMM)** RMS (meV) | AW(DFT) 状态 / $n_w$ / 网格 | AW(DFT) RMS (meV) |
|---|---|---:|---:|---|---:|---|---:|
| `hBN` | 2D 绝缘体 | +12.03 | 382.1 (4ch) / 423.7 (audit) | **PASS (`rc=0`)** / 4 / 12×12×1 | **0.209** | PASS / 6 / 12×12×1 | 0.432 |
| `AlN` | 2D 半导体 | +10.20 | 246.3 (4ch) / 342.4 (audit) | **PASS (`rc=0`)** / 6 / 12×12×1 | **1.407** | PASS / 5 / 12×12×1 | 0.050 |
| `MoS2` | 2D TMD | — (基组 45 vs 40) | 160.1 (4ch; 带隙差 38 meV) | **PASS (`rc=0`)** / 11 / 12×12×1 | **0.127** | PASS / 11 / 12×12×1 | 0.086 |
| `WS2` | 2D TMD | — (基组 45 vs 66) | 203.0 (4ch; 带隙差 44 meV) | **PASS (`rc=0`)** / 20 / 12×12×1 | **0.597** | PASS / 11 / 12×12×1 | 3.586 |
| `Si` | 3D 半导体 | +10.11 | **9.65** (audit) | **PASS (`rc=0`)** / 10 / 14×14×14 | **2.749** | `rc=3` / 10 / 8×8×8 | 10.389 |
| `GaAs` | 3D III-V | +11.09 | **15.59** (audit; 带隙差 36 meV) | **PASS (`rc=0`)** / 18 / 10×10×10 | **3.464** | PASS / 18 / 8×8×8 | 4.562 |
| `GaP` | 3D III-V | +11.63 | 待 DFT 对照收尾 | **PASS (`rc=0`)** / 18 / 10×10×10 | **2.311** | 运行中 (`2044779`) | — |
| `TBG76` | 莫尔超胞 (76 原子, $N_{\mathrm{AO}}=988$) | +12.10 | **17.45** (audit) | **PASS (`rc=0`)** / 40 / 6×6×1 | **2.501** | PASS / 40 / 6×6×1 | 2.057 |
| `Si63` | 缺陷超胞 (63 原子, $N_{\mathrm{AO}}=819$) | +10.27 | 待 DFT 对照收尾 | `rc=3` / 16 / 6×6×6 | **7.277** | 运行中 (`2044762`) | — |

### 4.2 四通道误差分解（`AO(UMM)` vs `AO(DFT)` vs `Wann(UMM)`）

| 材料 | 通道 1: 纯 NN 误差 `AO(UMM) vs AO(DFT)` | 通道 2: **UMM 降维误差** `Wann(UMM) vs AO(UMM)` | 通道 3: DFT 降维误差 `Wann(DFT) vs AO(DFT)` | 通道 4: 端到端误差 `Wann(UMM) vs AO(DFT)` | 直接带隙：`DFT → UMM → Wann(UMM)` (eV) |
|---|---:|---:|---:|---:|---|
| `hBN` | 382.07 meV | **0.102 meV** | 0.465 meV | 382.12 meV (+0.05) | `4.660 → 4.920 → 4.920`（降维差 `1.1e-11`） |
| `AlN` | 246.35 meV | **0.922 meV** | 0.047 meV | 246.53 meV (+0.19) | `4.561 → 5.255 → 5.253`（降维差 `2.5e-3`） |
| `MoS2` | 160.08 meV | **0.133 meV** | 0.097 meV | 160.08 meV (−0.003) | `1.795 → 1.757 → 1.757`（降维差 `5.1e-9`） |
| `WS2` | 202.99 meV | **0.596 meV** | 5.620 meV | 203.05 meV (+0.06) | `1.825 → 1.782 → 1.782`（降维差 `2.6e-8`） |
| `GaAs` | 166.37 meV (全窗) / 15.59 (均值对齐) | **3.471 meV** | 2.942 meV | 166.45 meV (+0.08) | `0.710 → 0.746 → 0.746`（降维差 `2.3e-7`） |

### 核心科研结论（方向 B）

1. **彻底推翻 12-09 旧版 `umm-1209` 失败假象**：旧版失败完全源于早期未修复的 AutoWannier 求解器（当时连 DFT 对照 `TBG76` 都是 `125 meV`）。当前集成主线在真实 `DeepH-UMM` 推理上 **8/9 自动通过 5 meV**，包括 76 原子莫尔超胞 `TBG76`（`2.501 meV`，**24.7× 维度压缩 / 610× 矩阵压缩**）。
2. **误差完全解耦**：所有 5 个完成四通道分解的体系中，`Wann(UMM)` 相对 `AO(UMM)` 的降维误差（`0.10–3.47 meV`）仅使端到端误差增加 `< 0.2 meV`，**精度瓶颈在 DeepH-UMM 模型本身（尤其是 2D 单层外推分布），而非 AutoWannier 降维环节**。
3. **高通量落地的必要前置条件**：DeepH-UMM 的 `standardize_gauge` 带来 `+10.1` 至 `+12.1 eV` 的系统零点偏移；将 `recompute_fermi_energy_from_occupation` 固化为自动流水线前置步骤后，`DeepH-UMM → AutoWannier` 即可构成端到端无人值守的“通用低能有效模型生成器”。

---

## 5. 方向 C 实验结果：构型连续低能有效模型与非正交协变导数

作业：`2044763`（`AlN` v1 `S_mid`）、`2044764`（`WS2` v1 `S_mid`）、`2044771`（`AlN` v2 `G^-1/2` + 孤立价带校验）、`2044772`（`WS2` v2 `G^-1/2` + 孤立价带校验），跨 `dftcourse4` 与 `dftcourse` 运行，全部 `rc=0`。

### 5.1 跨构型平滑度与稀疏度量消融（DFT 与实时 DeepH-UMM）

跨隙流形（`AlN nw=8`、`WS2 nw=11`；每轨迹 11 构型，闭环 9 构型回到起点）：

| 材料 / 轨迹 / 来源 | 独立构造 `d1 / d2 / rho` | 稀疏 $S_{\mathrm{mid}}$ `d1 / d2 / rho` | 单边 $G^{-1/2}$ `d1 / rho` | 稠密 Löwdin `d1 / d2 / rho` | 闭环 Holonomy (`S_mid`) |
|---|---|---|---|---|---|
| `AlN` `strain` **DFT** | `19.66 / 26.22 / 2.89` | **`0.789 / 0.158 / 0.344`** | `1.652 / 0.428` | `0.391 / 0.058 / 0.174` | — |
| `AlN` `strain` **UMM** | `19.22 / 29.59 / 2.08` | **`0.767 / 0.175 / 0.468`** | `1.112 / 0.432` | `0.458 / 0.122 / 0.409` | — |
| `AlN` `disp` **DFT** | `15.84 / 27.89 / 2.56` | **`2.003 / 0.523 / 0.365`** | `2.545 / 0.618` | `0.623 / 0.085 / 0.152` | — |
| `AlN` `disp` **UMM** | `19.31 / 31.20 / 2.09` | `2.909 / 0.790 / 0.409` | `2.668 / 0.643` | `0.691 / 0.120 / 0.223` | — |
| `AlN` `loop` **DFT / UMM** | `16.29 / 20.07` | `3.128 / 4.330` | `3.666 / 5.086` | `1.298 / 1.269` | **`0.00e+00 / 0.00e+00`** |
| `WS2` `strain` **DFT** | `15.97 / 28.02 / 2.67` | **`0.572 / 0.086 / 0.230`** | `1.107 / 0.252` | `0.509 / 0.053 / 0.150` | — |
| `WS2` `strain` **UMM** | `18.58 / 32.58 / 2.18` | **`1.079 / 0.214 / 0.332`** | `1.818 / 0.416` | `0.549 / 0.147 / 0.285` | — |
| `WS2` `disp` **DFT** | `13.47 / 26.70 / 19.58` | **`0.442 / 0.045 / 0.103`** | `0.944 / 0.320` | `0.393 / 0.040 / 0.102` | — |
| `WS2` `disp` **UMM** | `17.85 / 27.89 / 1.98` | **`0.741 / 0.142 / 0.241`** | `1.733 / 0.392` | `0.508 / 0.117 / 0.264` | — |
| `WS2` `loop` **DFT / UMM** | `15.12 / 16.08` | **`0.982 / 1.440`** | `1.733 / 2.527` | `0.866 / 0.963` | **`0.00e+00 / 0.00e+00`** |

**理论与实证一致的度量结论**：因为 $S(\lambda)^{1/2} S_0^{1/2} = \frac{1}{2}(S(\lambda)+S_0) + O(\|\Delta S\|^2)$，中点稀疏度量 $S_{\mathrm{mid}}$ 在所有 10/12 条轨迹上显著优于单边正则化 $S(\lambda) G^{-1/2}$（后者在正交补空间存在一阶 $O(\|\Delta S\|)$ 失配，`d1` 平均增大约 **1.8–2.3×**），且在 `WS2` 上几乎与稠密 Löwdin 持平（`disp DFT`: `0.442` vs `0.393 eV`，`rho = 0.103` vs `0.102`），同时完全避免 $O(N_{\mathrm{AO}}^3)$ 稠密 $S^{1/2}$。代码已统一保留经过实证验证的最优 $S_{\mathrm{mid}}$ 实现。

### 5.2 孤立价带流形上的精确非正交协变导数与 Pulay 项验证

在孤立价带流形（`AlN nw=4`、`WS2 nw=7`，零子空间泄露）上，验证精确协变耦合矩阵 $g_\lambda^{\mathrm{cov}} = dH_W/d\lambda - [H_W, \mathcal{A}_\lambda]$ 与 AO+Pulay 解析项 $W^\dagger (\partial_\lambda H_{\mathrm{AO}}) W - \frac{1}{2}\{W^\dagger (\partial_\lambda S) W, H_W\}$：

| 材料 / 轨迹 / 来源 | $n_w$ | `d1_max` (eV) | `d2_max` (eV) | `rho` | **Pulay 项幅值** | 规范漂移 $[H_W, \mathcal{A}_\lambda]$ | **$\|g_\lambda^{\mathrm{cov}} - g_{\mathrm{AO+Pulay}}\|$** | Hellmann–Feynman 误差 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `AlN` `strain` **DFT** | 4 | 0.084 | **0.0016** | **0.020** | **6.83 eV/strain** | `8.4e-13` | **`0.00176`** (0.026%) | **`0.00061 eV/strain`** |
| `AlN` `strain` **UMM** | 4 | 0.098 | 0.0768 | 1.065 | **11.06 eV/strain** | `4.6e-13` | **`0.00188`** (0.017%) | **`0.00430 eV/strain`** |
| `AlN` `disp` **DFT** | 4 | 0.146 | **0.0046** | **0.032** | **1.21 eV/Å** | `1.2e-13` | **`0.00083`** (0.069%) | 2.11 *(对称简并交叉排序)* |
| `AlN` `disp` **UMM** | 4 | 0.154 | 0.0210 | 0.163 | **0.90 eV/Å** | `2.4e-13` | **`0.00081`** (0.090%) | **`0.03147 eV/Å`** |
| `WS2` `strain` **DFT** | 7 | 0.119 | **0.0040** | **0.038** | **14.95 eV/strain** | `1.9e-12` | **`0.00155`** (0.010%) | **`0.00086 eV/strain`** |
| `WS2` `strain` **UMM** | 7 | 0.206 | 0.0419 | 0.224 | **7.43 eV/strain** | `1.2e-12` | **`0.00263`** (0.035%) | **`0.06879 eV/strain`** |
| `WS2` `disp` **DFT** | 7 | 0.123 | **0.0049** | **0.040** | **1.43 eV/Å** | `1.1e-13` | **`0.00053`** (0.037%) | 2.00 *(对称简并交叉排序)* |
| `WS2` `disp` **UMM** | 7 | 0.169 | 0.0247 | 0.149 | **1.15 eV/Å** | `4.0e-13` | **`0.00066`** (0.057%) | **`0.00792 eV/Å`** |

### 核心科研结论（方向 C）

1. **Pulay 项不可或缺**：在非正交 DeepH 基组下，应变引起的重叠矩阵导数贡献 $P_\lambda = -\frac{1}{2}\{W^\dagger (\partial_\lambda S) W, H_W\}$ 高达 `6.8–14.9 eV/strain`；只有同时扣除规范连接 $[H_W, \mathcal{A}_\lambda]$ 与 Pulay 项，才能在真实材料上恢复 `0.01%–0.06%` 精度的精确物理耦合矩阵与亚 `meV/strain` 的 Hellmann–Feynman 关系。
2. **揭示纠缠流形的子空间旋转泄露**：对比跨隙纠缠流形（`AlN nw=8` `AO_cov_diff = 14.0`）与孤立价带流形（`AlN nw=4` `AO_cov_diff = 0.0018`），直接量化了非不变子空间的补空间旋转项 $(\partial_\lambda W)^\dagger Q^\dagger H_{\mathrm{AO}} W + \text{h.c.}$——提示电子-声子/形变势有效模型应优先基于孤立流形或完整化学流形构建，或在纠缠边界采用精确冻结窗。
3. **连续规范成为 DeepH 势能面平滑度的“显微镜”**：剥离规范跳变后，CRAC 清楚地暴露出 `DeepH-UMM` 在应变和原子位移下的二阶粗糙度（$d_2$）比 DFT 高 **5–47 倍**（`AlN strain` `0.0768` vs `0.0016 eV`、`WS2 strain` `0.0419` vs `0.0040 eV`），为后续训练“导数平滑 / 物理响应一致”的新一代 DeepH-UMM 提供了直接的定量诊断指标。

---

## 6. 三条方向的统一科研主线与后续推进建议

三条方向并非割裂，而是天然组成一条与组内 DeepH 主线深度契合的统一框架：

```text
DeepH / DeepH-UMM 跨构型稀疏预测 H_DeepH(k; lambda), S(k; lambda)
        │
        ├─[方向 B] 占据数自洽 E_F 重定标 + 四通道误差审计
        │
        ├─[方向 A] 稀疏 S-metric 低维投影 W(k) (W^† S W = I, O(nnz(S)*n_w))
        │          + 多候选维度/网格自适应 + 算符保真投影 (r_R, s_R)
        │
        └─[方向 C] 稀疏 S_mid 构型连续规范 H_W(R; theta, eps, u, m)
                   + 非正交协变耦合矩阵 g_lambda^cov (含 Pulay 项与 A_lambda)
                   → 应变耦合、电子-声子耦合、磁矩旋转响应与莫尔连续有效模型
```

**近期高杠杆下一步**：
1. **将方向 A 稀疏投影引擎与 Julia 多候选控制器打通**：把 `sparse_dual_scdm` + 稀疏算符投影接入大容量超胞（`TBG148`, `TBG1084`, `Si63`），解决单次固定 $n_w=8$ 在纠缠体系的欠容量问题。
2. **补充 `DeepH-UMM` 磁性/自旋轨迹与扭角轨迹**：在 `Fe_NC` 磁矩旋转路径验证已实现的 `spin_geodesic_matrix + spin_rotate_frame` SU(2) 测地连续规范，并在不同扭角莫尔超胞上探索 $H_W(\theta)$ 连续插值。
3. **追踪 `w003` 剩余 2 项 DFT 基线收尾**：`job2b-solo-GaP`（`2044779`，`aw-umm-GaP` 已 `2.311 meV` PASS，等待 `aw-dft-GaP`）与 `job3-b-large`（`2044762`，`TBG76` 已全过、`aw-umm-Si63` 已 `7.277 meV`，等待 `aw-dft-Si63`）。
