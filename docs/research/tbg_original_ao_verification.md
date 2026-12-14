# TBG 系列原始稀疏 $H(\mathbf{k}),S(\mathbf{k})$ 高对称路径叠加与误差源诊断

日期：2026-12-14（2026-12-13 初版，12-14 增补四大优先方向集群实测）  
工作分支：`dev-lws`（代码提交 `bf53e8c`，基于 `09d66bc`）  
集群实测目录：`/home/public/dftcourse3/liwensheng/group-meeting-20261213/tbg_kpath_overlay/`  
复现工具：`tools/verify_large_ao_kpath.jl`

## 1. 核验方法

为回应组会关于「不能仅以 Wannier 插值曲线自证、必须与原始非正交 $H(\mathbf{k}), S(\mathbf{k})$ 直接叠加」的核心要求，本轮对 `TBG76`（DFT 与真实 DeepH-UMM 推理）、`TBG148`、`TBG1084`、`TBG3676` 与 **`TBG11164`（145,132 维 AO）** 全部采用 Julia 稀疏位移求逆本征求解器（MKL Pardiso，严禁稠密化），在严格修正的六角第一布里渊区高对称路径 $\Gamma(0,0)\to M(1/2,0)\to K(2/3,1/3)\to \Gamma(0,0)$（实空间 $\angle(\mathbf{a}_1,\mathbf{a}_2)=60^\circ$，倒空间 $\angle(\mathbf{b}_1,\mathbf{b}_2)=120^\circ$，段长比严格满足 $1:0.5774:1.1547$）上直接求解原始广义本征值问题 $H(\mathbf{k})\mathbf{c} = \varepsilon S(\mathbf{k})\mathbf{c}$，并与 `wannier90_hr.dat` 插值结果逐点叠加对照。

## 2. 全尺度原能带与 Wannier 叠加实测汇总

| 体系 | 原始 AO → $N_W$（压缩比） | 构造网格 | 稀疏本征残差最大 / $S$-正交性 | 目标带宽 AO / W (meV) | $K$ 点四重狄拉克展宽 AO / W (meV) | $\sigma_{\min}(M)$ / 边界跃迁 (meV) | 路径内最大单点偏差 (meV) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **TBG76 (DFT)** | 988 → 40 (24.7×) | $6\times 6$ | $1.0\times 10^{-10}$ / $8.4\times 10^{-13}$ | 3978.7 / 3978.7 | 1.25 / 1.25 (0.00 误差) | 0.437 / 15.40 | 8.25 |
| **TBG76 (DeepH-UMM)** | 988 → 40 (24.7×) | $6\times 6$ | $6.8\times 10^{-11}$ / $1.0\times 10^{-12}$ | 3986.4 / 3986.4 | 准确吻合 | 0.427 / 22.46 | 5.91 |
| **TBG148（旧记录：失败保留）** | 1,924 → 56 (34.4×) | $6\times 6$ | $5.3\times 10^{-11}$ / $9.4\times 10^{-14}$ | 3989.1 vs 4159.5 | $M\text{–}K$ 剧烈振荡 | **0.000** / 56.66 | **297.3（失败）** |
| **TBG148（修复：`count:4`）** | 1,924 → 48 (40.1×) | $6\times 6$ | $5.3\times 10^{-11}$ / $9.4\times 10^{-14}$ | **2651.9 / 2651.9 (0.0002 err)** | 精确（$K$ 误差 `0.0006 meV`） | 0.795（$N_W=16$） / 14.78 | **7.67（↓ 39×）** |
| **TBG1084** | 14,092 → 32 (440×) | $6\times 6$ | $3.7\times 10^{-8}$ / $1.9\times 10^{-11}$ | **658.8 / 658.8** | **0.14 / 0.14 (0.00 误差)** | 0.870 / 0.31 | **2.25** |
| **TBG3676（旧：$4\times 4$）** | 47,788 → 40 (1,195×) | $4\times 4$ | $9.3\times 10^{-8}$ / $1.3\times 10^{-12}$ | 156.6 / 156.6 | **0.14 vs 4.64（$4\times 4$ 漏 $K$ 劈裂）** | 0.653 / 2.51 | 3.59（$K$ 点） |
| **TBG3676（修复：$6\times 6$）** | **47,788 → 40 (1,195×)** | **$6\times 6$** | $9.3\times 10^{-8}$ / $1.3\times 10^{-12}$ | **156.6 / 156.6 (0.0004 err)** | **0.136 / 0.136 (0.0004 err)** | **0.767 / 2.11** | **0.136（↓ 26×！）** |
| **TBG11164（魔角 4 平带）** | **145,132 → 16 (9,071×)** | $6\times 6$ | $4.5\times 10^{-8}$ / $4.2\times 10^{-13}$ | **35.85 / 35.85** | **0.11 / 0.11 (0.000 误差)** | **0.893 / 0.96** | **4 平带 0.30**（8 带含边界 3.18） |

- **TBG11164 详细说明**：原始 145,132 维稀疏求解在 $\Gamma\text{–}M\text{–}K\text{–}\Gamma$ 共 10 个独立 $k$ 点（含 6 个网格间离网点）总耗时 4,334 s，中位残差 $2.16\times 10^{-10}$。中央 4 条魔角平带在 $\Gamma$ 处为 `[-17.89, -17.83, +17.95, +17.96] meV`，在 $M$ 处为 `[-2.08, -2.01, +2.20, +2.28] meV`，在 $K$ 处为 `[-0.08, -0.02, -0.01, +0.04] meV`；16 轨道 Wannier 模型在这 4 条魔角平带上全部 6 个网格间点的最大误差仅 **`0.298 meV`**。外侧第 8 条边界带的 `3.18 meV` 偏差源于 `count:8` 在 $\Gamma$ 处 `+22.59/+22.66 | +22.68/+22.73 meV` 四重近简并簇中间切分（上隙仅 `0.03 meV`）。
- **TBG11164 零分配流式跨 $k$ 点重叠审计（`audit_TBG11164_auto.json`）**：采用按实空间胞 $R$ 外循环的流式重叠算法（避免逐 $k$ 组装 145,132 维稀疏 $S(\mathbf{k})$，与 `kmesh.jl` 精确一致至 `1.69 × 10⁻¹⁵`，单节点 605.7 s 完成），实测得 $S$-正交误差 `2.34 × 10⁻¹³`、**$\sigma_{\min}(M)=0.8932$**（$\sigma_{\max}=0.9960$，为全部 TBG 体系中最高子空间光滑度）、规范不变展宽 $\Omega_I/N_W = 1077.89\text{ \AA}^2$（$\sqrt{\Omega_I/N_W}=32.8\text{ \AA}\approx 0.25 L_{\text{moiré}}$）、实空间边界跃迁 `0.955 meV`。

## 3. 误差源定量审计与因果修复验证

1. **误差源一：跨 $k$ 点子空间跳变（$\sigma_{\min}(M(\mathbf{k},\mathbf{b})) \to 0$）——`TBG148` 因果修复实测**：
   - 旧记录（`[-2,+2] eV` 冻结窗口，$N_W=56$）：网格点上 $\|W^\dagger SW-I\|_\infty=9.4\times 10^{-14}$、`HR` 还原差 `0.0000 meV`，但 **$\sigma_{\min}(M)=0.00000$**，相邻 $k$ 点冻结窗口内发生正交子空间跳变，导致边界跃迁 `56.66 meV`、带宽误差 `170.5 meV`、能带剧烈振荡 `297.3 meV`。
   - 因果修复（改用物理孤立目标 `--target count:4`，保留 $6\times 6$ 网格）：$N_W=16$ 即令 **$\sigma_{\min}(M)$ 由 `0.00000` 跃升至 `0.7946`**，带宽误差清零至 **`0.0002 meV`**（边界跃迁 `19.45 meV`，最大单点差 `32.78 meV`）；进一步取 $N_W=48$ 时，边界跃迁降至 **`14.78 meV`**、$K$ 点误差仅 **`0.0006 meV`**、全路径最大偏差降至 **`7.67 meV`（较失败记录降幅 39 倍）**。
2. **误差源二：六角晶格 $k$ 网格与 $K$ 点相称性——`TBG76` 与 `TBG3676`（47,788 AO）双重实测**：
   - `TBG76` 固定 $N_W=40$ 严格对照：`3×3×1`（含 $K$）$K$ 展宽精确 `1.25 meV` 但实空间截断过短（`edge_H=1175 meV`）；`4×4×1`（不含 $K$）导致 $K$ 点 4 带人为劈裂至 **`18.80 meV`（15 倍假劈裂）**；`6×6×1`（同时含 $M, K$）恢复精确 `1.25 meV`（$K$ 误差 `0.0008 meV`），最大偏差 `7.15 meV`。
   - **`TBG3676`（47,788 AO）4 账号并行缓存 $6\times 6$ 因果修复**：在 `4×4` 下即使 $N_W=40$ 也在 $K$ 点产生 **`4.64 meV` 假劈裂**（原 AO `0.136 meV`，最大误差 `3.59 meV`）；改用 $6\times 6$ 后：
     - $N_W=24$（轨道数少 40%）：$K$ 展宽 **`0.1355 meV`**（误差 `0.0003 meV`），全路径最大误差 **`0.867 meV`**（已比 `4×4 nw=40` 优 4 倍），`edge_H=1.35 meV`；
     - $N_W=32$：$K$ 误差 `0.0004 meV`，全路径最大误差 **`0.142 meV`**（降幅 25 倍）；
     - $N_W=40$（自动优选）：$\sigma_{\min}(M)$ 由 `0.653` 升至 **`0.767`**，平均展宽 `389.3 Å²`，`HR` 还原精度 `1.78 × 10⁻¹⁴ eV`，$\Gamma/M/K$ 误差全部 $\le 0.0005\text{ meV}$，$K$ 点四重简并完全恢复（`0.136 vs 0.136 meV`），**全路径网格间最大单点偏差仅 `0.136 meV`（较 $4\times 4$ 降幅 26 倍！）**，且新主线自动输出 `bands_overlay.csv` 且无任何告警。
   - `TBG1084`（14,092 AO）同趋势：`nw=8 (4×4)` 最大差 `54.1 meV`、`edge_H=38.2 meV`；`nw=24 (6×6)` 最大差 `92.6 meV`、`edge_H=19.5 meV`；`nw=32 (6×6)` $\sigma_{\min}(M)=0.870$、最大差 `2.25 meV`、`edge_H=0.31 meV`；而 `nw=48 (4×4)` 尽管轨道多 50%，因 $4\times 4$ 仍退化为 `edge_H=31.2 meV`、最大差 `5.42 meV`。
3. **误差源三：目标带数硬截断切开近简并簇**：
   - `TBG11164` 的 `count:8` 恰好切开 $\Gamma$ 点 `+22.6 meV` 处的四重近简并远带簇（上带隙 `0.03 meV`），导致第 8 带边界误差 `3.18 meV`，而完全孤立的中央 4 条魔角平带最大误差仅 `0.30 meV`。

## 4. 工程修复与外部软件对拍

1. **大体系内存安全与多账号共享缓存**：
   - `physics/model.py`（`WannierModel.from_tight_binding_ir`）增加 `max_dense_ao=2048` / `max_dense_bytes=2 GiB` 护栏，拒绝把如 `TBG11164`（337 GiB）之类大体系稀疏 AO 矩阵转为 Python 稠密矩阵，并提示使用 Julia 稀疏工具 `tools/verify_large_ao_kpath.jl`。
   - `jobs/eigen_cache.jl` 修复 `_atomic_h5` / `_atomic_json` 经 `mktemp` 创建 `0600` 权限导致跨账号共享特征值缓存无法互读的隐患（改名入库前统一 `chmod 0664`，已在 4 账号并行 `TBG3676 6×6` 实测验证）。
2. **自动化告警与网格相称性修复**：`workflow/fewband.jl` 在最终报告记录 `m_min_sv` / `m_max_sv` 并自动告警 $\sigma_{\min}(M)<0.1$ 子空间跳变与六角网格漏 $K$ 点；`workflow/fewband_lib.jl` 将六角体系 `refine_kmesh` 对齐至 6 的倍数（如 $4\times 4\to 6\times 6$）。
3. **成熟外部物性软件实测对拍（`hBN` 新版 DeepH-pack）**：
   - `--backend auto` 现已改为外部软件优先；实测 `./autowannier property "$HBN" --properties dos --kmesh 18,18,1` 自动调度 `postw90.x`，DOS 积分 `16.00000001 / 16`，同网格固定高斯展宽与原生插值相关系数 **`0.99999998`**（相对 $L_2$ 差 `1.34 × 10⁻⁴`）。
   - `WannierTools (wt.x)` 全路径 36 点 × 8 带与 AutoWannier `wannier90_hr.dat` 最大绝对偏差 **`5.31 × 10⁻⁹ eV`**。
   - `wannier90.x` 透传 `aw_hr.dat` 特征值偏差 `< 10⁻¹³ eV`。
   - 集群环境限制：`w003` 暂未安装 `HopTB.jl`、`WannierBerri`、`Z2Pack`（适配器与导出脚本已就绪，未安装时诚实返回 `unsupported`）。

## 5. 对应科研图件

集群路径 `/home/public/dftcourse3/liwensheng/group-meeting-20261213/figures/`（PDF / SVG / PNG 三格式）：
- `fig_tbg_original_ao_overlay.{pdf,svg,png}`：`TBG76 / 1084 / 3676 (6×6 + 4×4 K 点放大对照) / 11164 (145,132 AO + 4 平带放大)` 原始稀疏 $H,S$ 与 Wannier 叠加主图。
- `fig_tbg_umm_and_tbg148_diagnosis.{pdf,svg,png}`：`TBG76 (DeepH-UMM)` + `TBG148` 失败记录 vs `count:4` 修复三联图。
- `fig_tbg_error_source_diagnosis.{pdf,svg,png}`：六角 $K$ 点相称性（`TBG76` + `TBG3676`）、`TBG1084` 轨道数/网格收敛、以及全系列 9 组模型 $\sigma_{\min}(M)$ 与实空间局域性关系图（含 `TBG11164` 145k AO 星标与 `TBG148`/`TBG3676` 修复轨迹）。

## 6. 2026-12-14 四大优先方向集群实测与独立审计

全部 4 项扩展验证均在 `w003` 上以真实原始稀疏 $H(\mathbf{k}),S(\mathbf{k})$、真实 DeepH-UMM 神经网络推理及真实外部物性软件（`WannierTools wt.x` / `Wannier90 postw90.x`）独立完成并通过只读审验（全量 JSON 零 NaN/Inf，图件 PDF/SVG/PNG 齐备）。

### 6.1 TBG11164（145,132 AO）35 点致密高对称路径原能带叠加（Priority 1）

- **数据与图件**：`/home/public/dftcourse3/liwensheng/group-meeting-20261213/tbg11164_dense_kpath/`（`TBG11164_dense35_ao.csv`、`TBG11164_dense35_summary.json`、`TBG11164_band_scope_clarification.json`、`fig_tbg11164_dense35_overlay.{pdf,svg,png}`）。
- **原始 145,132-AO 求解精度**（8 路 PBS 并行 24 个新点 + 10 个既有验证点 = 35 路径点 / 34 独立 $k$ 点，含 6 网格点与 28 离网点，$E_F=8.3063\text{ eV}$）：稀疏本征残差最大值 `9.93e-8 eV`（中位 `3.43e-8 eV`），$S$-正交误差最大值 `9.22e-12`；中央 4 条魔角平带带宽 **`35.851 meV`**（`[-17.892, +17.959] meV`），狄拉克 $K$ 点四重劈裂 **`0.111 meV`**，$\Gamma$ 处 12 带流形上下孤立带隙 **`159.490 / 169.312 meV`**（内部簇隙 `-18.5` 双重 vs `-17.9` 四重为 `0.600 meV`，`+22.6 meV` 四重簇内仅 `0.029 meV`）。
- **28 个离网 $k$ 点原 AO vs Wannier 四口径误差对照（RMS / Max，meV；全 34 独立 $k$ 点见下节厘清表）**：

| 模型 | $N_W$（压缩比） | 4 魔角平带 `[22327..22330]` | 8 请求带 `[22325..22332]` | 12 $\Gamma$-孤立带 `[22323..22334]` | 16 全局吸附带 `[22323..22338]` | 关键物理特征 |
|---|---:|---:|---:|---:|---:|---|
| `TBG11164_out_conv` | 24 (6,047×) | `2.016 / 11.922` | `8.364 / 25.103` | `12.874 / 55.271` | `17.548 / 55.271` | 传统冻结窗口，平带展宽偏差 `40.61 vs 35.85 meV` |
| `TBG11164_auto`（未吸附 `count:8`） | 16 (9,071×) | `0.152 / 0.577` | `0.607 / 6.879` | `8.292 / 27.268` | `58.168 / 182.326` | 切开 `+22.6 meV` `0.03 meV` 四重簇，在 `GM_07_12` 出现 `6.879 meV` 尖峰 |
| **`TBG11164_snap12`（自动簇吸附 `8→16`）** | **32 (4,535×)** | **`0.028 / 0.106`** | **`0.041 / 0.146`** | **`0.575 / 5.405`** | **`0.586 / 5.405`** | **4 带 RMS ↓5.4×（较 `out_conv` ↓72×），8 带 RMS ↓14.8× / Max ↓47×，12 带 RMS ↓14.4×；$\Gamma$ `-18.5`/`+22.6` 簇误差 `0.0005 / 0.0004 meV`** |

#### 6.1.1 评估口径与 4 / 8 / 12 / 16 带流形厘清（`TBG11164_snap12`）

为避免组会汇报中不同能带集合与不同 $k$ 点集合的数值混淆，专门通过只读诊断脚本 `tbg11164_dense_kpath/scripts/audit_12b_vs_16b_scope.py`（输出 `TBG11164_band_scope_clarification.json`）在同一 32 轨道模型 `TBG11164_snap12` 上严格对齐全部四类能带口径与两套离网 $k$ 点集合：

| 评估口径（1-based 全局带序） | $k$ 点集合 | RMS (meV) | Max (meV) | 最大偏差位置（$k$ 点 / 带序） | 物理与数值归因 |
|---|---|---:|---:|---|---|
| **4 魔角平带** `[22327..22330]` | 28 离网 $\Gamma\text{–}M\text{–}K\text{–}\Gamma$（34 独立） | **0.0283** (`0.0257`) | **0.1064** | `KG_10_12` / `22330` | 物理核心平带流形，全路径亚 `0.11 meV` 精确复现 |
| **8 请求带** `[22325..22332]` | 28 离网 $\Gamma\text{–}M\text{–}K\text{–}\Gamma$（34 独立） | **0.0407** (`0.0369`) | **0.1462** | `GM_10_12` / `22332` | 完整消除 `TBG11164_auto` 在 `+22.6 meV` 处切簇引起的 `6.879 meV` 尖峰 |
| **12 $\Gamma$-孤立带** `[22323..22334]` | 28 离网 $\Gamma\text{–}M\text{–}K\text{–}\Gamma$（34 独立） | **0.5752** (`0.5220`) | **5.4047** | `KG_1_24` / **`22323`** | 全部 `5.405 meV` 误差来自最低边界带 `22323` 近 $K$ 点处（内部 `[22325..22334]` 10 带全路径 Max 仅 `0.196 meV`，在 `KG_1_24` 处 $\le 0.041\text{ meV}$） |
| **16 全局吸附带** `[22323..22338]` | 28 离网 $\Gamma\text{–}M\text{–}K\text{–}\Gamma$（34 独立） | **0.5859** (`0.5317`) | **5.4047** | `KG_1_24` / **`22323`** | 与 12 带口径同源（下边界带 `22323` 近 $K$ 点 `-5.405 meV`）；上边界带 `22338` 次峰 `3.513 meV`（`GM_07_12`，上隙收窄至 `2.52 meV`） |
| **16 全局吸附带** `[22323..22338]` | 9 个 BZ 内部离网点（`reference.json`） | **0.1020** | **0.5496** | `k_index=8` `[0.8457, 0.8457, 0]` | 9 个内部无理偏移点距 $K/K'$ 最小分数距离 `0.2182`，未落入 $K$ 点近邻下边界扭折区，故与致密路径无任何矛盾 |

- **为何 `snap_target_bands_to_gap` 从 `8` 吸附至 `16` 而未止于 `12`**：12 带流形 `[22323..22334]` 仅在 $\Gamma$ 点上下高度孤立（带隙 `159.49 / 169.31 meV`）；但 `snap_target_bands_to_gap` 在完整 `6×6` 布里渊区全部 36 个 $k$ 点上统一执行 `min_gap >= 2.0 meV` 判据。在狄拉克角 $K$ 点，第 11–12 带（`22333–22334`）色散升至 `+118.79 / +118.80 meV`，与自上色散而下的 `22335–22336`（`+118.82 / +118.83 meV`）汇合为四重近简并簇（上界 `22334|22335` 带隙仅 **`0.015 meV`**）；同时第 1–2 带（`22323–22324`）色散降至 `-102.75 / -102.74 meV`，与 `22321–22322`（`-102.77 / -102.76 meV`）汇合（下界 `22322|22323` 带隙仅 **`0.011–0.012 meV`**）。算法在 `max_expand=8` 上限内向下扩 2 带、向上扩 6 带至 `[22323..22338]`（16 带），成功将上边界清出至 `3.411 meV`（致密路径最小 `1.023 meV` @ `KG_09_12`），但因触及 `max_expand=8` 上限，下边界 `22322|22323` 仍在 $K$ 点留有 `0.012 meV` 切分，求解器亦在 `report.json` 中如实发出了边界切分告警。
- **为何 `KG_1_24` 处 12/16 带出现 `5.405 meV` 而内部 9 点 16 带仅 `0.550 meV`**：在距 $K$ 点仅 $\Delta k = 0.0310$ 的 `KG_1_24` 处，下边界 `22322|22323` 在 $K$ 点被强行钉扎于 `0.011 meV` 切口，使单一最低边界带 `22323` 在 $K$ 点近邻产生局域插值扭折（AO `-98.618 meV` vs Wannier `-104.023 meV`，偏差 `-5.405 meV`；该点其余 14 条带 `[22325..22338]` 偏差全部 $\le 0.049\text{ meV}$，4 条魔角平带全部 $\le 0.015\text{ meV}$）。该局域扭折随远离 $K$ 点迅速衰减（在远离 $K$ 点的全部路径点上均 $\le 0.41\text{ meV}$）。内部 9 个无理偏移离网点均位于布里渊区内部（距 $K/K'$ 分数距离 $\ge 0.2182$），自然测得 `0.102 / 0.550 meV`；而 28 点致密高对称路径刻意在 $K$ 点附近加密至 $\Delta k = 0.0233\text{–}0.0310$，精准暴露了 `max_expand=8` 下边界残留切口的影响。

### 6.2 主线自动修复与大体系内存流式化验证（Priority 2，`dev-lws @ bf53e8c`）

- **代码改动与全量测试**：落地 4 项核心修复（六角 `recommend_kmesh` 6/3 倍数相称性、`snap_target_bands_to_gap` + `--no-snap-degeneracy`、`compute_subspace_overlap_sv` / `continuous_outer_rank` + `Phase 2d-bis recovery_subspace_unfreeze`、`scdm_entanglement._LazySMul` 与 `_apply_bloch_S` 零组装流式重叠）；回归通过 `tests/release/fewband_status.jl`（**208/208**）、`tests/release/runtests.jl`（全过，含 `midpoint.jl` 与 `scdm_entanglement.jl` 零组装流式一致性测试）、`tools/check_repository.py`（0 错误）与 `pytest`（**116/116**：`tests/physics` 80 + `tests/structured` 26 + `tests/cli/test_fewband_contract.py` 10）。
- **Live Test A（`tbg148_autofix`）**：`/home/public/dftcourse3/liwensheng/group-meeting-20261213/p2_live_verify/tbg148_autofix/live_verify_summary.json`。在历史失败的 `[-2,+2] eV` 跨带窗口上，`Phase 2d-bis` 自动识别外空间连续秩 `continuous_outer_rank=55 < 56`，解冻并切换至缓冲维度 `nw=36,40,44`，使 $\sigma_{\min}(M)$ 由 `4×10⁻⁶` 恢复至 **`0.620–0.654`**（零子空间跳变告警），相对原始 AO 路径的离网最大偏差由 `297.28 meV` 降至 **`119.36 meV`**（离网 RMS `41.00 → 23.66 meV`）。
- **Live Test B（`tbg11164_snap12`）**：`/home/public/dftcourse3/liwensheng/group-meeting-20261213/p2_live_verify/tbg11164_snap12/live_verify_summary.json`。在 145,132-AO `halo18` 上未指定 `--kmesh` 仅给 `--target count:8`：(i) `recommend_kmesh` 自动选择 `[6,6,1]`；(ii) `snap_target_bands_to_gap` 捕获 `0.03 / 0.60 meV` 近简并边界并将目标自动扩展至 16 带（`22323..22338`，完整包络 12 带流形至 `3.411 meV` 上带隙）；(iii) `nw=32` 一次通过（$\sigma_{\min}(M)=0.8165$，9 个 BZ 内部离网点 16 带 RMS `0.102 meV` / Max `0.550 meV`；对应 28 点致密 $\Gamma\text{–}M\text{–}K\text{–}\Gamma$ 路径 4/8/12/16 带全口径见 6.1.1 节），流式重叠使峰值内存由 `48.4 GB` 降至 **`22.84 GB`**（总耗时 `1,964 s`）。

### 6.3 真实 DeepH-UMM 大超胞与 `TBG3676 halo22` 验证（Priority 3）

- **数据与图件**：`/home/public/dftcourse3/liwensheng/group-meeting-20261213/umm_large_supercells/`（`umm_large_supercells_summary.json`、`fig_deeph_umm_large_supercells.{pdf,svg,png}`）。所有新超胞均经 HPRO 计算精确 `overlap.h5` 并由真实 `DeepH-UMM (OpenMX P48M-Eagle, 48.08M 参数)` 推理输出原生 DeepH-pack `hamiltonian_pred.h5` 后，直接与原始稀疏 $H_{\text{pred}}(\mathbf{k}),S(\mathbf{k})$ 叠加核验：
  - **`MoS2_8x8_Vs`**（191 原子，2,867 AO → 16 W，**179.2×**，$4\times 4\times 1$）：宿主带隙 `1.777 eV`，$V_S$ 占据态 `7.771 eV` 与超平未占据 Mo-$4d$ 双重态 `8.927–8.930 eV` 间缺陷带隙 `1.15487 eV`（Wannier 误差 **`0.0075 meV`**），路径 RMS **`0.974 meV`**（Max `5.13 meV`，0 假带，$\sigma_{\min}(M)=0.862$，残差 $\le 4.7\times 10^{-14}$）。
  - **`hBN_10x10_Vb`**（199 原子，2,587 AO → 16 W，**161.7×**，$4\times 4\times 1$）：宿主带隙 `4.884 eV`，局域 N 悬挂键 $V_B$ 中隙双重态位于 `6.8155 eV`（高于 VBM `0.6973 eV`，轨道展宽 `5.02 Å²`），路径 RMS **`0.627 meV`**（Max `2.82 meV`，0 假带，$\sigma_{\min}(M)=0.875$，残差 $\le 3.4\times 10^{-11}$）。
  - **`TBG148_UMM`**（148 原子，1,924 AO → 48 W，**40.1×**，$6\times 6\times 1$）：4 条中央莫尔带路径 RMS **`0.991 meV`**（Max `3.53 meV`，0 假带，$\sigma_{\min}(M)=0.433$）；同几何直对 OpenMX DFT（19 点 $\Gamma\text{–}M\text{–}K_{\text{Dirac}}\text{–}\Gamma$）：带宽 `2.6450`（UMM）vs `2.6519 eV`（DFT），平移对齐后 UMM-AO vs DFT-AO RMS `5.780 meV`，Wannier 化引入误差仅 `1.409 meV`。
  - **3D 体相 `GaP_4x4x4` 对照（$3\times 3\times 3$）**：无缺陷 128 原子（2,048 AO，64 原胞折叠）原始稀疏 AO 验证间接带隙 `1.70363 eV`（$\Gamma$ 直接 `1.75712 eV`，残差 $\le 4.8\times 10^{-13}$），压至 $N_W < N_{\text{cell}}=64$ 时正确触发 $\sigma_{\min}(M)=0.0$ 平移对称性断层告警；含单磷空位 **`GaP_4x4x4_Vp`**（127 原子，2,035 AO → 8 W，**254.4×**）预测出孤立 $T_d$ 三重简并 $t_2$ 中隙缺陷态（`7.46–7.98 eV`），0 假带、$\sigma_{\min}(M)=0.465$、57 点 3D 路径 RMS `8.01 meV`（占缺陷带宽 1.5%）。
  - **`TBG3676 halo22` vs `halo18`**（3,676 原子，47,788 AO → 40 W，**1,194.7×**）：4,973 万个非零实空间矩阵元 $\Delta H(R)$ RMS 仅 `0.0281 meV`（相对 Frobenius 差 `3.53×10⁻⁵`）；6 个稀疏 $k$ 点实测中央 4 带偏差 `0.194 meV` RMS，`halo22` 将 $K_{\text{Dirac}}$ 劈裂由 `13.15` 锐化 **6.9×** 至 `1.91 µeV`，现有 $6\times 6$ 40W 模型直接迁移误差仅 **`0.190 meV` RMS**（Max `0.265 meV`）。

### 6.4 外部成熟软件物性实算（Priority 4：`WannierTools wt.x` 与 `Wannier90 postw90.x`）

- **数据与图件**：`/home/public/dftcourse3/liwensheng/group-meeting-20261213/external_wt_tbg/`（`all_wt_tbg_summary.json`、`deeph_umm_supercells/wt_deeph_supercells_summary.json`、`fig_external_software_properties.{pdf,svg,png}`、`fig_wt_deeph_umm_supercells.{pdf,svg,png}`）与 `/home/public/dftcourse3/liwensheng/group-meeting-20261213/external_postw90_umm/all_postw90_summary.json`。
- **`WannierTools (wt.x)`（24 进程 Intel MPI，全部 10 组能带与 `wannier90_hr.dat` 偏差 $\le 5.00\times 10^{-10}\text{ eV}$）**：
  - `TBG11164`（16 W）：$180\times 180\times 1$ DOS（1.77 s）清晰分辨双魔角平带范霍夫奇点峰值（`-0.80 meV: 1939.6 eV⁻¹`、`+0.40 meV: 1553.0 eV⁻¹`）与中心狄拉克谷（`0.00 meV: 1427.1 eV⁻¹`，$\eta=0.20\text{ meV}$，$\int_{[-18.2,+18.2]}\text{DOS}=8.12/8$）及 $160\times 160$ 二维费米/等能面轮廓。
  - `TBG3676` $6\times 6$ vs $4\times 4$（40 W）：$180\times 180\times 1$ DOS 实证 $6\times 6$ 在 `+12.95 meV` 处恢复清晰线性 V 形狄拉克态密度（`1.005 eV⁻¹` @ $\eta=0.2\text{ meV}$），而 $4\times 4$（假劈裂 `4.64 meV`）使谷底偏移至 `+13.6–13.8 meV` 并在 `+12.95 meV` 处将态密度虚高 **`4.58×`**（$\eta=0.2\text{ meV}$）/ **`2.54×`**（$\eta=0.4\text{ meV}$）。
  - 新建 DeepH-UMM 缺陷与莫尔超胞（$90\times 90\times 1$ DOS）：`MoS2_8x8_Vs`（$\int\text{DOS}=32.00003/32$，尖锐 $V_S$ 峰 `106.0 eV⁻¹` @ `+0.380 eV`）、`hBN_10x10_Vb`（$\int\text{DOS}=32.00000/32$，尖锐 $V_B$ 峰 `106.3 eV⁻¹` @ `+0.349 eV`）、`TBG148_UMM`（狄拉克 V 谷与双 VHS `-0.577 / +0.594 eV`）。
- **`Wannier90 (wannier90.x` + `postw90.x)`（DOS + BoltzWann 100/300/500 K，$\tau=10\text{ fs}$）**：
  - 全部 8 组模型（`hBN_deeph`、`hBN_UMM`、`MoS2`/`GaP`/`TBG76` DFT vs UMM）的 `postw90.x` DOS 与原生插值相关系数均为 **`1.000000`**（相对 $L_2$ 差 `8.1e-9..2.2e-8`；三方 `wt.x` vs `postw90.x` 在 `MoS2`/`hBN_deeph` 上 $r=0.9993\text{–}0.9998$）。
  - 300 K 真空无关二维片层输运（`boltz_2d_dir=z`）：`MoS2_UMM`（$E_g=1.730\text{ eV}$）vs `MoS2_DFT`（$E_g=1.901\text{ eV}$）在 `CBM+0.05 eV` 处 $\sigma_{2\text{D}}/\tau = 1.17\times 10^{10}$ vs $1.19\times 10^{10}\text{ S/s}$（差 `2.1%`）、$S=-120.3$ vs $-105.1\text{ }\mu\text{V/K}$、$\kappa_{e,2\text{D}}/\tau = 1.33\times 10^{5}$ vs $1.09\times 10^{5}\text{ W/(K}\cdot\text{s)}$；`hBN_deeph`（$E_g=4.660\text{ eV}$）在带边 $\pm 0.05\text{ eV}$ 处 $S=+106.4 / -127.8\text{ }\mu\text{V/K}$。

- **按物性粒度 `--backend auto` 外部软件优先调度实测（`p4_dispatch_verify/live_dispatch_summary.json`，PBS `2048849`）**：
  - 主线 `physics/backends/external.py`、`physics/property_runner.py` 与 `physics/cli.py` 落地按物性路由表（`PROPERTY_BACKEND_PREFERENCE` / `plan_property_backend_dispatch`），单次命令支持多外部后端协同、同后端物性合并单次调用、命中外部后端时跳过冗余内置计算（`native_skipped=true`，显式 `--cross-check-native` 才附加内置对拍）以及 `property_report.json` 全量 `backend_dispatch` 溯源；`pytest tests/physics tests/structured` 全部 **110/110** 通过。
  - `hBN`（含 `wannier90/aw.{chk,eig,win}` + `hr.dat`，`--kmesh 18,18,1`）：`--properties bands,dos --backend auto` 实测选中 `wanniertools+postw90`（`11.31 s`，0 告警：`bands → wt.x`、`dos → postw90.x` 积分 `16.000000012/16`，均 `native_skipped=true`）；混合请求 `bands,dos,effective_mass` 选中 `wanniertools+postw90+native`（`9.72 s`）；`--cross-check-native` 验证 `wt.x` vs 内置 $\Gamma$ 点能带最大差 `5.26×10⁻⁹ eV`、`postw90.x` vs 内置 DOS 积分 `16.00000001` vs `16.000166`。
  - `TBG3676_6x6`（40 W，仅 `wannier90_hr.dat`、无 `.chk`）：`--properties bands,dos --kmesh 18,18,1 --backend auto` 在 `dos` 检查 `postw90` 缺失 `.chk` 后自动合并路由至单次 `wt.x` 调用（`BulkBand_calc = T` + `Dos_calc = T`，`5.64 s`，`native_skipped=true`，0 告警），DOS 积分 **`79.999997 / 80`**（精确等于 $2\times 40$ 态/胞），$E_F$ 处态密度 `83.20 states/(eV·cell)`。

### 6.5 万原子级真实 DeepH-UMM 端到端闭环与溯源审计（10,367–11,164 原子）

- **数据与图件**：`/home/public/dftcourse3/liwensheng/group-meeting-20261213/deeph_10k_e2e/`（`deeph_10k_e2e_summary.json`、`audit/tbg11164_provenance_audit.json`、`fig_deeph_10k_end_to_end.{pdf,svg,png}`）。全部新算例均采用真实 **`DeepH-UMM.D20k-OpenMX.P48M-Eagle`**（48,079,884 参数，`epoch_176`，fp32）推理、`AutoWannier`（`dev-lws @ d6e336d`）构造、Julia 稀疏 AO 直接叠图与外部 **`WannierTools (wt.x)`** 实算。
- **四项闭环实证与硬件边界**：
  1. **现有 `TBG11164`（11,164 原子，145,132 AO）完整溯源审计（`tbg11164_provenance_audit.json`）**：
     - 核验 `/home/dftcourse/from_suzhou/models/DeepH-UMM.D20k-P48M/model/params/best.pytree/epoch_176` 全部 15/15 权重文件及基组 `C6.0.pao` 与标准 `DeepH-UMM.D20k-OpenMX.P48M-Eagle` **SHA-256 完全一致**；全部 `194/194` 分块（`6` 块 `stitch_v1` + `188` 块 `stitch_v2`，halo `18 Å`，`1,214–1,533` 原子/块，峰值 `53.77–67.86 GB`，总计 `10.16` 节点小时）均保留完整 `.npz` / `.json` / `infer.log` / `deepx.log`。
     - 拼接全矩阵含 `903,066` 原子对（`80.89/原子`）、`152,618,154` 矩阵元（`1.279 GB`），100% 有限、厄米误差 `0.0 eV`。诚实记录局限：12 月 7 日 HPRO 采用 `ecut=1800 Ha / kdense=15`（下文 `TBG1084` 实测较 `3600/30` 仅引入 $S$ RMS `4.18e-12`、$H_{\text{pred}}$ RMS `7.27e-8 eV`），当时未保存对称化前拼缝统计，且 `info.json` 含 `fermi_energy_eV=0.0` 占位符（由配置显式提供 `8.3063 eV`）。
  2. **全新直接不分块 `DeepH-UMM` `TBG1084` 端到端闭环（1,084 原子，14,092 AO，87,678 原子对）**：
     - `dock` HPRO（`ecut=3600, kdense=30`）耗时 `10.80 s`（`0.421 GiB`）；直接不分块 `deeph-infer` 耗时 `191.17 s`、峰值 **`53.626 GiB`**（`0.0 eV` 厄米误差，与 12 月 6 日 `sparse-m1-1206` 偏差 $H_{\text{pred}}$ RMS `7.27e-8 eV`、$S$ RMS `4.18e-12`）。
     - `AutoWannier` 自动选 `[6,6,1]` 生成 `32 W`（**440.4× 压缩**，0 告警，峰值 `7.675 GiB`，冷启动 `3,208.5 s`）：报告误差 `0.220 / 0.609 meV`；原始 14,092-AO $\Gamma\text{–}M\text{–}K\text{–}\Gamma$ 叠图（11 点，6 离网，4 目标带）离网 **`0.345 meV` RMS / `0.737 meV` Max**（全 11 点 RMS `0.274 meV`，稀疏残差 `1.61e-9`，$S$-正交 `2.63e-13`）；`wt.x`（$36\times 36\times 1$ DOS + 108 点能带，`4.59 s`、`31.55 MB`）与原始 `hr.dat` 最大差 **`3.0×10⁻⁶ meV`（`3.0 neV`）**。
  3. **直接不分块 `deeph-infer` 内存扩展边界实测（`TBG3676`，3,676 原子，47,788 AO，297,756 原子对）**：
     - 实测按原子对数线性增长（`~0.61 GiB / 1k pairs`）在 93 GiB CPU 节点运行 `153.89 s` 后触发 **XLA OOM**（请求分配 `179.43 GB` / `167.11 GiB`），定量给出常规 93 GiB 节点约 `~1,500` 原子以上必须采用 halo 空间分块的硬边界。
  4. **全新 10,367 原子（134,771 AO）`hBN_72x72_Vb`（单硼空位 $V_B$，缺陷间距 `18.07 nm`）端到端闭环**：
     - 全胞 HPRO `overlap.h5`（`ecut=3600, kdense=30`）：`52.83 s`、`1.739 GiB`（`539,021` 原子对，`763.3 MB`）。
     - 全新 `6×6 = 36` 块空间分块（`halo=18.0 Å`，`1,381–1,384` 原子/块）全部经真实 `deeph-infer` 在 12 个 PBS 节点并行推理完成（36/36 `deepx.log` 完整留存，并行墙钟 `~11.3 min`，总计 `1.916` 节点小时，单块 `157.1–255.5 s`、`41.12–41.43 GiB`）；拼接（`36.13 s`、`3.667 GiB`，100% 覆盖，对称化后 `0.0 eV` 厄米误差）直接测得 **109,662 个跨块边界对对称化前拼缝一致性：MAE `0.016 meV` / RMS `0.063 meV` / p99 `0.286 meV` / Max `2.871 meV`**（块内非对称 `0.000 meV`）。
     - 7 节点并行求解 13 个时间反演独立 134,771-AO 稀疏 $k$ 点（峰值 `23.35 GiB`）后运行 `AutoWannier`（`3×3×1`，`1,400.9 s`，峰值 `38.42 GiB`，0 告警）：将 **`134,771 AO` 压缩至 `12` 个 Wannier 轨道（11,230.9× 压缩）**，同时精准捕获顶部 2 条折叠价带（`~6.089 eV`）与孤立中隙 $V_B$ 双重态（`6.811 & 6.813 eV`，带隙 `+0.72 eV`）。
     - 精度与外部物性验证：AutoWannier 报告 `0.000759 meV`（`0.76 µeV`）RMS / `0.002387 meV`（`2.39 µeV`）Max；原始 134,771-AO $\Gamma\text{–}M\text{–}K\text{–}\Gamma$ 叠图（11 点，8 离网，4 目标带）离网 **`0.0010 meV`（`1.00 µeV`）RMS / `0.0030 meV`（`3.00 µeV`）Max**（残差 `8.44e-8`，$S$-正交 `4.79e-13`）；`wt.x`（$36\times 36\times 1$ DOS + 108 点能带，`2.89 s`、`27.78 MB`）DOS 积分 **`24.0000`**（精确等于 $2\times 12$），与原始 `hr.dat` 能带最大差 **`1.0×10⁻⁶ meV`（`1.0 neV`）**。
