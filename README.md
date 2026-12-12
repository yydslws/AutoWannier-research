# AutoWannier

开发入口为 [research/dev-lws](https://github.com/yydslws/AutoWannier-research/tree/dev-lws) 和 [RJ-Xue/dev-lws](https://github.com/RJ-Xue/AutoWannier/tree/dev-lws)。两个 main 保留各自历史。参见[版本与同步](docs/version-map.md)和[实验索引](docs/experiment-index.md)。

面向 DeepH 工作流的通用自动 Wannier 化工具：输入 DeepH（v0/v1）的 AO H(R)/S(R) 目录、目标物理空间和精度，输出经独立 k 点验证的 Wannier 模型（`wannier90_hr.dat`、`wannier90_tb.dat`、`wannier90_centres.xyz`、`report.json`）。覆盖 1D/2D/3D、金属、SOC 非磁、共线磁性和千–万原子超胞。现状见 [STATUS](docs/STATUS.md)，逐项能力与证据见 [能力矩阵](docs/capability-matrix.md)，限制见 [已知限制](docs/KNOWN-LIMITATIONS.md)，测试见 [testing](docs/testing.md)，开发集 / 盲测集与防过拟合规则见 [benchmark-protocol](docs/benchmark-protocol.md)。

本文后半部分“历史：路线 A”记录 11 月的二维定型方法（`autowannier.py select/run`），其中的协议与默认值不约束当前主线；该时期的规定已归档到 [docs/archive/route-a](docs/archive/route-a/README.md)。

## 当前主线：`./autowannier`（fewband CLI）

```bash
./autowannier INPUT -o EMPTY_OUTPUT --target auto|window:a,b|abs-window:a,b|halfwidth:x|count:N \
    [--tolerance-meV X] [--spin-channel up|dn] [--kmesh nx,ny,nz] [--backend NAME] \
    [--from-dft FMT] [--reference-dft DIR] [--config wannier.toml]
```

- 配置：`AW_CONFIG` 指向 TOML（设了但文件不存在直接失败），否则读 `INPUT/wannier.toml`。
- 目标空间：`--target window:a,b`（相对 Ef）/ `abs-window:a,b` / `halfwidth:x` / `count:N`，或 TOML 中的 `target_count`、`target_halfwidth_eV` 等；都不给时报错。`--target auto`（旧写法 `--auto-target`）按体系自动选：超胞孤立平带 / 隙内缺陷态、金属 `Ef±2 eV`、半导体跨带隙近费米窗；另有 `auto:fermi`、`auto:valence`。所选目标与人工参数计数写进 `report.json`。
- 验收：`tolerance_meV`（默认 1）限制独立点目标带 RMS，`max_ghost_states`（默认 0）限制假带数。验证点分两套：**选择集**（训练网格半格点，小原胞再加 √2/100 偏移）用于候选挑选、早停和 k 网格加密；**留出集**（半格点加 (√5−1)/100 偏移，与选择集和任何有理网格都不重合；小原胞 n ≤ 256 加密到 ≥ 4000 点，因为金属 RMS 用 10³ 个点估计时不同点集之间可差几十个百分点）只在选定模型后算一次，`report.json` 顶层指标与 `status` 都来自留出集，选择集数值在 `selection_metrics`（文件 `metrics_selection.json`、`reference_selection.json`）。`holdout_validation = false` 可关闭，此时报告标注结果偏乐观。
- 参数控制器：`num_band` 不给时自动定（≥32，随目标数增大）；`kmesh`、`scdm_entanglement_kernel`（gaussian/erfc）、优化预算可配；`num_wann_candidates = [..]` 在同一份缓存上扫描 nw，按“假带/缺失最少 → RMS 最低 → nw 最小”选。报告列出每个参数的来源和人工参数个数。
- 重叠矩阵 M(k,b)：AO 目录旁边能找到生成它的 OpenMX 输入（`../raw/openmx.dat`、`../input.dat` 等）且 n_ao ≤ 256 时，用 PAO 精确积分（`tools/exact_overlaps.py`，结果写进缓存目录，`report.json` 记 `overlap_mode = exact_pao`）；否则用中点近似。`overlap_mode = "midpoint"` 可强制关闭。缺 `position_matrix.h5` 时，`wannier90_tb.dat` 的位置矩阵同样来自 PAO 积分。
- 选择流程开关（默认开）：`dense_selection`（小原胞 ≥ 4000 点选择集）、`frozen_margin`（冻结窗外扩 0.15–0.5 eV）、`multi_seed_refine`（第 3 阶段加密第二候选）、`pdwf_full_window`（精确重叠下 PDWF 也在完整外窗上跑）、`pdwf_first`（3D 小原胞先跑 PDWF）、`parallel_candidates`；设为 `false` 关闭。
- 缓存：`AW_EIGEN_CACHE=<dir>` 后，训练网格本征态、邻点重叠 M(k,b)、验证点参考谱都进同一缓存；输入文件指纹按 (路径, 大小, mtime) 记忆，只在第一次算 SHA-256。坏条目自动重算。`julia --project=. workflow/cache_check.jl INPUT CACHE [config.toml]` 一次性列出缺失/损坏的 k 点。
- 外部模块：每次都用 WannierIO.jl 写 `wannier90/aw.{win,eig,mmn,amn}`（Wannier.jl 生成 Wannier90 兼容 b 矢量），用 Wannier.jl 计算 MV spread 并在同一子空间做 `max_localize`；有 `wannier90.x`（`AW_WANNIER90` 或 PATH）时实际运行它并对其 `_hr.dat` 用同一参考谱评分。外部复核失败只记录，不改变退出码。这一步只做诊断、不产出交付文件，默认只在装有 `wannier90.x` 时运行；`export_wannier90 = true` 强制运行，`= false` 关闭。
- 自旋：自动识别 spinless / collinear / noncollinear。共线磁性按通道运行（`--spin-channel up|dn`，每通道各跑一次）；用 `count:N` 这类按带序号的目标时还需给出该通道电子数 `n_valence`。SOC 非磁按旋量路径运行（Kramers 配对初值，未加严格 TRS 约束）；非共线磁性尚未实现，见 [已知限制](docs/KNOWN-LIMITATIONS.md)。

`report.json` 分开记录三种状态，退出码对应：

| 退出码 | `status` | 程序正常退出 `process` | 文件齐全 `files` | 物理验收 `quality` |
|---|---|---|---|---|
| 0 | passed | completed | complete | passed |
| 3 | quality_failed | completed | complete | failed（原因列在 `quality.reasons`） |
| 4 | files_incomplete | completed | incomplete | not_evaluated |
| 1 | failed | error（原因在 `process.reason`） | 视情况 | not_evaluated |
| 2 | — | 用法错误 | — | — |

PBS：`workflow/pbs/submit_fewband.sh INPUT OUT CACHE CONFIG [--auto-target]`（路径直接写进作业脚本；w003 上 `qsub -v` 传不进作业）。`OUT.status` 总以 `EXITED <码> <状态>` 结尾，脚本中途出错也一样。
回归测试：`julia --project=. tests/release/fewband_status.jl`、`tests/release/eigen_cache.jl`、`tests/release/spin_mode.jl`；`python -m unittest tests.cli.test_fewband_contract`（有 Julia 时在合成小模型上跑真实 CLI）。

## 历史：路线 A 二维定型方法（2026-11，代码冻结于 tag `route-a-stage1-20d3a0d`）

以下内容保留为历史记录：文中“默认”“推荐”“正式入口”均指当时的 `autowannier.py` 流程。

### 方法

1. 使用Γ中心24×24×1训练网格、midpoint重叠、erfc权重和optimal锚点。目标训练谱边界为L/U，W=U−L；μ=U−0.1W、σ=0.2W。目标带及投影轨道按输入材料预先固定。
2. 容量判据（2026-12-01 起）：训练网格上目标能带与最近外部能带的最小直接能隙 ≥0.3 eV（孤立）时固定nw=N；否则（缠绕）扫描extra=0/1/2/4/6，不扫描μ。此前的0.25投影度规则见下文历史记录。默认时间上限：筛选1800 s、确认10800 s、联合优化5400 s、联合后MLWF 1800 s；迭代上限与g_tol不变。
3. 扫描候选用固定种子2026111921、native MLWF最多600秒；按原224开发点全目标RMS选配置，同分按候选顺序。非扫描分支直接固定配置。
4. 已选配置运行24×24四种子2026112211/12/13、2026112314，每次最多3600秒。
5. 冻结下界L−0.1 eV，上界从Ef+3.6 eV以0.2 eV递减至冻结数不超过nw；沿用列池与输入manifold裁剪约定。log native MLWF，梯度阈值1e−6、f_tol=0、最多10000000步，约束误差<1e−8。冻结对齐允许完整SVD幺正补全；失败保留，不替换种子或调配置。
6. 同配置在16×16运行四种子，取最小有效有限Ω端点（包含未收敛端点）。从其AO系数反Fourier得到Wannier函数，在24×24做Bloch求和，再以S(k)度量投影和极分解初始化固定子空间规范，不加随机旋转，优化一次3600秒。与四随机24端点合为五候选，按开发全目标RMS选最终单端点；同池最小Ω选择仅作对照。缺失逐级端点时保留四随机候选。Ef±2在同一模型上附报，无目标态记NA。

完整规则与一次性留出协议见[定型混合方法](experiments/final-validation/final-hybrid-rule/README.md)。`select --capacity-policy legacy`保留历史14候选16×16流程；现有CLI的默认行为没有随这次实验报告改变。定型方法的复现与审计入口为`tools/final_hybrid_validation.py`，本轮复用已登记端点和输入，生成新材料模型仍须按上述步骤构造完整候选。

### 26材料最终留出检验（2026-11-26）

规则先提交，开发选择及新旧模型哈希冻结后，首次生成共享1000个新留出点，只评分一次。基线为final-validation的16×16扫描全目标开发选择端点（其余10材料为对应前瞻扫描臂）。下表误差均为meV，按新旧共同目标带区间比较；不同完整目标的结果另列[完整CSV](experiments/final-validation/final-hybrid-rule/comparison.csv)。Ef±2掩码由PAO参考和物理Ef定义，不另选近费米模型。

|材料|16扫描目标 RMS|定型方法目标 RMS|最小Ω对照目标 RMS|16扫描 Ef±2 RMS|定型方法 Ef±2 RMS|最小Ω对照 Ef±2 RMS|旧总用时 s|新总用时 s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|ZrS2|1.20307|0.0228265|0.0228287|0.638473|0.00285385|0.00285354|22290|6140.02|
|MoTe2|0.347257|0.0350989|0.0350989|0.269083|0.0198749|0.0198749|3765.62|10027.4|
|MoS2|0.0361624|0.000865797|0.000865183|0.0290393|0.000564042|0.000560197|2723.68|6367.53|
|SnSe2|0.165425|0.0300394|0.0300373|0.0477919|0.00707784|0.0070846|7989.61|3986.56|
|GaS|3.82398|1.69105|1.69105|1.86113|0.805156|0.805156|12985.2|21127.1|
|hBN|13.9989|5.99422|5.99422|NA|NA|NA|1746.4|5159.02|
|HfS2|4.34178|1.36986|1.36979|2.22094|0.283185|0.283036|15901.4|11036.9|
|SnS2|1.47634|0.535439|0.534567|0.415104|0.316608|0.316481|9844.19|6421.65|
|WSe2|0.232349|0.0188742|0.01888|0.216399|0.0260084|0.0260276|10626.6|4759.92|
|ZrSe2|0.985011|0.0203384|0.0203403|1.17003|0.00539307|0.00539424|20258.6|6301.25|
|InSe|2.01674|1.09873|1.09873|1.64423|0.811224|0.811224|21633.7|34236.9|
|GaSe|2.42892|1.04602|1.04207|1.37499|0.594905|0.553828|14430.3|19153.8|
|MoSe2|2.35807|0.00384016|0.00384391|1.38232|0.0025926|0.00259377|13123.6|5463.53|
|HfSe2|1.68439|0.941678|0.941743|1.12028|0.152145|0.152172|14734.7|8979.92|
|GaTe|2.1989|1.36142|2.40115|1.02586|1.15446|1.96458|16448.5|16720|
|PtSe2|0.57858|0.00358019|0.00358336|0.48986|0.00475114|0.00475413|14207.1|2575.69|
|WS2|0.186936|0.0120829|0.0120895|0.16297|0.0114318|0.0114299|3143.84|5227.23|
|PtS2|0.0344358|0.00143207|0.00143239|0.0466355|0.00174162|0.00174133|2389.32|2369.63|
|ZrTe2|0.365784|0.050223|0.050223|0.109648|0.00874937|0.00874221|4035.41|4855.6|
|NbSe2|0.0591383|0.00188049|0.00188437|0.0238742|0.000602444|0.000597139|4286.64|6693.18|
|InS|1.45439|0.49845|0.49845|0.702849|0.533177|0.533177|8925.49|24752.5|
|GaN|5.16722|2.12122|2.2467|1.37089|0.336316|0.37382|1072.71|5596.62|
|BP|16.7846|5.3023|5.30236|2.85365|6.01541|6.01534|842.595|4333|
|AlN|9.13656|0.011225|0.0112314|1.50449|0.00202147|0.00206398|1715.68|4482.54|
|InTe|1.95113|0.7126|0.71515|0.863795|0.356867|0.347603|10694.2|27650|
|TiS2|0.082419|0.00895795|0.00895875|0.116483|0.0113807|0.0113802|4859.89|6858.31|

定型方法共同目标RMS **26/26改善**，均值 **2.811481→0.880548**、中位数 **1.465366→0.042661 meV**；Ef±2 **23/25改善**，均值 **0.866433→0.458580**、中位数 **0.702849→0.019875 meV**，变差为GaTe、BP，hBN记NA。最小Ω对照目标RMS为25/26改善（GaTe变差），均值0.925280 meV；Ef±2均值0.490460 meV。主方法与Ω对照各23/26选中端点收敛，InS/InSe/InTe未收敛；BP逐级构造失败后仍由随机池输出。

累计训练用时 **244675.014→261275.801秒（+6.78%）**，含必要筛选、四随机24、四粗16、一次逐级24的全部尝试elapsed和，共享去重、包括失败和时限端点；不是CPU秒或并行墙钟。主方法与Ω对照共用候选成本。复用端点仍计入原训练成本，先前被本轮规则替代的InSe逐级尝试作为研发成本单列。留出评分另耗91.934秒。跨历史节点负载的时间比不作为严格同机速度比。

[完整报告](experiments/final-validation/final-hybrid-rule/RESULTS.md)、[冻结与缓存审计](experiments/final-validation/final-hybrid-rule/final-audit.json)、[留出比较图](experiments/final-validation/final-hybrid-rule/holdout-comparison.png)。留出结果未用于换端点或调整方法；以下开发登记和16材料表保留为历史记录。

### 加速内核耗时重测与网格/方法 2×2 消融拆解（2026-11-26）

在合并 `SpreadWorkspace` + 具体类型 `FastPowerStiefel` 流形加速及冻结行未冻结子块 SVD 修复（提交 `ff127de`）后，我们在独立目录完整重跑了 26 材料全流程计时，并补齐了 **“旧方法直接跑 24×24（`OldConfig-24`）”** 对照以分离网格贡献与方法贡献（不修改原已冻结 `final-hybrid-rule` 记录；所有端点选择仅用 224 开发点或 $\Omega$，1000 点数据为只读事后消融归因）：

| 对比臂（26 材料共同目标带） | 1000 点全目标均值 / 中位数 (meV) | `< 1 meV` | 1000 点 $E_F \pm 2$ 均值 / 中位数 (meV) | 4 种子确认耗时 (同代码 `ff127de`) | 收敛率 | 贡献解读 |
|---|---:|---:|---:|---:|---:|---|
| ① 旧方法 @ 16×16 (`Old-16`) | `2.8115` / `1.4654` | 11/26 | `0.8664` / `0.7028` | `35,773.7 s` (16×16) | — | 历史基线 |
| ② 旧配置 @ 24×24 (`OldConfig-24`) | `1.3814` / `0.6638` | 15/26 | `0.4562` / `0.3478` | `75,418.1 s` | 25/26 | **纯网格加密贡献 (16→24)** |
| ③ 新规则纯 24 (`New-Random24`) | `2.0007`* / `0.2924` | 17/26 | `0.5604` / `0.0260` | **`49,294.0 s`** | **26/26** | **投影度规则/新配置贡献** |
| ④ 新定型混合 24 (`New-Hybrid24`, 加速版) | **`0.8813` / `0.0427`** | **18/26** | **`0.4607` / `0.0199`** | 全流程 **`98,847.5 s`** | **26/26** | **+16→24 混合初始化贡献** |

*\*注：`New-Random24` 均值受单材料 `MoTe2` 纯随机 24×24 陷入局部极小（`28.08 meV`）拉高，经 16→24 混合初始化挽救至 `0.0351 meV`。*

- **耗时反转与 100% 收敛**：加速版 `final-hybrid`（284 次完整尝试）总耗时由 **`261,275.8 s` 降至 `98,847.5 s`（27.46 核小时，提速 2.64×）**，较旧 16 扫描历史（`244,675.0 s`）由 `+6.8%` 反转为 **提速 2.48×**，且收敛率升至 **`26/26`（原超时 `InS/InSe/InTe` 全部严格收敛）**；无 `random24` 轻量 16→24 流程总耗时仅 **`49,553.5 s`（提速 4.94×）**。同在加速代码 24×24 下，新方法确认耗时比旧配置快 **1.53×**（7 个过拟合大 `nw` 过渡金属快 **4.82×**）。
- **网格 vs 方法结论**：纯网格加密贡献了全目标均值降幅的 ~74%，但中位数仍停留在 `0.664 meV` 且对 `PtSe2` 等旧过拟合配置反而退化；叠加新规则与 16→24 混合初始化后，在纯网格加密基础上进一步将全目标均值再降 **36%**、全目标中位数再降 **15.5×**、$E_F \pm 2$ 中位数再降 **17.5×**。

完整报告、224 开发集拆解、逐材料 CSV 与对比图见 [加速计时与 2×2 消融报告](experiments/final-validation/speedup-and-mesh-ablation/README.md) 及 [RESULTS.md](experiments/final-validation/speedup-and-mesh-ablation/RESULTS.md)。

### 26 材料 6 层逐层对照实验（毕业论文原方案 → 最终定型方法，2026-11-27）

为补齐从毕业论文原方案（`Original`, `1278e092`）出发的完整证据链，全部 6 层在统一 `24×24×1` 网格、`3600 s` 预算与 `g_tol=1e-6, f_tol=0` 严格停止口径下逐层递进对照（L3 同时切换加速内核、子空间构造与 4 种子选优，并非单变量改动）（1000 点共同目标带只读参考；原始回执归档于 `$AW_DATA/thesis-6layer-ablation-20261127/`）：

| 层级 | 对照组 | 有效数 | 严格收敛 | 全目标均值 / 中位数 (meV) | `<1 meV` | $E_F\pm 2$ 均值 / 中位数 (meV) | 14 纠缠体系均值 / 中位数 (meV) |
|---|---|---:|---:|---:|---:|---:|---:|
| **L1** | **Original**（`1278e092`） | 23/26 | 2/23 | `447.75` / `0.0912` | 12/23 | `274.70` / `0.0358` | `936.2` / `741.8` (n=11) |
| **L2** | **Fixed**（`78fe95f`） | **26/26** | 17/26 | `592.68` / `90.61` | 12/26 | `431.67` / `2.7333` | `1100.7` / `840.0` |
| **L3** | **Fixed + 新子空间构造**（`standard`, $n_w=N$） | 26/26 | 15/26 *(57/104)* | `16.7469` / `1.2320` | 13/26 | `2.1652` / `0.1359` | `29.04` / `11.63` |
| **L4** | **+ Log-spread**（`log`, $n_w=N$） | 26/26 | **26/26** *(104/104)* | `11.0961` / `0.7406` | 14/26 | `1.1908` / `0.1522` | `18.42` / `4.12` |
| **L5** | **+ 自适应容量**（0.25 投影度规则） | 26/26 | **26/26** *(104/104)* | `2.0876` / `0.2949` | 17/26 | `1.1234` / `0.0260` | `1.690` / `1.191` |
| **L6** | **+ 多尺度初始化**（最终定型方法） | 26/26 | **26/26** *(129/129)* | **`0.8813` / `0.0427`** | **18/26** | **`0.4607` / `0.0199`** | **`1.623` / `1.072`** |

- **逐层归因清晰**：`Original→Fixed` 修复 3 例 Gram 舍入负特征值崩溃（`AlN/BP/GaN`）并将 12 个孤立带 TMD 精度全员改善 42%（`0.0285→0.0165 meV`）；`+新子空间构造` 将 14 个纠缠体系误差降 **38×**（$E_F\pm 2$ 降 **199×**）；`+Log-spread` 将严格收敛率由 **54.8%（57/104 种子）跃升至 100%（104/104）** 且纠缠中位数再降 **2.8×**；`+自适应容量` 将全量均值再降 **5.3×**（`AlN` 降 **1007×**、`GaN` 降 **80×**）；`+多尺度初始化` 彻底救回 `MoTe2` 随机初值局部极小陷阱（`30.45→0.0351 meV`，**867×**；该陷阱由 L3 的随机初值引入，L2 为 `0.0351 meV`），将全量中位数压至 **`0.0427 meV`**（$E_F\pm 2 <1$ meV 达 **23/25**）。L5→L6 的全量均值降幅约 97% 来自 `MoTe2` 单一材料，其余 25 材料均值仅 `0.953→0.915 meV`（`-4.0%`）；L6 同时把候选端点由 4 个增至 5 个，尚无“5 随机种子”对照来区分多尺度初值与多一次重启的作用。

完整报告、23 材料配对与分群拆解、逐材料明细 CSV 与对比图见 [6 层逐层消融报告](experiments/final-validation/thesis-6layer-ablation/README.md) 及 [RESULTS.md](experiments/final-validation/thesis-6layer-ablation/RESULTS.md)。

### 26 材料第 7 层联合子空间优化（2026-11-29）

L7 在 L6 之上加入 Grassmann×Unitary 联合子空间优化（Grassmann-CG）与双条件自动门控（`nw > N` 且 `Ω_I/nw ≥ 0.60 Å²`），触发后端到端重选容量。代码在 `9ce466e` 冻结并记录 SHA256 后，才生成全新 1000 点留出集一次性评分（新留出集上 L6 均值为 `0.8656 meV`，与上表旧留出集 `0.8813 meV` 不是同一组点）。

| 层级 | 严格收敛（≤1e-6） | 全目标均值 / 中位数 (meV) | `<1 meV` | $E_F\pm 2$ 均值 (meV) |
|---|---:|---:|---:|---:|
| L6 | 26/26 | `0.8656` / `0.0408` | 18/26 | `0.4640` |
| L7-Full | 21/26（其余 ≤ `1.02e-5`） | `0.2724` / `0.0408` | 24/26 | `0.0632` |

- 9 个触发材料全部改善（`-48.6%` 至 `-94.2%`），17 个跳过材料不变。固定 L6 容量的事后对照 L7-Pure 均值为 `0.4150 meV`（占总降幅 76.0%），但在 `GaTe`（`+38.9%`）、`InS`（`+4.8%`）上变差，需配合容量重选。
- **局限**：留出集只在 k 点层面独立；L7 超参数和 `0.60 Å²` 阈值（Stage 2 用的是 `0.75 Å²`）都在同一批 26 个材料上确定，跨材料泛化需要前瞻性新材料实验，结果尚未入库。严格收敛率由 26/26 降到 21/26；重体系联合阶段单材料用时可达 `1800 s`。
- 完整报告见 [thesis-7layer-ablation/RESULTS.md](experiments/final-validation/thesis-7layer-ablation/RESULTS.md)。

### 开发登记：按最高目标带投影度决定是否扫描容量

2026-11-24 登记以下规则：**最高目标能带的全 BZ 平均投影度 < 0.25 → 扫描 `num_wann`；否则 `num_wann = 目标能带数 N`，不扫描。** 恰好等于 0.25 时走不扫描分支。判据只使用已有 16×16×1 训练网格，不使用开发集 RMS 或留出集评分作分支判断。

投影度沿用本轮 Löwdin 定义：`p_n(k) = sum_{a∈I} |[S(k)^(1/2) C_n(k)]_a|²`；对每个 k 按能量排序，取目标区间最高一条 `n=N` 的 256 点等权均值。I 为本轮规定的投影轨道：MoS2/MoTe2/MoSe2/WSe2/ZrS2/ZrSe2/HfS2/HfSe2/PtSe2 用金属 d＋配体 s,p；GaS/GaSe/GaTe/InSe/SnS2/SnSe2/hBN 沿用 s+p。具体壳层及 AO 索引保存在训练投影记录中。

两分支均固定 `scdm_mu=U−0.1W`、`scdm_sigma=0.2W`，冻结窗口规则、log MLWF 和四种子取最小 Ω 保持本轮设置；扫描分支仅扫描容量。CLI 用 `select --capacity-policy auto` 自动分支；上文历史 14 候选流程由默认 `--capacity-policy legacy` 保留。

本规则在补齐 MoS2/MoTe2 各两条缺失训练投影之前登记（提交 `becac3f`），阈值未随补齐结果调整。仅对这两个材料已有训练 H/S 各做 256 个两带本征求解后，覆盖已达 213/213 条目标带、141/141 条对照带。**141 条对照带的逐带平均投影度全部 >0.25，最低为 SnS2 第 12 条目标带的 0.324031；五个损失较大主族材料最高目标带的均值均 <0.25，最大为 InSe 的 0.202116。** 因此本组训练数据对应 GaS/GaSe/GaTe/InSe/hBN 扫描容量，其余 11 材料不扫描。未新增 k 点，未运行 DFT、SCDM、MLWF 或参数扫描；本次仅核验判据，未执行新的分支实验。

完整逐带数据、补齐检查与分支判定见 [投影度规则核验](experiments/final-validation/projectability-rule/README.md)。服务器原始记录：`/home/public/dftcourse3/liwensheng/autowannier-data/no-scan-dev-20261124/projectability-training/`。判据只针对最高目标带；最高两三条带整体与对照组存在投影度重叠。

### 新六材料前瞻验证登记（2026-11-24）

在任何新材料计算前登记：WS2、PtS2、ZrTe2、NbSe2、InS、GaN（六角单层）。从既有 C2DB 结构库选非磁性六角候选，按每原子能量、结构 ID 排序选首个；保留结构、不弛豫，真空沿用至少 20 Å，OpenMX PBE19/Standard 基组、无 SOC/非自旋极化、12×12×1 SCF、400 Ry、300 K、NormRD<1e−8，转换 AO H/S。无合格结构或 SCF 不收敛如实记失败，不按模型误差换结构。

目标：四个过渡金属材料用金属 d＋配体 s,p，InS/GaN 用 s+p，训练 Löwdin 权重确定连续目标带块；所有材料 μ=U−0.1W、σ=0.2W。冻结窗沿用网格流程的 L−0.1 eV 下界与容量可行上界，log MLWF、四种子最小 Ω 规则不变。

先只用 16×16×1 训练数据计算最高目标带平均 Löwdin 投影度，按严格 `<0.25` 预测“扫描”，否则预测“不扫描”；**六材料预测和输入/代码摘要须提交后才运行开发筛选与确认**。固定两臂：不扫描 nw=N；容量扫描 extra∈{0,1,2,4,6,9}，不扫描 μ/σ。扫描候选各原单种子 600 s，224 个新开发点按目标 RMS 与 Ef±2 RMS 分别选配置，每个配置四新种子各最多 3600 s，仅取最小有限 Ω；不扫描直接对固定配置做同样四种子确认。相同配置的确认可共享。

判定预先固定在**开发集目标 RMS**：预测“不扫描”时，E_no≤1.5 E_scan **或** E_no−E_scan<0.5 meV 算对；预测“扫描”时，仅 E_no>1.5 E_scan 算对。E_scan 指按开发集目标 RMS 选配置、四种子最小 Ω 后的端点误差；不从确认种子中按误差挑端点。失败、无效比较记无法判定，Ef±2 无态记 NA。

全部材料的配置/种子/模型与开发集判定冻结后，才打开本轮新生成的 1000 个独立留出点，一次性报告两臂目标 RMS 和 Ef±2 RMS；留出误差不调阈值、不选结构、不选模型。目标 RMS 用各臂目标指标配置；另列按 Ef±2 选配置的近费米路径以保持可核对。CLI 将提供训练投影度驱动的自动容量分支，以及显式两臂验证模式；默认历史流程保留。完整登记与预测见 `experiments/final-validation/prospective-six/`，运行原件存服务器 `autowannier-data/projectability-prospective-six-20261124/`。

六材料已完成：开发集预登记判据 **6/6 命中**；WS2/PtS2/ZrTe2/NbSe2 预测不扫且扫描均选额外0条，InS/GaN 预测扫描且均选额外2条。所有12个主路径所选端点收敛。冻结306个文件的哈希后生成1000个独立新留出点一次评分；InS 目标RMS不扫8.497010、扫描1.574927 meV，GaN 不扫174.507576、扫描5.121767 meV。完整两臂目标/Ef±2留出表、训练预测、失败候选与冻结凭证见 [六材料前瞻验证报告](experiments/final-validation/prospective-six/README.md)。NbSe2 一次预登记收敛修复及原失败记录同时保留，补充预测先于该材料优化提交。

### 新五材料阈值前瞻登记（2026-11-24）

固定名单：**BP、SiC、AlN（六角单层）、InTe、TiS2**。沿用 prospective-six 的结构选择、DFT、训练预测、两臂开发比较及冻结后一次留出评分流程；主族 s+p，Ti d＋配体 s,p（均第一径向壳层）。名单与协议先提交，再生成训练输入；仅用 16×16×1 训练数据计算最高目标带平均 Löwdin 投影度，严格 <0.25 预测扫描，否则不扫描，预测与输入摘要提交后才允许 MLWF。固定 μ=U−0.1W、σ=0.2W；不扫描 nw=N，扫描 extra=0/1/2/4/6/9；600 s 筛选、四种子各 3600 s 确认并取最小有限 Ω。开发点224个，目标及 Ef±2 各选配置；配置相同时可共享确认。

判对错只看开发目标 RMS：预测不扫用 E_no≤1.5E_scan 或 E_no−E_scan<0.5 meV；预测扫描用 E_no>1.5E_scan。失败记无法判定，不因结果换材料/结构或修改阈值。全部两臂端点和开发判定冻结后，才生成1000个独立新留出点一次评分。原件目录 `autowannier-data/projectability-prospective-five-20261124/`；详见 [本轮协议](experiments/final-validation/prospective-five/README.md)。

HfS2/HfSe2 与 ZrS2/ZrSe2 的底部/半芯诊断独立使用既有训练与开发数据，首先不运行新 MLWF；只有诊断支持半芯接近机制后才在开发集试验避开半芯的冻结下限及纳入 Hf 4f 两种修法，不使用本轮新留出点调参。

Hf/Zr 只读诊断已完成：[逐带与半芯报告](experiments/final-validation/hf-semicore-diagnosis/README.md)。Hf两材料新增误差集中在最高两带，最底三带正新增贡献均为0；半芯/目标间隙约18 eV，Hf 4f在当前赝势芯中。因此不触发以半芯贴近为条件的开发修法。

2026-11-25 名单修订：原 C2DB 包按 `CSi` 和 `SiC` 均检索不到结构，按用户要求删除SiC，不自行构造。有效前瞻名单为BP、AlN、InTe、TiS2；开发判据4/4命中；冻结237个文件后已完成1000个新留出点一次评分，8个主路径端点全部收敛。目标RMS不扫→扫描（meV）：BP 28.402920→16.759055、AlN 107.699122→9.264001、InTe 7.593956→1.962443、TiS2 0.089047→0.089047。见[四材料完整结果](experiments/final-validation/prospective-five/README.md)及[名单修订记录](experiments/final-validation/prospective-five/SiC-removal.json)。

### 最高两目标带的缺失成分与最小投影阈值（训练诊断，2026-11-25）

已用既有训练AO Löwdin缓存分解16材料最高两带的全部轨道权重，列出所选投影之外的主要元素/径向壳层；[完整报告与32带逐壳层表](experiments/final-validation/top-band-missing-components/README.md)。Hf顶部两带缺失主要为配体d、第二径向Hf d及f极化；Zr也存在第二径向d缺失，不能仅据成分作因果判断。

若仅要求将原扫描组GaS/GaSe/GaTe/InSe/hBN再加入HfS2、其他分组不变，则“最高目标带256训练点最小投影度 < t”存在区间 **0.087999234641 < t ≤ 0.152104375528**，例如t=0.1；两端分别由HfS2、SnS2限制。这里是训练集事后可分性检验，不是独立准确率，也未替换已登记的均值0.25前瞻规则。

### 第三批前瞻登记（2026-11-25）

名单先登记：**HfTe2、TiSe2、TaS2、PtTe2**。流程同前两批；两条规则都在优化前提交训练预测：规则1最高目标带平均Löwdin投影度<0.25扫描；规则2最高目标带256点最小投影度<0.1扫描。相等时不扫。相同两臂、相同开发判据分别评判两规则；全部端点及判定冻结后才生成1000个新留出点一次评分。完整设置见[第三批预登记](experiments/final-validation/prospective-third/README.md)。

Hf插值开发检验另行固定HfS2、HfSe2、ZrS2的现有13带不扫描配置，仅将训练网格由16×16改为20×20、24×24；从既有AO H(R)/S(R)生成，不重跑DFT，不扫描容量，不读取留出。μ/σ、投影池、冻结窗和目标区间沿用16网格数值；每网格四种子各3600s取最小有限Ω，16网格复用已有四种子端点，统一使用每材料原224开发点。同时报告有限网格log展宽及H_W(R)随距离衰减。

### Hf/Zr 网格插值开发检验结果（2026-11-25）

只改变训练网格，H(R)/S(R)、13带不扫描配置及原224开发点固定，不重跑DFT、不读取留出。16/20/24网格开发目标RMS（meV）：HfS2 **5.351341→3.072142→1.778655**，HfSe2 **2.853820→1.563223→0.825780**，ZrS2 **0.207670→0.073674→0.032083**。9个选定端点全部收敛，共同离网格子集保持同样趋势。训练误差远小于开发误差，支持有限网格插值不足是重要来源；Hf具有更大的平面内展宽及更强的远距H_W(R)尾部。见[完整表、逐WF展宽与距离衰减图](experiments/final-validation/hf-mesh-development/README.md)。

### 第三批前瞻结果（2026-11-25）

两条规则的四材料训练预测均为“不扫描”，先提交ab1a131再优化；开发判据分别4/4命中，8个主路径端点全部收敛。冻结202个文件后生成1000个独立新留出点一次评分。留出目标RMS不扫→扫描（meV）：HfTe2 **2.665436→1.739927**、TiSe2 **0.046522→0.046522**、TaS2 **0.196633→0.196633**、PtTe2 **0.123313→0.123313**。HfTe2留出比值约1.532>1.5，开发命中不代表留出也满足该比例；留出未重新判定或调参。两规则本批预测相同，不能区分其优劣。完整训练预测、开发判定、同端点目标/Ef±2评分与第二近费米路径见[第三批完整报告](experiments/final-validation/prospective-third/README.md)。

### 历史16材料最终检验（16×16扫描）

以下全部误差单位 meV，来自固定方案在新 1000 留出点的一次性评分。起点为原 A（Ef±2 冻结窗）+standard Ω 的三个 3600 s 种子 RMS 算术均值；最终值是主路径四种子中按 Ω 选出的单端点，预算也是 3600 s。原 12 材料已有开发历史；最后四行为此前未用过的新材料。

|材料|起点全目标 RMS|最终全目标 RMS|最终 Ef±2 RMS|最终其余 RMS|配置|收敛|
|---|---:|---:|---:|---:|---|---|
|ZrS2|101.3186|1.213688|0.6344924|1.319837|grid-extra9-mu1|True|
|MoTe2|0.3534198|0.3543856|0.2769237|0.3992256|grid-extra0-mu1|True|
|MoS2|0.03817835|0.03819325|0.03232862|0.04035715|grid-extra0-mu1|True|
|SnSe2|0.1722996|0.1721573|0.04880852|0.2016063|grid-extra0-mu0|True|
|GaS|14.42901|3.827712|1.949717|3.957491|grid-extra2-mu0|True|
|hBN|1082.273|14.34442|NA|14.34442|grid-extra1-mu0|True|
|HfS2|30.13243|4.38211|2.284334|4.732695|grid-extra9-mu1|True|
|SnS2|11.64435|1.641038|0.4216187|1.902259|new-A|True|
|WSe2|13.26341|1.010159|0.2193043|1.141414|grid-extra0-mu1|True|
|ZrSe2|47.75617|1.047033|1.162568|1.008982|grid-extra9-mu0|True|
|InSe|30.58093|2.127384|1.708092|2.205702|grid-extra6-mu0|False|
|GaSe|60.37007|2.459906|1.289382|2.595535|grid-extra4-mu0|True|
|MoSe2|47.90676|2.534106|1.373426|2.848794|grid-extra6-mu1|True|
|HfSe2|16.11573|1.703136|1.095434|1.826564|grid-extra6-mu0|True|
|GaTe|37.81236|2.208823|1.099414|2.395789|grid-extra4-mu0|True|
|PtSe2|1.542998|0.5951222|0.5010834|0.6287205|grid-extra6-mu0|True|

14/16 全目标误差降低；MoTe2/MoS2 小幅升高约 0.27%/0.04%。全 16 等权均值 93.48187→2.478711，中位数 23.12408→1.67209；均值受 hBN 大误差主导。原 12 均值 116.0277→2.718182；新 4 全部改善，均值 25.84446→1.760297。主路径 15/16 梯度收敛，InSe 未收敛仍保留；起点 27/48、直接 SCDM 对照 48/48 收敛。

按开发集 Ef±2 另选配置的第二路径，在 15 个适用材料上近 Ef 均值为 0.662218（主路径 0.939795）；hBN 该项 NA。三项误差、第二路径及直接 SCDM 对照完整表见 [final-validation](experiments/final-validation/README.md)。结果比较的是整个方法流程，不能单独归因于 log、容量、窗口、补全或四种子。

### 构型空间连续 Wannier 规范构造（CRAC-Wannier，2026-11-27）

面向机器学习低能有效哈密顿量预测，针对原子位移、晶格应变与磁矩旋转下的规范跳变与多盆地不连续问题，实现了**共动参考锚定连续 Wannier 化（CRAC-Wannier）**内核（`continuous_gauge.jl` 及 `spread_functional.jl`/`maximally_localized.jl` 零分配正则锚定接口，默认 `anchor_gamma = 0.0` 保持原有行为完全不变）。在 WS₂（44 组 DFT）、AlN（44 组 DFT）与公平 14 带 MoTe₂-SOC 磁矩旋转三场景验证中，揭示了临界锚定锁定相变（$\gamma_c \approx 0.1$）及孤立流形下 $\gamma = \infty$ 解析恒等式：在强纠缠 AlN 上将 3D 热微扰下游 ML 端到端能带 RMS 由 **5953 meV** 降至 **2.58 meV**（$\gamma = \infty$，0 迭代）/ **7.20 meV**（$\gamma = 1.0$，0.96 s，提速 36×），避免 `PostPerK` 的展宽爆炸（$\Omega_{\max}=15.6 \to 7.8$）。需要注意：5953 meV 是最弱的独立 Wannier 基线；更简单的逐 k 极分解基线 `PostPerK` 在 AlN 上 ML 能带 RMS 为 **1.745 meV**，优于 CRAC 的 2.58 / 7.20 meV，WS₂ 上两者相同（21.13 meV，CRAC $\gamma=1$ 为 24.32 meV）；CRAC 的优势在于免迭代速度与规范平滑性，而非能带精度与顺序延续法的闭合回路和乐累积（6.93–18.01 eV $\to < 10^{-12}$ eV）；在 MoTe₂-SOC 自旋旋转上测地线 $SU(2)$ 协变输运将布洛赫球回路和乐压至 $3.6\times 10^{-7}$–$<10^{-12}$ eV。完整方法、评测表与图表见 [continuous-gauge-crac](experiments/final-validation/continuous-gauge-crac/README.md)。

### 安装与使用

需要 Julia 1.10 和 Python（numpy、scipy、h5py、matplotlib）；安装 Julia 依赖：

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

AO 输入目录需有 `hamiltonians_pred.h5`、`overlaps.h5`、`lat.dat`、`rlat.dat`、`site_positions.dat`、`orbital_types.dat`、`element.dat`、`info.json`。物理能量单位 eV，几何 Å；DFT H 可直接作为 hamiltonians_pred，无须 DeepH 推理。固定目标元数据最简配置为 `{"target_offset":4,"target_count":14}`（offset 为 0 起始）；历史材料用存档 A/B 配置：

```bash
python autowannier.py select \
  --config experiments/final-validation/configs/ZrS2.json \
  --deeph_dir "$AW_DATA/scdm-entanglement/inputs/ZrS2" \
  --development-kpoints experiments/final-validation/configs/development-old224.json \
  --scdm_dir "$AW_DATA/replay/ZrS2-final" --workers 8
```

`select` 从 AO 输入重新准备训练谱、14 候选、开发集参考谱、筛选和确认；输出目录必须不存在。只读取显式传入的开发点，无留出评分步骤。`result.json` 记录两路径结果，`all_target/` 与 `Ef_pm2/` 指向选中模型；可接 `autowannier.py bands --deeph_dir INPUT --scdm_dir OUTPUT/all_target`。普通单配置使用 `autowannier.py run --config CONFIG --deeph_dir INPUT --scdm_dir OUTPUT`；底层开关见 [methods](methods/README.md)。

投影度容量规则：配置需提供 `target.orbitals`，或在固定目标带区间之外另给 `projection_orbitals`。`python autowannier.py predict --config CONFIG --deeph_dir INPUT --output prediction.json` 只用训练谱写最高目标带平均投影度、0.25 预测、输入摘要，不读取开发点，不运行模型优化。`select ... --capacity-policy auto` 按训练预测选择容量扫描或直接四种子确认；`--capacity-policy scan` 强制 extra=0/1/2/4/6/9 的固定 μ0 网格；`--capacity-policy none` 强制 nw=N、直接四种子，不运行筛选种子。两强制模式也记录原规则预测，便于前瞻两臂验证。预测文件、输出目录已有时拒绝覆盖；不扫描模式仍在相同端点报告目标与 Ef±2 指标，无近费米参考态时为 NA。

原版/修正基线通过显式 `baseline=original` / `baseline=fixed` 导出固定历史提交执行，算法和历史默认值不受当前默认改动影响。孤立带旧流程和当前单配置流程均保留。SMV、SMV 窗口搜索及 agent 框架已移出当前实现；旧实验用归档版本复现。

### 新材料、数据与证据

本次新材料沿用七材料流程：C2DB 非磁性二维候选按每原子总能量、ID 选结构；PBE19/无 SOC/不弛豫，OpenMX Standard 基组；12×12×1 SCF、400 Ry、300 K、NormRD<1e−8，转换到 AO H/S。最小价基由 VPS 占据壳层与 pseudo.NandL 交集定义；主族最外 ns+np，过渡金属 (n−1)d+ns，其他全满价壳排为半芯；训练网格须有全局半芯间隙。完整 DFT 参数和生成脚本归档在服务器。老材料沿用原 224 开发点（包含原路径端点）；新四材料共用另一个种子产生的 224 离网格点，不改写旧点。

[六组实验](experiments/README.md) 保存结论、关键表和配置，以及[最终验证的 18 张 PNG 结果图](experiments/final-validation/README.md#能带图与绘图代码)；PDF、NPZ 缓存和全部原件/回执/JSON/gz/模型/Excel 在服务器 `/home/public/dftcourse3/liwensheng/autowannier-data/`，各组 README 记录精确路径与版本。新 1000 留出点已在全部选择冻结后打开一次；本次整理与复现只用开发集，不重复开封。

[历史结论与更正](docs/findings.md) · [测试](docs/testing.md) · [指标定义](docs/archive/route-a/evaluation.md) · [基线](baselines/README.md)

本次整理验收：MoS2 从 AO 输入完整重跑14候选与四种子确认；配置/失败状态、两项选择及最终种子均相同，三项开发误差逐值一致。Julia233+物理回归12断言、Python52项全部通过，详见 [验收记录](experiments/reproduction/README.md)。

#### NbSe2 SCF 收敛修复登记（模型优化前）

首次正常退出但末次 NormRD=1.7145e−8，原始失败及输出完整保留。仅允许再做一次相同结构、基组和其他参数的 SCF，停止阈值由 `scf.criterion=1e−8` 收紧为 `1e−10`；验收线仍为末次 NormRD<1e−8。该修复属于已授权的六材料 H/S 生成工作，先前的额外确认请求撤回；未改变投影度规则、开发判据或留出协议。新输入独立存放于 `retries/NbSe2-criterion-1e10/`，若再次不合格照实报失败；若合格，训练预测须另行提交后才优化该材料。
