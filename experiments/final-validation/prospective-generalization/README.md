# 跨化学家族普适性前瞻检验预登记（2026-11-30）

## 实验目标

在**完全冻结代码、全局规则与超参数**的前提下，使用未参与历史 26 材料开发与调参的独立非 SOC、非磁性二维新材料检验 AutoWannier（L6 vs L7-Full）的跨化学家族普适性，一次性记录精度、失败率、严格收敛率、门控触发率与耗时。

## 冻结基线与源码

- **源码快照**：`f015cbcd9a3bcd9c3cacd27db5fbd9ea7dc12a3c`（`dev-lws`，对应远端 `research/dev-lws @ 995f8d1`）
- **数据根路径（w003）**：`/home/public/dftcourse3/liwensheng/autowannier-data/prospective-generalization-20261130/`
- **目标带定义**：全部采用自动最小价基 `{"target": {"auto": true}}`，不做人工按材料微调。
- **双臂冻结配置**（均走真实生产入口 `autowannier.py select --capacity-policy final`，`24×24×1` 细网格 / `16×16×1` 粗网格，0.25 投影度阈值，`EXTRAS_FINAL = (0, 1, 2, 4, 6)`，5 候选池）：
  - **L6**：无 `subspace_opt_*`
  - **L7-Full**：完全沿用 `thesis-7layer-ablation/preregistration-freeze.json` 的单一全局超参数（`joint_manifold`, `cg`, `lambda=100.0`, `prox=0.5`, `outer_pad_eV=25.0`, `require_extra_capacity=true`, `min_omega_i_per_wann=0.6`, `freeze_targets_when_extra=true`, `iters=6000`, `seconds=1800.0`, `post_mlwf=true`, `post_mlwf_iters=5000`, `post_mlwf_seconds=600.0`）

## 18 材料固定登记名单

结构来源与历史前瞻批次保持一致：`/home/public1/databkp/taohg/data/C2DB/poscardata.zip`（`SHA256: a73ff6e356f9e242...`），按化学计量比一致、非磁性、`pbc=(T,T,F)`、每原子能量最低（ID 破平）自动选取，不弛豫、不手工构造、不替补。

- **C2DB 归档命中、进入 OpenMX DFT（13 种）**：`graphene`、`phosphorene`、`C3N`、`Ti2CO2`、`Nb2CO2`、`ZnO`、`MgOH2`（Mg(OH)₂）、`TiO2`、`MgCl2`、`ZrNCl`、`ZnPS3`、`Sb2S3`、`GeS`
- **C2DB 归档无结构、如实记入分母（5 种）**：`h-SiC`、`TiSi2N4`、`Cu2Si`、`Ti2B2`、`AB-bilayer-graphene`

## DFT 与留出防泄露协议

- **DFT**：OpenMX 3.9，GGA-PBE，Standard 基组（含硬赝势 `Zn_PBE19H`），无 SOC，非自旋极化，`12×12×1` k 网格，`400 Ry`，`300 K`，`scf.criterion = 1e-8`，无错误驱动参数重试。
- **开发点**：`development224.json`（`seed=2026113003`），验证与 `16×16×1` 和 `24×24×1` 网格 0 重合。
- **独立留出点**：`seed=202611301003`（1000 点），仅在全部 L6/L7 端点与文件哈希冻结至 `freeze.json` 后生成并一次性评分，不回流改规则或重选端点。
