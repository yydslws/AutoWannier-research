# reproduction

原版论文数字复现成功。数值修正不等于一致改善插值误差；本征配对修正按正确性并入 fixed。旧表中的 fixed 多为 5c776489，不能当成 78fe95f 的重新验证。

## 数据与版本

整理前代码/全部实验：`d1f420cec860695725e81717293f5c94f9e3bce0`。原件（含原始 JSON、gz、回执、运行脚本、原 README、表格/Excel）完整归档：

`/home/public/dftcourse3/liwensheng/autowannier-data/dev-lws-cleanup-20261123/experiments-before/`。本组子目录：reproduction, original-vs-fixed, fixed-baseline-certification。

校验清单：`/home/public/dftcourse3/liwensheng/autowannier-data/dev-lws-cleanup-20261123/archive-manifest.json`。计算输出原始路径仍见各原 README/registration；不移动正在引用的服务器数据。

## 关键结果

### reproduction

| 体系 | 量 | 论文 / 图名 | 复现 |
|---|---|---:|---:|
| MoTe2 非 SOC | 最佳锚点 + MLWF 路径 RMS | 3.099 meV | 3.0987 meV（差 −8.5×10⁻¹¹ eV） |
| MoTe2 非 SOC | 最佳锚点 | k-index 47，(0.25, 5/6, 0) | 相同 |
| MoTe2 SOC 16² | 论文锚点 + SCDM η | 3.92 meV | 3.917687 meV |
| MoTe2 SOC 16² | 论文锚点 + MLWF η | 1.26 meV | 1.256970 meV |
| MoTe2 SOC 16² | Γ 锚点 + MLWF η | 18.2 meV | 18.201752 meV |
| MoTe2 SOC 16² | Ω（SCDM / MLWF） | 340 / 272 | 339.75 / 272.22 Å² |

| 项目 | 期望 meV | 实测 meV | 核验 |
|---|---:|---:|---|
| 非 SOC 路径 RMS | 3.0987 | 3.098659214480 | 打印精度一致；锚点 47，(0.25, 5/6, 0) |
| SOC 论文锚点 SCDM η | 3.917687 | 3.917686924232 | 打印精度一致 |
| SOC 论文锚点 MLWF η | 1.256970 | 1.256970114669 | 打印精度一致 |
| SOC Γ 锚点 MLWF η | 约 18.2，不要求逐位一致 | 18.199993438270 | 通过；未达到梯度收敛 |

完整结论、限制和后续更正：服务器原件 `reproduction/README.md`。

### original-vs-fixed

| | 论文 η | 严格 RMS / max | Ω (Å²) | 收敛 |
|---|---:|---:|---:|---|
| 原版，原设置 | 1.257 | 0.898 / 7.22 | 272.2 | 否（g = 0.0102） |
| 原版，严格 | 2.741 | 1.550 / 14.18 | 272.6 | 否（g = 0.0046） |
| 修正版，原设置 | 0.153 | 0.113 / 1.58 | 28.2 | 否（g = 4.5e-4） |
| **修正版，严格** | **0.149** | **0.110 / 1.49** | **26.5** | **是（g = 9.5e-6）** |

| 配置 | 实测 RMS / max（meV） | 梯度无穷范数 | 核验 |
|---|---:|---:|---|
| soc16-paper-strict | 0.109751278 / 1.489627515 | 9.34888e-6 | 打印为 0.110 / 1.49，梯度收敛 |
| soc12-paper-strict | 0.616033453 / 4.999063243 | 9.21614e-6 | 打印为 0.616，梯度收敛 |
| nonsoc | 路径 RMS 1.282785386 | — | 打印为 1.283 |

完整结论、限制和后续更正：服务器原件 `original-vs-fixed/README.md`。

### fixed-baseline-certification

| 检查 | 结果 |
|---|---|
| 13 组回归（H/S/U 三个输出数据集） | 13/13 逐位相同，没有出现警告例外 |
| hBN 九候选初值最大 ‖U†U − I‖F | 修前最大约 1e44 → 修后 4.85e-12 |
| hBN 初始 Ω | 修前有 5 个负值 → 修后全部非负（80.3–111.8 Å²） |

| 组 | 实际步数（两层相同） | H/S/U 逐位相同 | Ω fixed → 候选 | 梯度 fixed → 候选 | Ef ± 2 RMS meV fixed → 候选 | 全目标 RMS meV fixed → 候选 | 列变 / 推荐锚点变 |
|---|---:|---|---:|---:|---:|---:|---|
| B1-16-gamma-scdm | 0 | 否/否/否 | 80.549219 → 80.549219 | 0.13203751 → 0.14735952 | 10.237834 → 10.237834 | 14.808326 → 14.808326 | 否/否 |
| B1-16-gamma-mlwf | 500 | 否/否/否 | 59.255086 → 57.479919 | 718.64784 → 3.5531193 | 5.7519259 → 5.8359956 | 13.223659 → 13.592707 | 否/否 |
| B1-16-best-scdm | 0 | 否/否/否 | 47.298999 → 47.298999 | 0.080584199 → 0.080584199 | 40.29173 → 40.29173 | 26.761664 → 26.761664 | 否/否 |
| B1-16-best-mlwf | 500 | 否/否/否 | 39.645008 → 39.308923 | 1.6977571 → 9265.9872 | 8.8222643 → 10.413327 | 6.2138671 → 7.1438723 | 否/否 |
| B1-12-gamma-scdm | 0 | 否/否/否 | 72.733393 → 72.733393 | 0.2844281 → 0.2844281 | 13.388241 → 13.388241 | 18.761298 → 18.761298 | 否/否 |
| B1-12-gamma-mlwf | 500 | 否/否/否 | 59.406535 → 59.42068 | 1808.7003 → 119.36015 | 15.388786 → 14.946305 | 16.603368 → 16.463885 | 否/否 |
| B1-12-best-scdm | 0 | 否/否/否 | 41.188256 → 41.188256 | 0.13728071 → 0.13728071 | 10.360746 → 10.360746 | 7.4282146 → 7.4282146 | 否/否 |
| B1-12-best-mlwf | 500 | 否/否/否 | 26.088687 → 26.088687 | 4.217591e-05 → 4.2913717e-05 | 0.83679034 → 0.83679018 | 0.55171954 → 0.55171947 | 否/否 |
| ablation-MoTe2 | 190 | 否/否/否 | 12.891523 → 12.891523 | 9.859247e-06 → 9.8661747e-06 | 1.000456 → 1.000456 | 0.70735384 → 0.70735376 | 否/否 |
| ablation-MoTe2-SOC | 1155 | 否/否/否 | 46.998998 → 47.006488 | 2.6947284 → 1644.1632 | 10.654655 → 10.522058 | 8.7856577 → 8.7644846 | 否/是 |
| ablation-SnS2 | 269 | 否/否/否 | 10.150086 → 10.150086 | 9.8272988e-06 → 9.8257497e-06 | 0.43467873 → 0.43467871 | 0.47001313 → 0.4700131 | 否/是 |
| ablation-WSe2 | 358 | 否/否/否 | 10.123321 → 10.123321 | 8.7252167e-06 → 8.7217052e-06 | 1.4795729 → 1.479573 | 0.8412672 → 0.84126728 | 否/否 |
| ablation-InSe | 338 | 否/否/否 | 9.7556212 → 9.7556212 | 9.2764896e-06 → 9.2724122e-06 | 0.73868535 → 0.73868534 | 0.43759085 → 0.43759084 | 否/是 |

完整结论、限制和后续更正：服务器原件 `fixed-baseline-certification/README.md`。

## 怎么重跑

历史协议的脚本已归档，不用新默认值覆盖历史配置。导出整理前快照（包含原目录及脚本），按其原 README 的登记预算/输入与环境运行：

```bash
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
mkdir -p "$AW_DATA/replay/d1f420c"
git archive d1f420c | tar -x -C "$AW_DATA/replay/d1f420c"
```

留存的单模型配置放在本目录 `configs/`；用其显式历史字段和对应版本运行 `autowannier.py run --config CONFIG --deeph_dir INPUT --scdm_dir NEW_OUTPUT`。固定基线须显式写 `baseline=original/fixed`；更早 fixed 表须导出对应提交。已开封留出结果仅从归档表读，不重新开封或据此调整任何配置。

`configs/*-registered.json` 是从原登记中提取、去重的配置列表（`ids` 保留原登记键），不含原始结果/回执。历史复现先按所选条目的 `config` 导出单个 JSON，再用所登记版本运行；其运行种子和预算以原协议为准，不拿当前默认值覆盖历史。

## 当前正式入口从头验收（MoS2）

本次用允许的任一材料 MoS2 完整验收。由原始 AO H/S 重新对角化训练谱、生成全部14候选、224开发点参考、600秒筛选、配置冻结、全新四种子3600秒确认。两指标同选 `grid-extra0-mu1`，共享四次确认，4/4梯度收敛；均按最小 Ω 选择种子2026112212。

|核对项|结果|
|---|---|
|14候选配置/有效配置哈希|全部与原登记一致|
|14候选成功/构造失败状态|全部一致（8有效、6失败；失败不补跑）|
|两指标配置与最终种子|全部一致|
|全目标开发 RMS|0.038187492561180196 meV，差0|
|Ef±2开发 RMS|0.03482158976806813 meV，差0|
|其余开发 RMS|0.03945849179680695 meV，差0|

开发复现与留出性能是不同数字；以上只比较原 development 回执，不再打开/评分任何留出点。逐项比较见 MoS2-development-reproduction.csv，四种子见 MoS2-four-seeds.csv。核对器事先使用1e−6 meV容差，本次实际差均为0；相同候选与种子不是通过改阈值获得。

```bash
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
python autowannier.py select \
  --config experiments/final-validation/configs/MoS2.json \
  --deeph_dir "$AW_DATA/frozen-scdm-extension-20261119/incoming/MoS2" \
  --development-kpoints experiments/final-validation/configs/development-old224.json \
  --scdm_dir "$AW_DATA/replay/MoS2-final" --workers 8
python tools/compare_reproduction.py \
  "$AW_DATA/replay/MoS2-final/result.json" \
  "$AW_DATA/final-validation-20261123/complete/MoS2.json" \
  "$AW_DATA/replay/MoS2-comparison.csv"
```

本轮完整输出/配置/输入和求解代码哈希/逐种子回执：`/home/public/dftcourse3/liwensheng/autowannier-data/dev-lws-cleanup-20261123/MoS2-reproduction/`。日志在同级 MoS2-reproduction.log。原 ZrS2 只完成部分筛选后主动停止，以 MoS2 作为完整验收；ZrS2-reproduction/STOPPED.json 如实记录，未记为通过。

### 测试

Julia单元233断言、物理回归12断言；Python structured26、CLI17、release评价器9项，全部通过。CLI包含真实bands插值验证：SCDM正交模型缺省单位度量可直接导出能带；模型多出的容量带不混入固定目标误差。另通过主Julia入口加载、绘图工具help、仓库六目录/相对链接/无原始实验输出检查与git diff --check。

完整测试日志与 test-summary.json 放服务器 `$AW_DATA/dev-lws-cleanup-20261123/`，不入仓库。退役SMV专用测试保留在服务器源归档，不算当前通过数。

## ZrS2 完整开发集复现（2026-11-24）

从 AO 输入重新运行 14 候选筛选及两条路径各四个独立种子的确认，预算仍为 600/3600 s，只使用 old224 开发点。候选配置哈希/失败状态、两条路径所选配置/种子/收敛状态和全部六项开发误差均与 final-validation 一致，六项差值全部为 0（检查容差 1e−6 meV）。此前 11-23 中途停止的 ZrS2 尝试不计入本次结果。

|路径|候选|种子|全目标 RMS (meV)|Ef±2 RMS (meV)|
|---|---|---:|---:|---:|
|all_target|grid-extra9-mu1|2026112314|1.3569434213717606|0.7273241225780446|
|Ef_pm2|grid-extra9-mu0|2026112212|1.3565527774929949|0.7853229168333511|

逐项对照见 [CSV](ZrS2-development-reproduction.csv)。完整配置、模型、回执、日志和比较结果在服务器 `$AW_DATA/development-ablation-20261124/ZrS2-reproduction/` 及同级 `ZrS2-reproduction.csv`。收尾比较脚本曾因相对路径在快照目录失效退出；修正为绝对路径后仅重跑比较并通过，未重算模型，原退出日志及 `ZrS2-reproduction-comparison-retry.json` 均保留。

配置改为 `target`、`reference`、`expanded`，兼容旧 offset/count、A/B；删去退役阶段及固定 native 流程不生效的字段。训练数据上逐个核对 16 材料的 224 个候选：所有有效配置、候选顺序及容量失败状态与原登记相同。证据在同级 `checks/config-equivalence-final.json`。
