# final-validation

16 材料最终冻结方案：新 1000 留出点只在所有选择冻结后打开一次。旧 12 个材料已有开发历史；新 4 个 MoSe2/HfSe2/GaTe/PtSe2 单独报告。全目标 RMS 14/16 改善，等权均值 93.48187→2.478711 meV（均值主要受 hBN 影响），新 4 材料全部改善，25.84446→1.760297 meV。主路径 15/16 收敛，InSe 为有限未收敛端点。只说明整套流程收益，不能拆归因。

## 数据与版本

整理前代码/全部实验：`d1f420cec860695725e81717293f5c94f9e3bce0`。原件（含原始 JSON、gz、回执、运行脚本、原 README、表格/Excel）完整归档：

`/home/public/dftcourse3/liwensheng/autowannier-data/dev-lws-cleanup-20261123/experiments-before/`。本组子目录：final-validation-20261123。

校验清单：`/home/public/dftcourse3/liwensheng/autowannier-data/dev-lws-cleanup-20261123/archive-manifest.json`。计算输出原始路径仍见各原 README/registration；不移动正在引用的服务器数据。

## 关键结果

### final-validation-20261123

|材料|组|方法|候选/种子|全目标 RMS|Ef±2 RMS|其余 RMS|收敛|失败|
|---|---|---|---|---:|---:|---:|---|---|
|ZrS2|原12|最终主指标|grid-extra9-mu1/2026112314|1.213688|0.6344924|1.319837|True|False|
|ZrS2|原12|最终Ef±2指标|grid-extra9-mu0/2026112212|1.288234|0.6631403|1.402138|True|False|
|ZrS2|原12|start-A-standard|三种子均值|101.3186|17.06295|113.0057|0/3|0|
|ZrS2|原12|direct-SCDM-standard|三种子均值|132.2304|14.13209|147.741|3/3|0|
|MoTe2|原12|最终主指标|grid-extra0-mu1/2026112314|0.3543856|0.2769237|0.3992256|True|False|
|MoTe2|原12|最终Ef±2指标|grid-extra0-mu0/2026112211|0.3543996|0.2769418|0.3992379|True|False|
|MoTe2|原12|start-A-standard|三种子均值|0.3534198|0.2762844|0.3980822|3/3|0|
|MoTe2|原12|direct-SCDM-standard|三种子均值|0.4628469|0.324814|0.5379179|3/3|0|
|MoS2|原12|最终主指标|grid-extra0-mu1/2026112212|0.03819325|0.03232862|0.04035715|True|False|
|MoS2|原12|最终Ef±2指标|grid-extra0-mu1/2026112212|0.03819325|0.03232862|0.04035715|True|False|
|MoS2|原12|start-A-standard|三种子均值|0.03817835|0.03240356|0.04031252|3/3|0|
|MoS2|原12|direct-SCDM-standard|三种子均值|0.03820601|0.03250961|0.04031442|3/3|0|
|SnSe2|原12|最终主指标|grid-extra0-mu0/2026112314|0.1721573|0.04880852|0.2016063|True|False|
|SnSe2|原12|最终Ef±2指标|new-A/2026112211|0.1722767|0.04845407|0.2017838|True|False|
|SnSe2|原12|start-A-standard|三种子均值|0.1722996|0.04803604|0.2018517|3/3|0|
|SnSe2|原12|direct-SCDM-standard|三种子均值|0.3712332|0.09231837|0.4359206|3/3|0|
|GaS|原12|最终主指标|grid-extra2-mu0/2026112314|3.827712|1.949717|3.957491|True|False|
|GaS|原12|最终Ef±2指标|grid-extra0-mu0/2026112213|7.252505|1.302777|7.572238|True|False|
|GaS|原12|start-A-standard|三种子均值|14.42901|4.027885|15.02996|0/3|0|
|GaS|原12|direct-SCDM-standard|三种子均值|24.07151|4.302445|25.13306|3/3|0|
|hBN|原12|最终主指标|grid-extra1-mu0/2026112212|14.34442|NA|14.34442|True|False|
|hBN|原12|最终Ef±2指标|None/None|NA|NA|NA|NA|True|
|hBN|原12|start-A-standard|三种子均值|1082.273|NA|1082.273|3/3|0|
|hBN|原12|direct-SCDM-standard|三种子均值|1082.273|NA|1082.273|3/3|0|
|HfS2|原12|最终主指标|grid-extra9-mu1/2026112314|4.38211|2.284334|4.732695|True|False|
|HfS2|原12|最终Ef±2指标|grid-extra2-mu0/2026112211|4.131389|1.596851|4.51507|True|False|
|HfS2|原12|start-A-standard|三种子均值|30.13243|5.578627|33.29141|0/3|0|
|HfS2|原12|direct-SCDM-standard|三种子均值|207.64|52.8232|228.7542|3/3|0|
|SnS2|原12|最终主指标|new-A/2026112212|1.641038|0.4216187|1.902259|True|False|
|SnS2|原12|最终Ef±2指标|grid-extra0-mu1/2026112314|1.769244|0.422168|2.053419|True|False|
|SnS2|原12|start-A-standard|三种子均值|11.64435|11.50124|11.69657|3/3|0|
|SnS2|原12|direct-SCDM-standard|三种子均值|270.0818|335.3829|241.6501|3/3|0|
|WSe2|原12|最终主指标|grid-extra0-mu1/2026112212|1.010159|0.2193043|1.141414|True|False|
|WSe2|原12|最终Ef±2指标|grid-extra0-mu0/2026112211|1.010193|0.2192819|1.141453|True|False|
|WSe2|原12|start-A-standard|三种子均值|13.26341|0.3797339|15.06553|3/3|0|
|WSe2|原12|direct-SCDM-standard|三种子均值|65.5209|72.52372|63.34207|3/3|0|
|ZrSe2|原12|最终主指标|grid-extra9-mu0/2026112314|1.047033|1.162568|1.008982|True|False|
|ZrSe2|原12|最终Ef±2指标|grid-extra1-mu0/2026112213|4.0079|0.5282698|4.571701|True|False|
|ZrSe2|原12|start-A-standard|三种子均值|47.75617|4.98032|54.51532|0/3|0|
|ZrSe2|原12|direct-SCDM-standard|三种子均值|230.5632|108.8092|256.5584|3/3|0|
|InSe|原12|最终主指标|grid-extra6-mu0/2026112314|2.127384|1.708092|2.205702|False|False|
|InSe|原12|最终Ef±2指标|grid-extra1-mu1/2026112211|2.11546|0.2387675|2.325401|True|False|
|InSe|原12|start-A-standard|三种子均值|30.58093|2.3763|33.63456|0/3|0|
|InSe|原12|direct-SCDM-standard|三种子均值|69.69748|25.14428|75.82484|3/3|0|
|GaSe|原12|最终主指标|grid-extra4-mu0/2026112212|2.459906|1.289382|2.595535|True|False|
|GaSe|原12|最终Ef±2指标|grid-extra1-mu1/2026112212|3.988527|0.9966596|4.270669|True|False|
|GaSe|原12|start-A-standard|三种子均值|60.37007|8.164814|64.8339|0/3|0|
|GaSe|原12|direct-SCDM-standard|三种子均值|147.6751|65.78798|156.6491|3/3|0|
|MoSe2|新增4|最终主指标|grid-extra6-mu1/2026112211|2.534106|1.373426|2.848794|True|False|
|MoSe2|新增4|最终Ef±2指标|B/2026112211|2.534106|1.373426|2.848794|True|False|
|MoSe2|新增4|start-A-standard|三种子均值|47.90676|3.236499|56.10998|3/3|0|
|MoSe2|新增4|direct-SCDM-standard|三种子均值|147.5955|127.3891|154.4659|3/3|0|
|HfSe2|新增4|最终主指标|grid-extra6-mu0/2026112211|1.703136|1.095434|1.826564|True|False|
|HfSe2|新增4|最终Ef±2指标|grid-extra1-mu1/2026112211|3.082468|0.7015785|3.436501|True|False|
|HfSe2|新增4|start-A-standard|三种子均值|16.11573|2.959247|18.00014|3/3|0|
|HfSe2|新增4|direct-SCDM-standard|三种子均值|124.5229|69.93231|135.001|3/3|0|
|GaTe|新增4|最终主指标|grid-extra4-mu0/2026112314|2.208823|1.099414|2.395789|True|False|
|GaTe|新增4|最终Ef±2指标|grid-extra4-mu0/2026112314|2.208823|1.099414|2.395789|True|False|
|GaTe|新增4|start-A-standard|三种子均值|37.81236|4.444844|41.95813|0/3|0|
|GaTe|新增4|direct-SCDM-standard|三种子均值|127.7816|82.96208|136.1754|3/3|0|
|PtSe2|新增4|最终主指标|grid-extra6-mu0/2026112213|0.5951222|0.5010834|0.6287205|True|False|
|PtSe2|新增4|最终Ef±2指标|new-A/2026112212|1.217657|0.4332094|1.413947|True|False|
|PtSe2|新增4|start-A-standard|三种子均值|1.542998|0.454848|1.802219|3/3|0|
|PtSe2|新增4|direct-SCDM-standard|三种子均值|48.17376|17.70749|55.86885|3/3|0|

|材料|路径|起点全目标 RMS|最终全目标 RMS|绝对降幅|百分比降幅|
|---|---|---:|---:|---:|---:|
|ZrS2|all_target|101.3186|1.213688|100.105|98.80211|
|ZrS2|Ef_pm2|101.3186|1.288234|100.0304|98.72853|
|MoTe2|all_target|0.3534198|0.3543856|-0.000965838|-0.2732835|
|MoTe2|Ef_pm2|0.3534198|0.3543996|-0.0009797802|-0.2772284|
|MoS2|all_target|0.03817835|0.03819325|-1.490652e-05|-0.03904444|
|MoS2|Ef_pm2|0.03817835|0.03819325|-1.490652e-05|-0.03904444|
|SnSe2|all_target|0.1722996|0.1721573|0.0001422982|0.08258766|
|SnSe2|Ef_pm2|0.1722996|0.1722767|2.294316e-05|0.01331585|
|GaS|all_target|14.42901|3.827712|10.6013|73.47211|
|GaS|Ef_pm2|14.42901|7.252505|7.176506|49.73665|
|hBN|all_target|1082.273|14.34442|1067.929|98.6746|
|hBN|Ef_pm2|1082.273|NA|NA|NA|
|HfS2|all_target|30.13243|4.38211|25.75032|85.45717|
|HfS2|Ef_pm2|30.13243|4.131389|26.00104|86.28923|
|SnS2|all_target|11.64435|1.641038|10.00331|85.907|
|SnS2|Ef_pm2|11.64435|1.769244|9.875106|84.80599|
|WSe2|all_target|13.26341|1.010159|12.25325|92.38387|
|WSe2|Ef_pm2|13.26341|1.010193|12.25322|92.38361|
|ZrSe2|all_target|47.75617|1.047033|46.70914|97.80754|
|ZrSe2|Ef_pm2|47.75617|4.0079|43.74827|91.60758|
|InSe|all_target|30.58093|2.127384|28.45355|93.04343|
|InSe|Ef_pm2|30.58093|2.11546|28.46547|93.08242|
|GaSe|all_target|60.37007|2.459906|57.91016|95.92529|
|GaSe|Ef_pm2|60.37007|3.988527|56.38154|93.3932|
|MoSe2|all_target|47.90676|2.534106|45.37265|94.71034|
|MoSe2|Ef_pm2|47.90676|2.534106|45.37265|94.71034|
|HfSe2|all_target|16.11573|1.703136|14.4126|89.43184|
|HfSe2|Ef_pm2|16.11573|3.082468|13.03326|80.87293|
|GaTe|all_target|37.81236|2.208823|35.60354|94.15846|
|GaTe|Ef_pm2|37.81236|2.208823|35.60354|94.15846|
|PtSe2|all_target|1.542998|0.5951222|0.9478759|61.43079|
|PtSe2|Ef_pm2|1.542998|1.217657|0.3253409|21.08498|

|组|路径|误差项|可比/材料|改善/持平/变差|起点均值|最终均值|平均降幅|平均百分比降幅|
|---|---|---|---|---|---:|---:|---:|---:|
|old12|all_target|all_RMS|12/12|10/0/2|116.0277|2.718182|113.3095|68.43695|
|old12|all_target|near_RMS|11/12|9/0/2|4.948054|0.9115972|4.036457|48.44421|
|old12|all_target|outside_RMS|12/12|10/0/2|118.6655|2.820794|115.8447|68.36933|
|old12|Ef_pm2|all_RMS|11/12|9/0/2|28.18717|2.375302|25.81187|62.7022|
|old12|Ef_pm2|near_RMS|11/12|9/0/2|4.948054|0.5750581|4.372996|58.18088|
|old12|Ef_pm2|outside_RMS|11/12|9/0/2|31.06484|2.590315|28.47453|62.49358|
|new4|all_target|all_RMS|4/4|4/0/0|25.84446|1.760297|24.08417|84.93286|
|new4|all_target|near_RMS|4/4|3/0/1|2.77386|1.017339|1.75652|46.41188|
|new4|all_target|outside_RMS|4/4|4/0/0|29.46761|1.924967|27.54265|86.04487|
|new4|Ef_pm2|all_RMS|4/4|4/0/0|25.84446|2.260764|23.5837|72.70668|
|new4|Ef_pm2|near_RMS|4/4|4/0/0|2.77386|0.9019069|1.871953|53.4698|
|new4|Ef_pm2|outside_RMS|4/4|4/0/0|29.46761|2.523758|26.94386|72.91636|
|all16|all_target|all_RMS|16/16|14/0/2|93.48187|2.478711|91.00315|72.56093|
|all16|all_target|near_RMS|15/16|12/0/3|4.368269|0.9397951|3.428474|47.90226|
|all16|all_target|outside_RMS|16/16|14/0/2|96.36605|2.596837|93.76921|72.78821|
|all16|Ef_pm2|all_RMS|15/16|13/0/2|27.56245|2.344758|25.21769|65.37006|
|all16|Ef_pm2|near_RMS|15/16|13/0/2|4.368269|0.6622178|3.706051|56.92459|
|all16|Ef_pm2|outside_RMS|15/16|13/0/2|30.63891|2.572567|28.06635|65.27299|

完整结论、限制和后续更正：服务器原件 `final-validation-20261123/RESULTS.md`。

## 怎么重跑

历史协议的脚本已归档，不用新默认值覆盖历史配置。导出整理前快照（包含原目录及脚本），按其原 README 的登记预算/输入与环境运行：

```bash
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
mkdir -p "$AW_DATA/replay/d1f420c"
git archive d1f420c | tar -x -C "$AW_DATA/replay/d1f420c"
```

留存的单模型配置放在本目录 `configs/`；用其显式历史字段和对应版本运行 `autowannier.py run --config CONFIG --deeph_dir INPUT --scdm_dir NEW_OUTPUT`。固定基线须显式写 `baseline=original/fixed`；更早 fixed 表须导出对应提交。已开封留出结果仅从归档表读，不重新开封或据此调整任何配置。

## 正式入口复现

以下从 AO 输入重新构造训练谱、生成 14 候选、筛选配置并做四种子确认，仅用开发点：

```bash
python autowannier.py select \
  --config experiments/final-validation/configs/ZrS2.json \
  --deeph_dir "$AW_DATA/scdm-entanglement/inputs/ZrS2" \
  --development-kpoints experiments/final-validation/configs/development-old224.json \
  --scdm_dir "$AW_DATA/replay/ZrS2-final" --workers 8
```

其他材料使用同名配置；原 12 材料用 development-old224.json，新 4 材料用 development-new224.json。输入路径与原始 DFT/预处理生成配置在服务器 final-validation-20261123/registration.json；原 new_materials.py 和 new-material-dft-registration.json 在上述归档。预处理和最小价基规则见顶层 README。

输出 candidates.json、choices.json、逐尝试回执和 result.json；all_target/、Ef_pm2/ 指向各自选中的模型，可接 bands/evaluate。未收敛有限端点参与 Ω 选择，失败不补候选、不换种子。

最终原始结果/模型/日志：`/home/public/dftcourse3/liwensheng/autowannier-data/final-validation-20261123`；报告/Excel/回执副本在 experiments-before/final-validation-20261123。新留出已经开封，禁止再次运行历史 score.py；当前 select 入口只接收开发坐标。

`configs/*-registered.json` 是从原登记中提取、去重的配置列表（`ids` 保留原登记键），不含原始结果/回执。历史复现先按所选条目的 `config` 导出单个 JSON，再用所登记版本运行；其运行种子和预算以原协议为准，不拿当前默认值覆盖历史。

## 能带图与绘图代码

绘图代码已与正式方法整理合并在 `tools/plot_final_validation.py`。能带图是最终验证结果的一部分：18 张 PNG 保存在本目录 `figures/` 并在下方直接展示；PDF 与 NPZ 缓存继续只放服务器。

仓库 PNG 与服务器绘图输出逐文件一致。当前包含全部 `nw` 条最终 Wannier 带的 16 张能带/误差图、六材料 2×3 对照、16 材料 RMS 总览的服务器原件（各 PNG/PDF）及路径统计：
`/home/public/dftcourse3/liwensheng/autowannier-data/final-validation-20261123/all-nw-crossing-plots/`。
前一版仅目标 Wannier 带的图仍保存在服务器 `dev-lws-cleanup-20261123/merged-band-plots/`。
合并前图及说明原样归档到同级 `figures-before-plot-integration/`；`plot-integration-archive.json` 记录逐文件哈希。

### 图与误差口径

- `*-bands.png/.pdf`：16 个材料，每张上方能带、下方逐目标带绝对误差。灰色细线画显示能量窗口内的全部 PAO 带（包括穿过窗口的非目标带）；目标 PAO 黑实线，最终模型前 `target_count` 条 Wannier 带用红虚线，其余 `nw - target_count` 条用浅红细虚线；按每个 k 的能量排序划分，不作轨道性或连续带身份追踪。全部 `nw` 条都绘制，显示能量范围随全部 Wannier 带扩展；灰色 PAO 也随该窗口扩展，便于检查额外带是否跟随参考谱。起点蓝点线仅在 hBN、ZrS2、ZrSe2、GaSe、MoSe2、GaTe 显示。
- `start-vs-final-2x3.png/.pdf`：上述六个材料按此顺序排成 2 行 × 3 列，每格含能带和误差面板。
- `RMS-overview.png/.pdf`：原 16 材料的留出 RMS 总览；起点是原报告的三种子均值。

去除目标带包络填充，仅保留绿色冻结窗横条及其边界、Ef 点划线。16 个输入结构均为六角晶格，路径 Γ–M–K–Γ，481 点。每张独立图标出从 1 开始的目标带索引，图下一行保留材料、模型 nw、最终端点全目标 / Ef±2 RMS（meV）。这些 RMS 是已发表 1000 点留出集指标，与下方高对称路径的逐带误差区分。hBN 的 Ef±2 无目标态，显示 N/A；InSe 保留有限未收敛端点并标注。

误差面板按每个 k 的能量排序逐目标带计算 `1000 * abs(E_W - E_PAO)`（meV），每条线对应一条目标带。最终红实线、起点蓝点线，采用相同对数纵轴；精确零和小于 1e-6 meV 的值只在显示时抬至 1e-6 meV，不修改缓存。不同材料的误差纵轴上限独立设置，单格的起点和最终共用纵轴。起点固定使用原种子 2026112211。

### RMS 总览

![16 材料留出 RMS 总览](figures/RMS-overview.png)

### 六材料起点与最终结果对比（2×3）

![hBN、ZrS2、ZrSe2、GaSe、MoSe2、GaTe 起点与最终能带及误差对比](figures/start-vs-final-2x3.png)

### 16 材料能带与误差

#### 原 12 材料

![ZrS2 能带与逐目标带绝对误差](figures/ZrS2-bands.png)

![MoTe2 能带与逐目标带绝对误差](figures/MoTe2-bands.png)

![MoS2 能带与逐目标带绝对误差](figures/MoS2-bands.png)

![SnSe2 能带与逐目标带绝对误差](figures/SnSe2-bands.png)

![GaS 能带与逐目标带绝对误差](figures/GaS-bands.png)

![hBN 能带与逐目标带绝对误差](figures/hBN-bands.png)

![HfS2 能带与逐目标带绝对误差](figures/HfS2-bands.png)

![SnS2 能带与逐目标带绝对误差](figures/SnS2-bands.png)

![WSe2 能带与逐目标带绝对误差](figures/WSe2-bands.png)

![ZrSe2 能带与逐目标带绝对误差](figures/ZrSe2-bands.png)

![InSe 能带与逐目标带绝对误差](figures/InSe-bands.png)

![GaSe 能带与逐目标带绝对误差](figures/GaSe-bands.png)

#### 新增 4 材料

![MoSe2 能带与逐目标带绝对误差](figures/MoSe2-bands.png)

![HfSe2 能带与逐目标带绝对误差](figures/HfSe2-bands.png)

![GaTe 能带与逐目标带绝对误差](figures/GaTe-bands.png)

![PtSe2 能带与逐目标带绝对误差](figures/PtSe2-bands.png)

### 近交叉区域与路径 RMS

仅统计原 Γ–M–K–Γ 路径的 481 个采样点（包含重复的首尾 Γ）；**本节 RMS 是路径指标，不是上文 1000 点留出 RMS**。全部点、全部目标带等权，按能量排序逐带匹配，`RMS = sqrt(mean((1000*(E_W-E_PAO))²))`，不使用对数显示下限。

近交叉点：同一 k 上，任意目标 PAO 带与任意非目标 PAO 带（目标索引段下方和上方均纳入）的最小能量距离 **严格 < 50 meV**。这是按能量间距定义的邻近区域，不要求精确简并，也不把目标带之间的交叉算入。去除时删除整个 k 点的全部目标带误差，保留原目标索引和模型。误差最大点固定取每材料逐点全目标 RMS 最高的 `ceil(481×10%) = 49` 个；并列时按原路径顺序取点。所有判据均基于同一路径的缓存，不重新选择模型。

16 材料共有 305/7696 个近交叉点（3.96%），每材料前 49 个最大误差点中共 43/784 个落入其中（5.48%，相对占比为 1.38 倍）。关联并不普遍：GaS、SnS2、InSe、PtSe2 的最大误差点富集较明显，SnSe2 也有一定富集；ZrS2、hBN、HfS2、ZrSe2、HfSe2、GaTe 的前 49 个最大误差点均不在近交叉区域。仅凭此统计不能作误差因果归因。

将所有材料的目标带—k 点误差项合并后，RMS **3.803014 → 3.699440 meV**；逐材料 RMS 的等权均值为 **2.569880 → 2.523179 meV**。SnS2 的变化最明显：仅去除 37/481 点（7.69%），即去除了 54.24% 的平方误差，RMS **2.100804 → 1.479199 meV**。有些材料删除后 RMS 略升，说明其近交叉点的误差低于其余点；表中如实保留。

|材料|近交叉点 / 481|最大误差点中近交叉点 / 49|富集倍数|路径全目标 RMS (meV)|去除近交叉点后 RMS (meV)|
|---|---:|---:|---:|---:|---:|
|ZrS2|56|0|0.00|1.518060|1.578784|
|MoTe2|0|0|—|0.236990|0.236990|
|MoS2|0|0|—|0.036931|0.036931|
|SnSe2|20|4|1.96|0.118139|0.117921|
|GaS|16|9|5.52|2.580008|2.496550|
|hBN|42|0|0.00|17.093988|17.006244|
|HfS2|20|0|0.00|3.341517|3.359122|
|SnS2|37|15|3.98|2.100804|1.479199|
|WSe2|0|0|—|0.913650|0.913650|
|ZrSe2|20|0|0.00|1.176914|1.193955|
|InSe|26|9|3.40|1.833554|1.767427|
|GaSe|22|1|0.45|1.699292|1.711027|
|MoSe2|0|0|—|3.219762|3.219762|
|HfSe2|9|0|0.00|2.129351|2.145381|
|GaTe|19|0|0.00|2.371738|2.373383|
|PtSe2|18|5|2.73|0.747379|0.734546|

富集倍数 = 最大误差点中的近交叉占比 / 全路径近交叉占比；无近交叉点时为“—”。机器可读汇总：[path-crossing-summary.csv](path-crossing-summary.csv)。逐点 k 坐标、最小带间距、逐点 RMS、近交叉/最大误差标记仅存服务器上述输出目录的 `path-crossing-analysis.json`。

### 缓存与核对

原始 `*-bands.npz` 和 `provenance.json` 保存在：

`/home/public/dftcourse3/liwensheng/autowannier-data/dev-lws-cleanup-20261123/figures-from-5de7882/`

原 NPZ 只含目标 PAO 带；此前已在其 `k_fractional` 原路径上补算全部 PAO 广义本征值，存入服务器：

`/home/public/dftcourse3/liwensheng/autowannier-data/final-validation-20261123/plot-pao-cache/`

此前 PAO 补算不计算 Wannier 谱。PAO 补算前检查原登记与 PAO 输入哈希；补算后将目标带与原 NPZ 逐点核对，绝对容差 1e-9 eV。[pao-checks.json](/home/public/dftcourse3/liwensheng/autowannier-data/final-validation-20261123/plot-pao-cache/pao-checks.json) 记录实际最大差值及原/补充 NPZ 哈希。[render-manifest.json](/home/public/dftcourse3/liwensheng/autowannier-data/dev-lws-cleanup-20261123/merged-band-plots/render-manifest.json) 记录绘图读取的输入哈希及输出哈希。原 NPZ 保持原样。

本次在同一 `k_fractional` 路径上从已冻结最终模型插值全部 `nw` 条 Wannier 带，不拟合、不换端点、不读取留出坐标、不重评留出集。补算前核对原登记、配置、全部端点模型文件和原缓存记录的 H 哈希，全部 16 个材料的前 `target_count` 条与原缓存逐点最大差值均为 **0 eV**（校验容差 1e-9 eV）。补充 NPZ 与 `wannier-checks.json` 只存服务器：

`/home/public/dftcourse3/liwensheng/autowannier-data/final-validation-20261123/plot-wannier-cache/`

当前绘图输入与 PNG/PDF/统计文件哈希见服务器 `all-nw-crossing-plots/render-manifest.json`。

仅用已有缓存重新画图：

```bash
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
"$AW_PYTHON" tools/plot_final_validation.py \
  --cache-dir "$AW_DATA/dev-lws-cleanup-20261123/figures-from-5de7882" \
  --pao-cache-dir "$AW_DATA/final-validation-20261123/plot-pao-cache" \
  --wannier-cache-dir "$AW_DATA/final-validation-20261123/plot-wannier-cache" \
  --output-dir "$AW_DATA/final-validation-20261123/all-nw-crossing-plots"
```

若需复现此前的 PAO 补算，在上述命令增加 `--supplement-pao "$AW_DATA/final-validation-20261123"`。若需复现全部 Wannier 带补算，在上述命令增加 `--supplement-wannier "$AW_DATA/final-validation-20261123"`。本次未使用 `--extract`，原始路径缓存保持原样。


开发集代码规范与逐项简化实验见 [development-ablation](development-ablation.md)，不重复使用留出点。

本轮 16 材料单种子开发集简化试验已完成，见 [完整表及结论](development-ablation-results.md)：冻结按 k 的两档阈值保留为选项；逐 k μ、直接模板、容量早停放弃；MoSe2 11 带重选保留。默认历史流程不变。
