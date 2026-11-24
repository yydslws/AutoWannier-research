# AutoWannier

从 OpenMX/DeepH 的 AO Hamiltonian 与 overlap 构造 Wannier 模型。当前推荐方法是加权 Löwdin SCDM、冻结态补全与固定子空间 log-spread MLWF；用开发集选择容量和窗口，再用四个独立初始化中最小 Ω 的端点输出模型。当前最终流程支持非 SOC 二维材料。

## 方法

16×16×1、midpoint 重叠、erfc 权重、optimal 锚点。默认 `spread_form=log`，冻结下界为目标训练谱最小值 L−0.1 eV，上界 Ef+2 eV；`scdm_frozen_allow_rank_deficient_alignment=true`。Q′X 秩不足时用完整 SVD 极分解补齐幺正规范，保持冻结完成子空间；原选列秩、冻结容量和约束检查仍须通过。显式 `scdm_frozen_bounds`（相对物理 Ef）或 `scdm_frozen_halfwidth` 覆盖默认窗；`spread_form=standard`、对齐开关 false 可复现旧选择。

固定 14 个候选：new-A、B、extra∈{0,1,2,4,6,9}×μ∈{U−0.1W,U+0.05W}（网格候选 σ=0.2W）。L/U 是固定目标训练谱全局边界，W=U−L。A 保留原池与 μ/σ，仅改冻结窗；B/网格以 L−0.1 为下界，上界从 Ef+3.6 每次降 0.2 eV 至冻结数不超过 nw。新材料 A 为 nw=N、全 AO 池、μ=U、σ=0.1W；B 为 nw=N+6，按完整元素/l/径向壳层移除排芯权重占比严格>0.5 的列。已登记材料的 A/B 原参数完整保留在配置中。

14 候选各用单种子 2026111921、native 600 s；独立按 224 开发点的全目标 RMS、参考 Ef±2 RMS 各选一次配置，同分取候选顺序较早者。每个选中配置全新运行种子 2026112211/12/13、2026112314，各 native 3600 s，取有效有限端点中 Ω_log 最小者；同分按种子顺序，不按收敛或误差预筛。相同配置的两路径可共享确认。失败不补候选或种子；Ef±2 无参考项记 NA；Ω 不跨配置混排。阈值 g∞≤1e−6、f_tol=0、最多 10000000 步、无重启；三个约束误差均<1e−8。

## 开发登记：按最高目标带投影度决定是否扫描容量

2026-11-24 登记以下规则：**最高目标能带的全 BZ 平均投影度 < 0.25 → 扫描 `num_wann`；否则 `num_wann = 目标能带数 N`，不扫描。** 恰好等于 0.25 时走不扫描分支。判据只使用已有 16×16×1 训练网格，不使用开发集 RMS 或留出集评分作分支判断。

投影度沿用本轮 Löwdin 定义：`p_n(k) = sum_{a∈I} |[S(k)^(1/2) C_n(k)]_a|²`；对每个 k 按能量排序，取目标区间最高一条 `n=N` 的 256 点等权均值。I 为本轮规定的投影轨道：MoS2/MoTe2/MoSe2/WSe2/ZrS2/ZrSe2/HfS2/HfSe2/PtSe2 用金属 d＋配体 s,p；GaS/GaSe/GaTe/InSe/SnS2/SnSe2/hBN 沿用 s+p。具体壳层及 AO 索引保存在训练投影记录中。

两分支均固定 `scdm_mu=U−0.1W`、`scdm_sigma=0.2W`，冻结窗口规则、log MLWF 和四种子取最小 Ω 保持本轮设置；扫描分支仅扫描容量。CLI 用 `select --capacity-policy auto` 自动分支；上文历史 14 候选流程由默认 `--capacity-policy legacy` 保留。

本规则在补齐 MoS2/MoTe2 各两条缺失训练投影之前登记（提交 `becac3f`），阈值未随补齐结果调整。仅对这两个材料已有训练 H/S 各做 256 个两带本征求解后，覆盖已达 213/213 条目标带、141/141 条对照带。**141 条对照带的逐带平均投影度全部 >0.25，最低为 SnS2 第 12 条目标带的 0.324031；五个损失较大主族材料最高目标带的均值均 <0.25，最大为 InSe 的 0.202116。** 因此本组训练数据对应 GaS/GaSe/GaTe/InSe/hBN 扫描容量，其余 11 材料不扫描。未新增 k 点，未运行 DFT、SCDM、MLWF 或参数扫描；本次仅核验判据，未执行新的分支实验。

完整逐带数据、补齐检查与分支判定见 [投影度规则核验](experiments/final-validation/projectability-rule/README.md)。服务器原始记录：`/home/public/dftcourse3/liwensheng/autowannier-data/no-scan-dev-20261124/projectability-training/`。判据只针对最高目标带；最高两三条带整体与对照组存在投影度重叠。

## 新六材料前瞻验证登记（2026-11-24）

在任何新材料计算前登记：WS2、PtS2、ZrTe2、NbSe2、InS、GaN（六角单层）。从既有 C2DB 结构库选非磁性六角候选，按每原子能量、结构 ID 排序选首个；保留结构、不弛豫，真空沿用至少 20 Å，OpenMX PBE19/Standard 基组、无 SOC/非自旋极化、12×12×1 SCF、400 Ry、300 K、NormRD<1e−8，转换 AO H/S。无合格结构或 SCF 不收敛如实记失败，不按模型误差换结构。

目标：四个过渡金属材料用金属 d＋配体 s,p，InS/GaN 用 s+p，训练 Löwdin 权重确定连续目标带块；所有材料 μ=U−0.1W、σ=0.2W。冻结窗沿用网格流程的 L−0.1 eV 下界与容量可行上界，log MLWF、四种子最小 Ω 规则不变。

先只用 16×16×1 训练数据计算最高目标带平均 Löwdin 投影度，按严格 `<0.25` 预测“扫描”，否则预测“不扫描”；**六材料预测和输入/代码摘要须提交后才运行开发筛选与确认**。固定两臂：不扫描 nw=N；容量扫描 extra∈{0,1,2,4,6,9}，不扫描 μ/σ。扫描候选各原单种子 600 s，224 个新开发点按目标 RMS 与 Ef±2 RMS 分别选配置，每个配置四新种子各最多 3600 s，仅取最小有限 Ω；不扫描直接对固定配置做同样四种子确认。相同配置的确认可共享。

判定预先固定在**开发集目标 RMS**：预测“不扫描”时，E_no≤1.5 E_scan **或** E_no−E_scan<0.5 meV 算对；预测“扫描”时，仅 E_no>1.5 E_scan 算对。E_scan 指按开发集目标 RMS 选配置、四种子最小 Ω 后的端点误差；不从确认种子中按误差挑端点。失败、无效比较记无法判定，Ef±2 无态记 NA。

全部材料的配置/种子/模型与开发集判定冻结后，才打开本轮新生成的 1000 个独立留出点，一次性报告两臂目标 RMS 和 Ef±2 RMS；留出误差不调阈值、不选结构、不选模型。目标 RMS 用各臂目标指标配置；另列按 Ef±2 选配置的近费米路径以保持可核对。CLI 将提供训练投影度驱动的自动容量分支，以及显式两臂验证模式；默认历史流程保留。完整登记与预测见 `experiments/final-validation/prospective-six/`，运行原件存服务器 `autowannier-data/projectability-prospective-six-20261124/`。

六材料已完成：开发集预登记判据 **6/6 命中**；WS2/PtS2/ZrTe2/NbSe2 预测不扫且扫描均选额外0条，InS/GaN 预测扫描且均选额外2条。所有12个主路径所选端点收敛。冻结306个文件的哈希后生成1000个独立新留出点一次评分；InS 目标RMS不扫8.497010、扫描1.574927 meV，GaN 不扫174.507576、扫描5.121767 meV。完整两臂目标/Ef±2留出表、训练预测、失败候选与冻结凭证见 [六材料前瞻验证报告](experiments/final-validation/prospective-six/README.md)。NbSe2 一次预登记收敛修复及原失败记录同时保留，补充预测先于该材料优化提交。

## 新五材料阈值前瞻登记（2026-11-24）

固定名单：**BP、SiC、AlN（六角单层）、InTe、TiS2**。沿用 prospective-six 的结构选择、DFT、训练预测、两臂开发比较及冻结后一次留出评分流程；主族 s+p，Ti d＋配体 s,p（均第一径向壳层）。名单与协议先提交，再生成训练输入；仅用 16×16×1 训练数据计算最高目标带平均 Löwdin 投影度，严格 <0.25 预测扫描，否则不扫描，预测与输入摘要提交后才允许 MLWF。固定 μ=U−0.1W、σ=0.2W；不扫描 nw=N，扫描 extra=0/1/2/4/6/9；600 s 筛选、四种子各 3600 s 确认并取最小有限 Ω。开发点224个，目标及 Ef±2 各选配置；配置相同时可共享确认。

判对错只看开发目标 RMS：预测不扫用 E_no≤1.5E_scan 或 E_no−E_scan<0.5 meV；预测扫描用 E_no>1.5E_scan。失败记无法判定，不因结果换材料/结构或修改阈值。全部两臂端点和开发判定冻结后，才生成1000个独立新留出点一次评分。原件目录 `autowannier-data/projectability-prospective-five-20261124/`；详见 [本轮协议](experiments/final-validation/prospective-five/README.md)。

HfS2/HfSe2 与 ZrS2/ZrSe2 的底部/半芯诊断独立使用既有训练与开发数据，首先不运行新 MLWF；只有诊断支持半芯接近机制后才在开发集试验避开半芯的冻结下限及纳入 Hf 4f 两种修法，不使用本轮新留出点调参。

Hf/Zr 只读诊断已完成：[逐带与半芯报告](experiments/final-validation/hf-semicore-diagnosis/README.md)。Hf两材料新增误差集中在最高两带，最底三带正新增贡献均为0；半芯/目标间隙约18 eV，Hf 4f在当前赝势芯中。因此不触发以半芯贴近为条件的开发修法。

2026-11-25 名单修订：原 C2DB 包按 `CSi` 和 `SiC` 均检索不到结构，按用户要求删除SiC，不自行构造。有效前瞻名单为BP、AlN、InTe、TiS2；开发判据4/4命中；冻结237个文件后已完成1000个新留出点一次评分，8个主路径端点全部收敛。目标RMS不扫→扫描（meV）：BP 28.402920→16.759055、AlN 107.699122→9.264001、InTe 7.593956→1.962443、TiS2 0.089047→0.089047。见[四材料完整结果](experiments/final-validation/prospective-five/README.md)及[名单修订记录](experiments/final-validation/prospective-five/SiC-removal.json)。

## 最高两目标带的缺失成分与最小投影阈值（训练诊断，2026-11-25）

已用既有训练AO Löwdin缓存分解16材料最高两带的全部轨道权重，列出所选投影之外的主要元素/径向壳层；[完整报告与32带逐壳层表](experiments/final-validation/top-band-missing-components/README.md)。Hf顶部两带缺失主要为配体d、第二径向Hf d及f极化；Zr也存在第二径向d缺失，不能仅据成分作因果判断。

若仅要求将原扫描组GaS/GaSe/GaTe/InSe/hBN再加入HfS2、其他分组不变，则“最高目标带256训练点最小投影度 < t”存在区间 **0.087999234641 < t ≤ 0.152104375528**，例如t=0.1；两端分别由HfS2、SnS2限制。这里是训练集事后可分性检验，不是独立准确率，也未替换已登记的均值0.25前瞻规则。

## 第三批前瞻登记（2026-11-25）

名单先登记：**HfTe2、TiSe2、TaS2、PtTe2**。流程同前两批；两条规则都在优化前提交训练预测：规则1最高目标带平均Löwdin投影度<0.25扫描；规则2最高目标带256点最小投影度<0.1扫描。相等时不扫。相同两臂、相同开发判据分别评判两规则；全部端点及判定冻结后才生成1000个新留出点一次评分。完整设置见[第三批预登记](experiments/final-validation/prospective-third/README.md)。

Hf插值开发检验另行固定HfS2、HfSe2、ZrS2的现有13带不扫描配置，仅将训练网格由16×16改为20×20、24×24；从既有AO H(R)/S(R)生成，不重跑DFT，不扫描容量，不读取留出。μ/σ、投影池、冻结窗和目标区间沿用16网格数值；每网格四种子各3600s取最小有限Ω，16网格复用已有四种子端点，统一使用每材料原224开发点。同时报告有限网格log展宽及H_W(R)随距离衰减。

## Hf/Zr 网格插值开发检验结果（2026-11-25）

只改变训练网格，H(R)/S(R)、13带不扫描配置及原224开发点固定，不重跑DFT、不读取留出。16/20/24网格开发目标RMS（meV）：HfS2 **5.351341→3.072142→1.778655**，HfSe2 **2.853820→1.563223→0.825780**，ZrS2 **0.207670→0.073674→0.032083**。9个选定端点全部收敛，共同离网格子集保持同样趋势。训练误差远小于开发误差，支持有限网格插值不足是重要来源；Hf具有更大的平面内展宽及更强的远距H_W(R)尾部。见[完整表、逐WF展宽与距离衰减图](experiments/final-validation/hf-mesh-development/README.md)。

## 第三批前瞻结果（2026-11-25）

两条规则的四材料训练预测均为“不扫描”，先提交ab1a131再优化；开发判据分别4/4命中，8个主路径端点全部收敛。冻结202个文件后生成1000个独立新留出点一次评分。留出目标RMS不扫→扫描（meV）：HfTe2 **2.665436→1.739927**、TiSe2 **0.046522→0.046522**、TaS2 **0.196633→0.196633**、PtTe2 **0.123313→0.123313**。HfTe2留出比值约1.532>1.5，开发命中不代表留出也满足该比例；留出未重新判定或调参。两规则本批预测相同，不能区分其优劣。完整训练预测、开发判定、同端点目标/Ef±2评分与第二近费米路径见[第三批完整报告](experiments/final-validation/prospective-third/README.md)。

## 16 材料最终检验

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

## 安装与使用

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

## 新材料、数据与证据

本次新材料沿用七材料流程：C2DB 非磁性二维候选按每原子总能量、ID 选结构；PBE19/无 SOC/不弛豫，OpenMX Standard 基组；12×12×1 SCF、400 Ry、300 K、NormRD<1e−8，转换到 AO H/S。最小价基由 VPS 占据壳层与 pseudo.NandL 交集定义；主族最外 ns+np，过渡金属 (n−1)d+ns，其他全满价壳排为半芯；训练网格须有全局半芯间隙。完整 DFT 参数和生成脚本归档在服务器。老材料沿用原 224 开发点（包含原路径端点）；新四材料共用另一个种子产生的 224 离网格点，不改写旧点。

[六组实验](experiments/README.md) 保存结论、关键表和配置，以及[最终验证的 18 张 PNG 结果图](experiments/final-validation/README.md#能带图与绘图代码)；PDF、NPZ 缓存和全部原件/回执/JSON/gz/模型/Excel 在服务器 `/home/public/dftcourse3/liwensheng/autowannier-data/`，各组 README 记录精确路径与版本。新 1000 留出点已在全部选择冻结后打开一次；本次整理与复现只用开发集，不重复开封。

[历史结论与更正](docs/findings.md) · [测试](docs/testing.md) · [指标定义](docs/evaluation.md) · [基线](baselines/README.md)

本次整理验收：MoS2 从 AO 输入完整重跑14候选与四种子确认；配置/失败状态、两项选择及最终种子均相同，三项开发误差逐值一致。Julia233+物理回归12断言、Python52项全部通过，详见 [验收记录](experiments/reproduction/README.md)。

### NbSe2 SCF 收敛修复登记（模型优化前）

首次正常退出但末次 NormRD=1.7145e−8，原始失败及输出完整保留。仅允许再做一次相同结构、基组和其他参数的 SCF，停止阈值由 `scf.criterion=1e−8` 收紧为 `1e−10`；验收线仍为末次 NormRD<1e−8。该修复属于已授权的六材料 H/S 生成工作，先前的额外确认请求撤回；未改变投影度规则、开发判据或留出协议。新输入独立存放于 `retries/NbSe2-criterion-1e10/`，若再次不合格照实报失败；若合格，训练预测须另行提交后才优化该材料。
