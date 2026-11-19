# 初轮开发集结果与主动停止（2026-11-19）

仓库RJ-Xue/AutoWannier，dev-lws。干净移植起点ec84e54；计算快照bc60e90。
meta-agent作业及数据保留在旧AW_DATA目录，代码未合入本分支。

测试：Python structured22项、CLI11项及release评价器9项通过；新增SCDM16项
（含单位权重与旧gen_initial_guess_U逐元素完全相同）与公开入口/MLWF子空间保持5项
通过。原Julia单元、物理回归12项和参考方法回归4项通过。完整日志在
`$AW_DATA/scdm-entanglement/validation-v3.log`，退出0。
初次公开入口测试的fixture用了稠密S，已改为接口要求的sparse，未改生产算法。

权重公式核对Damle&Lin arXiv:1703.06958v2式(19)/(23)及QE
pw2wannier90.f90的scdm_occupation。默认PAO系数、全网格maximin选锚，
Lowdin-AO与Gamma另作对照；SCDM没有冻结窗。当前材料比较都不做MLWF。

以下是224个**开发点**误差，尚未完成SMV对照，不是留出点结果或最终性能结论。
每组固定6候选：mu=Ef+[0,2,4]，sigma=[1,3]eV。

|材料|核/表示/锚点|全目标RMS meV|Ef±2eV RMS meV|
|---|---|---:|---:|
|ZrS2|erfc / PAO / optimal|98.559|0.410|
|ZrS2|erfc / Lowdin / optimal|78.056|0.314|
|ZrS2|erfc / Lowdin / Gamma|46.207|0.474|
|ZrS2|gaussian / PAO / optimal|3784.131|2643.237|
|MoTe2|erfc / PAO / optimal|1.563|1.646|
|MoTe2|erfc / Lowdin / optimal|1.402|1.492|
|MoTe2|gaussian / PAO / optimal|617.379|627.625|

每材料48候选都已落盘；ZrS2有24项秩不足失败，MoTe2有12项，均保留，
不以SVD虚构零空间列、不补参数或补跑。该窄网格不能代表Gaussian方法本身无效。

## 为什么停下

Gaussian ZrS2约3.8eV大误差触发用户“结果明显不对就停下”要求。
2006702/2006703已取消，SMV只产生部分现场，不作为完整比较；未提交最终评分，
新holdout未打开。不依开发结果更改原网格后假装同一对照。

对已存在Gamma点AO波函数做S度量投影核验：Gaussian PAO优胜配置mu=Ef、sigma=3，
目标最低两条约-18.789/-17.468eV的投影覆盖均约0，却选入更高的态；
模型能谱从约-10.064eV开始。近Ef态覆盖接近1也不能修复固定目标序号比较：
丢失低带后，整个有序目标映射发生错位。没有通过逐点重匹配/删带隐藏这个失败。
erfc PAO保住前13条目标态，但第14条约0.706eV态在Gamma覆盖约1.1e-6，
模型对应态为0.884eV；远离Ef误差仍然存在，不能说SCDM自动解决全部问题。
MoTe2 Gaussian的最低目标带Gamma覆盖约0.981，模型-9.535eV对AO-9.776eV；
离网格进一步恶化。现有证据首先指向当前mu/sigma范围不适合宽目标能区，
未发现公式/正交性错误，但未作跨参数范围的充分排除。

无冻结窗影响：ZrS2 erfc PAO最差近Ef训练态覆盖0.999999758，训练近Ef RMS
0.000139meV；MoTe2覆盖0.999072，训练近Ef RMS0.480meV。均不是数学上精确保留，
不能用小训练误差代替离网格精度。诊断含min/mean/not-exact比例。

全部输出：`$AW_DATA/scdm-entanglement/`，原始选参在runs/<材料>/scdm-selection.json；
Gamma投影诊断abnormal-gaussian-diagnosis.json；停止回执stopped-before-holdout.json。
下一步需用户确认是否按全部目标带能区重新固定mu/sigma范围，再完整跑相同对照；
不能在本轮结果上悄悄扩大范围并开原留出集。

## v2重跑登记（用户已批准，计算前）

用户同意按全部目标能区固定新mu/sigma范围，先补SMV开发集对照，再完整重跑。
具体公式、训练能区与候选数已写PLAN v2：mu围绕全目标最高能量U，sigma按全目标
带宽W取0.05/0.10/0.20；只从训练AO能量计算，不从误差反馈调范围。
本轮宽价带+低导带目标只跑erfc，ZrS2 Gaussian记不适用，绝不为其专门放宽；
MoTe2也未定义窄d带子任务，所以不纳入Gaussian。旧结果原样保留。
输出改为 `$AW_DATA/scdm-entanglement-v2`；开发224点与未打开的留出200点不变。

### v2：先完成的SMV开发集对照

运行冻结提交7ba2185，输出scdm-entanglement-v2；SMV默认+random6三种子均完成。
均无MLWF，开发点与v1相同；本表不含留出集结果。

|材料|SMV配置|全目标RMS meV|Ef±2eV RMS meV|
|---|---|---:|---:|
|ZrS2|default|22158.186|760.954|
|ZrS2|random6 seed1901|229.244|38.102|
|ZrS2|random6 seed1902|413.713|0.546|
|ZrS2|random6 seed1903|150.490|2.041|
|MoTe2|default|518.429|138.565|
|MoTe2|random6 seed1901|1.670|1.992|
|MoTe2|random6 seed1902|1.670|1.992|
|MoTe2|random6 seed1903|1.670|1.992|

ZrS2默认巨大误差经过核验：正确offset4、冻结约束误差6.75e-15；训练全目标
RMS也达21966.97meV，Gamma模型高态约27.99eV对目标最高0.706eV。
这是默认SMV选入劣质高能自由子空间，并非离网格评价器错误；SMV残差9.93e-8
严格收敛也不能保证目标带精度。不以这个失效default作为证明SCDM优越的主要参照。
随机选窗采用原训练eta2而非开发全目标目标，误差权衡按原规则保留。
2026-11-19 SMV退出0后才提交SCDM重跑2006715/2006716；未开留出。
