# 结论与更正（时间顺序）

> 本页保存早期研究结论。最新范围以[进展](STATUS.md)和[版本表](version-map.md)为准。

这里只记录有证据的结论及其适用范围。整理前完整实验和原文已归档在
`/home/public/dftcourse3/liwensheng/autowannier-data/dev-lws-cleanup-20261123/experiments-before/`；
代码快照为 `d1f420c`，逐文件 SHA256 见同目录上级的 archive-manifest.json。
六组 README 保留关键表，旧目录映射在 experiments/reproduction/directory-map.csv。

|日期|发现/当时结论|更正、限制与当前处理|证据组|
|---|---|---|---|
|11-05～11-10|早期 rounds/pilots 多次报告自动流程“通过”|口径/目标带数曾改变；auto-target 第二轮是在改判据后通过，不作为冻结验证结论。AO irreps 在材料协变性门停止，无材料结果|reproduction，旧 docs/inventory.md|
|11-11～11-12|初始 Ω/短跑 Ω 在同体系候选上有很高 AUC|独立难例确认 Ω20 仅救回 2/7；不能当通用选列准则|capacity-selection/column-selection|
|11-13|原作者论文数字复现；五处修正改善某些固定锚点结果|复现口径包含论文路径，不能混同离网格误差；SOC 锚点必须明确。旧 fixed 表多为本征配对修正前版本|reproduction|
|11-13|Gram 奇异导致 hBN 初值不酉/负 Ω|SVD 极分解修复数值正确性；13 组不触发场景逐位相同。hBN 科学成功未因此普遍解决|reproduction/fixed-baseline-certification|
|11-13|成功 WF 应大多为非原子中心|成功 hBN 仅 1/9 非原子中心，低于登记 80%；该假说被否定|capacity-selection/center-diagnosis|
|11-14|多初值在 MoTe2-SOC 上曾出现 10.06→5.41 meV|正式入口复核不能复现收益；关闭函数停止后 Ω 更低、近 Ef 误差却从 5.75 升到 11.53。旧 multi_start 不是最终四种子规则|capacity-selection/multistart|
|11-14～11-18|SMV 搜窗在五材料显著降低近 Ef 误差；三优化器旧目标均 18/30 收敛|局部/条件证据，不代表全目标、SOC 或新目标普适。粗网格优胜者不可靠，后移除粗网格搜索；本次再移除全部 SMV 及其窗口搜索代码|disentanglement、log-spread|
|11-18|本征配对修正按正确性并入 fixed=78fe95f|旧 Arpack S 正交化会置换本征向量而不配对能量；13 组 H/S/U 都改变，误差并非一致改善。旧固定表不伪装为新版复算|reproduction|
|11-19|直接加权 SCDM 可构造纠缠子空间；SCDM→SMV 改善部分近 Ef 误差|ZrS2 远 Ef 误差未保住，不能宣布整带更好；转向非迭代冻结补全。冻结仍不保证离网格精度|disentanglement|
|11-19|ZrS2 冻结补全后的 Q′X 近秩退化|原加权选列本身并未相同程度退化；需区分初始列、补空间与最终对齐。精确 PAO 二阶矩与离散 Ω 也不是同一量|disentanglement/frozen-scdm-extension|
|11-20|A/B 自动规则、+6 容量、壳层移除、锚点与多初始化探索|容量/池/窗口相互作用；不同 nw 不能直接按未归一化 Ω 排质量。锚点 Gram 分数不是误差保证|capacity-selection|
|11-20～11-22|agent E 的某些 E/B 数值门槛通过|提示词包含已知赢家配方与既往开发结果，先验不对等；改称“有配方提示时可复现低误差”，撤回自主判断/从零发现归因。fair/scratch/结构化对照保留，单搜索轨迹不支持搜索层统计显著性|agent|
|11-21|standard/log 的两网格、五材料、120 终点配对正式比较|旧 formal 留出已用过，仅本轮冻结复核；不是首次新盲集。log 未保证所有候选/种子改善，也不能据该表证明整套最终方法收益来自 log|log-spread|
|11-22|无标签 +6/Ω 门槛尝试推广到七新材料；后补充结构化 G/J 对照|未形成普适可靠无标签容量判据；结构化补充发生在留出披露后且复用点，不能称独立确认。最终改用开发集选容量/参数|capacity-selection、agent|
|11-23|五个选中 log 配置：native 3600 s 全部 3/3 收敛|native600 与 LBFGS600 并非都能收敛；LBFGS 对 hBN 坏局部解有改善，但不能宣称稳定全面优于 native。预算和目标变化后不沿用旧 18/30 的普适表述|log-spread/convergence-seeds|
|11-23|八种子检验最小 Ω 与最小开发误差|hBN 最小 Ω 的 dev RMS 7.8812，开发 oracle 6.6046；SnS2 2.0422 vs 1.7758。Ω 并不总能分开好坏解。四种子 Ω 选择是后续明示操作规则，不是相关性被证实|log-spread|
|11-23|GaSe 原/新 A 冻结对齐秩不足|冻结数未超过 nw，失败位于 Q′X；用完整 SVD 任意补齐零奇异方向幺正。两窗各 3/3 可构造，新窗 dev 均值约 13.189，原窗约 58.993；不是全部梯度收敛。其他11材料33配对在相同步数下逐元素不变|capacity-selection/frozen-alignment-repair|
|11-23|预登记 16 材料、14 候选、600 s 筛选与 3600 s 确认/对照，最终新1000点一次评分|全目标14/16改善，主路径15/16收敛，InSe保留未收敛端点；MoTe2/MoS2小幅变差。旧12材料有开发历史，新4单独报告；只能归因于整个冻结流程|final-validation|
|本次整理|默认改 log、冻结下界 L−0.1、秩不足对齐补全打开；正式 select 入口|历史 original/fixed 仍显式导出固定提交；实验原件服务器归档。MoS2 从头复现只用开发集，不重开最终留出点|reproduction、final-validation|

历史结果中的“默认”“关闭”等文字描述的是当时设置，不覆盖当前代码默认。
历史 SMV/agent 代码的删除不否定已观测的条件数值，也不保留其未经证明的普适/归因主张。
