# 六材料前瞻验证

完整协议在顶层 [README](../../../README.md#新六材料前瞻验证登记2026-11-24) 中先登记。材料固定为 WS2、PtS2、ZrTe2、NbSe2、InS、六角单层 GaN。训练数据预测先提交，再运行两臂开发实验；所有选择冻结后才打开新生成留出点。

登记阶段尚无新材料预测或评分。后续结构来源、训练预测、开发判定、留出结果及 CLI 复核将在此记录。服务器原件：`/home/public/dftcourse3/liwensheng/autowannier-data/projectability-prospective-six-20261124/`。

## 训练预测（模型优化前提交）

|材料|最高目标带平均投影度|预测|
|---|---:|---|
|WS2|0.7157261552491895|none|
|PtS2|0.738650853420843|none|
|ZrTe2|0.5633442209596959|none|
|NbSe2|NA|unavailable_SCF_acceptance_failed|
|InS|0.21107460601540595|scan|
|GaN|0.1470555054841672|scan|

NbSe2 首次 OpenMX 正常结束，但末次 NormRD=1.7145e−8，未达到预登记 <1e−8 验收线，未转换为可用模型输入。原失败记录保留；其余五材料预测先提交，后做两臂实验。是否允许明确修订后收紧 SCF 阈值重跑一次仍待用户决定，不影响已登记五材料预测。

CLI：`predict` 只读取训练输入；`select --capacity-policy auto` 自动分支，`scan/none` 强制两臂，默认 `legacy` 保留旧流程。CLI 26项与评分3项测试通过。
