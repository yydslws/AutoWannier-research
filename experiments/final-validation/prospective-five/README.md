# 五材料阈值前瞻检验

名单：BP、SiC、AlN（六角单层）、InTe、TiS2。协议先于新计算提交；严格沿用顶层 README 登记与 prospective-six 协议。训练预测须单独提交后再运行两臂；冻结全部端点和开发判定后才生成新留出点。状态：协议提交39b4002；BP/AlN/InTe/TiS2已完成DFT并通过NormRD<1e−8，训练预测已完成，提交后运行MLWF。SiC在登记的C2DB包中缺失，已请求结构来源；等待期间不冻结本轮、不生成留出点。

数据根：`/home/public/dftcourse3/liwensheng/autowannier-data/projectability-prospective-five-20261124/`。

## 训练预测（提交后才允许模型优化）

|材料|最高目标带平均投影度|预测|目标offset/count|
|---|---:|---|---|
|BP|0.119488453|scan|0 / 8|
|AlN|0.099157823|scan|0 / 8|
|InTe|0.126284031|scan|20 / 16|
|TiS2|0.859909681|none|4 / 13|

SiC等待结构来源，不用其他材料替补。四材料SCF均通过原验收线；未读取开发误差或留出数据生成以上预测。

四材料两臂计算已于预测提交 `3234509` 后启动，作业2013822–2013825；依赖报告作业在两臂结束后将开发结果写入数据根 `DEVELOPMENT.md` 和 `development-progress.json`，不生成留出点。SiC结构来源仍待补充，留出阶段有显式阻断标记。
