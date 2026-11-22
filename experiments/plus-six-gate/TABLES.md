# 无标签 +6 判据验证

[已有五材料比值与逐种子表](EXISTING.md) · [Excel](existing-ratios.xlsx) · [JSON](existing-ratios.json)

[预登记规则](README.md) · [新材料数据清点](DATA-INVENTORY.md)

固定七材料已按用户澄清后的统一 DFT 设置和 VPS 最小价基规则完成；原五材料结果不回改。

[七材料全部表格](TABLES-SEVEN.md) · [Excel](seven-results.xlsx) · [JSON](seven-results.json) · [运行与一次性评分记录](SEVEN-PROVENANCE.md)

七种SCF均收敛，七种均通过排芯边界检查（hBN无排芯边界）。42次A/B任务产生36个有效终点，其中14个达到梯度1e-6；GaSe的A三次规范对齐秩不足，hBN的B三次冻结约束/正交性检查失败。未修补或补跑。全部终点审计和Ω选择先冻结、提交后，才一次性开启1000留出点评分。材料级误差比较、可用性回退和判据不可用分别记录。
