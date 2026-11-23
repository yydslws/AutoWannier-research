# 最终检验运行中

方案先于任何新输入/点生成或运行提交：a6b0359；运行脚本归档：f31a653。

新4材料 SCF、转换及16材料训练谱/目标检查全部通过。每材料14候选已登记，
筛选/两项选择/确认/对照正在 PBS 执行。最终性能只来自3600秒预算端点。
此状态文件不含新留出误差。新坐标只由 sealed/ 下的独立文件保存，
本目录仅保存其 SHA256 和随机种子，求解/开发选择代码不读取坐标。

- 数据根目录：`/home/public/dftcourse3/liwensheng/autowannier-data/final-validation-20261123`
- 作业依赖及ID：submission.json；全部输入、候选和开发哈希：registration.json。
- 新输入、SCF收据：new-material-dft-registration.json、new-material-dft-results.json及输入压缩包。
- 留出开封要求：freeze.py 审计所有16材料与模型哈希，score.py 独占创建开封收据。
- 所有端点完成并成功一次性评分后，report.py 生成 RESULTS.md、summary.json、results.xlsx；
  有上限的 publisher 只发布已完成结果，不重跑科学步骤或重开留出。
- 缺失回执/审计不通过会阻止开封；固定名单中的已登记科学失败保留为失败行。

请以最终 complete.json / RESULTS.md 为完成标记；本文件仅记录启动状态。
