# 复现与冻结清单

运行目录 `/home/public/dftcourse3/liwensheng/autowannier-data/spread-form-formal-20261121`。`source.json`记录正式求解器归档提交及SHA256。实现和预登记规则先提交为fd5e884；2bb3f42仅将实验独立梯度与集成梯度的核对改为绝对/相对容差，以容纳standard近零处的大梯度，未修改求解器、参数或收敛阈值。运行使用fd5e884源码归档及2bb3f42实验封装。

初始12网格60次运行由20个PBS任务2011969–2011988执行，每组同材料/A或B/形式的3种子；完整任务映射见submission.json。运行器只做训练构造、优化和审计，不计算开发或留出误差。外层2700秒，PBS50分钟。原始日志、完整构造报告、初始Q与模型U/W_AO/H_k保留在runs/<组>/<种子>/。

在source原环境 `/home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh` 后，Julia使用`$AW_JULIA --project=<运行目录>/code solve.jl <registration的键>`，或用Python `launch.py` 提交；拒绝覆盖。脚本以自身目录定位，复现时把入库脚本、registration与source.json放回运行目录，按source提交导出code目录；原输入路径和哈希已登记。

两网格120次全部完成后Python `evaluate.py` 先核对120配置与终点、配对Q/锚点/列、输入哈希、固定子空间与冻结态、对应网格傅里叶回代，写入opened.json后才读原formal1000点并算参考谱。评价目录formal-evaluation存在即拒绝再次评分。report.py只读已完成评分做格式化，可重建Markdown/JSON/Excel而不再计算盲测误差。opened.json保存冻结的每个文件哈希及预检查，complete.json记录原始formal-scoring-results.json评分结果哈希。

endpoint-audits.json.gz保留逐WF初始与终点最小值、所有近零位置及两种Ω/梯度；省略体积较大的构造候选/全网格Gram/冻结矩阵，完整report.json仍在源目录且已哈希。results.json与formal-12.xlsx / formal-16.xlsx含新旧形式逐种子三项/逐带指标及配对差。构造失败保留错误和阶段，无终点指标。validation.json汇总成功数、检查与训练回代上界。

求解器修改验证：完整Julia release测试（含新有限差分、近单位模等价、两后端log小模型）、Python structured 24项、归档物理解回归12项。日志及SHA256见tests.json；测试使用合成/已有回归数据，没有使用本轮formal评分。

16网格追加规则先提交为6f6ca69，配置完全沿用auto-rule16网格；此时未打开本轮formal评分。submission.json列出全部40组，初始12登记保留registration-12-initial.json，两网格均先冻结再统一评分。表格与Excel分网格，不混合统计。

本轮两个网格一次统一评分已完成：原始120行评分保存在formal-scoring-results.json，results.json为不改变数值的汇总版本；格式化可重复执行，不重开评分。config-pairing-check.json核对120配置除了spread_form均与对应网格auto-rule配置一致。默认standard与修改前2c659e4实现的40组逐位Ω/梯度一致核对见standard-unchanged.json；check-standard-unchanged.jl及旧函数副本支持复现。
