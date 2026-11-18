# Meta-agent 实验

预登记见 SUMMARY.md。正式材料为 ZrS2 / GaS；MoTe2 只做工程流程检查。

当前已实现：规则/随机策略接口、输入复制和身份/结构校验、初始化哈希、
完整盲测延后开关、收敛先导（40→120→300秒）。正式搜索调度、材料候选表、
共同目标可变维数评价与预算账本尚未完成，不能把当前代码称为完整元优化流程。

先加载本机 `$AW_JULIA`、`$AW_PYTHON`、`$AW_DATA`。输入准备示例：

```bash
$AW_PYTHON experiments/meta-agent/prepare.py ZrS2 --source "$AW_DATA/meta-agent/incoming/ZrS2"
$AW_PYTHON experiments/meta-agent/prepare.py GaS --source "$AW_DATA/meta-agent/incoming/GaS"
```

在 PBS 分配节点内执行（先将代码冻结为 git archive 快照，保持 Project/Manifest）：

```bash
$AW_PYTHON experiments/meta-agent/pilot.py ZrS2
$AW_PYTHON experiments/meta-agent/pilot.py GaS
```

先导的 summary.json 写 `$AW_DATA/meta-agent/pilot/<材料>/`；两材料统一使用两者
所需的较长 MLWF 时间。默认配置和固定随机六候选优胜配置各三种初始化。
MoTe2 命令为 `pilot.py MoTe2 --smoke`，不参与正式材料的限时或成功判断。
程序拒绝覆盖已有先导回执；失败也保留。需要续跑时应增加显式恢复审核，
不要删除失败或换种子后当原运行。

`window_search_defer_test=true` 让候选调参阶段不生成、加载或评价留出点；
未开启时保持既有窗口搜索行为。规则 agent 输入仅允许开发诊断。
`test_deferred_search.jl` 用不可读取的盲测参数验证该隔离路径。
所有科学成功判据保持 SUMMARY.md 不变；README 中进度不代表性能结论。

本轮将自动同步暂设为 fetch-only，避免运行中改动源码；原定时任务仍刷新远端引用。
