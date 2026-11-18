# Meta-agent 实验

预登记见 SUMMARY.md。正式材料为 ZrS2 / GaS；MoTe2 只做工程流程检查。

当前已实现：规则/随机策略接口、输入复制和身份/结构校验、初始化哈希、
固定共同目标评价（拒绝隐式删带/错位）、完整盲测延后开关、收敛先导（40→120→300秒）。正式搜索调度、材料候选表、
预算账本尚未完成，不能把当前代码称为完整元优化流程。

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

## 初步工程结果（不作为正式材料证据）

PBS 2006534.w003，冻结实现 127d334，MoTe2 三个不同初始化，SMV/MLWF各40秒。
MLWF严格收敛1/3，梯度为8.36e-7、9.50e-6、1.07e-5；SMV严格收敛0/3，
残差约7.25e-7..7.52e-7。初始化SHA256互异。仅为工程烟雾检查，未开盲测，
未据此选择正式预算。完整回执在 `$AW_DATA/meta-agent/pilot/MoTe2/summary.json`。
Julia现有单元测试、参考方法回归通过；新增规则/共同目标Python测试6项及
延迟盲测Julia测试7项通过。

数据中转：在Mac终端从w003取回 `copy-inputs-from-mac.sh`，然后在Mac运行它。
脚本使用本机papp-gpu-bz/cmt别名，源端只读；八个输入传输前后及目标端SHA256
必须一致，已有文件拒绝覆盖，任何失败停止。源目录不存在时先核实路径，
不要擅自改用data-locations.json中的另一份ZrS2。
