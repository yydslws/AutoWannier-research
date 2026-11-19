# 当前运行协议：v2（2026-11-19用户授权）

SUMMARY 的v2变更记录优先于下方历史进度。旧先导及其依赖全部取消，保留原目录。
搜索候选只做SMV（40秒），所有组最终候选才做MLWF（每初始化600秒，三次）；
每组每搜索种子预算固定3600单核秒，不随MLWF限时增长。候选可能因预算提前耗尽。
`campaign.py schedule` 现只提交验证→六个正式作业→冻结/开盲，不再提交逐级先导。
最终配置在MLWF之前写入 `winner-selection.json`，不按定位结果重新挑选。
收敛、MLWF前后误差分开报告；SMV初始子空间是确定性的，三个种子扰动的是MLWF。
新输出根目录使用 `AW_META_ROOT=$AW_DATA/meta-agent/campaign-smv-only-20261119`。

---

# Meta-agent 实验

预登记见 SUMMARY.md。正式材料为 ZrS2 / GaS；MoTe2 只做工程流程检查。

当前已实现：规则/随机策略接口、输入复制和身份/结构校验、初始化哈希、
固定共同目标评价（拒绝隐式删带/错位）、完整盲测延后开关、收敛先导（40→120→300秒）。正式搜索调度、材料候选表、
预算账本和最终冻结/评分入口；尚无正式性能结论。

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

自动同步已恢复为每10分钟 fetch + 干净工作区的快进更新；远端实验分支不存在时跳过，
不回退 main。所有计算引用 git archive 快照。

2026-11-19 正式起点已按用户决定冻结在 SUMMARY 的提交 `a745f11`，数值核心为
main `ec84e54` 的 midpoint。新输出目录为
`$AW_DATA/meta-agent/campaign-main-midpoint-20261119`，通过 `AW_META_ROOT` 指定。
`campaign.py schedule --env-file /path/to/env.sh --submit` 在冻结快照内提交有限 PBS
依赖链：两材料先导 → 补齐并锁定统一限时 → 六个材料/搜索种子作业（各依次 A/B/C/D）
→ 全部优胜配置冻结后开盲评分。每步失败即停止其后续依赖，不自动重试或补种子。
作业号与日志在输出目录 `pipeline/`；不启动常驻监控。
首轮启动检查的测试曾继承 `AW_META_ROOT`，只产生了伪求解器测试文件；
已隔离测试目录并将这些文件移到审计目录，未进行科学求解，冻结判据不变。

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

## 正式评分与候选表（实现中）

`window_search_objective=common_target_rms` 使用固定共同目标 RMS，要求显式提供
`registered_model_offset`、`common_target_offset/count` 和 `near_guard_meV`。
原 `eta2` 选择不变。不能只改目标标签：评分路径必须实际使用共同目标切片。
`window_search_max_seconds` 限制启动新候选；外层作业还须实施总预算硬限时。

`catalog.py` 只读取开发点的 Lowdin 投影，按同元素、角动量、径向的完整壳层
生成附加/等维替换动作。包含半芯态的动作必须补足完整壳层，使每条原排除带的
开发集平均投影覆盖达到90%，并满足固定目标索引的维数要求；登记偏移为0。
这是候选生成规则，不是放宽成功判据。谱带次序始终固定，不做误差最小匹配。
候选表在正式搜索前提交；投影覆盖排序可能偏向大模型，因此仍须报告等维结果。

`search.py` 正式调度草案：A/B用24候选；C/D用3轮、每轮8候选的DE，
各轮重建种群（4成员），轮间只用开发诊断选择下个离散动作。C和D共享候选表和预算。
三个优胜初始化不再选优。账本记录失败/不可行候选、动作理由、开发诊断及总墙钟；
预留三个初始化的求解与启动成本，外层子进程限制总剩余预算。该调度仍需端到端验证，
尚未产生正式性能结果。

两个材料先导都必须在统一最终限时下完成6次复核，`select_cap.py` 才允许冻结限时。
如果材料先独立停止于较低限时，显式使用 `pilot.py 材料 --resume --minimum-cap 120`
（或300）补齐；恢复只复用配置完全相同的原回执，不覆盖、不重试失败、不重抽窗口。

`finalize.py freeze` 在两个材料、四组、三个搜索种子的所有初始化结果（含失败）
齐全后，冻结模型/配置/输入的SHA256；这个阶段不读盲测点。
`finalize.py evaluate` 先复核冻结清单，再记录首次开盲，评价200个新点，输出完整重复、
每带与能区误差、失败率、配对改善及两种近费米保护检查。失败模型记无穷损失
（JSON以null表示），不删、不补跑、不重选。两条命令都拒绝覆盖已有阶段回执。

已观察到 ZrS2 默认40秒试跑出现近零重叠、很大的MLWF梯度及负展宽。
这属于原有 midpoint 重叠/MLWF 路径上的诊断，不能因进程退出0而称收敛；
目前不改变算法，也未据此启动正式比较。先导继续完成预登记的限时检查。
