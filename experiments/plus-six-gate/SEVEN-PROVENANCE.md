# 七材料运行记录

运行根目录：`/home/public/dftcourse3/liwensheng/autowannier-data/plus-six-gate-seven-20261122`。全部使用同一材料同一份 DFT H/S 对照 A/B；没有复用旧五材料的 DFT 输入，也不要求旧生成流程一致。

规则、最小价基定义、旧五材料计数核对、七个结构ID和完整原始输入先在 `729ffed` 登记并同步两仓库，再启动七个 SCF。此前最初的信息缺项审计保留为历史记录，本轮用户澄清已解除其停止条件。第一次生成登记因部分 ASE 记录省略默认全零 `initial_magmoms` 字段而中止，草稿目录保留为同根 `-registration-draft`，没有启动计算；修正为接受 ASE 默认全零后重新完整登记，不改变任何候选/结构排序规则。

DFT任务 `2012831–2012837.w003`，各单MPI/4 OpenMP，七种均正常完成并达到SCF阈值，无参数重试。集群拒绝4核资源请求，未启动计算；改用队列允许的24核/48GB节点分配，实际OpenMX线程数仍为4，物理设置不变。`seven-dft-submission.json`为材料到任务ID映射；`seven-dft-results.json`记录迭代次数、末次残差、原始输出和八文件输入SHA256。

统一Standard基组来自所存 `openmx-standard-source.html`（手册表1/2），不从元素页面的benchmark基组反推。`seven-material-dft-registration.json`保存全部候选ID、源能量排序、原胞、平移后的坐标、真空、基组/赝势与SHA256。源C2DB文件和实际OpenMX输入、SCF stdout归档于 `seven-dft-inputs.tar.gz`；完整scfout和OpenMX详细输出保留在运行根 `dft/<材料>/raw/`，不把大文件入库。

转换为 DeepH 新格式后再 downgrade 回旧格式，保留其原子/实球谐顺序变换；原样复制 DFT H 到仓库要求的 `hamiltonians_pred.h5` 文件名，不使用机器学习预测。`seven-source.json`保存OpenMX二进制、转换源码和运行封装哈希。转换器Git HEAD直接从可读ref文件解析，不能据此宣称他人工作区干净，故另存实际工作文件哈希。

半芯全局间隙、256训练点S正定与H/S厄米性、逐壳层 Löwdin 投影、训练L/U/W、删列池、冻结上限下调轨迹和42份配置保存在 `seven-model-registration.json`；在构造前提交为 `3a8460e`。所有材料均通过半芯检查（hBN无排芯边界）。Python读原始H/S与Julia稀疏缓存的三个固定训练点全谱另作核对，最大差异6.49e-11 eV；见 `verify-cache.jl` 和 `seven-cache-validation.json`。

求解器为 `729ffed` 的Git源码归档 `code/`，求解器文件未改。沿用 `spread-form-formal/solve.jl` 和独立 `log-objective.jl` 封装，执行集成log优化并核对独立目标/梯度；每次存初始Q、终点U、AO规范、H(k)、完整冻结/选列审计。42次配置固定为七材料×A/B×3种子，六个独立单线程进程同节点运行，任务 `2012838–2012844.w003`；2700秒外层/PBS50分钟，内部600秒，不续跑，不补种子，不修构造秩不足。

全部终点都存在后，`seven-analysis.py freeze`先核验输入/缓存/运行封装哈希、固定子空间、冻结态、正交性、同组跨种子锚点与选列一致性，以及模型的256训练点傅里叶回代，再只用log Ω写入 `selection-before-scoring.json`，其中明确 `holdout_reference_read=false`。将该选择文件入库提交后，`score`才读取已登记的1000留出点/参考谱；评分目录存在就拒绝重开。训练间隙、结构选择、配置与gate均不使用留出误差。

复现顺序（先 `source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh`）：`new-materials.py preregister` → 提交规则和输入 → `submit-dft` → 等七份DFT结果 → 建立登记提交的求解器归档 `code/` → `prepare-models` → 核验缓存 → 提交配置 → `submit-models` → 等全部42份结果 → `seven-analysis.py freeze` → 提交选择 → `score` → `report`。脚本拒绝覆盖现有登记/缓存/运行/评分；另一次复现应设置新的 `AW_DATA` 根目录，不能覆盖本次数据。生成登记使用入库手册快照，不依赖临时下载文件。

报告只读一次性评分产物；`TABLES-SEVEN.md`和`seven-results.json`可重复格式化，不重新打开评分。材料平均误差只在三个有效种子齐全时给出；A失败则gate不可用，B失败回退A只记可用性回退。逐种子gate为辅助记录，不改变材料级三种子均值规则。所有七材料及失败情况均保留。

本轮已完成。42份结果中36份有效，14份达到log梯度1e-6，22份在600秒预算结束时未达到该阈值（逐次实际墙钟和停止原因见表）。GaSe/A三个种子均在冻结规范对齐时秩不足；hBN/B三个种子均在冻结约束/正交性检查失败；均原样保留，没有重试。36个有效终点的近零项计数均为0。

全部终点核验、输入哈希和训练回代通过后，选择文件以 `8105925` 提交并同步两仓库，之后才执行一次 `score`。原始评分保留在运行根 `holdout-evaluation/results.json`；`opened.json`记录预先冻结选择的SHA256，`complete.json`记录原始评分SHA256及终点文件未变。对应文件入库为 `seven-opened.json`、`seven-complete.json`，原始逐行评分另保留为 `seven-holdout-scoring-results.json`。格式化版JSON只增加可用一组的描述性平均Ω（即使另一组失败也展示），不改已冻结选择和任何误差数值。

`seven-endpoint-audits.json.gz`保留各有效终点初始/最终逐WF最小链接、近零位置、standard/log Ω和梯度，附原report SHA256。完整选列候选审计、U/W_AO/H(k)及优化日志保留在运行根。Excel分为gate、逐终点、逐带和DFT页；所有数字由同一原始评分格式化，没有第二次参考谱计算。
