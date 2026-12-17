# 版本、证据与双仓同步

2026-12-17 核对。日常集成以 [research/dev-lws](https://github.com/yydslws/AutoWannier-research/tree/dev-lws) 为准，[RJ-Xue/dev-lws](https://github.com/RJ-Xue/AutoWannier/tree/dev-lws) 跟随。两边 main 分别保留历史提交 ec84e54 和 1278e09。research 默认展示 dev-lws；RJ-Xue 默认仍为 main，使用上方链接进入开发版。实时分支头用下方命令查询。

[进展总览](STATUS.md) · [研究路线图](roadmap.md) · [工作规则](workflow.md)

| 提交 | 对应工作 | 可引用的证据 |
|---|---|---|
| 69a32c3 | P14 阶段，3D 网格上限测试 | git 历史 `2026-12-11` 快照中 `p14-overnight-69a32c3` |
| 36b8264 | 非共线磁性物性检查与离网 TRS 审计 | P15 目录名含此提交，逐算例版本待核 |
| 2712c1a | 判别实验设计 | [X1、X2、X3](experiment-index.md) 的共同分叉点 |
| c333eb7 | OpenMX 输入查找、自旋相关修正 | P15 实测范围（详录见 git 历史） |
| a5c3940 | 合并物理功能和迭代预算，含测试修正 | 合并测试记录（详录见 git 历史） |
| 9d65812 | 增加协作分工与看板 | 相对 a5c3940 仅文档 |
| a5157cc | 更新 P15 证据、限制和状态 | 双仓首次整理时的共同快照，相对 9d65812 仅三份文档 |
| 00210093 | 双仓同步工具、测试和实验索引 | 2026-12-12 复盘基线，计算路径与 a5c3940 一致 |
| a681d6a | 文档评审与定向测试记录 | 2026-12-13 `w003` 核验基线（MKL / `runtests.jl` / `structured` 26/26 / `cli` 69/69 全过） |
| integration-1213 | 合入 `feat/six-metrics-1212`、`agy/aw-next-property-framework`（含原型）、opt-in `agy/tail-objective`、`agy/data-engine`；归档 `agy/qo-proto` | 2026-12-13 集成批次（`w003` 独立 worktree 核验，保留原有运行目录未原地切换） |
| `7f6668a` | 统一离网评估工具、30 项 `results.csv`、9/9 性能基准与新版文档 | [STATUS.md](STATUS.md) · [PERFORMANCE.md](PERFORMANCE.md) · [results.csv](data/results.csv) |
| `fffbd1c` | `/tidy`：合并 5 处重复代码规则、清理 95 个过时文档/死脚本、瘦身 `AGENTS.md`、安装 `>20 KB` 提交钩子与一致性测试 | 双端 `research`/`rj` `dev-lws` 同步 |
| `66b5553` / `dd5951c` | Wave 2：`WindowBracket` 带隙惯性修复、性能 `[实测]/[外推]/[重构]` 审计与 36/36 `build_time_s` 补齐、36 体系统一叠图、拆分 `STATUS.md`/`PERFORMANCE.md` (`< 20 KB`) | [STATUS.md](STATUS.md) · [PERFORMANCE.md](PERFORMANCE.md) · [results.csv](data/results.csv) |
| `7a0c905` | 严格目标能窗 `missing_bands` 修复、`eval_offgrid` 模块化拆分（`< 20 KB`）、36 体系重评与活跃文档统一 | [STATUS.md](STATUS.md) · [results.csv](data/results.csv) |
| `4272220` | 新增万原子三维 `Si_11x11x11_VSi`（10,647 原子 `fp32-ir` 单节点闭环，`11 µeV`）并同步 37/37 活跃文档 | [STATUS.md](STATUS.md) · [PERFORMANCE.md](PERFORMANCE.md) · [results.csv](data/results.csv) |

| `3227e05` | 合并 `team/p0-p1-p2-20261217`：WP1 超胞折叠防呆（`SupercellGuard`）、WP3 `OuterBufferPolicy`（`tMoS2_2p28/2p00` 大幅提精）、WP4 进程瘦身与 FP32 可插拔后端（`Si_11³` MaxRSS `50.14→41.40 GiB`）、`Si_4³` 200 点 AO 实测与 `hBN72` 万原子空缓存 `[实测]` | [STATUS.md](STATUS.md) · [PERFORMANCE.md](PERFORMANCE.md) · [results.csv](data/results.csv) |

运行版本以作业的工作目录、提交和未提交差异为准。2026-12-13 已完成 `w003` 核验（全部旧 worktree 干净无未推送提交），后续测试均在独立 worktree 中固定运行版本，不在运行中的目录原地切换。

## 每次集成

1. 使用独立的 research、rj 远端，各自只有一个读写 URL。旧工作区可能有多个 origin 推送地址，先查 `git remote -v`。新工作区可用以下命令。
2. 按[并行分工](multi-agent/parallel-dev.md)领取任务。从 research/dev-lws 分出独立分支。拉取最新集成分支，解决冲突，按[测试说明](testing.md)验证。行为变动同步更新测试，默认算法变动在代表性体系跑标准离网复测并核对 `docs/data/results.csv`。
3. 把已审核提交集成到干净的本地 `dev-lws`，再执行发布（`w003` 上 HTTPS HTTP/2 偶发超时时统一使用 `git -c http.version=HTTP/1.1` 推送与 `ls-remote` 核验）。保留两端返回的 SHA，确保 `research/dev-lws` 与 `rj/dev-lws` 一致。

```sh
git clone -o research -b dev-lws https://github.com/yydslws/AutoWannier-research.git repo
cd repo
git remote add rj https://github.com/RJ-Xue/AutoWannier.git
tools/sync-dev-lws.sh --check
```

| 命令参数 | 行为 |
|---|---|
| `--check`（默认） | 只查询两端 dev-lws，两个 SHA 一致时返回 0 |
| `--sync` | 用 research 的远端提交快进 rj，适合第二次推送中断后重试 |
| `--publish` | 从干净的本地 dev-lws 先推 research，核实后推 rj，再读回两端 |

两次推送相互独立。任一命令报错后先复查两端。若 rj 有独立提交，从 research/dev-lws 建集成分支合入 rj/dev-lws 并完成评审测试，先将合并提交快进到 research/dev-lws，再运行 `--sync`。禁止强推、更新 main 或直接覆盖分叉。工具自测用 `python3 -m unittest discover -s tests/cli -p test_sync_dev_lws.py`，仅使用本地临时仓库。
