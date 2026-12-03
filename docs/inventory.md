> 本文件记录 2026-11-18 的历史整理，不描述当前默认流程。当前工作分支为 dev-lws，SMV 与 agent 框架已移除；固定基线只通过显式 baseline 导出。最新目录映射与服务器路径见 experiments/reproduction/directory-map.csv 和 docs/findings.md。

# 旧仓库去向表

旧仓库：[yydslws/AutoWannier-lws](https://github.com/yydslws/AutoWannier-lws)（整理时 43 个分支，约 100 MB）。本仓库于 2026-11-18 从中整理出来。旧仓库只读归档，下表的提交 SHA 是永久链接，即使旧分支以后被删除，按 SHA 仍然能找到。

## 本仓库的分支（2026-12-03 整理）

| 分支 | 内容 |
|---|---|
| `dev-lws` | 唯一工作分支：当前代码 + 全部实验记录（含大体系对比 `experiments/large-system-compare-20261202/`） |
| `perf/large-system` | 大体系提速 WIP（overlap 精确伴随配对、相对停滞停止），未在完整基准上验证；验证后并入 `dev-lws` 再删 |
| `reference/original` | 原版参照代码（`1278e092`） |
| `baseline/fixed` | 修正版基线代码（`78fe95f`），唯一基线 |
| `main` | 11-18 整理时的快照，已完整包含在 `dev-lws` 历史中；按 AGENTS.md 不改动 |

已删除、但用 tag 保留的分支：`exp/meta-agent` → tag `archive/exp-meta-agent-20261119`（SMV/agent 探索，方向已放弃）；`results/large-system-compare-20261202` → tag `archive/results-large-system-compare-20261202`（内容已并入 `dev-lws`）。`fix/critical-issues-20261130` 已完整合并进 `dev-lws`，直接删除。新实验结果直接提交到 `dev-lws` 的 `experiments/` 下，不再另开 results 分支。

`1278e092`、`5c776489` 和 `78fe95f` 必须保留在历史里：`baselines/materialize.py` 用 `git show <SHA>` 导出 `original`/`fixed` 源码，全关入口依赖它。

### 命名对照

| 旧名 | 新名 |
|---|---|
| B0 | `original`（原版） |
| B1（只有五处修正） | 不再单独提供；历史提交 `decf7dc` |
| B1.1、B1.2（运行时补丁） | 并入 `fixed`（历史 B1.2 = `5c776489`，新版 fixed 另含本征配对修正） |
| B1.3（运行时补丁） | 已并入 `fixed`；`fixed-eigpair` 保留为历史认证导出 |
| `smv_window_search` / `c2` / `multistart` / `spin_double` | `auto_window` / `column_select_by_spread` / `multi_start` / `soc_init_from_nonsoc` |
| `gauge_transport` / `reference_subspace` / `window_transfer` | `align_to_reference_gauge` / `project_to_reference` / `reuse_window` |
| `formal_grid` | 删除（已是默认行为） |
| `target_energy` + `target_energy_range_eV` | 普通配置项 `target_energy_range` |

## 旧分支逐一去向

| 旧分支 | tip | 去向 |
|---|---|---|
| `main` | `1278e092` | → `reference/original` 的代码 |
| `fix/core-bugs` | `decf7dc1` | → `baseline/fixed` 的代码（再加 Gram 稳定修正） |
| `release/structured` | `84775527` | → `main` 的代码（压缩为一个提交）；其中 soc14、b1-1、b1-2、convergence-budget、multistart-v2、task3a、hard-columns-2 的结论 → `experiments/` |
| `fix/code-review-20261116` | `01292209` | 已合并进 `release/structured`（PR #11） |
| `claude/structure-refactor` | `43c438f7` | 已合并进 `release/structured`（PR #9、#10） |
| `exp/multistart-v2` | `88bff7ab` | 已合并进 `release/structured`（PR #8）→ `experiments/multistart` |
| `upstream/numerical-fixes` | `877353ab` | 给原作者提 PR 用的 B1 补丁集；对应修正已在 `main` 代码中（Gram 修正已并入 `fixed`，本征配对修正已完成认证试跑并按用户决定并入 fixed） |
| `cluster-reproduction` | `d3548fff` | 根提交 `214fda17`（11-05 非 SOC 复现）→ `experiments/reproduction`；之后的 pilots 归档 |
| `exp/paper-compare` | `3f0fcec2` | → `experiments/reproduction`（SOC 复现）、`experiments/original-vs-fixed`（配对比较） |
| `exp/ablation` | `b3b1ef9a` | 任务 2 → `experiments/window-search`；任务 1/3/4 归档（无合法 B1 对照或来源未收敛） |
| `exp/b1-1` | `d223ea70` | → `experiments/fixed-baseline-certification` |
| `exp/b1-2` | `262ffabf` | → `experiments/fixed-baseline-certification` |
| `exp/convergence-budget-final-20261113` | `fee91f41` | → `experiments/convergence-budget` |
| `exp/columns` | `781fba09` | → `experiments/column-selection` |
| `exp/blind-columns` | `3907efd6` | → `experiments/column-selection` |
| `exp/hard-columns` | `c8a3bdb3` | → `experiments/column-selection` |
| `exp/hard-columns-2` | `8a6b6909` | → `experiments/column-selection` |
| `exp/center-diagnosis` | `3770bdce` | → `experiments/center-diagnosis`（未合并分支） |
| `exp/ao-irreps` | `97a03112` | 归档：停在 AO 协变性验证门，无材料结果（未合并分支） |
| `exp/auto-target` | `01667fec` | 归档：第二轮事后修改判据 |
| `exp/protocol` | `44d46b3a` | 归档：同上 |
| `release/clean` | `e634cc74` | 归档：`release/structured` 的前身；统一历史复算勘误表 `docs/final-results.md` 在此 |
| `improvements` | `629d8b15` | 归档：最早的改进集合，结论已被勘误 |
| `exp/round1` … `exp/round16` | 见下 | 归档：早期探索，结论已被统一复算勘误 |
| `claude/project-thread-jetqqz` | `24c938cd` | 归档：与 `exp/ablation` 内容重复的工作分支 |
| `baseline/b0-reproduction` | `214fda17` | 11-18 临时建的原版复现分支，已被本仓库原版参照 `reference/original` 取代 |
| `baseline/b1-fixed` | `decf7dc1` | 11-18 临时建的基线分支，已被本仓库 `baseline/fixed` 取代 |

round 分支 tip：round1 `d1d0a128`、round2 `6ac5d4d2`、round3 `9bab083d`、round4 `67c8b1e3`、round5 `0e98dcc7`、round6 `505e7319`、round7 `94c7b57a`、round8 `e324d5ab`、round9 `53f1b3e4`、round10 `8b588db7`、round11 `542ec304`、round12 `d7a39fec`、round13 `f7102412`、round14 `0315e57a`、round15 `ae4a65d8`、round16 `eba6b872`。各轮一句话结论见旧仓库 [`release/structured:docs/experiments.md`](https://github.com/yydslws/AutoWannier-lws/blob/847755274ce45746656e9ce188a18ebbc4c8f02f/docs/experiments.md)。

## 从 `main` 代码里删掉的内容

都还在旧仓库 `release/structured@8477552` 中：

- `experiments/`（466 个文件，46 MB）：精选结论已迁入新的 `experiments/`，每个实验只留 README 和重跑配置
- `results/`（15 个文件，6.7 MB）：历史复算和回归的大 JSON
- `archive/`：封存方法的代码（a1、d1–d3、exact-pao、coarse-window-search 等），主流程不调用
- `RESULTS.md`、`SUMMARY.md`（根目录）：hard-columns-2 确认集报告，结论 → `experiments/column-selection`
- `tools/final/` 和 `tools/verify/` 下的集群编排脚本（prepare、submit、publish、audit、report、worker 等）：写死了服务器路径，只服务于当时的批量作业。评价器 `tools/final/evaluate.py`、`tools/verify/evaluate.py`、`tools/evaluation.py` 保留
- `docs/experiments.md`、`docs/final-results.md`、`docs/regression-investigation.md`、`docs/verification.md`：历史勘误和复核记录
- `baselines/b0-harness/`、`baselines/b1/`：运行外壳和历史补丁说明（含 hard-columns 用过的 `erfc-sixth.patch`），说明已并入 `baselines/README.md`
- `tests/structured/test_b1_1.py`、`test_b1_2.py`、`test_b1_3.py`：由 `test_baselines.py` 取代
- `docs/research-log.md`、`docs/baselines.md`：由 `baselines/README.md` 和 `docs/testing.md` 取代
- 各方法的旧文档（`methods/c2.md` 等）：按新开关名重写
