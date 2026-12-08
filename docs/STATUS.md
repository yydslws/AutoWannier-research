# 现状（2026-12-08 14:50）

每轮结束时主持人更新。一页以内。旧版（12-08 14:00 及更早）见 git 历史。

## 项目总纲（12-08 导师重定目标）

AutoWannier = 面向 DeepH 工作流的通用自动 Wannier 化工具包。成功标准：DeepH 用户只给输入、目标物理空间和精度，尽量少人工干预就拿到经过质量验证的 Wannier 模型。正确性、通用性、自动化、效率、可靠性优先；不再以 TBG11164 为唯一目标、不刷小材料 RMS、不要求算法原创。

- 架构（10 个模块、接口、后端分层、自旋/对称性处理）：`docs/architecture.md`
- 路线与验收（阶段 0–4、代表性回归矩阵）：`docs/roadmap.md`
- 能力现状（✅/🟡/🔴/➡）：`docs/capability-matrix.md`
- 外部方案调研与复用选型（Gemini）：`docs/research/prior-art-and-reuse.md`（已交，`289d5aa`）
- 旧课题卡全部移到 `docs/projects/archive/`，只作证据，不再驱动开发。

## 已确立的（可直接引用）

- 二维小原胞（26 个，DFT H）：独立 1000 点全部目标带 RMS 中位 0.043 meV、24/26 < 1 meV（L7）；超参数在同一批材料上定，跨材料泛化未验证。
- 超胞：MoS74 0.0004 meV；TBG76 0.14、TBG148 0.29 meV（Ef±2 eV，全带 SCDM-erfc 路线）。
- 万原子谱检查：TBG11164 刚性结构 4 条平带各宽 17.8–18.0 meV，下方与远带间隙 0.009 meV（基本相连），上方 4.6 meV；每 k 点 3.3 h、峰值 45.5 GiB。
- DeepH 切块拼接 H：18 Å 缓冲已收敛（与 22 Å 差 0.014 meV，扣整体平移后）。

## 仍有效的导师规定

- 12-08 13:47：小材料批量对照暂停；≥ 75% 可用节点给大体系主线；每个作业提交前写明消除哪个障碍；只报核实过的进展。
- 少带模型评价口径（12-07）：目标带 RMS/最大误差、带宽与能隙误差、ΔE_DeepH 与 ΔE_Wannier 分开、耗时、峰值内存、降维比、人工参数个数、假带数。
- 代码 `dev-lws`，结果 `results/…`；核心保持 MIT，与 GPL 的 DeepH-dock 只走文件/子进程。

## 在跑的作业（12-08 14:45，Codex 直查 PBS）

- TBG1084 缓存 `2025860–63`：已退出（码 0），缓存完整性待核。
- TBG11164 缓存：运行 `2025864–67`、`2026012–13`；挂起 `2026026`、`2026028`（时限 18 h，逐 k 点落盘）。
- 软件：`2026009` 失败（目标窗为空，PBS 却记 0）；检查作业 `2026027` 运行中。
- 僵尸 `2024843`（node44）待管理员清。

## 第一轮结果（12-08）

- 调研：没有现成方案能替代 AutoWannier；直接调用 WannierIO.jl/Wannier.jl（输出、WS 折回）、Wannier90 v4 库（LGPL，SMV/PDWF/SAWF 基线）、SLEPc（多节点求解）、WannierBerri/WannierTools（下游，文件接口）。
- 阶段 0：`./autowannier <DeepH目录> -o <输出>` 在 w003 跑通 TBG76 少带（988 AO → 8 WF，目标 4 带）：64/64 目标态匹配，独立 16 点 RMS 124.6 meV、最大 366.6 meV，两段优化未收敛 → **精度未过验收**；入口和依赖未提交，全新检出不能复现。
- 导师 12-08 14:53：**先做好大体系**；其他功能（磁性、强 SOC、三维、一维等）先写代码 + 单元测试，验证延后 → 暂不补算新 DFT。目标空间未指定时默认报错，`--auto-target` 开关启用“最孤立一组带”（主持人按建议定）。

## 第二轮（12-08 批准，大体系优先）

1. 可复现：CLI 与依赖提交到 `dev-lws`，全新检出复跑 TBG76；空窗、精度不达标返回非零错误码并写进 `report.json`；PBS 用退出状态模板。
2. TBG76 少带 124.6 meV 查原因（初值/外窗/优化预算）——作为大体系路径的廉价代理。
3. TBG1084：核缓存完整性 → 同一 CLI 出少带模型（独立 k 点 RMS/最大误差、假带、耗时、内存）。
4. TBG11164：缓存继续；齐后接同一流程。
5. 只写代码不验证（标 🟡）：WannierIO.jl/Wannier.jl 输出与 WS 折回、自旋类型自动识别（`--spin-mode`）、共线拆通道、`--auto-target`。

## 第三轮派工（12-08 15:50，主持人 Claude；导师已授权直接派工）

代码在 PR #1（`claude/fewband-acceptance-cache`，可合并）：恢复验收/失败报告/AW_CONFIG/退出码，三态 `report.json`（`process`/`files`/`quality`；退出码 0 通过、1 失败、3 验收不过、4 缺文件），本征态+邻点重叠+参考谱统一缓存（目录名与旧缓存一致，TBG1084 现有缓存直接复用；输入指纹只算一次），WannierIO.jl/Wannier.jl/wannier90.x 实际调用，nw 候选扫描，共线拆通道。**不要再做额外的 sha256 审计。**

**Codex（w003 执行）**，按顺序，每步交棒时只报结果：
1. 不动 dev-lws 工作副本。另建 `/home/public/dftcourse3/liwensheng/aw-pr1`：clone 本仓库并 checkout `claude/fewband-acceptance-cache`；`source env.sh`；`$AW_JULIA --project=. -e 'using Pkg; Pkg.instantiate()'`。
2. TBG1084 缓存一次性检查：`$AW_JULIA --project=. workflow/cache_check.jl <TBG1084输入> <缓存根> tbg1084.toml`。`tbg1084.toml`：`target_count = 4`、`kmesh`/`num_band` 与 `2025860–63` 的请求一致、`tolerance_meV = 1.0`。报 ok/missing/unreadable 数。
3. 提交：`qsub -v INPUT=..,OUT=<空目录>,CACHE=<缓存根>,CONFIG=tbg1084.toml,CODE=/home/public/dftcourse3/liwensheng/aw-pr1 workflow/pbs/fewband.pbs`；w003 有 `wannier90.x` 就加 `AW_WANNIER90`。确认 R + STARTED 后报作业号和预计完成时间。
4. 结束后报 `report.json` 的 `status/process/files/quality/target_rms_meV/target_max_meV/unmatched_inside_target_span/cache_stats/external/elapsed_seconds/peak_julia_rss_bytes`。退出码 3 也是有效结果，照实报。
5. TBG11164：只报缓存作业进度；齐了再用同一 `fewband.pbs` 提交。
6. 顺手核对：`julia --project=. tests/release/runtests.jl` 中 `soc_scdm.jl:76`（离网 TRS 1.50 > 1.0 meV）在 w003 上是否也失败。

**agy（Gemini）**：读 PR #1 的 `workflow/w90_bridge.jl`，评审 b 矢量/M(k,b) 与 Wannier90 的一致性（合成模型上 Ω_I 两边一致、wannier90.x 的 hr 与自写 hr RMS 一致到 1e-4 meV，但 Ω_D 不一致），给出 Ω_D 差异原因；不要开新的小材料实验。
