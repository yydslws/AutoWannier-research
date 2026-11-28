# 任务 ④ 方案登记：按最小价基自动推导目标带

- **任务编号**：`task4-autotarget`
- **分支与基线**：`feat/auto-target`（基于 `feat/cli-final-policy @ b70ed43`）
- **数据输出目录**：`/home/public/dftcourse3/liwensheng/autowannier-data/campaign-20261128/task4-autotarget/`
- **登记日期**：2026-11-28
- **数据红线**：`development_only = true`，仅读取 26 材料训练集输入与历史目标设定表，零留出触碰。

## 最小价基规则（按周期表元素族与 AO 第一径向壳层）
- `s` 区元素（H/He 及第 1、2 主族）：第一径向 `s`；
- `p` 区主族元素（第 13–18 族）：第一径向 `s, p`（若 AO 基组缺其中某角动量则仅取存在壳层）；
- `d` 区过渡金属（第 3–12 族，Sc–Zn、Y–Cd、La/Hf–Hg）：第一径向 `d`；
- `f` 区镧系/锕系（Ce–Lu、Th–Lr）：第一径向 `d, f`（按基组存在项）；
- 当配置省略 `target`（或传入 `target: {"auto": true}`）时，自动生成 `target.orbitals` 并同时作为 `projection_orbitals` 供容量判定使用（兼容非 SOC 与 spinful）。

## 验收标准
- 对全部 26 个 2D 材料（外加 `MoTe2_soc`）验证自动推导的 `orbitals`、`target_offset`、`target_count` 与现有手工设定是否一致；任何不一致逐个列出并说明原因；
- 全部既有及新增单元测试通过。
