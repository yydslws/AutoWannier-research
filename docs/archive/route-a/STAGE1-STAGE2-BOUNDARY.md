# 路线 A 第一阶段快照与第二阶段边界说明

## 第一阶段完整科研快照（可立即成文与复现）

- **冻结快照提交**：`20d3a0d169ae1a1567854de915fa292e6a76822a`（Git 标签：`route-a-stage1-20d3a0d`，本地备份分支：`backup/dev-lws-20d3a0d`）。
- **范围**：2D 非磁无 SOC 体系的定型方法（Löwdin 投影度 `0.25` 容量规则 + 24×24 细网格 4 种子与 16→24 AO-Bloch bootstrap 5 候选混合策略），包含 26 材料开发集与独立留出集（holdout）的完整验证结果及 `experiments/final-validation/` 全部成图与收据。
- **使用原则**：第一阶段成果已成熟闭环，**不等待第二阶段任何推广任务**，可直接基于 `route-a-stage1-20d3a0d` 整理论文与阶段性成果；如需检出纯净第一阶段代码，执行 `git checkout route-a-stage1-20d3a0d`。

## 第二阶段扩展工作（`dev-lws`，`20d3a0d..HEAD`）

- **定位**：在第一阶段定型方法之上的五项工程化与物理推广（`development_only = true`，全程未触碰第一阶段任何留出集）：
  1. 任务 ①：`select --capacity-policy final` 一条命令全流程入口；
  2. 任务 ②：非磁 SOC 支持（旋量成对 SCDM、简并团保护偶数冻结窗、辛酉初猜与事后 TRIM/离网格 $(k,-k)$ TRS 审计）；
  3. 任务 ③：精确保持冻结态的联合流形子空间优化（`joint_manifold` + 外窗收缩截断 + 后置固定子空间 MLWF + 无监督门控）；
  4. 任务 ④：最小价轨道自动推导目标带；
  5. 任务 ⑤：3D `kmesh` 连通对称壳层修复、自适应 `auto_dk` 网格策略与 3D 离网格开发点校验。
- **完整验收结果归档目录**：`experiments/campaign-20261128/`（包含全部 5 项任务的逐材料 CSV/JSON 验收明细、超算实测回执及二阶段加固验证记录）。
