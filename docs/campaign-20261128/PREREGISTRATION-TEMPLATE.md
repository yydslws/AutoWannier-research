# AutoWannier 研究任务方案登记模板（Preregistration Template）

> 使用规则：任何修改业务代码或启动集群批量计算的实验，必须先在本模板基础上填写具体协议文件，并提交到对应任务分支（`docs/campaign-20261128/reg-<task-id>.md`）与数据目录（`<campaign_dir>/<task_dir>/registration.json`），**禁止事后回改登记门槛或挑选指标**。

---

## 1. 元信息

- **任务编号与名称**：`taskX-<slug>`（如 `task1-cli` / `task2-soc` / `task3-subspace` / `task4-autotarget` / `task5-3d`）
- **负责人（Author）**：`<Developer / Reviewer / Advisor>`
- **审查人（Reviewers，必须与作者不同）**：`<Reviewer / Advisor + Developer>`
- **把关人（Gatekeeper）**：`<Lead / 代理 Lead>`
- **Git 分支与基线提交**：`<branch-name>`（基线 `dev-lws @ <commit-sha>`）
- **数据输出目录**：`/home/public/dftcourse3/liwensheng/autowannier-data/campaign-20261128/<task_dir>/`
- **登记日期（UTC+8）**：`YYYY-MM-DD`

---

## 2. 目标与改动范围

- **解决的具体问题**：（1–3 句，引用诊断结论或代码缺口）
- **拟修改的文件清单**：
  - `path/to/file1`（改动摘要）
  - `path/to/file2`（改动摘要）
- **遵循的 Step 0 冻结接口**：明确确认未破坏 `STEP0-INTERFACE-FREEZE.md` 中的向后兼容性；若确需微调接口，先更新 Step 0 并记录变更理由。
- **显式不做项（Out of Scope）**：列出不碰的模块/数据/物理场景。

---

## 3. 实验设置与不可变约束

- **材料集合与输入哈希**：列出全部材料路径（或引用 `registration.json` 中的 `input_sha256`）。
- **评估坐标集（严禁留出）**：
  - 26 个 2D 材料：固定使用 `final24-rule-validation-20261125/runs/<mat>/development-reference.npz`（224 开发点）。
  - 新材料（SOC / 3D）：注明采样维度、点数（2D: 224，3D: 256）、随机种子（严禁使用 `2026112619007319`）与离网格排除校验。
  - **声明**：`development_only = true`，本轮任何脚本均不得打开任何 `holdout/` 路径。
- **固定超参数与预算**（必须在开跑前锁定，禁止逐材料调参）：
  - 网格策略：`<fixed24 / auto_dk>`
  - 随机种子：`SEARCH_SEED = 2026111921`，`SEEDS = [2026112211, 2026112212, 2026112213, 2026112314]`
  - 优化器与停止准则：`spread_form = log`，`mlwf_g_tol = 1e-6`，`mlwf_f_tol = 0`，`mlwf_seconds = 3600`（筛选 `600`）
  - 任务特有超参数（如 ③ 的 `lambda`, `prox`, `alpha`, `iters`）：`<锁定值>`
- **失败处理规则**：失败、未收敛、超时端点全部保留在回执与汇总表中，**不静默剔除、不重采样、不事后替换**。

---

## 4. 预先锁定的定量验收标准

- **单元测试与回归检查**：
  - Python 全部单测：`python3 -m unittest discover -s tests`
  - Julia 全部单测：`julia --project=. tests/release/runtests.jl`
  - 新增专项单测：`<列出测试文件名与断言>`
- **定量指标门槛**（逐条复制已批准方案中的定量口径，不可放宽）：
  1. `<指标 1 及精确数值门槛>`
  2. `<指标 2 及精确数值门槛>`
  3. `<约束护栏：orthonormality < 1e-8, frozen_projector_error < 1e-8, 非退化门槛等>`
- **失败/未达标预案（Fallback）**：若未过线，记录诊断结果、不强行合入，提出下一轮可检验修订并重新登记。

---

## 5. 机器可读登记文件（`registration.json` 最小 Schema）

```json
{
  "task_id": "taskX-slug",
  "registered_utc": "2026-11-28T00:00:00Z",
  "development_only": true,
  "holdout_forbidden": true,
  "base_commit": "20d3a0d",
  "branch": "feat/...",
  "protocol_doc": "docs/campaign-20261128/reg-taskX.md",
  "protocol_sha256": "<sha256>",
  "hyperparameters": {},
  "materials": {
    "<name>": {
      "inputs": "/abs/path/to/preprocessed",
      "input_sha256": {},
      "development_kpoints_sha256": "<sha256>"
    }
  },
  "acceptance_criteria": []
}
```

---

## 6. 审查与合入签核表

| 阶段 | 角色 | 签核人 | 结论（Pass / Revisions / Block） | 日期 | 备注 |
|---|---|---|---|---|---|
| 方案登记 | 提出 / 把关 | | | | |
| 实现完成 | 作者 | | | | |
| 独立审查 | 审查人（≠作者） | | | | |
| 最终准入 | Lead / 代理 Lead | | | | |
| 合入确认 | 用户 | | | | 确认后方可合入 `dev-lws` 并双推 |
