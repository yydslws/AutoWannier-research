# 测试

在仓库根目录运行。需要 Julia 1.10（先 `julia --project=. -e 'using Pkg; Pkg.instantiate()'`）和装有 `numpy scipy h5py matplotlib` 的 Python。
w003 上先 `source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh`。

## 当前主线（`./autowannier`）

```bash
julia --project=. tests/release/runtests.jl            # Julia 单元测试（含 p3_generality、p3_cli_pos_soc、eigen_cache、spin_mode、block_krylov 等）
julia --project=. tests/release/fewband_status.jl      # report.json 三态与退出码（已含在 runtests 中，可单独跑）
python -m unittest tests.cli.test_fewband_contract     # 合成小模型上跑真实 CLI（有 wannier90.x 时一并对照）
python -m unittest tests.cli.test_evaluate tests.cli.test_agent_tuner
python workflow/regression_stage0.py --help            # hBN / MoS₂ / TBG76 端到端回归（集群上空缓存复跑，合并门槛）
```

最近一次各项通过数记录在 [能力矩阵](capability-matrix.md) G 节。

## 历史：路线 A（`autowannier.py`）

以下是 2026-11 路线 A 时期的测试说明，保留供复现；其中评价协议已归档到 [archive/route-a](archive/route-a/evaluation.md)。

```bash
# Julia 单元测试和物理回归
julia --project=. tests/release/runtests.jl
julia --project=. tests/release/physical_regression.jl

# Python
python -m unittest discover tests/structured   # 开关解析、基线导出（需要完整 git 历史）
python -m unittest discover tests/cli          # autowannier.py 入口
python -m unittest discover tests/release     # 评价器
```

- `tests/structured/test_baselines.py` 用 `git show` 导出 `original`、`fixed` 两个固定提交，所以必须在有完整历史的克隆里跑（浅克隆会提示要 fetch 的提交）。
- 物理回归用归档的收敛规范（`tests/release/fixtures/`）重新计算重叠、梯度和插值，验证的是数值实现，不代表从新初猜能自动找到这些解。
- `tests/structured/regression.py` 是集群上的端到端逐位回归：需要已完成的 SOC14 原版/修正版 16×16 计算目录，参数是那个控制目录；Julia 路径从环境变量 `AW_JULIA` 读取。

### 评价器

`python tools/final/evaluate.py CONFIG.json OUTPUT.json` 是统一评价入口（`autowannier.py evaluate` 也调用它）：在固定的离网格 k 点上比较模型能带和原子轨道能带，输出全目标带和 Ef ± 2 eV 的 RMS / max、带隙和有效质量误差、收敛类别。指标定义见 [evaluation.md](archive/route-a/evaluation.md)。

SCDM纠缠实现的单位权重精确退化、核函数、全网格锚点、相位不变性与秩不足检查
包含在 `tests/release/runtests.jl`；Python开关测试在 `tests/structured`。
w003继续复用用户环境：`source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh`，
代码仓库改为 `/home/public/dftcourse3/liwensheng/AutoWannier` 的 `dev-lws`；
旧环境路径只是解释器/依赖位置，不再作为开发仓库。

### 本次整理验证

新选择流程的测试覆盖：14 候选顺序/容量失败、空 Ef±2、同分规则、有限未收敛端点参与 Ω 选择、600/3600预算、四个全新种子、两指标同配置共享确认、禁止覆盖输出、固定目标与额外模型带分离。
SMV/窗口搜索及依赖它们的 P1 专用测试随源码退役；其原件在服务器 retired-source/ 和整理前 d1f420c 快照，未将删除算法的用例继续计入通过数。
当前保留梯度、重叠、Nyquist、Gram、几何、后端、SOC 初猜、参考对齐、本征配对、SCDM/冻结补全、物理回归、CLI 与评价器测试。

MoS2 从头复现命令、结果比较和本轮测试摘要见 experiments/reproduction/README.md。完整日志放 `$AW_DATA/dev-lws-cleanup-20261123/`。

### 2026-11-24 目标配置整理

Python CLI 23 项、结构 26 项、评价器 11 项均通过；Julia 单元 239 项断言及物理回归 12 项断言均通过，仓库链接/实验文件检查通过。覆盖轨道完整壳层、径向编号、能量参考、价带内部能量目标、旧格式兼容、按 k 冻结及 μ，以及复现比较器允许删无效字段但拒绝数值参数变化。

16 材料 224 个候选的有效配置/顺序/容量状态与原登记相同；ZrS2 完整两路径四种子开发集复现六项误差差值全部为 0，见 [复现记录](../experiments/reproduction/README.md#zrs2-完整开发集复现2026-11-24)。日志/哈希/回执放 `$AW_DATA/development-ablation-20261124/checks/` 及同级复现目录；留出数据未重开。
