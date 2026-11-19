# 测试

在仓库根目录运行。需要 Julia 1.10（先 `julia --project=. -e 'using Pkg; Pkg.instantiate()'`）和装有 `numpy scipy h5py matplotlib` 的 Python。

```bash
# Julia 单元测试和物理回归
julia --project=. tests/release/runtests.jl
julia --project=. tests/release/physical_regression.jl
julia --project=. tests/structured/reference_methods.jl

# Python
python -m unittest discover tests/structured   # 开关解析、基线导出（需要完整 git 历史）
python -m unittest discover tests/cli          # autowannier.py 入口
for f in tests/release/test_*.py; do python "$f"; done   # 评价器
```

- `tests/structured/test_baselines.py` 用 `git show` 导出 `original`、`fixed` 两个固定提交，所以必须在有完整历史的克隆里跑（浅克隆会提示要 fetch 的提交）。
- 物理回归用归档的收敛规范（`tests/release/fixtures/`）重新计算重叠、梯度和插值，验证的是数值实现，不代表从新初猜能自动找到这些解。
- `tests/structured/regression.py` 是集群上的端到端逐位回归：需要已完成的 SOC14 原版/修正版 16×16 计算目录，参数是那个控制目录；Julia 路径从环境变量 `AW_JULIA` 读取。

## 评价器

`python tools/final/evaluate.py CONFIG.json OUTPUT.json` 是统一评价入口（`autowannier.py evaluate` 也调用它）：在固定的离网格 k 点上比较模型能带和原子轨道能带，输出全目标带和 Ef ± 2 eV 的 RMS / max、η₂、带隙和有效质量误差、收敛类别。指标定义见 [evaluation.md](evaluation.md)。

SCDM纠缠实现的单位权重精确退化、核函数、全网格锚点、相位不变性与秩不足检查
包含在 `tests/release/runtests.jl`；Python开关测试在 `tests/structured`。
w003继续复用用户环境：`source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh`，
代码仓库改为 `/home/public/dftcourse3/liwensheng/AutoWannier` 的 `dev-lws`；
旧环境路径只是解释器/依赖位置，不再作为开发仓库。
