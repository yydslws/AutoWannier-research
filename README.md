# AutoWannier

面向 **DeepH-UMM** 预测的大规模非正交原子轨道（AO）哈密顿量，自动构造高精度、低维度的 Wannier 有效紧束缚模型，以降低大体系电子结构计算的时间与内存开销。

**统一入口：`./autowannier`** · [研究现状](docs/STATUS.md) · [速度与内存基准](docs/PERFORMANCE.md) · [研究路线图](docs/roadmap.md) · [工作规则](docs/workflow.md) · [架构说明](docs/architecture.md)

## 核心目标与当前范围

本阶段聚焦回答四个核心问题：

1. **算得准不准（精度）**：相对同一份 DeepH-UMM 哈密顿量的 AO 直接求解，Wannier 有效模型在严格离网 $k$ 点上的能带误差、假带数与漏带数是多少。
2. **算得快不快（速度与内存）**：在相同节点与核数下，相对 AO 直接求解基线（单节点 MKL Pardiso shift-invert / 多节点 SuperLU_DIST）的后处理加速比、总加速比、盈亏平衡 $k$ 点数 $N_k^*$、峰值内存与磁盘占用。
3. **能做到多大（规模）**：在 2D 莫尔、2D/3D 点缺陷及 3D 体系上可稳定闭环的最大原子数与 AO 维数，以及 3D 稀疏填充等明确的内存边界。
4. **能适用于多少种体系（适用广度）**：覆盖莫尔平带、点缺陷、带边体系（非晶/晶界/合金等）与金属等多类材料体系的表现与适用边界。

### 关键范围约定

- **输入标准（DeepH-pack）**：原生对接新版 **DeepH-pack** 目录（`POSCAR`、`info.json`、`hamiltonian.h5` / `hamiltonian_pred.h5`、`overlap.h5` 及可选 `position_matrix.h5`）。旧版 DeepH-E3 与原始 DFT 数据通过 `--from-dft` 调用 DeepH-dock 转换。
- **评估原则**：以同一份 DeepH-UMM 哈密顿量的 AO 直接求解为参考（多版本 $H$ 按目录名区分，仅引用最新版本）；在严格离网 $k$ 点上采用按带序 1-to-1 匹配（无全局能量平移、能量零点取 $E_F$）；**不设通过/不通过硬阈值**，如实汇报全部数值指标；金属体系针对 $E_F$ 附近能窗内全部态（$O(1)$ 压缩比）；已取消开发集/盲测集划分与轮换。
- **唯一数据源**：`docs/data/results.csv`。`docs/STATUS.md`、图表与组会汇报统一从该表拉取，精度规范见 [docs/STATUS.md](docs/STATUS.md)，速度与内存基准见 [docs/PERFORMANCE.md](docs/PERFORMANCE.md)。
- **范围边界**：保留既有量子几何/拓扑/输运与外部物性软件接口（`./autowannier property`），本阶段不再继续投入扩展，也不专门验证材料特异性物性；仅在遇到明确瓶颈时修改算法；同一体系上同类问题失败两次即记录为边界并推进下一体系。

## 安装

准备 Git、Julia 1.10 和 Python 3（集群 `w003` 单节点大体系求解需配置 Intel MKL / Pardiso，多节点分布式求解需配置 MPI + PETSc/SLEPc + SuperLU_DIST）：

```sh
git clone -o research -b dev-lws https://github.com/yydslws/AutoWannier-research.git
cd AutoWannier-research
python3 -m venv ../aw-venv
. ../aw-venv/bin/activate
python -m pip install numpy scipy h5py matplotlib
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -e 'using Pardiso; println(Pardiso.mkl_is_available())'
```

## 快速开始

### 1. 小体系端到端试跑

```sh
demo=$(mktemp -d)
python3 tests/cli/fewband_fixture.py "$demo/input"
./autowannier "$demo/input" -o "$demo/model" --target auto --tolerance-meV 5
python3 tools/plot_band_overlay.py "$demo/model" -o "$demo/bands_overlay.png"
```

### 2. 真实 DeepH-pack 目录建模与预检

```sh
# 预检输入格式、费米能与能窗内态数
./autowannier preflight ./deeph_pack_dir --window -2,2

# 按能窗构造（例如费米能附近 -2 到 +2 eV）
./autowannier ./deeph_pack_dir -o ./model-window --target window:-2,2 --kmesh 4,4,4

# 按目标带数构造（例如莫尔平带/点缺陷）
./autowannier ./deeph_pack_dir -o ./model-flat --target count:8 --kmesh 6,6,1

# 从旧版 DeepH-E3 或原始 DFT 目录自动转换后构造
./autowannier ./legacy_deeph_e3 -o ./model --from-dft deeph-v0 --target auto
```

### 3. 统一离网评估与入表

所有正式评估统一在严格离网 $k$ 点（不在构造网格上、也不用于模型选择）上运行标准离网评估工具，并将结果写入唯一数据源 `docs/data/results.csv`：

- 离网评估脚本：`tools/eval_offgrid.py`（输出 `eval_offgrid.json` 与 CSV 行）
- 结果汇总脚本：`tools/update_results_csv.py`（更新 `docs/data/results.csv`）
- 超大体系稀疏 AO 路径求解：`tools/verify_large_ao_kpath.jl`
- 大超胞 DeepH 分块与接缝诊断：`tools/deeph_tiling_diagnose.py`

## 命令行接口

统一入口 `./autowannier` 提供四个子命令：

| 命令 | 后端实现 | 用途 |
|---|---|---|
| `./autowannier <deeph_dir> -o <out_dir> [options]` | `workflow/fewband.jl` | 主构建流程：自动构造低能 Wannier 模型并导出 Wannier90 文件 |
| `./autowannier preflight <deeph_dir> [options]` | `tools/preflight.jl` | 建模前预检（结构、稀疏度、$E_F$、目标态数与资源估算） |
| `./autowannier check <out_dir> [options]` | `tools/physics_check.py` | 模型文件与基础物理一致性检查 |
| `./autowannier property <model_dir> [options]` | `python3 -m physics property` | 下游物性/外部软件接口（按现状保留，本阶段不再扩展） |

另提供 Python 封装入口 `python3 autowannier.py <build|run|bands|evaluate|...>` 用于脚本化插值与批量调用。

### 主构建常用选项

| 选项 | 说明 |
|---|---|
| `-o, --output <dir>` | 输出目录（须为空或不存在） |
| `--mode wannier \| auto \| primitive-unfold \| defect-extract` | 执行模式（默认 `wannier`） |
| `--target auto \| window:a,b \| abs-window:a,b \| halfwidth:x \| count:N \| defect` | 目标能带/能窗定义（`window:a,b` 相对 $E_F$） |
| `--tolerance-meV <val>` | 控制器内部目标误差提示（仅用于内部搜索/加密控制；正式科研评估不设硬阈值） |
| `--kmesh <nx,ny,nz>` | 显式指定 Wannier 构造 $k$ 网格（如 `6,6,1`） |
| `--spin up \| dn \| both` | 共线自旋通道（`both` 同时构建 `spin_up/` 与 `spin_dn/`） |
| `--ef <eV>` / `--electron-count <N>` / `--charge <Q>` | 显式指定费米能或供自动 $E_F$ 校验使用的价电子数与净电荷 |
| `--config <path>` | 显式指定 TOML 配置文件（CLI 参数优先级更高） |
| `--auto-adapt` | 当目标态数超过预设候选时自动扩容 `num_wann_candidates` |
| `--backend auto \| dense_interior \| sparse_interior \| petsc_slepc` | 本征求解后端 |
| `--solver-precision fp64 \| fp32-ir \| fp32-ir-gmres \| auto-ram-relief` | 稀疏求解精度策略（默认 `fp64`） |
| `--distributed-nodes <N>` / `--distributed-ranks-per-node <R>` / `--distributed-solver <S>` | 多节点 MPI PETSc/SLEPc 分布式求解（支持 `superlu_dist` / `mumps` / `petsc`） |
| `--incremental-from <dir>` / `--warm-solve` / `--gauge-anchor-gamma <val>` | 基于参考模型的增量热启动求解与连续规范锚定 |
| `--from-dft <fmt>` | 通过 DeepH-dock 转换原始 DFT / 旧版 DeepH（`openmx\|abacus\|fhi-aims\|qe\|siesta\|vasp\|deeph-v0`） |
| `--output-policy minimal \| research \| debug` / `--save-w-ao` / `--adaptive-k-audit` | 输出保留策略、全量 `W_AO.h5` 落盘与自适应 $k$ 热点审计 |

## 输出文件与程序返回码

核心输出文件：`wannier90_hr.dat`、`wannier90_tb.dat`、`wannier90_centres.xyz`、`bands_overlay.csv`、`reference.json`、`metrics.json`、`report.json`。

程序返回码反映运行与控制器内部状态（**注意**：正式科研评估不设通过/不通过硬阈值，一律以 `docs/data/results.csv` 中的离网实测数值为准）：

| 返回码 | 状态 | 含义 |
|---|---|---|
| `0` | `passed` | 模型文件完整，且满足用户本次指定的 `--tolerance-meV` 与内部诊断 |
| `1` | `failed` | 运行出错，查看 `report.json` 中 `process.reason` |
| `2` | 用法错误 | 命令行参数不合法 |
| `3` | `quality_failed` | 模型已写出但未达到用户本次 `--tolerance-meV` 或存在内部告警（仍可按离网协议记录实测误差与假带数） |
| `4` | `files_incomplete` | 必需输出文件缺失或为空 |

## 测试

```sh
# 仓库结构与文档链接检查
python3 tools/check_repository.py

# Julia 回归测试套件
julia --project=. tests/release/runtests.jl

# 离网评估、性能基准、叠图、文档一致性与 CSV 校验
python3 -m unittest tests/test_eval_offgrid.py tests/test_bench_perf.py tests/test_audit_perf_provenance.py tests/test_plot_band_overlays.py tests/test_docs_consistency.py tests/cli/test_check_repository.py
julia --project=. tests/test_window_bracket.jl
python3 tools/update_results_csv.py --csv docs/data/results.csv --validate

# Python CLI 与物性模块测试
python3 -m unittest discover -s tests/cli -p 'test_*.py'
python3 -m pytest -v tests/physics tests/cli/test_exact_overlaps.py
```
