# AutoWannier

AutoWannier 从 DeepH 原子轨道哈密顿量和重叠矩阵构造 Wannier 紧束缚模型。
给定目标能带和容差，程序选择候选子空间、优化模型，再在独立 k 点上检查误差、缺带和假带。

**当前入口是 `./autowannier`。** [研究进展](docs/STATUS.md) · [能力矩阵](docs/capability-matrix.md) · [已知限制](docs/KNOWN-LIMITATIONS.md) · [下一步](docs/roadmap.md)

日常开发使用 [research/dev-lws](https://github.com/yydslws/AutoWannier-research/tree/dev-lws)，同步到 [RJ-Xue/dev-lws](https://github.com/RJ-Xue/AutoWannier/tree/dev-lws)。
两个仓库的 `main` 都保留历史代码。阅读旧链接时请核对分支。

## 适用范围

- 已有一维链、二维材料、三维金属与半导体、缺陷超胞和扭转双层石墨烯的算例。
- 支持无自旋、共线磁性、非磁 SOC 和破缺时间反演的非共线磁性路径。后者目前有两个倾斜铁磁金属实测。
- 可输入 DeepH v0/v1 数据。需要由原始 DFT 输出转换时，另行准备 DeepH-dock 并指定 `--from-dft`。
- 输出可供能带插值使用。依赖位置、自旋等算符的物性需要额外验证。

## 安装

准备 Git、Julia 1.10 和 Python 3，使用有权限访问仓库的账号。以下示例在 POSIX shell 中运行。

```sh
git clone -o research -b dev-lws https://github.com/yydslws/AutoWannier-research.git
cd AutoWannier-research
python3 -m venv ../aw-venv
. ../aw-venv/bin/activate
python -m pip install numpy scipy h5py matplotlib
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -e 'using Pardiso; println(Pardiso.mkl_is_available())'
```

最后一行检查 MKL 可用性。若为 `false`，依赖 MKL Pardiso 的惯性计数会失败。
已在 Apple Silicon 遇到此限制。完整验证请使用具备 MKL 的环境，详见[测试说明](docs/testing.md)。

## 快速开始

下面生成一个合成小模型并尝试自动选择目标。示例显式使用 5 meV，只用于熟悉流程。
每次运行使用新目录，避免覆盖结果。合成数据只验证使用流程，若返回 3，仍可检查报告和输出。

```sh
demo=$(mktemp -d)
python tests/cli/fewband_fixture.py "$demo/input"
./autowannier "$demo/input" -o "$demo/model" --target auto --tolerance-meV 5
echo "exit=$?"
python -m json.tool "$demo/model/report.json"
```

实际计算时，把输入替换为自己的 DeepH 目录，其中应包含结构、基组、哈密顿量及对应的重叠信息。
例如，只考察相对费米能 −2 到 +2 eV 的能窗：

```sh
./autowannier ./input -o ./model-window --target window:-2,2 --tolerance-meV 5
```

有完整模型后，可单独运行快速物性体检或完整下游物性计算（内部由 Python [`physics/`](physics/__init__.py) 引擎执行，用户只需使用统一入口 `./autowannier`）：

```sh
./autowannier check ./model-window
./autowannier property ./model-window --properties electronic --out-dir ./prop-out
```

## 输入与参数

| 选项 | 用法 |
|---|---|
| `-o` | 新目录或空目录 |
| `--target auto` | 按体系选择目标。也可显式选择 `auto:fermi` 或 `auto:valence` |
| `--target window:a,b` | 相对费米能的能窗，单位 eV。绝对能窗用 `abs-window:a,b` |
| `--target count:N` | 指定带数。共线计算按通道给出必要的电子数 `n_valence` |
| `--target halfwidth:x` | 以费米能为中心的半窗宽，单位 eV |
| `--tolerance-meV` | 目标带 RMS 容差，**默认 5 meV**。高精度实验可显式指定 1 meV |
| `--spin-channel` | 共线磁性分别跑 `up` 和 `dn`，使用不同输出目录 |
| `--kmesh` | 显式指定网格，如 `6,6,1` |
| `--reference-dft` | 提供 DFT 参照，用于区分输入预测偏差和 Wannier 拟合误差 |
| `--output-policy` | 输出保留策略：`minimal`、`research`（**默认**）、`debug`。默认仅长期保存入选模型大矩阵，候选方案保留参数、指标、选择依据与失败诊断，并在 `report.json` 记录 `disk_usage` |
| `--keep-cache` / `--no-keep-cache` | 覆盖输出目录内本地缓存（如 `exact_pao/`）保留开关；不删除外部共享缓存 `AW_EIGEN_CACHE` |
| `--keep-temp` / `--no-keep-temp` | 覆盖求解器临时目录（`<out>/temp/`）保留开关（默认清理） |

必须通过参数或配置提供目标。命令行选项覆盖 TOML；配置文件按 `--config`、`AW_CONFIG`、输入目录的 `wannier.toml` 顺序选择。
显式指定的配置文件不存在时会报错。重复计算可设置 `AW_EIGEN_CACHE` 复用缓存。

## 输出与验收

[六类指标与配置示例](docs/six-metrics.md)涵盖留出误差、能区加权、η₂、能态匹配与逐轨道展宽。

先看 `report.json` 的 `status`，再看 `process`、`files`、`quality` 和未通过原因。

| 退出码 | 状态 | 如何处理 |
|---|---|---|
| 0 | `passed` | 模型文件齐全并满足本次验收参数 |
| 1 | `failed` | 查看 `process.reason` 及错误输出 |
| 2 | 用法错误 | 检查参数，可能没有报告 |
| 3 | `quality_failed` | 文件已生成，查看 `quality.reasons`，不要标为通过 |
| 4 | `files_incomplete` | 检查缺失或为空的文件 |

程序检查 `wannier90_hr.dat`、`wannier90_tb.dat`、`wannier90_centres.xyz`、`reference.json`、`metrics.json` 是否齐全。
默认要求目标 RMS 不超过容差、目标态全部匹配、假带数为零。默认使用留出点验收；关闭 `holdout_validation` 的结果要单独标记。
`selection_metrics` 只用于选候选。外部 Wannier90 复核默认取决于 `wannier90.x` 是否可用，`export_wannier90` 可覆盖该设置。

## 代表性实测

以下是不同版本的历史记录，不代表每个新提交都跑过这些体系。

| 任务 | 记录 | 适用范围 |
|---|---|---|
| 37 项回归 | `2695b27` 记录 35/37，上一轮 36/37 | 混合容差，见[任务拆分](docs/benchmark-tasks.md) |
| 1 meV 摸底 | P14 为 13/16，P15 累计 13/17 | 已完成算例，另有超时任务 |
| TBG11164 | P14 自动目标，留出 RMS 0.107 meV，0 假带 | 留出网格 3×3×1，单一体系 |
| 非共线磁性 | Fe、Co 分别为 3.840、3.400 meV | P15，5 meV，倾斜铁磁 + SOC |

## 当前限制

1 meV 下 W、Nb、AsB、Pd 的已测配置仍有超差。无配套 PAO 的输入可能使用中点近似。
非共线反铁磁和绝缘体覆盖不足。物性检查成功只表示检查程序完成，各物理量还需对照参照值。

## 开发与测试

```sh
python3 tools/check_repository.py
python3 -m unittest discover -s tests/cli -p 'test_check_repository.py'
python3 -m pytest -v tests/physics tests/cli/test_exact_overlaps.py
```

- [实际数据流与代码入口](docs/architecture.md) · [完整测试与集群环境](docs/testing.md)
- [版本与双仓同步](docs/version-map.md) · [分工看板](docs/multi-agent/board.md)
- [实验和未合入分支](docs/experiment-index.md) · [研究历程与失败记录](docs/progress-history.md)
- [路线 A 历史首页](docs/archive/route-a/project-readme.md) · [二维实验协议](docs/archive/route-a/README.md)

历史入口 `autowannier.py select/run` 使用另一套配置。11 月的 26 材料成绩对应那条路线，不能直接代替当前 CLI 的验收结果。
