# AutoWannier

AutoWannier 面向 **DeepH-pack** 输出的非正交原子轨道哈密顿量与重叠矩阵，自动构造紧凑、局域的低能 Wannier 紧束缚模型，并导出标准 Wannier90 格式对接外部成熟物性计算包。

**统一入口：`./autowannier`** · [研究进展](docs/STATUS.md) · [已知限制](docs/KNOWN-LIMITATIONS.md) · [开发路线](docs/roadmap.md)

## 设计原则与适用范围

1. **输入标准（DeepH-pack）**：原生仅对接新版 **DeepH-pack**（`POSCAR`、`info.json`、`hamiltonian.h5` / `hamiltonian_pred.h5`、`overlap.h5` 及可选 `position_matrix.h5`）。老版 DeepH-E3 与原始 DFT 数据统一通过 DeepH-pack / `dock convert deeph upgrade` 转换（当环境存在 `dock` 时自动转换）。
2. **标准验证（高对称路径原始能带叠加对照）**：默认沿晶格对应的高对称 $k$ 路径（`--validation-mode kpath`）直接计算原始 AO 参考能带，与 Wannier 插值能带叠加对照（自动输出 `bands_overlay.csv` 及通用能带距离 $\eta_2$、RMS、Max Error、假带数和 Wannier 展宽 $\bar{\Omega}, \Omega_{\max}$），不再默认使用非通用的选择集/留出集双网格划分。
3. **下游物性（优先对接成熟外部物性包）**：AutoWannier 导出标准 Wannier90 格式（`wannier90_hr.dat`、`wannier90_tb.dat`、`wannier90_centres.xyz`），通过 `./autowannier property --backend wannierberri|postw90|wanniertools|hoptb` 直接准备输入或调用成熟外部计算包，避免重复自造物性计算器。
4. **核心目标**：聚焦**超大体系**（莫尔超胞 TBG、缺陷超胞、DeepH-UMM 真实预测哈密顿量）的低能有效模型精度与物理保真。

## 安装

准备 Git、Julia 1.10 和 Python 3：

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

```sh
# 1. 生成合成 DeepH-pack 小模型并运行自动 Wannier 化（默认高对称路径验证）
demo=$(mktemp -d)
python tests/cli/fewband_fixture.py "$demo/input"
./autowannier "$demo/input" -o "$demo/model" --target auto --tolerance-meV 5

# 2. 直接绘制原始 AO vs Wannier 高对称能带叠加图
python tools/plot_band_overlay.py "$demo/model" -o "$demo/bands_overlay.png"

# 3. 导出/调用成熟外部物性包（如 postw90 / WannierBerri / WannierTools / HopTB）
./autowannier property "$demo/model" --backend postw90 --properties dos --out-dir "$demo/prop-out"
```

使用真实 DeepH-pack 目录（例如针对费米能附近 $-2$ 到 $+2\;\mathrm{eV}$ 能窗）：

```sh
./autowannier ./deeph_pack_dir -o ./model-window --target window:-2,2 --tolerance-meV 5
```

如需从老版 DeepH-E3 或 OpenMX/ABACUS/VASP 转换，请先通过 DeepH-pack 转换或使用 `--from-dft`：

```sh
./autowannier ./legacy_deeph_e3 -o ./model --from-dft deeph-v0 --target auto --tolerance-meV 5
```

## 主要选项

| 选项 | 说明 |
|---|---|
| `-o <dir>` | 输出目录（新目录或空目录） |
| `--target auto \| window:a,b \| count:N \| halfwidth:x` | 目标能带选择方式 |
| `--tolerance-meV <val>` | 目标能带误差容差（默认 `5.0` meV） |
| `--validation-mode kpath \| legacy-split` | 验证模式：默认 `kpath`（凝聚态通用高对称路径叠加对照）；`legacy-split` 仅用于复现历史脚本 |
| `--kmesh nx,ny,nz` | 显式指定 Wannier 构造 $k$ 网格 |
| `--spin-channel up \| dn` | 共线磁性体系按自旋通道分别构造 |
| `--from-dft deeph-v0 \| openmx \| abacus \| vasp ...` | 通过 DeepH-dock 自动转换为标准 DeepH-pack 后建模 |
| `--output-policy minimal \| research \| debug` | 输出保留策略（默认 `research`） |

## 验收输出与退出码

核心输出文件：`wannier90_hr.dat`、`wannier90_tb.dat`、`wannier90_centres.xyz`、`bands_overlay.csv`、`reference.json`、`metrics.json`、`report.json`。

| 退出码 | 状态 | 含义 |
|---|---|---|
| `0` | `passed` | 文件完整且高对称路径能带误差达标、0 假带、0 漏带 |
| `1` | `failed` | 运行出错，查看 `report.json` 中 `process.reason` |
| `2` | 用法错误 | 命令行参数不合法 |
| `3` | `quality_failed` | 模型已生成但未达到精度/无假带要求，**不可当通过结果使用** |
| `4` | `files_incomplete` | 必需输出文件缺失或为空 |

## 测试

```sh
python3 tools/check_repository.py
python3 -m unittest discover -s tests/cli -p 'test_check_repository.py'
python3 -m pytest -v tests/physics tests/cli/test_exact_overlaps.py
```
