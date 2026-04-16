# SCDM Wannier → HopTB 使用说明

## 文件结构

```
scdm2hoptb/
├── ft_transform.jl           # Fourier变换模块
├── create_tbmodel_from_scdm.jl # TBModel构建模块
├── calc_property.jl          # 性质计算脚本
└── calc_property.sh          # Bash运行脚本
```

## 运行方法

### 方法1：在数据目录下运行（推荐）

```bash
cd tests/MoTe2_soc
./calc_property.sh --calc-job band --nkpts 30
```

### 方法2：指定数据目录

```bash
julia --project=. scdm2hoptb/calc_property.jl --data-dir tests/MoTe2_soc --calc-job band
```

## 命令行参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `-d, --data-dir` | 数据目录 | 当前目录 |
| `--calc-job` | 计算任务: band, dos, shift, all | all |
| `--nkpts` | 能带每段k点数 | 60 |

## 数据目录要求

```
<data-dir>/
├── scdm/
│   ├── H_k_wann.h5
│   ├── S_k_wann.h5
│   └── scdm_config.json
│
└── preprocessed/
    ├── lat.dat
    ├── rlat.dat
    └── info.json
```

## 输出文件

```
<data-dir>/hoptb_band.dat     # 能带
<data-dir>/hoptb_dos.dat      # 态密度
<data-dir>/hoptb_shift_XXX.dat # Shift current
```