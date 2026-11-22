# 输入生成链核查（2026-11-22，w003）

**OpenMX 和现有转换程序的实际 smoke test 通过；尚不能确认按原五材料同一生成口径复现，七材料正式计算暂未启动。** 没有读取新材料留出谱、没有改变 plus-six 判据。缺项见末节。固定名单不因这次核查增删。

## 原五材料来源

原始输入/输出归档根目录：
`/home/public/dftcourse3/liwensheng/autowannier-data/meta-agent/overlap-investigation/incoming-pao-models-20261119-101405/source/share/lws/projects/autowannier/control/rerun-20261110/outputs/benchmark-method/`。

|材料|已核验的原始输入与输出|PAO/赝势证据|
|---|---|---|
|GaS|`7/data/GaS/raw/openmx.dat`、`attempt-1/openmx.out`、`scf.command.json`；输出版本 3.9.9|Ga7.0-s2p2d2 / Ga_PBE19；S7.0-s2p2d1 / S_PBE19|
|ZrS2|`15/data/ZrS2/raw/openmx.dat`、`attempt-1/openmx.out`；输出版本 3.9.9|Zr7.0-s3p2d2 / Zr_PBE19；S7.0-s2p2d1 / S_PBE19|
|MoTe2|本机仅定位到旧预处理数据及其收据；没有找到对应 raw 输入和生成脚本|轨道列表对应 Mo s3p2d1、Te s3p2d2；不能从列表反推截断半径、赝势或 OpenMX 版本|
|MoS2|同上；收据原路径为不可访问的 `/share/lws/projects/autowannier/pilots-20261105/full-valence-five-materials-20261108/MoS2/preprocessed`|轨道列表对应 Mo s3p2d1、S s2p2d1；半径/赝势/版本未核验|
|SnSe2|同上；收据原路径为不可访问的 `/share/lws/projects/autowannier/pilots-20261105/trusted-five-20261109/SnSe2/preprocessed`|轨道列表对应 Sn s2p2d2、Se s3p2d2；半径/赝势/版本未核验|

GaS/ZrS2 两份 raw 的共同设置：GGA-PBE，非自旋、无 SOC，300 K，400 Ry，12×12×1 SCF，band 求解器，rmm-diisk，混合初值/最小/最大 0.1/0.001/0.3，history=10，StartPulay=8，SCF criterion=1e-8，maxIter=300，dstevx，nomd，HS.fileout on/version 3，无 Band.dispersion。原胞 c=24 Å；这两份结构是明确坐标的旧输入，未找到由 C2DB 到它们的生成脚本。

GaS 原 scf.command.json 的执行文件是 `/share/lws/projects/autowannier/pilots-20261105/pilot2-real-geometry/software/openmx3.9/source/openmx`，`-nt 4`，返回 0，71.008 s。输入 DATA.PATH 指向旧 `openmx-3.9-overlap/.../DFT_DATA19`；这个库路径本身**不能证明执行的是 overlap-only 二进制**。

本机原 PAO 归档的 Ga7.0、Zr7.0、S7.0 与当前标准安装 PAO 的 SHA256 逐一完全相同。未找到旧 VPS 文件可供相同比较。原五材料的输入生成器、旧预处理器脚本/版本尚未定位。归档中的 `tools/final/prepare.py` 是历史结果清点器，不是 DFT 输入生成器。其他用户目录里的 `gen_openmx_input_2d.py` 参数不同，不能充当原来源。

## w003 实际运行验证

- 标准安装：`/home/dftcourse/from_suzhou/software/openmx3.9`，安装说明为 OpenMX 3.9.9、patch3.9.9、Intel 2020.1.217 / Intel MPI / 静态 MKL；`ldd source/openmx` 未见缺库。
- 在独立目录以旧 GaS 输入做 **1 次 SCF 迭代、2×2×1** smoke test；仅修改 DATA.PATH、maxIter、Kgrid，400 Ry 等其余参数保留。单 MPI / 2 OpenMP，38.123 s 正常退出并生成 4.4 MB scfout。**不是 SCF 收敛验证，也不是新材料正式计算。**
- 实际命令：`OMP_NUM_THREADS=2 timeout 180 /home/dftcourse/from_suzhou/software/openmx3.9/bin/openmx openmx.dat -nt 2`。
- 当前可用转换入口：`/home/zhaobh/.uvenv/deeph-1.0.6/bin/dock`。其实际 Python 包位于 `/home/public1/zhaobh/Program/Calc/DeepH-dock/deepx_dock/`。不是已核验的历史预处理器。
- 对这次 scfout 实际运行 `dock convert openmx to-deeph <smoke> <deeph-new> -t -1 -j 1`，再运行 `dock convert deeph downgrade <deeph-new> <deeph-legacy> -t -1 -j 1`，均成功，生成八个旧格式文件。`hamiltonians.h5` 是 DFT H；仓库读取名为 `hamiltonians_pred.h5`，正式接入时只需显式复制并登记来源，不需要 DeepH 推理模型。
- smoke 结果为 62 AO、212 个 H/S 原子对块。Γ 点 H 厄米残差 3.3890e-9 eV，S 厄米残差 1.0446e-10，S 最小本征值 0.01986479，H 元素绝对值总和 10088.80225 eV。转换器确实输出非零 H；尚未做与原五材料旧预处理器的同源 scfout 数值比对。

完整 smoke 目录为 `/home/public/dftcourse3/liwensheng/autowannier-data/plus-six-gate/openmx-audit/`，本目录保留小型输入/日志及矩阵检查。`audit.json` 记录二进制、转换源码、PAO/VPS、原数据与 smoke 产物 SHA256。`../audit-input-generation.py` 只清点，不运行优化或评分。

另有 `/home/dftcourse/from_suzhou/software/openmx3.9-overlap`，其源码明确将位置/动量矩阵清零；本次没有使用该二进制。标准安装成功输出 H/S 并不等于其与旧环境的全部物理设置已经等同。

## 固定七材料的 C2DB 结构与库文件

结构来源：`/home/public1/databkp/taohg/data/C2DB/poscardata.zip`，43,329,842 bytes。清点只按化学式，不读取模型误差；排除 `__MACOSX`。有多个结构时尚未按能量或误差选择多型。

|固定材料|归档化学式|POSCAR 候选数|所需 7.0 Bohr PAO / PBE19 VPS|
|---|---|---:|---|
|ZrSe2|ZrSe2|3|有|
|HfS2|HfS2|3|有|
|GaSe|Ga2Se2|7|有|
|InSe|In2Se2|6|有|
|SnS2|SnS2|3|有|
|WSe2|WSe2|3|有|
|hBN|BN|1|有|

各候选 ID、POSCAR 头部和 SHA256 均在 audit.json；存在结构不代表已经选定所需单层多型。库中有文件也不代表已核验每种材料应使用的径向数与半芯处理。

## 当前缺项与停止位置

1. 原 MoTe2/MoS2/SnSe2 的 raw OpenMX 输入，以及原五材料输入生成/预处理脚本或可追溯版本。当前能证明的是两材料 raw 的设置和五材料旧 H/S/AO 元数据，不能声称五者生成过程全部相同。
2. 用户所指的“已登记最小价基规则”的实际定义/登记位置：每元素保留哪些物理轨道、排芯带范围、目标带数/范围。当前 `plus-six-gate/README.md` 只规定目标必须先登记，未列该规则；`window-search/configs/evaluation-targets.json` 仅有旧五材料 offset/occupied，不能定义这七材料的目标。

按“不能用就停下”执行：**工具本身可运行，但原口径复现所需信息未齐，停止正式七材料 SCF、A/B 构造和留出评分。** 没有把猜测的目标规则登记成既有规则，没有替换固定名单。补齐上述来源后，需先登记七材料具体结构 ID、基组/赝势和目标，再按现有 plus-six-gate 规则运行；不改变 gate、种子、预算或留出点。
