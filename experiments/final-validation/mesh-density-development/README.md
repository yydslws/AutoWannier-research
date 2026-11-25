# 26 材料开发集网格实验

只读原 224 个开发点，不使用留出集。材料为原 16 个及前两批前瞻材料（six 中 6 个、five 中排除 SiC 后 4 个），不纳入第三批。

每材料分别训练 16×16、20×20、24×24，各一次：固定种子 2026112211、nw=目标带数、log MLWF，上限 3600 秒。沿用已登记不扫描配置的目标带、列池、μ、σ和冻结边界，只改变训练网格。原 16 材料沿用 no-scan-dev 的目标（过渡金属为第一径向金属 d＋配体 s,p；主族为原注册 s+p）；前瞻材料沿用各自注册轨道目标。有限未收敛端点保留，失败不替换或调参。计算输入和源码均留存哈希。

主族 GaS、GaSe、GaTe、InSe、hBN、InS、GaN、BP、AlN、InTe 比较本轮不扫描24×24与已有开发目标 RMS 选出的扫描16×16。扫描端点经过四种子确认、同配置内按最小有限 Ω 取端点；本轮是单种子，预算差异必须与结论一起报告。目标 RMS 和 Ef±2 RMS 均评价该同一模型；hBN 无 Ef±2 目标态，记 NA。

无参考能带的主指标：16×16 模型 H_W(k) 逆傅里叶的最外两层（max(|R1|,|R2|)≥7）Frobenius 范数平方和，占全部非零 R 的范数平方和。最外一层与包含 onsite 的分母作为敏感性分析。Nyquist ±8 拆分通过重数校正，保留唯一 Fourier 模式的平方质量。非零 R 分母不受能量零点影响，指标仍依赖 Wannier 规范和超胞形状。计算指标先于开发参考能带加载。

“明显改善”预先定义为16→24目标RMS同时下降至少30%且至少0.5 meV。报告与 log2(E16/E24) 的 Spearman 相关、识别明显改善的 AUC，以及固定方向（大尾部份额预测改善）的留一法平衡准确率；每次只在其他材料上选择阈值。本批属于探索性开发集分析，不能当独立前瞻验证。

原始配置、登记、训练输出、PBS脚本、每次计算回执、哈希和完整报告：

`/home/public/dftcourse3/liwensheng/autowannier-data/mesh-density-dev-20261125/`

```bash
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
# 新目录登记（不会训练或评分）：
"$AW_PYTHON" tools/mesh_density.py register --data "$AW_DATA" --output NEW_OUTPUT
# 每个登记材料和网格各运行一次；已有输出目录会拒绝覆盖：
"$AW_PYTHON" tools/mesh_density.py run --output NEW_OUTPUT --material GaS --mesh 24
# 汇总已完成回执；全部78次结束后生成科学绘图：
"$AW_PYTHON" tools/report_mesh_density.py --output NEW_OUTPUT
```

训练总用时包含 Julia 启动/准备、SCDM、MLWF及模型输出；同时保留 solver、MLWF 和含开发评分的总用时。节点并行负载会影响墙钟用时。扫描历史被选端点用时不代表完整扫描预算。

新增 Fourier 检验在16/20/24网格验证训练点精确重建、Nyquist质量及能量平移下非零R份额不变；Python release 13项、CLI 26项通过。

全部78次已完成：76次收敛，MoTe2/GaTe的24×24为3600秒有限未收敛端点，无失败。完整78端点哈希/配置/缓存指标审计通过；全部26个16×16的开发指标和Ω与历史同种子完全一致。

结果与表格：[完整报告](RESULTS.md)、[78次RMS与用时](mesh-results.csv)、[主族10材料对照](main-group-comparison.csv)、[边界指标及加密收益](boundary-prediction.csv)。静态科学绘图PNG/PDF保存在服务器数据根的 `mesh-boundary.*`、`main-group.*`。审计及原始模型保持服务器存储。

26材料16→24均改善，其中12个同时下降至少30%和0.5 meV。主族仅hBN/BP/AlN符合约定可比标准，仅hBN严格优于扫描最优；24×24不能普遍替代额外Wannier函数。主指标外两层非零R份额的AUC=0.80357，留一法平衡准确率=0.85119（TP/TN/FP/FN=11/11/3/1）。全开发集拟合阈值为份额≥3.6095e−6（0.00036095%），仅供未来独立验证。对log2相对收益的Spearman ρ=−0.65128，不能用于估计改善倍数；分类标签还受起始误差影响，不能据此确认截断机制。

Python release 13项、CLI 26项通过；`check_repository.py` 仍因既有实验目录中的原始JSON/PDF/脚本布局失败，日志保存在服务器 `repository-check.log`，本轮未改动历史文件。
