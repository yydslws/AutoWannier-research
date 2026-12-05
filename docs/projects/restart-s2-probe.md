# S2 探针：短程模型的"能带 + 几何"保真度（12-06 00:30 导师批准 A）

## 可行性核查（Claude，10 分钟）
- dev8 的 AO 输入是预处理后的 `hamiltonians_pred.h5 / overlaps.h5 / site_positions.dat`，**没有位置算符矩阵**；原始 `openmx.scfout` 在 `/share/lws/...`（不在 w003）。
- w003 有 OpenMX 3.9（`/home/dftcourse/from_suzhou/software/openmx3.9/bin/openmx`）。OLPpo 只依赖结构和基组，若探针为阳性，第二步可用 1 步 SCF 补算精确 ⟨φ|r|φ⟩（含原子内偶极）。
- **本探针统一用原子中心近似**（每个 AO 的位置 = 所在原子位置，忽略原子内偶极）。参考和所有模型同一近似，相对比较公平，绝对值打折——汇报时写明。

## 数据位置（w003 `liwensheng/autowannier-data/`）
- AO 参考：`l7-dual-36mat-20261201/runs/<m>/run.json["inputs"]`，加载方式抄 `restart-e4/e4_run.py` 第 40–60 行（AO、references、dev_kpoints、能带配对 offset/n）。
- B0：`l7-dual-36mat-20261201/runs/<m>/all_target/`（`W_AO.h5` 形状 Nk×Nw×Nao，`H_k_wann.h5`；截断到 D1 的 `radius_A`）。
- D1：`restart-e3/fits/<m>-r2-...-active/`（`result.json`、`model.npz`，选法同 e4_run.py）。
- C1o / C1n：`restart-e4/fits/<m>/<shell>/<arm>/`，按 `comparison.json` 取选中 seed 的 `<seed>.npz`（h, s, r）。

## 要算的东西（dev8 × 壳 1/2，验证点 val k 点打分）
统一做法：每个模型给出"正交、位置对角"的基 + 轨道中心 τ，用 TB 约定 e^{ik·(R+τ_j−τ_i)} 构造 H(k)（非正交的 C1n、AO 参考先做 Löwdin 正交化），再用**有限差分 / link 变量**算规范不变量（简并处用多带行列式），这样所有模型算法完全相同。
1. 量子度规 tr g_n(k)（所有材料）；
2. Berry 曲率 Ω_n(k)（只在无反演的 hBN、MoS2、WS2、GaN、GaS、InSe 上，石墨烯/BP 跳过）；
3. 光跃迁强度 |v_cv(k)|²，v = ∂H/∂k（TB 约定），价带顶 → 导带底（无导带的模型跳过）；
4. 评测带：E4a 能带配对里落在 Ef±2 eV 内的带。指标：相对 AO 参考的相对 RMS（%），同时列各模型能带 RMS（照抄 E4a）。

## 模型臂
- B0-diag：B0 截断，r 只取对角（Wannier 中心，原子中心近似下由 W_AO 算出）；
- **B0-rfull**：B0 截断，加上同半径截断的非对角 r_W(R)（原子中心近似下 r_mn(R)=Σ c*_m τ c_n）——直接检验"非对角位置算符值不值得拟"；
- D1：显式轨道 → 中心同上（可选 rfull）；
- C1o、C1n：只拟本征值，没有自带位置，借用 B0 的 Wannier 中心做对角嵌入。

## 判读与止损
- **止损**：C1o/C1n 在 tr g、Ω、|v_cv|² 上相对误差都 ≤ 5%，且和 B0 相当 → S2 没有痛点，关掉。
- **转主线**：C1 能带更准但几何误差明显大于 B0/D1（例如 >20% 或差 3× 以上），或 B0-rfull 明显好于 B0-diag → "联合拟合 H(R) + r(R)"有空间。
- 输出：`restart-s2/s2_table.csv`（材料、壳、模型、量、相对 RMS%、能带 RMS meV）+ 一页摘要；代码放 w003 `autowannier-data/restart-s2/`，提交到 `dev-lws` 的 `experiments/restart/s2_probe.py`。
