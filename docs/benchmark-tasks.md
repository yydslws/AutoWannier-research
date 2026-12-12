# 37 项回归的任务口径

12 月 12 日核对了前两轮本地提交清单（blindnew/cases.json、blind2/cases.json）和对应 run.py。下表仅摘录分组、名称和参数，两份清单逐项一致，均指定 `--target auto`。未读取新冻结集的结果，未重算历史分数。原始规则和使用次数见[基准协议](benchmark-protocol.md)。

| 轮次 | 执行目录（w003 的 autowannier-data 下） | 已登记通过数 | 证据范围 |
|---|---|---|---|
| 581df57 | blind-regress-1210 | 25/37 | 已核提交清单 |
| a1d0b59 | blind-regress2-1210 | 36/37 | 已核提交清单，旧日志记录 W 的 1 meV 任务失败 |
| 2695b27 | blind-regress3-1211 | 35/37 | 派工记录要求复制上一轮清单；实际文件和逐项退出码待核 |

**5 meV 共有 32 项**，包括 18 个金属通道任务、8 个三维化合物和 6 个二维材料。**1 meV 另有 5 项**，其中 MoS₂、CaO、W 已列入开发集，HfS₂、ZrSe₂ 在此批内还各有一个 5 meV 任务。因此不能将 37 作为独立材料数或纯 5 meV 盲测分母。原汇总保持原值。按当时记录第二轮 5 meV 为 32/32，1 meV 为 4/5；其余轮次不根据总分猜测拆分。

协议中的快速开发集还列出 ZrSe₂、HfS₂，与二维盲测清单交叉。看板另有部分旧盲测材料曾用于严格容差摸底的记录。交叉清单不证明发生过调参，但需要审查使用时间。核清前不将这些体系用于调整算法，也不宣称整批独立。未改变冻结、轮换或合并规则。

| 组 | 任务 | 容差 (meV) | 自旋通道 |
|---|---|---|---|
| A | Al | 5 | — |
| A | NiAl | 5 | — |
| A | Pt | 5 | — |
| A | Co_up | 5 | up |
| A | CoPt_up | 5 | up |
| A | Cr_up | 5 | up |
| A | FeCo_up | 5 | up |
| A | Ni_up | 5 | up |
| A | Ni3Al_up | 5 | up |
| B | Nb | 5 | — |
| B | Pd | 5 | — |
| B | Ti | 5 | — |
| B | Co_dn | 5 | dn |
| B | CoPt_dn | 5 | dn |
| B | Cr_dn | 5 | dn |
| B | FeCo_dn | 5 | dn |
| B | Ni_dn | 5 | dn |
| B | Ni3Al_dn | 5 | dn |
| C | AlRe2 | 5 | — |
| C | Au2Y | 5 | — |
| C | B2Hf | 5 | — |
| C | F2Ti | 5 | — |
| C | BiNa | 5 | — |
| C | CaI2 | 5 | — |
| C | PtS2 | 5 | — |
| C | Na2Se | 5 | — |
| D | GaSe | 5 | — |
| D | HfS2 | 5 | — |
| D | InSe | 5 | — |
| D | SnS2 | 5 | — |
| D | WSe2 | 5 | — |
| D | ZrSe2 | 5 | — |
| D | tol1_MoS2 | 1 | — |
| D | tol1_ZrSe2 | 1 | — |
| D | tol1_HfS2 | 1 | — |
| D | tol1_CaO | 1 | — |
| D | tol1_W | 1 | — |
