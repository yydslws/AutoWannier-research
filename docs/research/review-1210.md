# 复核 12-10（替补复核：Claude）

> Gemini 连续 4 次 HTTP 403，导师指示由替补复核。复核对象含 Claude 本人 02:30/10:16 的结论，故**不算完全独立**；全部结论均直接回到 w003 原始文件核对。Gemini 恢复后建议补一次独立复核。

数据：`autowannier-data/shared-w90-1210/`（2026907）、`autowannier-data/p7-overnight-1210/ov*`（通宵 7 组），代码 `AutoWannier` `dev-lws`。

## 1. 2026907 用的是旧代码，"5 个纠缠体系只过 1 个"已过时
- 作业代码快照 `code/workflow/fewband.jl` mtime 01:25、`fewband_lib.jl` 00:28；仍含 `d.n <= 2048` 上限。**未包含** `65a9132`(01:49)、`0cf83ec`(02:18)、`6836cc7`(02:35)、`cb0d359`；`report.json` 无 `diagnosis/recommendations` 字段。
- 通宵 `p7-overnight-1210`（新代码，人工给目标窗）按 5 meV 口径：InP 2.107、O₂Pb₂ 2.736、AsB 3.469、hBN(count:4) 2.003、MoS₂ d 带 0.136、Fe_dn 2.392、InPd 2.976 meV —— **7 个过**；W 5.71、Si63 6.49、Fe_up 20.71、CaO 跨带隙 21.43、Cu4Sc2 77.06、AgSc 117.6 meV —— **6 个不过**。合计 7/13。
- 孤立价带三体系与 W90 相差 ≤0.03 meV：只证明对接与评估一致，不评判方法。**成立。**

## 2. 和 Wannier90 的对照：不成立，应撤回
- InP、CaO 的 W90 `Omega I` 为**负值**（−5.29、−410.9 Å²），物理上不可能 → 交给 W90 的 `aw.mmn/amn` 本身有误（对接脚本问题），不是 W90 方法差。
- Fe_dn、InP、CaO、W 四个 W90 解缠全部打满 `dis_num_iter=200` 未收敛。
- 冻结窗直接取目标窗上沿（如 Fe_dn `dis_froz_max=-3.605` = 目标窗顶），对 W90 偏苛刻。
- Fe_up：`num_iter=0, dis_num_iter=0`，无 `.wout`，W90 实际没跑。
- 结论：**"W90 差几倍"不能用**；修好 mmn 对接、放开解缠迭代后再比。

## 3. 人工参数漏算：成立（代码 bug）
- `manual_parameter_count` 只来自 `resolve_parameters` 的 opts；`--target window:...` 不计入。通宵报告中明确给了窗口的 `*_xgap_ov`、`*_metal_ov` 均显示 `manual=[]`。STATUS 中 "manual=0/1" 的说法据此偏乐观。

## 4. InP 6.15、CaO 1.38 未复现：不是退步，是目标不同
- `--target auto` 的 CaO 选 nw=3、InP 选 nw=4、GaP nw=7：auto 选的是**孤立价带**（最容易的子空间）。CaO 0.302、InP 0.702 meV 属这一类。
- 跨带隙目标窗（真正难的）：InP 2.107 meV（已改善）、CaO 21.43 meV（仍不过）。

## 5. 各提交说法
- `4dbbd2e`/`65a9132` `--target auto`：能跑且 7/7 <1 meV 属实，但**只覆盖孤立价带**，不等于"给目标物理空间就自动"。`8fca610` 写成"零人工参数 7/7"需加此限定。
- `65a9132` 自称 InP 默认 2.455 meV：通宵实测 InP 跨带隙 2.107/2.095 meV，同量级，**基本支持**；TBG76 2.292 meV 与 ov3 一致，**支持**（但在 1 meV 门槛下 report 为 quality_failed）。
- `0cf83ec` Fe_up nw=18：通宵 Fe_up 仍 nw=14、20.71 meV，**未见证据**。
- `6836cc7` 失败诊断：2026907 未用上；通宵报告是否含 `diagnosis` 字段未逐一核对，**待补**。
- `8fca610` STATUS 写 W `3.956 meV PASSED`：通宵 ov1/ov7 实测均为 **5.71 meV failed**，3.956 来源未找到（可能在 2028738 中），**暂不采信**。

## 待跑（12-10 10:40 qstat）
2028737 p8-tbglrg（≤6h）、2028738 p8-5mev（≤4h）、2028748 p8-11164（≤3h）、2028751 p8-caofe（≤2h）。

## Codex 复核

以下路径均相对于 w003 的 autowannier-data/。第 1、3 项涉及本人参与的作业和代码，属于回查原始记录。

1. **7/13 成立于指定的 13 个目标、按全部目标带 RMS ≤5 meV 事后计数。** 逐读 p7-overnight-1210/{ov1-metal,ov2-xgap,ov4-defect}/out/*/report.json。达标的是 InP 2.107、O₂Pb₂ 2.736、AsB 3.469、hBN count:4 2.003、MoS₂ d 带 0.136、Fe_dn 2.392、InPd 2.976。其余为 W 5.710、Si63 缺陷窗 6.491、Fe_up 20.709、CaO 21.434、Cu4Sc2 77.061、AgSc 117.628。原作业有自己的验收门槛，Fe_dn 的原状态即 quality_failed。也不能将 7/13 写成 Ef±2 eV RMS 通过率：O₂Pb₂ 在该口径为 30.279，hBN 为 null。通宵 runner.py 调主工作树入口，报告含新版 diagnosis；2026907 的 run.pbs 明确调 ./code/autowannier 快照。可以区别两批，runner 未固定提交号。
2. **纠缠体系的这批结果不足以支持方法排名，已在 MMN 定位到具体坏块。** 直接读取 shared-w90-1210/{InP,CaO}/wannier90/aw.mmn，两者首个邻接块均为 (k=1,k′=2,G=0)。对原始复矩阵做 SVD，最大奇异值分别为 1.325712 和 16.114492。两组正交归一 Bloch 态间的重叠矩阵最大奇异值应 ≤1。快照的 w90_overlaps 调 kmesh.jl 的 get_overlap，以中点 S 和轨道位置相位近似有限步长重叠，再写入 MMN。该近似产生的输入已违反此界，现有证据不能同时判定 AMN 损坏。对应 wout 的 ΩI 分别为 −5.292233、−410.903158 Å²。明确打印解缠未收敛的共四个（含 InP、CaO，另两个是 Fe_dn、W）；Fe_up 目录仅有输入，win 两个迭代上限均为零，无可评分的 W90 输出。
3. **7 个 auto 报告均明确选中孤立价带。** ov6-auto-all/out 下七份 report.json 的 target_source 均为 auto (isolated_valence, largest boundary gap)，manual_parameter_count 均为 0。全部目标 RMS（meV）为 GaP 0.687、AsB 0.721、O₂Pb₂ 0.371、InP 0.702、CaO 0.302、hBN 0.241、MoS₂ 0.230。另查 ov2-xgap/run.py 显式传 InP 的 window:-1.5,1.5 和 CaO 的 window:-2.0,2.0，两份报告仍记 0。该统计漏计人工指定目标窗，不能据此声称全流程零人工输入。
4. **W 的 3.956 有原始出处，撤销“无来源”。** p6-sprint-1210/pdwf_joint/out/W_pdwf_joint_p6/report.json 记录 status=passed、全部目标 RMS 3.9558507918、Ef±2 RMS 3.9501022606 meV。更早 p5-pdwf-1210/metal/out/W_3D_metal_pdwf/report.json 的候选有相同 RMS，但整次状态为 quality_failed。p8-finalize-1210/pass5mev/out/W_metal_5mev/report.json 也记录 passed、3.9558505867 meV。通宵 ov1/ov7 的 5.710 属另外两次运行，保留在该批统计中。文档出处为 w003 主代码库 8fca610 的 STATUS 记录。
