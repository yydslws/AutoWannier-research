# 实验 B：纯物理目标自动化对照结果

- 运行目录：`/home/public/dftcourse3/liwensheng/runs-expB-pilot-v3-20261218`
- 统计范围：10 项（构建 PASS：8 项，离网评估：9 项）

## 核心对比表（实验 A 人工参考 vs 实验 B 纯物理目标自动）

| 体系 | 人工 RMS | 自动 RMS | 人工 W | 自动 W | 耗时比 | 自动恢复次数 | 人工介入 |
|---|---:|---:|---:|---:|---:|---:|---|
| TBG76 | 2.095 | 2.917 | 40 | 16 | 1.04 | 1 | 无 |
| TBG148 | 1.359 | 1.101 | 48 | 24 | 2.73 | 3 | 无 |
| tMoS2_7p34 | 6.478 | 16.799 | 16 | 28 | 2.62 | 4 | 无 |
| TBG1084_relaxed | 0.323 | 1.058 | 32 | 16 | 2.25 | 2 | 无 |
| MoS2_8x8_Vs | 0.869 | 1.732 | 16 | 8 | 1.28 | 1 | 无 |
| hBN_10x10_Vb | 0.546 | 0.306 | 16 | 36 | 2.22 | 3 | 无 |
| GaP_4x4x4_Vp | 9.472 | 0.703 | 8 | 10 | 2.06 | 1 | 无 |
| Si_4x4x4_VSi | 0.142 | 0.136 | 6 | 5 | 2.81 | 4 | 无 |
| MoS2_MoSe2_3p91 | 0.774 | - | 16 | 38 | 3.06 | 3 | 无 |
| Gr_GB_21p79 | 2.282 | 1.095 | 40 | 24 | 1.98 | 7 | 无 |

## 完整诊断表（假带 / 漏带 / 最大误差 / 内存 / 恢复轨迹 / 失败记录）

| 体系 | 类别 | 物理目标 | 状态 | 假/漏带 | Max误差 meV | 峰值内存 GB | kmesh | chosen_phase | phases_run | 离网(剔除选点) | 失败/备注 |
|---|---|---|---|---:|---:|---:|---|---|---|---|---|
| TBG76 | 2D_moire | `count:4` | passed | 0/0 | 12.564 | 11.95 | 12x12x1 | refined_kmesh | default,refined_kmesh | 12(0) | - |
| TBG148 | 2D_moire | `count:4` | passed | 0/0 | 4.416 | 16.24 | 12x12x1 | recovery_nw_esc_1 | default,refined_kmesh,refined_kmesh_2,recovery_nw_esc_1 | 12(0) | - |
| tMoS2_7p34 | 2D_moire | `count:12` | quality_failed | 38/0 | 52.365 | 16.02 | 3x3x1 | polished_winner | default,router_nb_expand_1,router_nb_expand_2,recovery_subspace_unfreeze,polished_winner | 12(0) | ERR_QUALITY_FAILED |
| TBG1084_relaxed | 2D_moire | `count:4` | passed | 0/0 | 4.781 | 10.99 | 6x6x1 | recovery_nw_esc_1 | default,refined_kmesh,recovery_nw_esc_1 | 12(0) | - |
| MoS2_8x8_Vs | 2D_defect | `count:4` | passed | 0/0 | 10.522 | 13.40 | 6x6x1 | refined_kmesh | default,refined_kmesh | 12(0) | - |
| hBN_10x10_Vb | 2D_defect | `count:5` | passed | 0/0 | 0.869 | 12.21 | 6x6x1 | refined_kmesh | default,recovery_smv,recovery_joint,refined_kmesh | 12(0) | - |
| GaP_4x4x4_Vp | 3D_defect | `abs-window:7.1,8.06` | passed | 0/0 | 2.100 | 11.20 | 4x4x4 | default | default,recovery_pdwf | 12(0) | - |
| Si_4x4x4_VSi | 3D_defect | `abs-window:7.1,7.52` | passed | 0/0 | 0.302 | 9.25 | 4x4x4 | refined_kmesh | default,recovery_nw_esc_1,router_nb_expand_1,router_nb_expand_2,refined_kmesh | 12(0) | - |
| MoS2_MoSe2_3p91 | 2D_heterobilayer | `abs-window:9.54,9.6` | quality_failed | - | - | 11.12 | 3x3x1 | default | default,router_nb_expand_1,router_nb_expand_2,polished_winner | - | ERR_QUALITY_FAILED |
| Gr_GB_21p79 | 2D_grain_boundary | `abs-window:7.98,8.78` | passed | 0/0 | 2.927 | 6.48 | 4x4x1 | recovery_nw_esc_3 | default,recovery_joint,recovery_nw_esc_1,recovery_nw_esc_2,router_nb_expand_1,router_nb_expand_2,refined_kmesh,recovery_nw_esc_3 | 12(0) | - |

## 实验 C（`--target auto`）目标一致性独立审计

> 目标不一致体系仅评价目标选择合理性，不与实验 A/B 直接比较 RMS。

| 体系 | 实验 A 目标 | 实验 C 自动目标 | 目标一致 | 实验 C RMS | 假/漏带 | 审计说明 |
|---|---|---|:---:|---:|---:|---|
| TBG76 | `4 bands [151..154]` | `[6.253,10.253]` | 否 | 8.544 | 0/5 | kind_mismatch(win=[6.253361362354546, 10.253361362354546], bands=None) |
| TBG148 | `4 bands [295..298]` | `[6.261,10.261]` | 否 | 23.664 | 0/21 | kind_mismatch(win=[6.260602387322029, 10.26060238732203], bands=None) |
| tMoS2_7p34 | `12 bands [1585..1596]` | `bands 1586..1586` | 否 | 3.345 | 0/0 | bands=1586..1586 vs A=1585..1596 |
| TBG1084_relaxed | `4 bands [2167..2170]` | `bands 2167..2170` | 是 | 9.256 | 0/10 | bands=2167..2170 vs A=2167..2170 |
| MoS2_8x8_Vs | `4 bands [828..831]` | `defect-extract` | 否 | 0.003 | 0/17 | mode=defect-extract |
| hBN_10x10_Vb | `5 bands [396..400]` | `defect-extract` | 否 | 3.438 | 0/45 | mode=defect-extract |
| GaP_4x4x4_Vp | `3 bands [-0.250,+0.710] eV` | `defect-extract` | 否 | 5.340 | 0/3 | mode=defect-extract |
| Si_4x4x4_VSi | `3 bands [-0.314,+0.106] eV` | `defect-extract` | 否 | 0.271 | 0/1 | mode=defect-extract |
| MoS2_MoSe2_3p91 | `6-7 bands [+0.578,+0.638] eV` | `bands 3640..3640` | 否 | 1.358 | 0/0 | kind_mismatch(win=None, bands=1) |
| Gr_GB_21p79 | `2-4 bands [-0.401,+0.399] eV` | `bands 505..510` | 否 | 113.092 | 0/0 | kind_mismatch(win=None, bands=6) |
