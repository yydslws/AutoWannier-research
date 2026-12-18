# 实验 B：纯物理目标自动化对照结果

- 运行目录：`/home/public/dftcourse3/liwensheng/runs-expB-pilot-v2-20261218`
- 统计范围：15 项（构建 PASS：4 项，离网评估：15 项）

## 核心对比表（实验 A 人工参考 vs 实验 B 纯物理目标自动）

| 体系 | 人工 RMS | 自动 RMS | 人工 W | 自动 W | 耗时比 | 自动恢复次数 | 人工介入 |
|---|---:|---:|---:|---:|---:|---:|---|
| TBG76 | 2.095 | 3.564 | 40 | 54 | 1.49 | 3 | 无 |
| TBG148 | 1.359 | 0.738 | 48 | 36 | 5.81 | 8 | 无 |
| tMoS2_7p34 | 6.478 | 9.520 | 16 | 15 | 1.28 | 3 | 无 |
| TBG1084_relaxed | 0.323 | 2.794 | 32 | 8 | 2.64 | 4 | 无 |
| MoS2_8x8_Vs | 0.869 | 0.678 | 16 | 54 | 1.22 | 3 | 无 |
| hBN_10x10_Vb | 0.546 | 7.142 | 16 | 8 | 1.77 | 6 | 无 |
| GaP_4x4x4 | 2.958 | 17.927 | 32 | 24 | 1.07 | 5 | 无 |
| GaP_4x4x4_Vp | 9.472 | 0.703 | 8 | 10 | 2.08 | 1 | 无 |
| Si_4x4x4_VSi | 0.142 | 11.996 | 6 | 5 | 0.83 | 3 | 无 |
| Cu_4x4x4_Ni | 8.586 | 16.111 | 192 | 71 | 1.27 | 3 | 无 |
| Al_5x5x5_VAl | 17.599 | 31.611 | 112 | 73 | 1.16 | 3 | 无 |
| MoS2_MoSe2_3p91 | 0.774 | 1.178 | 16 | 38 | 1.84 | 2 | 无 |
| Gr_GB_21p79 | 2.282 | 159.830 | 40 | 8 | 0.29 | 3 | 无 |
| aSi_216 | 13.030 | 3.978 | 32 | 48 | 2.20 | 2 | 无 |
| SiGe_4x4x4 | 7.952 | 38.174 | 48 | 12 | 1.23 | 2 | 无 |

## 完整诊断表（假带 / 漏带 / 最大误差 / 内存 / 恢复轨迹 / 失败记录）

| 体系 | 类别 | 物理目标 | 状态 | 假/漏带 | Max误差 meV | 峰值内存 GB | kmesh | chosen_phase | phases_run | 离网(剔除选点) | 失败/备注 |
|---|---|---|---|---:|---:|---:|---|---|---|---|---|
| TBG76 | 2D_moire | `count:4` | passed | 0/0 | 12.615 | 12.77 | 6x6x1 | recovery_nw_esc_1 | default,recovery_smv,recovery_joint,recovery_nw_esc_1 | 12(0) | - |
| TBG148 | 2D_moire | `count:4` | passed | 0/0 | 3.272 | 18.17 | 12x12x1 | refined_kmesh_nw_esc | default,recovery_smv,recovery_joint,recovery_nw_esc_1,recovery_k_selective_smooth_freeze,recovery_tail_joint,refined_kmesh,refined_kmesh_2,refined_kmesh_nw_esc | 12(0) | - |
| tMoS2_7p34 | 2D_moire | `count:4` | quality_failed | 0/0 | 34.109 | 8.64 | 3x3x1 | recovery_joint | default,recovery_joint,recovery_nw_esc_1,recovery_k_selective_smooth_freeze | 12(0) | ERR_QUALITY_FAILED |
| TBG1084_relaxed | 2D_moire | `count:4` | quality_failed | 0/0 | 10.735 | 11.57 | 6x6x1 | refined_kmesh | default,recovery_joint,recovery_nw_esc_1,recovery_k_selective_smooth_freeze,refined_kmesh | 12(0) | ERR_QUALITY_FAILED |
| MoS2_8x8_Vs | 2D_defect | `count:4` | passed | 0/0 | 2.760 | 10.21 | 3x3x1 | recovery_nw_esc_1 | default,recovery_smv,recovery_joint,recovery_nw_esc_1 | 12(0) | - |
| hBN_10x10_Vb | 2D_defect | `count:4` | quality_failed | 0/0 | 20.555 | 14.44 | 3x3x1 | recovery_joint | default,recovery_smv,recovery_joint,recovery_nw_esc_1,recovery_k_selective_smooth_freeze,recovery_tail_joint,refined_kmesh | 12(0) | ERR_QUALITY_FAILED |
| GaP_4x4x4 | 3D_semiconductor | `abs-window:6.0,6.45` | quality_failed | 0/2 | 40.797 | 13.59 | 4x4x4 | recovery_k_selective_smooth_freeze | default,recovery_smv,recovery_joint,recovery_nw_esc_1,recovery_k_selective_smooth_freeze,recovery_tail_joint | 12(0) | ERR_QUALITY_FAILED |
| GaP_4x4x4_Vp | 3D_defect | `abs-window:7.1,8.06` | passed | 0/0 | 2.100 | 10.83 | 4x4x4 | default | default,recovery_pdwf | 12(0) | - |
| Si_4x4x4_VSi | 3D_defect | `abs-window:7.1,7.52` | quality_failed | 0/0 | 26.836 | 6.44 | 2x2x2 | recovery_k_selective_smooth_freeze | default,recovery_joint,recovery_nw_esc_1,recovery_k_selective_smooth_freeze | 12(0) | ERR_QUALITY_FAILED |
| Cu_4x4x4_Ni | 3D_metal | `abs-window:6.975,7.475` | quality_failed | 0/24 | 66.412 | 15.09 | 4x4x4 | recovery_nw_esc_1 | default,recovery_nw_esc_1,recovery_split_smooth_freeze,recovery_subspace_unfreeze | 12(0) | ERR_QUALITY_FAILED |
| Al_5x5x5_VAl | 3D_metal | `abs-window:7.913,8.313` | quality_failed | 124/10 | 109.376 | 15.09 | 2x2x2 | recovery_subspace_unfreeze | default,recovery_nw_esc_1,recovery_split_smooth_freeze,recovery_subspace_unfreeze | 12(0) | ERR_QUALITY_FAILED |
| MoS2_MoSe2_3p91 | 2D_heterobilayer | `abs-window:9.54,9.6` | quality_failed | 0/2 | 2.819 | 14.59 | 3x3x1 | default | default,recovery_nw_esc_1,recovery_subspace_unfreeze | 12(0) | ERR_QUALITY_FAILED |
| Gr_GB_21p79 | 2D_grain_boundary | `abs-window:7.98,8.78` | quality_failed | 1/2 | 525.381 | 4.41 | 2x2x1 | default | default,recovery_joint,recovery_nw_esc_1,recovery_k_selective_smooth_freeze | 12(0) | ERR_QUALITY_FAILED |
| aSi_216 | 3D_amorphous | `abs-window:7.28,7.6` | quality_failed | 6/0 | 13.941 | 13.29 | 4x4x4 | recovery_tail_joint | default,recovery_k_selective_smooth_freeze,recovery_tail_joint | 12(0) | ERR_QUALITY_FAILED |
| SiGe_4x4x4 | 3D_alloy | `abs-window:6.75,7.1` | quality_failed | 0/20 | 61.291 | 11.48 | 2x2x2 | recovery_subspace_unfreeze | default,recovery_nw_esc_1,recovery_subspace_unfreeze | 12(0) | ERR_QUALITY_FAILED |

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
| GaP_4x4x4 | `1-5 bands [-1.100,-0.650] eV` | `primitive-unfold` | 否 | - | - | mode=primitive-unfold |
| GaP_4x4x4_Vp | `3 bands [-0.250,+0.710] eV` | `defect-extract` | 否 | 5.340 | 0/3 | mode=defect-extract |
| Si_4x4x4_VSi | `3 bands [-0.314,+0.106] eV` | `defect-extract` | 否 | 0.271 | 0/1 | mode=defect-extract |
| Cu_4x4x4_Ni | `12-20 bands [-0.250,+0.250] eV` | `[6.770,7.910]` | 否 | 39.799 | 2/26 | win=[6.770,7.910] vs A=[6.975,7.475] (IoU=0.44) |
| Al_5x5x5_VAl | `33-58 bands [-0.200,+0.200] eV` | `[8.109,8.244]` | 否 | 12.265 | 90/5 | win=[8.109,8.244] vs A=[7.913,8.313] (IoU=0.34) |
| MoS2_MoSe2_3p91 | `6-7 bands [+0.578,+0.638] eV` | `bands 3640..3640` | 否 | 1.358 | 0/0 | kind_mismatch(win=None, bands=1) |
| Gr_GB_21p79 | `2-4 bands [-0.401,+0.399] eV` | `bands 505..510` | 否 | 113.092 | 0/0 | kind_mismatch(win=None, bands=6) |
| aSi_216 | `9-12 bands [-0.157,+0.163] eV` | `bands 430..433` | 否 | 35.576 | 0/14 | kind_mismatch(win=None, bands=4) |
| SiGe_4x4x4 | `1-4 bands [-0.497,-0.147] eV` | `[6.250,7.024]` | 否 | 45.873 | 0/66 | win=[6.250,7.024] vs A=[6.750,7.100] (IoU=0.32) |
