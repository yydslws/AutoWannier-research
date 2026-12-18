# 实验 B：纯物理目标自动化对照结果

- 运行目录：`/home/public/dftcourse3/liwensheng/runs-expB-pilot-v3-20261218`
- 统计范围：16 项（构建 PASS：9 项，离网评估：16 项）

## 核心对比表（实验 A 人工参考 vs 实验 B 纯物理目标自动）

| 体系 | 人工 RMS | 自动 RMS | 人工 W | 自动 W | 耗时比 | 自动恢复次数 | 人工介入 |
|---|---:|---:|---:|---:|---:|---:|---|
| TBG76 | 2.095 | 2.917 | 40 | 16 | 1.04 | 1 | 无 |
| TBG148 | 1.359 | 1.101 | 48 | 24 | 2.73 | 3 | 无 |
| tMoS2_7p34 | 6.478 | 16.799 | 16 | 28 | 2.62 | 4 | 无 |
| TBG1084_relaxed | 0.323 | 1.058 | 32 | 16 | 2.25 | 2 | 无 |
| MoS2_8x8_Vs | 0.869 | 1.732 | 16 | 8 | 1.28 | 1 | 无 |
| hBN_10x10_Vb | 0.546 | 0.306 | 16 | 36 | 2.22 | 3 | 无 |
| GaP_4x4x4 | 2.958 | 15.187 | 32 | 122 | 3.38 | 10 | 无 |
| GaP_4x4x4_Vp | 9.472 | 0.703 | 8 | 10 | 2.06 | 1 | 无 |
| Diamond_4x4x4_NV | 1.303 | 0.165 | 16 | 5 | 2.91 | 0 | 无 |
| Si_4x4x4_VSi | 0.142 | 0.136 | 6 | 5 | 2.81 | 4 | 无 |
| Cu_4x4x4_Ni | 8.586 | 30.116 | 192 | 137 | 2.16 | 5 | 无 |
| Al_5x5x5_VAl | 17.599 | 33.020 | 112 | 89 | 1.71 | 5 | 无 |
| MoS2_MoSe2_3p91 | 0.774 | 1.178 | 16 | 38 | 3.06 | 3 | 无 |
| Gr_GB_21p79 | 2.282 | 1.095 | 40 | 24 | 1.98 | 7 | 无 |
| aSi_216 | 13.030 | 2.241 | 32 | 108 | 10.17 | 9 | 无 |
| SiGe_4x4x4 | 7.952 | 8.866 | 48 | 30 | 7.46 | 9 | 无 |

## 完整诊断表（假带 / 漏带 / 最大误差 / 内存 / 恢复轨迹 / 失败记录）

| 体系 | 类别 | 物理目标 | 状态 | 假/漏带 | Max误差 meV | 峰值内存 GB | kmesh | chosen_phase | phases_run | 离网(剔除选点) | 失败/备注 |
|---|---|---|---|---:|---:|---:|---|---|---|---|---|
| TBG76 | 2D_moire | `count:4` | passed | 0/0 | 12.564 | 11.95 | 12x12x1 | refined_kmesh | default,refined_kmesh | 12(0) | - |
| TBG148 | 2D_moire | `count:4` | passed | 0/0 | 4.416 | 16.24 | 12x12x1 | recovery_nw_esc_1 | default,refined_kmesh,refined_kmesh_2,recovery_nw_esc_1 | 12(0) | - |
| tMoS2_7p34 | 2D_moire | `count:12` | quality_failed | 38/0 | 52.365 | 16.02 | 3x3x1 | polished_winner | default,router_nb_expand_1,router_nb_expand_2,recovery_subspace_unfreeze,polished_winner | 12(0) | ERR_QUALITY_FAILED |
| TBG1084_relaxed | 2D_moire | `count:4` | passed | 0/0 | 4.781 | 10.99 | 6x6x1 | recovery_nw_esc_1 | default,refined_kmesh,recovery_nw_esc_1 | 12(0) | - |
| MoS2_8x8_Vs | 2D_defect | `count:4` | passed | 0/0 | 10.522 | 13.40 | 6x6x1 | refined_kmesh | default,refined_kmesh | 12(0) | - |
| hBN_10x10_Vb | 2D_defect | `count:5` | passed | 0/0 | 0.869 | 12.21 | 6x6x1 | refined_kmesh | default,recovery_smv,recovery_joint,refined_kmesh | 12(0) | - |
| GaP_4x4x4 | 3D_semiconductor | `abs-window:6.0,6.45` | quality_failed | 0/2 | 45.454 | 28.89 | 4x4x4 | router_nb_expand_1 | default,recovery_nw_esc_1,recovery_nw_esc_2,router_nb_expand_1,router_nb_expand_2,recovery_nw_esc_3,recovery_smv,recovery_joint,recovery_k_selective_smooth_freeze,recovery_tail_joint,polished_winner | 12(0) | ERR_QUALITY_FAILED |
| GaP_4x4x4_Vp | 3D_defect | `abs-window:7.1,8.06` | passed | 0/0 | 2.100 | 11.20 | 4x4x4 | default | default,recovery_pdwf | 12(0) | - |
| Diamond_4x4x4_NV | 3D_defect | `abs-window:10.5,12.2` | passed | 0/0 | 0.505 | 9.19 | 4x4x4 | default | default | 12(0) | - |
| Si_4x4x4_VSi | 3D_defect | `abs-window:7.1,7.52` | passed | 0/0 | 0.302 | 9.25 | 4x4x4 | refined_kmesh | default,recovery_nw_esc_1,router_nb_expand_1,router_nb_expand_2,refined_kmesh | 12(0) | - |
| Cu_4x4x4_Ni | 3D_metal | `abs-window:6.975,7.475` | quality_failed | 5/9 | 272.598 | 23.19 | 4x4x4 | recovery_subspace_unfreeze | default,router_nb_expand_1,router_nb_expand_2,recovery_split_smooth_freeze,recovery_subspace_unfreeze,polished_winner | 12(0) | ERR_QUALITY_FAILED |
| Al_5x5x5_VAl | 3D_metal | `abs-window:7.913,8.313` | quality_failed | 28/14 | 105.603 | 16.19 | 2x2x2 | recovery_split_smooth_freeze | default,router_nb_expand_1,router_nb_expand_2,recovery_split_smooth_freeze,recovery_subspace_unfreeze,polished_winner | 12(0) | ERR_QUALITY_FAILED |
| MoS2_MoSe2_3p91 | 2D_heterobilayer | `abs-window:9.54,9.6` | quality_failed | 0/2 | 2.819 | 11.12 | 3x3x1 | default | default,router_nb_expand_1,router_nb_expand_2,polished_winner | 12(0) | ERR_QUALITY_FAILED |
| Gr_GB_21p79 | 2D_grain_boundary | `abs-window:7.98,8.78` | passed | 0/0 | 2.927 | 6.48 | 4x4x1 | recovery_nw_esc_3 | default,recovery_joint,recovery_nw_esc_1,recovery_nw_esc_2,router_nb_expand_1,router_nb_expand_2,refined_kmesh,recovery_nw_esc_3 | 12(0) | - |
| aSi_216 | 3D_amorphous | `abs-window:7.28,7.6` | quality_failed | 0/1 | 8.239 | 32.35 | 4x4x4 | polished_winner | default,recovery_nw_esc_1,router_nb_expand_1,router_nb_expand_2,recovery_nw_esc_2,polished_winner,recovery_smv,recovery_joint,recovery_k_selective_smooth_freeze,recovery_tail_joint | 12(0) | ERR_QUALITY_FAILED |
| SiGe_4x4x4 | 3D_alloy | `abs-window:6.75,7.1` | quality_failed | 0/4 | 26.450 | 16.42 | 4x4x4 | recovery_k_selective_smooth_freeze | default,router_nb_expand_1,router_nb_expand_2,recovery_subspace_unfreeze,refined_kmesh,recovery_nw_esc_1,recovery_nw_esc_2,recovery_nw_esc_3,recovery_k_selective_smooth_freeze,polished_winner | 12(0) | ERR_QUALITY_FAILED |
