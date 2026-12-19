# Experiment B — V4/V5 38-System Progress Snapshot (2026-12-19)

- **Evaluated**: **30/38** (`0/0` spurious/missing: **27/30**; off-grid RMS <= Exp-A: **17/30**)
- **Total build time across 30 evaluated systems (Auto Exp-B vs Exp-A)**: **77382.9 s vs 89180.9 s** (**0.87x**)
- **Off-grid pending**: 0 (``)
- **Queued / Running / Pending**: 8 systems remaining (`tMoS2_2p28, tMoS2_2p00, TBG11164, MoS2_58x58_VS, hBN_72x72_Vb_5x5, Cu_6x6x6_Ni, Cu_7x7x7_Ni, Si_11x11x11_VSi`)

| # | System | Category | Wave | Status | Exp-A RMS | Exp-B RMS | Exp-B Max | sp/ms | Exp-A NW | Exp-B NW | Exp-B k-mesh | Exp-A t (s) | Exp-B t (s) | Ratio | rc |
| ---: | :--- | :--- | :---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| 1 | `TBG76` | 2D_moire | V5 | evaluated | 2.0953 | 2.6548 | 8.1759 | 0/0 | 40 | 54 | `6x6x1` | 558.75 | 382.14 | 0.684x | 0 |
| 2 | `TBG148` | 2D_moire | V4W4 | evaluated | 1.3593 | 1.2223 | 3.8208 | 0/0 | 48 | 41 | `9x9x1` | 789.63 | 1214.17 | 1.538x | 0 |
| 3 | `tMoS2_7p34` | 2D_moire | V4W5 | evaluated | 6.4775 | 0.9304 | 5.8186 | 0/0 | 16 | 38 | `6x6x1` | 795.47 | 789.04 | 0.992x | 0 |
| 4 | `tMoS2_5p09` | 2D_moire | V4W5 | evaluated | 9.3798 | 0.9829 | 3.1294 | 0/0 | 24 | 14 | `3x3x1` | 887.33 | 561.06 | 0.632x | 0 |
| 5 | `Gr_hBN_3p50` | 2D_moire | V4W5 | evaluated | 2.2601 | 3.2182 | 13.1925 | 0/0 | 32 | 19 | `6x6x1` | 743.67 | 978.52 | 1.316x | 0 |
| 6 | `TBG1084` | 2D_moire | V4W5 | evaluated | 0.2864 | 1.9742 | 8.5681 | 0/0 | 32 | 12 | `6x6x1` | 3154.00 | 1081.81 | 0.343x | 0 |
| 7 | `TBG1084_relaxed` | 2D_moire | V4W4 | evaluated | 0.3227 | 2.7943 | 10.7354 | 0/0 | 32 | 8 | `6x6x1` | 1101.88 | 986.18 | 0.895x | 0 |
| 8 | `tMoS2_3p89` | 2D_moire | V4W5 | evaluated | 0.3827 | 0.0473 | 0.2441 | 0/0 | 24 | 16 | `6x6x1` | 1672.78 | 1830.85 | 1.094x | 0 |
| 9 | `tMoS2_3p89_relaxed` | 2D_moire | V4W5 | evaluated | 3.3310 | 0.2333 | 0.6245 | 0/0 | 16 | 16 | `3x3x1` | 1808.94 | 1261.02 | 0.697x | 0 |
| 10 | `tMoS2_2p88` | 2D_moire | V4W5 | evaluated | 1.3445 | 0.4684 | 1.6942 | 0/0 | 16 | 38 | `3x3x1` | 3743.78 | 2265.07 | 0.605x | 0 |
| 11 | `TBG3676` | 2D_moire | V5-B2 | evaluated | 0.0697 | 0.8793 | 2.9406 | 0/0 | 40 | 13 | `6x6x1` | 6170.56 | 4179.63 | 0.677x | 0 |
| 12 | `TBG3676_relaxed` | 2D_moire | V5-B2 | evaluated | 0.0776 | 0.5925 | 2.1587 | 0/0 | 40 | 13 | `6x6x1` | 6763.40 | 4049.68 | 0.599x | 0 |
| 13 | `tMoS2_2p28` | 2D_moire | PENDING | pending | 0.7817 | - | - | - | 24 | - | - | 4980.26 | - | - | - |
| 14 | `tMoS2_2p00` | 2D_moire | PENDING | pending | 1.1377 | - | - | - | 16 | - | - | 3703.20 | - | - | - |
| 15 | `TBG11164` | 2D_moire | PENDING | pending | 0.5305 | - | - | - | 32 | - | - | 11472.42 | - | - | - |
| 16 | `MoS2_8x8_Vs` | 2D_defect | V4W4 | evaluated | 0.8693 | 1.7322 | 10.5217 | 0/0 | 16 | 8 | `6x6x1` | 568.60 | 576.22 | 1.013x | 0 |
| 17 | `hBN_10x10_Vb` | 2D_defect | V4W2 | evaluated | 0.5465 | 0.5834 | 2.0306 | 0/0 | 16 | 24 | `6x6x1` | 434.20 | 409.76 | 0.944x | 0 |
| 18 | `MoS2_58x58_VS` | 2D_defect | PENDING | pending | 0.0000 | - | - | - | 3 | - | - | 9684.80 | - | - | - |
| 19 | `hBN_72x72_Vb_5x5` | 2D_defect | PENDING | pending | 0.0008 | - | - | - | 12 | - | - | 11071.50 | - | - | - |
| 20 | `GaP_4x4x4` | 3D_semiconductor | V4W4 | evaluated | 2.9581 | 2.4648 | 9.7557 | 0/0 | 32 | 84 | `5x5x5` | 3017.81 | 3389.32 | 1.123x | 3 |
| 21 | `GaP_4x4x4_Vp` | 3D_defect | V5 | evaluated | 9.4720 | 0.8190 | 1.8761 | 0/0 | 8 | 64 | `4x4x4` | 561.17 | 1471.70 | 2.623x | 0 |
| 22 | `3CSiC_4x4x4_VSi` | 3D_defect | V4W5 | evaluated | 0.0889 | 0.0629 | 0.1562 | 0/0 | 6 | 57 | `4x4x4` | 700.37 | 2449.88 | 3.498x | 0 |
| 23 | `Diamond_4x4x4_NV` | 3D_defect | V4W4 | evaluated | 1.3029 | 0.2888 | 1.0831 | 0/0 | 16 | 5 | `4x4x4` | 1231.56 | 2237.21 | 1.817x | 0 |
| 24 | `GaAs_4x4x4_VAs` | 3D_defect | V5 | evaluated | 5.1182 | 1.4356 | 6.9769 | 0/0 | 8 | 39 | `4x4x4` | 659.82 | 4175.74 | 6.329x | 0 |
| 25 | `Si_4x4x4_VSi` | 3D_defect | V4W2 | evaluated | 0.1418 | 0.1362 | 0.3022 | 0/0 | 6 | 5 | `4x4x4` | 806.89 | 803.32 | 0.996x | 0 |
| 26 | `Si_6x6x6_VSi` | 3D_defect | V4W5 | evaluated | 0.0475 | 0.0636 | 0.1454 | 0/0 | 6 | 12 | `3x3x3` | 3002.10 | 3677.03 | 1.225x | 0 |
| 27 | `Cu_4x4x4_Ni` | 3D_metal | V4W5 | evaluated | 8.5859 | 29.4761 | 298.7013 | 0/11 | 192 | 93 | `4x4x4` | 5156.20 | 8042.57 | 1.560x | 3 |
| 28 | `Al_5x5x5_VAl` | 3D_metal | V4W5 | evaluated | 17.5987 | 23.9372 | 129.1526 | 214/27 | 112 | 99 | `2x2x2` | 2778.81 | 1503.18 | 0.541x | 3 |
| 29 | `Cu_6x6x6_Ni` | 3D_metal | PENDING | pending | 17.8986 | - | - | - | 128 | - | - | 2649.43 | - | - | - |
| 30 | `Cu_7x7x7_Ni` | 3D_metal | PENDING | pending | 9.1457 | - | - | - | 192 | - | - | 5895.12 | - | - | - |
| 31 | `Si_8x8x8_VSi` | 3D_defect | V5-B2 | evaluated | 0.1529 | 0.4474 | 0.8008 | 0/0 | 6 | 24 | `1x1x1` | 18346.80 | 9015.33 | 0.491x | 0 |
| 32 | `MoS2_MoSe2_3p91` | 2D_heterobilayer | V4W3 | evaluated | 0.7744 | 0.0294 | 0.0794 | 0/0 | 16 | 62 | `6x6x1` | 967.19 | 2214.79 | 2.290x | 0 |
| 33 | `Gr_GB_21p79` | 2D_grain_boundary | V4W4 | evaluated | 2.2821 | 0.6304 | 2.2230 | 0/0 | 40 | 12 | `6x6x1` | 836.33 | 312.69 | 0.374x | 0 |
| 34 | `aSi_216` | 3D_amorphous | V4W4 | evaluated | 13.0295 | 0.5156 | 1.6589 | 0/0 | 32 | 107 | `5x5x5` | 1041.94 | 4125.75 | 3.960x | 0 |
| 35 | `SiGe_4x4x4` | 3D_alloy | V4W5 | evaluated | 7.9520 | 3.1992 | 7.9168 | 1/0 | 48 | 32 | `4x4x4` | 941.92 | 3906.84 | 4.148x | 3 |
| 36 | `tMoSe2_3p89` | 2D_moire | V4W5 | evaluated | 0.1890 | 0.0218 | 0.0808 | 0/0 | 12 | 30 | `6x6x1` | 2688.60 | 2761.36 | 1.027x | 0 |
| 37 | `Si_11x11x11_VSi` | 3D_defect | PENDING | pending | 0.0110 | - | - | - | 3 | - | - | 25954.98 | - | - | - |
| 38 | `TBG11164_relaxed` | 2D_moire | V5-B2 | evaluated | 0.0509 | 12.5222 | 19.6562 | 0/0 | 16 | 32 | `1x1x1` | 17250.39 | 6730.99 | 0.390x | 3 |
