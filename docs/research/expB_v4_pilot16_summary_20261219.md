# Experiment B — V4 16-System Pilot Summary (W2–W4, 2026-12-19)

Zero manual solver parameters (`--target` + `--tolerance-meV` only). All metrics are post-run off-grid (`expB_eval_offgrid.json`) vs Experiment A (`docs/data/results.csv`) and Experiment B V3 (`docs/data/expB_pilot_v3_summary_20261218.csv`).

## Headline Metrics (16/16 Pilot Systems)
- **Zero spurious & zero missing bands (`0/0`)**: **13/16**
- **Off-grid RMS <= Experiment A**: **10/16**
- **Total build time (V4 vs Exp-A)**: **24900.5 s vs 21588.3 s** (**1.15×**; down from V3's 2.86× across the same 16 systems)
- **Task 3 Regressions Fixed**: `Gr_GB_21p79` (`3.093 -> 0.6304 meV`, `0.374×` Exp-A), `TBG148` (`2.541 -> 1.2223 meV`)
- **Top Cost Reductions (W3 -> W4)**: `GaP_4x4x4` (`7291 s -> 3389.3 s`), `tMoS2_7p34` (`4867 s -> 2060.4 s`), `aSi_216` (`5697.8 s -> 4125.8 s`)

## System-by-System Comparison

| System | Wave | Exp-A RMS | V4 RMS | V4 Max | sp/ms | Exp-A NW | V4 NW | V4 k-mesh | Exp-A t (s) | V4 t (s) | Time Ratio | rc | Notes |
| :--- | :---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | :--- |
| `TBG76` | V4W4 | 2.0953 | 0.4917 | 1.2802 | 0/0 | 40 | 81 | `6x6x1` | 558.75 | 640.84 | 1.147× | 0 | - |
| `TBG148` | V4W4 | 1.3593 | 1.2223 | 3.8208 | 0/0 | 48 | 41 | `9x9x1` | 789.63 | 1214.17 | 1.538× | 0 | - |
| `tMoS2_7p34` | V4W4 | 6.4775 | 8.3310 | 33.7677 | 0/0 | 16 | 30 | `6x6x1` | 795.47 | 2060.44 | 2.590× | 3 | - |
| `TBG1084_relaxed` | V4W4 | 0.3227 | 2.7943 | 10.7354 | 0/0 | 32 | 8 | `6x6x1` | 1101.88 | 986.18 | 0.895× | 0 | - |
| `MoS2_8x8_Vs` | V4W4 | 0.8693 | 1.7322 | 10.5217 | 0/0 | 16 | 8 | `6x6x1` | 568.60 | 576.22 | 1.013× | 0 | - |
| `hBN_10x10_Vb` | V4W2 | 0.5465 | 0.5834 | 2.0306 | 0/0 | 16 | 24 | `6x6x1` | 434.20 | 409.76 | 0.944× | 0 | - |
| `GaP_4x4x4` | V4W4 | 2.9581 | 2.4648 | 9.7557 | 0/0 | 32 | 84 | `5x5x5` | 3017.81 | 3389.32 | 1.123× | 3 | - |
| `GaP_4x4x4_Vp` | V4W4 | 9.4720 | 0.9345 | 2.0754 | 0/0 | 8 | 64 | `4x4x4` | 561.17 | 1140.20 | 2.032× | 0 | - |
| `Diamond_4x4x4_NV` | V4W4 | 1.3029 | 0.2888 | 1.0831 | 0/0 | 16 | 5 | `4x4x4` | 1231.56 | 2237.21 | 1.817× | 0 | - |
| `Si_4x4x4_VSi` | V4W2 | 0.1418 | 0.1362 | 0.3022 | 0/0 | 6 | 5 | `4x4x4` | 806.89 | 803.32 | 0.996× | 0 | - |
| `Cu_4x4x4_Ni` | V4W4 | 8.5859 | 32.2020 | 133.6663 | 1/16 | 192 | 58 | `4x4x4` | 5156.20 | 1327.70 | 0.257× | 3 | - |
| `Al_5x5x5_VAl` | V4W4 | 17.5987 | 23.9372 | 129.1526 | 214/27 | 112 | 99 | `2x2x2` | 2778.81 | 1492.04 | 0.537× | 3 | - |
| `MoS2_MoSe2_3p91` | V4W3 | 0.7744 | 0.0294 | 0.0794 | 0/0 | 16 | 62 | `6x6x1` | 967.19 | 2214.79 | 2.290× | 0 | - |
| `Gr_GB_21p79` | V4W4 | 2.2821 | 0.6304 | 2.2230 | 0/0 | 40 | 12 | `6x6x1` | 836.33 | 312.69 | 0.374× | 0 | - |
| `aSi_216` | V4W4 | 13.0295 | 0.5422 | 1.8631 | 0/0 | 32 | 107 | `5x5x5` | 1041.94 | 4125.75 | 3.960× | 0 | build_from_V4W4 (4125.75s, nw=107); offgrid_from_V4W3 (5697.8s, nw=108) while V4W4 eval_offgrid running |
| `SiGe_4x4x4` | V4W3 | 7.9520 | 7.2994 | 15.2379 | 1/3 | 48 | 20 | `4x4x4` | 941.92 | 1969.85 | 2.091× | 3 | - |

## Open Wave 5 Targets
- `tMoS2_7p34`: `exp_b_targets_38.json` aligned from `count:12` (`1581..1592`) to `bands:1585..1596` matching `eval_target_bands` (bands `1595..1596` had been unfrozen, causing the `33.8 meV` tail while `p50=0.8045 meV`).
- `Cu_4x4x4_Ni` & `Al_5x5x5_VAl` & `SiGe_4x4x4`: enabled `expand_num_band` when `nw_saturated` inside current `num_band`, 3D `X`-point inertia probing, sparse `nb` headroom up to `384`, clean `split_joint_manifold`/`cg` during `nw_escalate` & `nb_expand`, and `global_no_gain_streak` reset across new meshes/outer Hilbert spaces.
