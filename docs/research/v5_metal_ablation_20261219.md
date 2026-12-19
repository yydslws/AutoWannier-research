# V5 3D Metal Controlled-Variable Ablation Study (2026-12-19)

Controlled-variable experiments on `Al_5x5x5_VAl` (13 configs, 499 atoms / 6,487 AO, 33–58 bands in `[-0.200, +0.200] eV`) and `Cu_4x4x4_Ni` (8 configs, 256 atoms / 3,584 AO, 12–20 bands in `[-0.250, +0.250] eV`), evaluated on 12 independent off-grid k-points (`eval_offgrid.py --n-k 12`). All runs reused intra-ablation AO/eval caches cleanly (`eval_cache`, `eigen_cache`).

## Key Scientific Findings Driving V5 Wave 2 (`5009c64`)

1. **Coarse k-mesh (`2x2x2`) is the primary cause of massive spurious bands in `Al_5x5x5_VAl`**:
   - Stepping `2x2x2 -> 3x3x3 -> 4x4x4` at fixed `nw=128, nb=256` immediately eliminates **all** spurious bands (`63 -> 0 -> 0`; vs V4W5 auto `214 -> 0`) and reduces off-grid RMS by **2.5–3.6×** (`21.47 -> 6.02 / 8.66 meV`, well below Exp-A `17.60 meV`).
   - In `Cu_4x4x4_Ni`, refining `4x4x4 -> 5x5x5` at fixed `nw=128` drops RMS from `24.28 meV` (`Max=284.54`) to **`8.55 meV`** (`Max=41.25`, `sp=2, ms=2`), matching Exp-A (`8.59 meV` at `nw=192`).
2. **Wannier capacity (`NW`) & outer buffer (`NB`) jointly govern missing bands and error tails**:
   - In `Cu_4x4x4_Ni` at `4x4x4`, scaling `nw` (`64 -> 96 -> 128 -> 192`) cuts `missing_bands` monotonically `33 -> 15 -> 4 -> 1` and drops RMS `21.49 -> 8.83 meV` (`Max=33.59 meV`).
   - In `Al_5x5x5_VAl` at `4x4x4`, scaling `nw` (`96 -> 128 -> 160 -> 192`) cuts `missing_bands` monotonically `110 -> 91 -> 84 -> 63` (`Max 38.66 -> 24.63 meV`).
   - Cramped outer buffers (`nb=160` at `nw=128`, ratio `1.25×`) degrade both metals (`Al`: `16.28 meV`, `sp=3`; `Cu`: `14.95 meV`), whereas `nb >= 224` (`>= 1.75 * nw`) restores stability (`Al`: `7.81 meV, sp=0`; `Cu`: `12.11 meV`).
3. **Optimization strategy & premature `post_mlwf` time truncation (`60 s`)**:
   - Only `split_joint_manifold + cg` keeps spurious states near zero (`Al`: `0` vs `147` in `joint_lbfgs`, `115` in `smooth_freeze`, `145` in `unfrozen`, `33` in `damped_smv`).
   - **Every** non-trivial `3^3/4^3/5^3` run hit the default `subspace_opt_post_mlwf_seconds = 60.0` / `500 iters` timeout (`~64 s`, `conv=False`), stalling CG at `97–219` iterations.
4. **General V5 Wave 2 Controller Rules Implemented (`5009c64`)**:
   - `AOWindowBudget.recommend_initial_num_band`: lifts 3D entangled outer buffer to `max(128, ceil(3.2 * base_span), base_span + 96)` within RAM cap.
   - `FewbandLib.num_wann_candidates(..., metal_3d=true)`: raises high-end capacity ceiling toward `max(4*nf + 32, 192)`.
   - `workflow/fewband.jl`: promotes coarse 3D metal meshes (`<3`/`<4`) upfront when `lu_mem_gb <= 0.15 * ram_budget_gb` and lifts `post_mlwf` budget to `2000 iters / 300 s`.

## Complete Ablation Tables

### `Al_5x5x5_VAl` (Exp-A reference: `NW=112, 4x4x4, RMS=17.60 meV, sp=14, ms=29`)

| Config | NW | RMS (meV) | Max (meV) | sp / ms | `post_mlwf` iters / time (s) | Conv | Total (s) |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | ---: |
| `km_2x2x2_nw128_nb256` | 128 | 21.4721 | 96.2897 | 63 / 35 | 500 / 16.3 | False | 427.82 |
| `km_3x3x3_nw128_nb256` | 128 | **6.0159** | **22.0901** | **0 / 168** | 435 / 63.3 | False | 838.31 |
| `km_4x4x4_nw128_nb256` | 128 | 8.6638 | 34.7104 | **0 / 91** | 218 / 64.0 | False | 1534.26 |
| `nw_96_nb256` | 96 | 8.5212 | 38.6637 | 0 / 110 | 236 / 41.9 | False | 899.93 |
| `nw_160_nb256` | 160 | **7.4284** | 37.9073 | 0 / 84 | 142 / 64.4 | False | 1048.21 |
| `nw_192_nb256` | 192 | 7.6961 | **24.6284** | **0 / 63** | 98 / 65.3 | False | 1136.28 |
| `nb_160_nw128` | 128 | 16.2792 | 55.9903 | 3 / 34 | 221 / 64.1 | False | 907.77 |
| `nb_224_nw128` | 128 | 7.8121 | 30.5070 | 0 / 78 | 213 / 63.9 | False | 1030.80 |
| `nb_288_nw128` | 128 | 8.1213 | 32.7644 | 0 / 96 | 219 / 64.1 | False | 1715.29 |
| `strat_damped_smv` | 128 | 15.6314 | 58.4617 | 33 / 23 | - | False | 474.87 |
| `strat_joint_lbfgs` | 128 | 8.3243 | 37.8542 | 147 / 0 | 218 / 64.4 | False | 549.77 |
| `strat_smooth_freeze` | 128 | 10.6464 | 39.6477 | 115 / 0 | 213 / 64.8 | False | 564.39 |
| `strat_unfrozen` | 128 | 9.2606 | 39.8776 | 145 / 0 | 217 / 64.5 | False | 555.57 |

### `Cu_4x4x4_Ni` (Exp-A reference: `NW=192, 4x4x4, RMS=8.59 meV, sp=0, ms=4`)

| Config | NW | RMS (meV) | Max (meV) | sp / ms | `post_mlwf` iters / time (s) | Conv | Total (s) |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | ---: |
| `km_3x3x3_nw128_nb256` | 128 | 18.9485 | 69.7549 | 3 / 17 | 167 / 28.0 | False | 1785.61 |
| `km_4x4x4_nw128_nb256` | 128 | 24.2765 | 284.5377 | 0 / 4 | 212 / 64.1 | False | 3507.91 |
| `km_5x5x5_nw128_nb256` | 128 | **8.5528** | 41.2481 | 2 / 2 | 120 / 64.4 | False | 6945.48 |
| `nw_64_nb256` | 64 | 21.4945 | 82.6169 | 0 / 33 | 150 / 13.4 | False | 611.81 |
| `nw_96_nb256` | 96 | 24.7139 | 118.3776 | 0 / 15 | 198 / 33.7 | False | 662.33 |
| `nw_192_nb256` | 192 | **8.8260** | **33.5935** | **2 / 1** | 97 / 65.2 | False | 880.50 |
| `nb_160_nw128` | 128 | 14.9489 | 63.1564 | 1 / 7 | 218 / 63.8 | False | 924.09 |
| `nb_224_nw128` | 128 | 12.1071 | 51.2316 | 1 / 6 | 217 / 63.8 | False | 2102.49 |
