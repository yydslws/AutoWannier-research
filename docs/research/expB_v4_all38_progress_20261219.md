# Experiment B — V4/V5 38-System Progress Snapshot (2026-12-19)

- **Evaluated**: **34/38** (`0/0` spurious/missing: **28/34**; off-grid RMS <= Exp-A: **21/34**)
- **Total build time across 34 evaluated systems (Auto Exp-B vs Exp-A)**: **182001.7 s vs 119354.5 s** (**1.52x**)
- **Off-grid pending**: 0
- **Remaining**: 4 systems (`tMoS2_2p00, MoS2_58x58_VS, Cu_7x7x7_Ni, Si_11x11x11_VSi`; 0 running; `Cu_7x7x7_Ni_d1` hit 12h walltime at 3x3x3 lbfgs Iter 300, `MoS2_58x58_VS` V6.1 hit FP32 2N inertia odd-parity guard `neg=87473` after solving 151k AO cleanly, `Si_11x11x11_VSi` confirmed 88 GiB 3D complex-k OOM boundary)

## Notable Updates This Sync
- `tMoS2_2p28` (V6 `2059075`): **`0.2489 meV (Max=1.6524, 0/3 besc=3, nw=14, 6x6x1, 20435.66 s, MaxRSS=35.69 GB, rc=0)`** — same **3.1x** better RMS vs Exp-A as V5, **`4,960 s` faster (`-19.5%`)**.
- `TBG11164_relaxed_d1` (V6 `2059082`): SIGKILL `137` at `6:49:58` (`MaxRSS=62.85 GB`) after 120 opt iters; V5-B2 passing model (`0.5351 meV, 0/0, nw=12, 6x6x1`) remains active.
- `Cu_6x6x6_Ni` (V6): **`7.4865 meV (Max=50.0895, sp/ms=36/1 besc=1, nw=179, nb=281, 4x4x4, 25741.77 s, MaxRSS=31.85 GB, rc=3)`** — cuts RMS nearly in half vs V5W2 (`13.84 -> 7.49 meV`, **`2.39x`** better than Exp-A `17.90 meV`) and collapses missing bands **`65 -> 1`** (0 non-boundary missing!).
- `MoS2_58x58_VS` (V6.1 `2059105`, 151,367 AO): **solved cleanly** (`max_eig_residual=3.76e-10`, `solve_seconds=4172.4 s`, `peak_lu=8.68 GB`, `ef=8.32196 eV`), then aborted at `workflow/inertia.jl:191` (`FP32 2N inertia odd/mismatch neg=87473 pos=215261; skipping FP64 2N fallback to avoid OOM`).
- `TBG11164_relaxed` (V5-B2 `2058990`, 11,164 atoms / 145,132 AO): **`0.5351 meV (Max=1.7332, 0/0, nw=12, nb=60, 6x6x1, 30922.68 s, MaxRSS=61.91 GB, rc=0)`** — **`12,094×` compression** (`25%` smaller than Exp-A `nw=16`), smashing `[1,1,1]` `12.5222 meV` by **`23.4×`**!
- `Al_5x5x5_VAl` (V6.1): **`6.9112 meV (Max=22.2861, sp/ms=0/84 besc=18, nw=168, nb=263, 4x4x4, 5867.96 s, MaxRSS=26.98 GB, rc=3)`** — **best result ever**: beats V5W2 on RMS (`7.03->6.91`), Max (`29.31->22.29`), missing (`101->84`), NW (`187->168`), and time (`8802.6->5868.0 s`, **`-33.3%`**).
- `aSi_216` (V6.1): `0.5701 meV (Max=1.7403, 0/0, nw=107, 5x5x5, 3239.95 s, MaxRSS=31.23 GB, rc=0)` — restored cleanly from V6 `39/0` spurious regression and **886 s faster** than V4W4 (`4125.75 s`).
- `TBG11164_relaxed` (V5 `2058990`): `status=passed, nw=12` (`12,094×` compression, `30,922.7 s`); off-grid evaluation in progress.
- `tMoS2_2p28` (V5): `0.2489 meV (Max=1.6524, 0/3 besc=3, nw=14, 6x6x1, 25395.61 s, MaxRSS=34.74 GB, rc=0)` — **3.1× better RMS** and **1.7× smaller NW** than Exp-A (`0.7817 meV, nw=24`).
- `GaP_4x4x4_Vp` (V6): `1.1478 meV (Max=2.9792, 0/0, nw=20, nb=128, 4x4x4, 1179.64 s, MaxRSS=15.26 GB, rc=0)` — compressed **`64 -> 23 -> 20`** (**101.75×**, `3.2×` smaller than V5 `64`, `88.45 µs/kpt` = **`4.4×` faster interp**).
- `Al_5x5x5_VAl` (V6 composite loss): `8.0876 meV (Max=30.9041, sp/ms=69/0, nw=168, nb=263, fm=0.15 eV, 6147.74 s, MaxRSS=26.64 GB, rc=3)` — **30% faster** (`8802.6 -> 6147.7 s`) and **all 101 missing bands eliminated (`101 -> 0`)**, trading `101 ms` for `69 sp` (`ghost_weight=8.0, cov_spur=4.0` too soft vs `fm=0.15 eV`).
- `TBG76` (V6): `2.3380 meV (Max=7.6279, 0/0, nw=60, 6x6x1, 606.01 s, rc=0)` — rejected `nw=45/52` cleanly.
- `MoS2_MoSe2_3p91` (V6): `0.0978 meV (Max=0.3499, 0/1 besc=1, nw=19, nb=48, 9x9x1, 2353.34 s, MaxRSS=16.0 GB, rc=0)` — compressed **`62 -> 26 -> 19`** (**747×**, `89.7 µs/kpt`, `4×` faster interp) while rejecting `nw=14` and `nw=16` cleanly.
- `tMoS2_7p34` (V6): `0.9184 meV (Max=5.8379, 0/0, nw=38, 6x6x1, 985.72 s, MaxRSS=7.30 GB, rc=0)` — unified `is_compression_feasible` (`max_ratio=2.5`) rejected borderline `nw=28` (`max=7.68`) & `nw=33` (`max=5.65`) and cleanly rolled back to `nw=38`.
- `TBG1084_relaxed` (V6): `1.8285 meV (Max=7.9096, 0/0, nw=12, 6x6x1, 974.60 s, MaxRSS=11.92 GB, rc=0)` — `0.85 * tol` `refined_kmesh` safety margin eliminated premature `nw=8` early-stop (down from `2.7943 meV`).
- `Cu_4x4x4_Ni` (V5W2): `8.4669 meV (0/3, nw=234, nb=384, 4x4x4)` — beats Exp-A (`8.5859 meV, 0/4`).
- `Al_5x5x5_VAl` (V5W2): `7.0336 meV (0/101, nw=187, nb=384, 4x4x4)` — **2.5x** better RMS than Exp-A (`17.5987 meV`) with zero spurious bands.
- `Cu_6x6x6_Ni` (V5W2): `13.8423 meV (1/65, nw=94, nb=384, 4x4x4)` — beats Exp-A (`17.8986 meV, 0/76`) with smaller `nw=94` vs `128`.
- `hBN_72x72_Vb_5x5` (V5-B2): `0.0974 meV (0/0, nw=4, nb=60, 1x1x1, MaxRSS=31.95 GB, rc=0)` — 10,367 atoms compressed **33,693x** (`3.0x` smaller than Exp-A `nw=12`).
- `TBG11164` (V5-B2, pre-`5009c64` `d78992c`): `29.6516 meV (0/0, nw=32, nb=64, 1x1x1, MaxRSS=65.97 GB, rc=3)` — completed without OOM.
- `Si_11x11x11_VSi`: hit PBS SIGKILL `137` at `3:26:54` (`MaxRSS=54.43 GB` on 88 GiB node; 3D complex-k 138k AO memory boundary).

| # | System | Category | Wave | Status | Exp-A RMS | Exp-B RMS | Exp-B Max | sp/ms | Exp-A NW | Exp-B NW | Exp-B k-mesh | Exp-A t (s) | Exp-B t (s) | Ratio | rc |
| ---: | :--- | :--- | :---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| 1 | `TBG76` | 2D_moire | V6 | evaluated | 2.0953 | 2.3380 | 7.6279 | 0/0 | 40 | 60 | `6x6x1` | 558.75 | 606.01 | 1.085x | 0 |
| 2 | `TBG148` | 2D_moire | V4W4 | evaluated | 1.3593 | 1.2223 | 3.8208 | 0/0 | 48 | 41 | `9x9x1` | 789.63 | 1214.17 | 1.538x | 0 |
| 3 | `tMoS2_7p34` | 2D_moire | V6 | evaluated | 6.4775 | 0.9184 | 5.8379 | 0/0 | 16 | 38 | `6x6x1` | 795.47 | 985.72 | 1.239x | 0 |
| 4 | `tMoS2_5p09` | 2D_moire | V4W5 | evaluated | 9.3798 | 0.9829 | 3.1294 | 0/0 | 24 | 14 | `3x3x1` | 887.33 | 561.06 | 0.632x | 0 |
| 5 | `Gr_hBN_3p50` | 2D_moire | V4W5 | evaluated | 2.2601 | 3.2182 | 13.1925 | 0/0 | 32 | 19 | `6x6x1` | 743.67 | 978.52 | 1.316x | 0 |
| 6 | `TBG1084` | 2D_moire | V4W5 | evaluated | 0.2864 | 1.9742 | 8.5681 | 0/0 | 32 | 12 | `6x6x1` | 3154.00 | 1081.81 | 0.343x | 0 |
| 7 | `TBG1084_relaxed` | 2D_moire | V6 | evaluated | 0.3227 | 1.8285 | 7.9096 | 0/0 | 32 | 12 | `6x6x1` | 1101.88 | 974.60 | 0.884x | 0 |
| 8 | `tMoS2_3p89` | 2D_moire | V4W5 | evaluated | 0.3827 | 0.0473 | 0.2441 | 0/0 | 24 | 16 | `6x6x1` | 1672.78 | 1830.85 | 1.094x | 0 |
| 9 | `tMoS2_3p89_relaxed` | 2D_moire | V4W5 | evaluated | 3.3310 | 0.2333 | 0.6245 | 0/0 | 16 | 16 | `3x3x1` | 1808.94 | 1261.02 | 0.697x | 0 |
| 10 | `tMoS2_2p88` | 2D_moire | V4W5 | evaluated | 1.3445 | 0.4684 | 1.6942 | 0/0 | 16 | 38 | `3x3x1` | 3743.78 | 2265.07 | 0.605x | 0 |
| 11 | `TBG3676` | 2D_moire | V5-B2 | evaluated | 0.0697 | 0.8793 | 2.9406 | 0/0 | 40 | 13 | `6x6x1` | 6170.56 | 4179.63 | 0.677x | 0 |
| 12 | `TBG3676_relaxed` | 2D_moire | V5-B2 | evaluated | 0.0776 | 0.5925 | 2.1587 | 0/0 | 40 | 13 | `6x6x1` | 6763.40 | 4049.68 | 0.599x | 0 |
| 13 | `tMoS2_2p28` | 2D_moire | V6 | evaluated | 0.7817 | 0.2489 | 1.6524 | 0/3 | 24 | 14 | `6x6x1` | 4980.26 | 20435.66 | 4.103x | 0 |
| 14 | `tMoS2_2p00` | 2D_moire | PENDING | pending | 1.1377 | - | - | - | 16 | - | - | 3703.20 | - | - | - |
| 15 | `TBG11164` | 2D_moire | V5-B2 | evaluated | 0.5305 | 29.6516 | 68.0619 | 0/0 | 32 | 32 | `1x1x1` | 11472.42 | 11637.67 | 1.014x | 3 |
| 16 | `MoS2_8x8_Vs` | 2D_defect | V4W4 | evaluated | 0.8693 | 1.7322 | 10.5217 | 0/0 | 16 | 8 | `6x6x1` | 568.60 | 576.22 | 1.013x | 0 |
| 17 | `hBN_10x10_Vb` | 2D_defect | V4W2 | evaluated | 0.5465 | 0.5834 | 2.0306 | 0/0 | 16 | 24 | `6x6x1` | 434.20 | 409.76 | 0.944x | 0 |
| 18 | `MoS2_58x58_VS` | 2D_defect | PENDING | pending | 0.0000 | - | - | - | 3 | - | - | 9684.80 | - | - | - |
| 19 | `hBN_72x72_Vb_5x5` | 2D_defect | V5-B2 | evaluated | 0.0008 | 0.0974 | 0.2132 | 0/0 | 12 | 4 | `1x1x1` | 11071.50 | 12287.43 | 1.110x | 0 |
| 20 | `GaP_4x4x4` | 3D_semiconductor | V4W4 | evaluated | 2.9581 | 2.4648 | 9.7557 | 0/0 | 32 | 84 | `5x5x5` | 3017.81 | 3389.32 | 1.123x | 3 |
| 21 | `GaP_4x4x4_Vp` | 3D_defect | V6 | evaluated | 9.4720 | 1.1478 | 2.9792 | 0/0 | 8 | 20 | `4x4x4` | 561.17 | 1179.64 | 2.102x | 0 |
| 22 | `3CSiC_4x4x4_VSi` | 3D_defect | V4W5 | evaluated | 0.0889 | 0.0629 | 0.1562 | 0/0 | 6 | 57 | `4x4x4` | 700.37 | 2449.88 | 3.498x | 0 |
| 23 | `Diamond_4x4x4_NV` | 3D_defect | V4W4 | evaluated | 1.3029 | 0.2888 | 1.0831 | 0/0 | 16 | 5 | `4x4x4` | 1231.56 | 2237.21 | 1.817x | 0 |
| 24 | `GaAs_4x4x4_VAs` | 3D_defect | V5 | evaluated | 5.1182 | 1.4356 | 6.9769 | 0/0 | 8 | 39 | `4x4x4` | 659.82 | 4175.74 | 6.329x | 0 |
| 25 | `Si_4x4x4_VSi` | 3D_defect | V4W2 | evaluated | 0.1418 | 0.1362 | 0.3022 | 0/0 | 6 | 5 | `4x4x4` | 806.89 | 803.32 | 0.996x | 0 |
| 26 | `Si_6x6x6_VSi` | 3D_defect | V4W5 | evaluated | 0.0475 | 0.0636 | 0.1454 | 0/0 | 6 | 12 | `3x3x3` | 3002.10 | 3677.03 | 1.225x | 0 |
| 27 | `Cu_4x4x4_Ni` | 3D_metal | V5W2 | evaluated | 8.5859 | 8.4669 | 31.1695 | 0/3 | 192 | 234 | `4x4x4` | 5156.20 | 14632.68 | 2.838x | 3 |
| 28 | `Al_5x5x5_VAl` | 3D_metal | V6.1 | evaluated | 17.5987 | 6.9112 | 22.2861 | 0/84 | 112 | 168 | `4x4x4` | 2778.81 | 5867.96 | 2.112x | 3 |
| 29 | `Cu_6x6x6_Ni` | 3D_metal | V6 | evaluated | 17.8986 | 7.4865 | 50.0895 | 36/1 | 128 | 179 | `4x4x4` | 2649.43 | 25741.77 | 9.716x | 3 |
| 30 | `Cu_7x7x7_Ni` | 3D_metal | PENDING | pending | 9.1457 | - | - | - | 192 | - | - | 5895.12 | - | - | - |
| 31 | `Si_8x8x8_VSi` | 3D_defect | V5-B2 | evaluated | 0.1529 | 0.4474 | 0.8008 | 0/0 | 6 | 24 | `1x1x1` | 18346.80 | 9015.33 | 0.491x | 0 |
| 32 | `MoS2_MoSe2_3p91` | 2D_heterobilayer | V6 | evaluated | 0.7744 | 0.0978 | 0.3499 | 0/1 | 16 | 19 | `9x9x1` | 967.19 | 2353.34 | 2.433x | 0 |
| 33 | `Gr_GB_21p79` | 2D_grain_boundary | V4W4 | evaluated | 2.2821 | 0.6304 | 2.2230 | 0/0 | 40 | 12 | `6x6x1` | 836.33 | 312.69 | 0.374x | 0 |
| 34 | `aSi_216` | 3D_amorphous | V6.1 | evaluated | 13.0295 | 0.5701 | 1.7403 | 0/0 | 32 | 107 | `5x5x5` | 1041.94 | 3239.95 | 3.110x | 0 |
| 35 | `SiGe_4x4x4` | 3D_alloy | V4W5 | evaluated | 7.9520 | 3.1992 | 7.9168 | 1/0 | 48 | 32 | `4x4x4` | 941.92 | 3906.84 | 4.148x | 3 |
| 36 | `tMoSe2_3p89` | 2D_moire | V4W5 | evaluated | 0.1890 | 0.0218 | 0.0808 | 0/0 | 12 | 30 | `6x6x1` | 2688.60 | 2761.36 | 1.027x | 0 |
| 37 | `Si_11x11x11_VSi` | 3D_defect | PENDING | pending | 0.0110 | - | - | - | 3 | - | - | 25954.98 | - | - | - |
| 38 | `TBG11164_relaxed` | 2D_moire | V5-B2 | evaluated | 0.0509 | 0.5351 | 1.7332 | 0/0 | 16 | 12 | `6x6x1` | 17250.39 | 30922.68 | 1.793x | 0 |
