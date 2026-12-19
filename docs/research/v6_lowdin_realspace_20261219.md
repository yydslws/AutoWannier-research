# V6 Standalone Real-Space Löwdin Downfolding & Adaptive Path Boundary (2026-12-19)

Complete 5-system evaluation of build-mesh physical descriptors ($w_{\mathrm{retained}}$, $\Delta_Q$, $C_{PQ}$, $C_{PQ}^2/\Delta_Q$), adaptive reduction path routing, and standalone Wannier90-compatible real-space Löwdin effective Hamiltonians (`wannier90_hr.dat`, exported by [lowdin_downfold.py](file:///Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/AutoWannier-research/tools/lowdin_downfold.py) using `physics.wannier_io` Wigner–Seitz conventions). All descriptors are computed strictly on the uniform construction `kmesh` (never using off-grid evaluation points).

## Key Scientific Findings

1. **Standalone real-space `wannier90_hr.dat` matches `eval_offgrid.py` directly with zero special casing**:
   - Exported `GaP_4x4x4_Vp` models scored directly via `tools/eval_offgrid.py --model-dir` agree with internal `lowdin_hr_rms_mev` to full printed precision (`r=32`: `2.5152 meV`, `r=24`: `2.5963 meV`, `r=16`: `3.0484 meV`, all `0/0` spurious/missing, `max_herm_err = 0.0`).
2. **Resolvent Fourier aliasing law (`ov=1` vs `ov=2` on `GaP_4x4x4_Vp`, zero extra AO solves)**:
   - On the original `4×4×4` grid (`ov=1`), the resolvent $(E_0 - H_{QQ}(\mathbf{k}))^{-1}$ produces weak boundary tails (`h_edge = 4.97–5.82 meV`), inflating real-space `lowdin_hr` RMS over k-space `lowdin_k` (`2.515` vs `0.953 meV` at `r=32`).
   - Applying **`ov=2` Fourier oversampling** (`8×8×8` FT of the exact same `4×4×4` Wannier model — **0 extra AO solves**) collapses boundary tails by **~50–97×** (`5.82 -> 0.06 meV`) and reproduces k-space Löwdin accuracy to `< 0.006 meV` (`r=32`: **`0.948 meV`**, `r=24`: **`1.080 meV`**, `r=16`: **`1.722 meV`**, all **`0/0`**)!
   - Standalone `r=16 (ov=2)` achieves **`151.7 µs/kpt`** (**`6.2×` faster** than original `NW=64` at `946.5 µs/kpt`) with only `2.03 s` downfolding time (`< 0.2%` of the `1,140 s` AO build).
3. **$\Delta_Q = 0$ cleanly separates Löwdin-valid vs pole-unstable regimes**:
   - **Positive gap ($\Delta_Q > 0$)**:
     - `GaP_4x4x4_Vp` (`dQ = 0.10–0.23 eV`, `ov=2`): `lowdin_hr = 0.948–1.722 meV (0/0)`, beating direct spectral truncation (`1.450–7.262 meV`) by **1.5–4.2×**.
     - `MoS2_MoSe2_3p91` (`dQ = 0.044–0.068 eV`, `ov=1`): `r=32` yields **`0.199 meV`** (`edge = 0.19 meV`, **`5.8×` faster** `142.1 µs` vs `823.2 µs`, `t_downfold = 0.27 s`), beating direct truncation (`1.551 meV`) by **7.8×**.
     - `tMoS2_7p34` (`dQ = 0.019–0.056 eV`, `ov=1`): `lowdin_hr` matches `lowdin_k` within `0.06 meV` (`edge = 1.66 meV`, `0/0`), no pole blow-up.
   - **Zero gap ($\Delta_Q = 0$, interior Q-poles)**:
     - `TBG76` (`dQ = 0.0`, `C_PQ = 4.88–6.40 eV`): `lowdin_hr` diverges to **`151–293 meV`** with **`h_edge = 2.53–17.62 eV`**.
     - `aSi_216` (`dQ = 0.0`, `C_PQ = 1.01–1.21 eV`): `lowdin_hr` stalls at **`12.0–16.1 meV`** (`13–70` missing, `h_edge = 0.84–2.09 eV`).
     - In both cases the build-mesh selector routes directly to `nonlinear_reopt`, preventing catastrophic pole-induced delocalization.
4. **Conservative router observation**: On `GaP_4x4x4_Vp` (`r=32`, `dQ = 0.228 eV`) and `MoS2_MoSe2_3p91` (`r=32`, `dQ = 0.068 eV`), `select_reduction_method` remained conservative (`nonlinear_reopt`) because `dQ` was smaller than `1.5 * win_width_eV`; empirical `min_q_pole_dist_eV` (`0.745 eV` on `GaP`) is much larger than `dQ` (`0.228 eV`), showing a natural refinement axis if future work replaces edge distance `dQ` with pole distance $|E_0 - E_Q|$ when gating `lowdin_realspace`.

## Complete Results Table (Full data in `docs/data/v6_lowdin_realspace_20261219.csv`)

| System | `ov` | `NW` -> `r` | $w_{\text{ret}}$ | $\Delta_Q$ (eV) | $C_{PQ}$ (eV) | Trunc RMS (meV) | `low_k` RMS (meV) | **`low_hr` RMS (meV)** | `low_hr` sp/ms | Edge (meV) | `t_downfold` (s) | Interp (µs/kpt) | Size (KB) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `GaP_4x4x4_Vp` | 1 | 64 → 16 | 0.9944 | 0.103 | 0.674 | 7.262 | 1.719 | 3.048 | 0/0 | 5.03 | 0.25 | 55.0 | 2,375 |
| `GaP_4x4x4_Vp` | 1 | 64 → 24 | 0.9977 | 0.119 | 0.710 | 3.115 | 1.086 | 2.596 | 0/0 | 5.29 | 0.45 | 109.4 | 5,344 |
| `GaP_4x4x4_Vp` | 1 | 64 → 32 | 0.9992 | 0.228 | 0.711 | 1.450 | 0.953 | 2.515 | 0/0 | 5.82 | 0.70 | 187.4 | 9,500 |
| `GaP_4x4x4_Vp` | **2** | 64 → 16 | 0.9944 | 0.103 | 0.674 | 7.262 | 1.719 | **1.722** | **0/0** | **0.10** | 2.03 | **151.7** | 13,852 |
| `GaP_4x4x4_Vp` | **2** | 64 → 24 | 0.9977 | 0.119 | 0.710 | 3.115 | 1.086 | **1.080** | **0/0** | **0.10** | 3.49 | 279.5 | 31,166 |
| `GaP_4x4x4_Vp` | **2** | 64 → 32 | 0.9992 | 0.228 | 0.711 | 1.450 | 0.953 | **0.948** | **0/0** | **0.06** | 5.49 | 466.9 | 55,405 |
| `MoS2_MoSe2_3p91` | 1 | 62 → 16 | 0.9174 | 0.007 | 0.078 | 5.326 | 0.981 | 1.002 | 0/2 | 0.07 | 0.11 | 46.0 | 931 |
| `MoS2_MoSe2_3p91` | 1 | 62 → 24 | 0.9686 | 0.044 | 0.084 | 3.313 | 0.422 | 0.435 | 0/1 | 0.08 | 0.18 | 83.1 | 2,095 |
| `MoS2_MoSe2_3p91` | 1 | 62 → 32 | 0.9885 | 0.068 | 0.074 | 1.551 | 0.204 | **0.199** | 0/1 | **0.19** | 0.27 | **142.1** | 3,724 |
| `tMoS2_7p34` | 1 | 38 → 24 | 0.8971 | 0.019 | 0.094 | 15.167 | 13.192 | 13.201 | 0/0 | 1.66 | 0.17 | 87.9 | 2,095 |
| `tMoS2_7p34` | 1 | 38 → 32 | 0.9757 | 0.056 | 0.078 | 4.380 | 3.876 | 3.933 | 0/0 | 1.66 | 0.26 | 220.7 | 3,724 |
| `TBG76` | 1 | 81 → 24 | 0.9229 | **0.000** | 5.883 | 83.058 | 75.189 | 204.874 | 4/4 | 3,264.68 | 0.21 | 88.4 | 2,095 |
| `TBG76` | 1 | 81 → 40 | 0.9927 | **0.000** | 6.401 | 31.777 | 10.528 | 151.164 | 16/0 | 11,760.55 | 0.43 | 345.7 | 5,819 |
| `aSi_216` | 1 | 107 → 64 | 0.9520 | **0.000** | 1.204 | 9.117 | 4.598 | 13.841 | 0/33 | 1,326.99 | 2.99 | 986.1 | 38,000 |
| `aSi_216` | 1 | 107 → 80 | 0.9823 | **0.000** | 1.211 | 10.008 | 1.992 | 16.117 | 0/13 | 2,089.89 | 4.50 | 1,601.8 | 59,375 |

Original baselines (`base_rms_mev / base_interp_us`): `GaP_4x4x4_Vp` (`0.9345 meV / 946.5 µs`), `MoS2_MoSe2_3p91` (`0.0294 meV / 823.2 µs`), `tMoS2_7p34` (`0.9304 meV / 337.4 µs`), `TBG76` (`0.4917 meV / 1,479.5 µs`), `aSi_216` (`0.5156 meV / 3,050.1 µs`).
