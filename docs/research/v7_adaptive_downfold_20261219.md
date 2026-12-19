# V7 Adaptive Downfolding, Anisotropic Oversampling & Cost Selection (2026-12-19)

Implementation: [adaptive_downfold_core.py](file:///Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/AutoWannier-research/tools/adaptive_downfold_core.py) and [adaptive_downfold.py](file:///Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/AutoWannier-research/tools/adaptive_downfold.py). All routing, oversampling, truncation, and internal verification strictly use the build mesh and internal midpoint grid (zero off-grid AO leakage).

## Key Results (`docs/data/v7_adaptive_downfold_20261219.csv`)

1. **Task 4 — Fixed the overly conservative `0/0/24` router** using pole distance $d_{\mathrm{pole}}$ and static self-energy variation $\delta_\Sigma$:
   - `GaP_4x4x4_Vp` (`r=16, 24, 32`): routed to `lowdin_realspace_trial` ($d_{\mathrm{pole}} = 0.583\text{–}0.708\text{ eV}$, $\delta_\Sigma = 0.281\text{–}0.303\text{ eV}$).
   - `MoS2_MoSe2_3p91` (`r=32`): routed to `lowdin_realspace` ($d_{\mathrm{pole}} = 0.059\text{ eV}$, $\delta_\Sigma = 0.049\text{ eV}$). Direct truncation passed internal midpoints (`0.917 meV, 0/0`), while independent off-grid caught `2` boundary misses (`0.809 meV, 0/2`), confirming tight-gap systems ($\Delta_Q \approx 29\text{ meV}$) still benefit from Löwdin (`0.199 meV, 0/0` in V6).
   - `TBG76`, `aSi_216`, `tMoS2_7p34`: all correctly routed to `nonlinear_reopt` ($\Delta_Q = 0$, $d_{\mathrm{pole}} \le 0.053\text{ eV}$).

2. **Task 6 — Adaptive anisotropic Fourier oversampling + `0.1 meV` Hermitian truncation (`GaP_4x4x4_Vp`)**:
   - `r=16` (`ov=[3, 2, 3]` — saved oversampling on the $y$-axis!):
     - No cutoff: `1,521` blocks, `29.6 MB`, `edge=0.0045 meV`, `off_rms=1.7203 meV (0/0)`, `interp=270.73 µs/kpt`.
     - **`hr_cutoff=0.1 meV`**: **`271` blocks (`5.6×` fewer)**, **`4.30 MB` (`6.9×` smaller)**, **`off_rms=1.7133 meV (0/0)`**, **`interp=77.24 µs/kpt` (`3.5×` faster)**.
   - `r=24` (`ov=[3, 3, 3]`):
     - No cutoff: `2,197` blocks, `96.2 MB`, `off_rms=1.0858 meV (0/0)`, `interp=688.30 µs/kpt`.
     - **`hr_cutoff=0.1 meV`**: **`261` blocks (`8.4×` fewer)**, **`9.32 MB` (`10.3×` smaller)**, **`off_rms=1.0830 meV (0/0)`**, **`interp=149.33 µs/kpt` (`4.6×` faster)**.

3. **Task 7 — Same-hardware head-to-head (`GaP_4x4x4_Vp`, `r=16` truncated Löwdin vs `NW=20` nonlinear reopt)**:
   - `original` (`NW=64`): `972.66 µs/kpt`, `off_rms=0.9345 meV (0/0)`, `t_build=1,140.20 s`.
   - `lowdin_ov323 + 0.1 meV` (`r=16`): **`77.24 µs/kpt`** (`12.6×` faster than `NW=64`!), `off_rms=1.7133 meV (0/0)`, `t_reduce=8.24 s`.
   - `nonlinear_reopt` (`NW=20`, V6): **`72.47–88.69 µs/kpt`**, `off_rms=1.1478 meV (0/0)`, `t_build=1,179.64 s`.
   - Post-build, truncated real-space Löwdin (`r=16`, **`77.24 µs/kpt`**) matches full nonlinear re-optimization (`NW=20`, **`72.47–88.69 µs/kpt`**) at `~8.2 s` extra cost vs running a separate nonlinear optimization loop.
