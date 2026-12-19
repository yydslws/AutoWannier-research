# V7 Metal Spectral-Coverage Ablation & `Cu_4x4x4_Ni` Sweep (2026-12-20)

Zero-hardcoding cached-AO ablation of Scheme A (multi-energy cumulative DOS $\mathcal{L}_{\mathrm{spec}}$) and Scheme B ($S(\mathbf{k})$-metric projection-miss $\mathcal{L}_{\mathrm{miss}}$) on `Al_5x5x5_VAl` (6/6 completed) and controlled `NB/NW` sweep on `Cu_4x4x4_Ni` (5/8 completed, 3 running in `2059127.w003`).

## Key Findings (`docs/data/v7_metal_spectral_20261220.csv`)

1. **Task 3 — `Cu_4x4x4_Ni` minimum effective capacity pinpointed (`nb256_nw160_dos`)**:
   - **`NW=160, NB=256` (`split_joint + L_spec`)**: **`RMS = 8.3112 meV`**, **`P95 = 15.7063 meV`**, **`Max = 25.5850 meV`**, **`sp/ms = 1 / 3` (all 3 boundary-escaping, 0 non-boundary missing)** in **`898.1 s`**.
   - Beats Exp-A (`8.5859 meV, NW=192, 0/4`) and V5W2 (`8.4669 meV, Max=31.17, NW=234, NB=384`) at **smaller `NW` (`160` vs `192/234`) and smaller `NB` (`256` vs `384`)**.
   - Raising `NW` from `128 → 160` drops RMS `24.65 → 8.31 meV` (`3.0×`), while `NW=160 → 192` or `NB=256 → 320` gives zero accuracy gain and `NB=320` costs `4.7×` extra time (`4,220.0 s`).
   - Raising `NB=128 → 256` alone (`nb256_nw128_base`) already cut V6.1's regression from `32.25 → 24.65 meV` (`0/10 → 1/5`), validating the `nb_floor_m = 256` fix in [ao_window_budget.jl](file:///Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/AutoWannier-research/workflow/ao_window_budget.jl).

2. **Task 2 — `Al_5x5x5_VAl`: `split_joint` structurally locks in missing bands; `joint + L_spec` breaks the trade-off**:
   - On `split_joint_manifold`, the hard `Qv/Qc` block split keeps missing bands locked at `74–80` across all `dos_w / pmiss_w` settings (`sj_base: 8.10 meV, 0/78`; `sj_dos_w1p0_pm1p0: 8.13 meV, 0/74`).
   - On `joint_manifold` (`lbfgs`), **`L_spec` alone (`jt_dos_w1p0`, no `ghost_weight`)** cut spurious bands by **`2.6×` (`71 → 27`)** with only `10` missing (`0` boundary-escaping), in **`837.8 s`**.
   - Adding `ghost_weight=2.0` (`jt_dos_w1p0_gh2p0`) triggered `ob_active` → `frozen_margin = 0.15 eV`, pushing `sp/ms` back to `71 / 0`.
   - Follow-up job `v7b_al5_jt` (submitted 2026-12-20) runs 7 cached-AO `joint_manifold` cases with `frozen_margin = false`, stronger `dos_w ∈ {0, 1, 3, 8}`, `pmiss_w = 2.0`, `cg` vs `lbfgs`, and `NW=208` at `800 iters / 300 s`.

3. **V7b Clean A/B on `Al_5x5x5_VAl` (`joint_manifold`, `frozen_margin = false`, `800 iters / 300 s`)**:
   - `jt_base_nofm` (`dos_w = 0.0`): **`RMS = 6.4349 meV`**, `P95 = 14.5413`, `Max = 27.6426`, **`sp/ms = 114 / 0`**, `969.5 s`.
   - `jt_dos_w1p0_nofm` (`dos_w = 1.0`): `RMS = 19.5753 meV`, `P95 = 38.1265`, `Max = 75.5611`, **`sp/ms = 22 / 7 (besc=1)`**, `948.3 s` — **obliterates `81%` of spurious bands (`114 -> 22`, `5.2x`)**, proving `dos_w = 1.0` is too strong relative to `Omega_I` smoothness.
   - Cancelled over-weighted `dos_w=3/8` cases in `2059157` and launched matched Pareto sweeps `v7c_al5_par` (`2059180`) and `v7c_cu4_par` across `dos_w in {0.02, 0.05, 0.10, 0.20, 0.40}`.
