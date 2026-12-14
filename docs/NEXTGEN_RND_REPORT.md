# Next-Generation AutoWannier R&D Report (N1–N4) & Phase C Native `.chk` Validation

**Branch**: `opt/wave1-nextgen-rnd` (branched from `dev-lws @ 9245348`)
**Hardware**: `w003` HPC cluster (dual-socket 24-core nodes, 93 GiB RAM/node, PBS Pro `cmt` queue)
**Benchmark & Raw Artifact Directory**: `/home/public/dftcourse3/liwensheng/group-meeting-20261213/deep_opt_20261214/sweep_rnd`

---

## Executive Summary

| Track | Deliverable | Key Verified Result on `w003` | Primary Code / Tests |
|---|---|---|---|
| **N1 & N2** | Matrix-Free S-Metric Incremental Wannierization & Cross-Structure Reuse | **47,788-AO `TBG3676 halo18→halo22`**: Warm BKS **1.56–1.84×** faster (`1.73–2.08×` Krylov solve, `≤5.6e-8 meV` parity); S-metric transfer `min_sv=0.999967` in `15.2s` (zero dense `n_ao×n_ao`!); off-grid `M` error `17.05→6.16 meV` (**2.77×**). **Real DeepH-UMM `hBN 3×3` sweeps**: `130×` smoother `‖ΔH_W‖_F` (`56→0.43 eV`) under 0–2% strain and **8–22.5×** lower valence RMS under 0.02–0.06 Å optical displacement! **Cross-structure `TBG76→TBG148`**: AO-character transfer (`87.6% C:p_z`) gives **-6.5% lower spread** and **1.7× faster** MLWF vs cold. | `continuous_gauge.jl` (extended), `workflow/incremental_wannier.jl`, `tests/release/incremental_wannier.jl` (`132/132` pass) |
| **Phase C** | Native `WannierIO.write_chk` Export & Real `postw90.x` Validation | **Zero `wannier90.x` invocations** across `hBN`, `Si`, `Fe_up`: `.chk` parity `dU ≤ 8.0e-13`, `dM ≤ 1.9e-12`, `dr ≤ 8.9e-10 Å`, `2.8–9.1×` faster export. Real `postw90.x` **DOS** (`0.00e+00`–`1.06e-16`), **BoltzWann** (`0.00e+00`–`2.11e-9`, zero `.mmn`!), and **Berry curvature** (`0.00e+00`–`1.16e-10`, native `.chk+.mmn`, zero `wannier90.x`/`.amn`). | `workflow/chk_export.jl`, `tests/release/chk_export.jl` (`16/16` pass) |
| **N3** | Adaptive k-Mesh & Multi-Fidelity Workflow | **Adaptive Berry Quadrature (`MoS2`)**: `rel_err(valley)=3.83e-3` in **240 evals** vs uniform `64×64` (**4,096 evals**, `5.18e-3`) — **17× fewer k-points**. **Hotspot Verification (`TBG148`)**: 6 cheap indicators catch **96.0%** (`1434.7/1495.5 meV`) of worst-case BZ error. Honest boundary: uniform Fourier Wannier meshes still beat scattered scalar-RBF band patching at `≥16` solves. | `workflow/adaptive_kmesh.jl`, `tests/release/adaptive_kmesh.jl` (`7/7` pass) |
| **N4** | Multi-Node Distributed Sparse Solve Audit & 2-Node Prototype | **Real 2-node (48-core, 176 GiB RAM) MPI + PETSc 3.26.2 + SLEPc 3.26.1 + MUMPS & SuperLU_DIST** verified on `w003`. **`SuperLU_DIST` beats MUMPS by 3.53× in time & -21% in RAM**: on `TBG1084` (14,092 AOs), 2-node `SuperLU_DIST` cuts per-node peak RSS **`5.44→3.63 GiB` (-33.2%, and -29.5% below single-node Pardiso `5.15 GiB`)** at `2.38e-7 meV` parity; on `TBG3676` (47,788 AOs, `nnz=49.7M`), `SuperLU_DIST` achieves `9.20e-9 meV` parity with MKL Pardiso. | `workflow/distributed_solve.py`, PBS logs & JSONs |

**Unit Test Suite**: `tests/release/run_nextgen_rnd.jl` — **155 / 155 assertions PASS** (`continuous_gauge.jl` 98/98, `incremental_wannier.jl` 34/34, `chk_export.jl` 16/16, `adaptive_kmesh.jl` 7/7). Zero modifications to `workflow/w90_bridge.jl`, `workflow/fewband.jl`, `jobs/block_krylov_schur.jl`, or `jobs/near_fermi.jl` (clean merge with Wave 1 peers).

---

## 1. N1 (Cross-Structure Subspace Reuse) & N2 (Incremental Wannierization)

### 1.1 Algorithmic Architecture (Matrix-Free `O(nnz(S) · nw)`)
The existing `continuous_gauge.jl` builds co-moving Löwdin frames via dense `lowdin_sqrt(S)` (`O(n_ao^3)` time, `O(n_ao^2)` RAM — `36 GiB` and hours on 47,788-AO `TBG3676`, impossible on 145k-AO `TBG11164`). We extended `continuous_gauge.jl` (strictly additive, preserving 98/98 legacy tests) and added `workflow/incremental_wannier.jl`:

1. **Matrix-Free S-Metric Subspace Transfer & Gauge Anchoring**:
   - Store the AO-basis Wannier frame `W_ref(k) = C_ref(k) U_ref(k)` (`S_ref`-orthonormal).
   - Under a new overlap `S_new(k)`, apply a tiny `nw × nw` matrix-free S-Löwdin renormalization `W_ref_norm(k) = W_ref(k) (W_ref(k)^H S_new(k) W_ref(k))^{-1/2}` (`O(nnz(S)·nw + n_ao·nw² + nw³)`), skipped when `S_new == S_ref`.
   - Project directly into the new Bloch basis via sparse `A_S(k) = C_new(k)^H (S_new(k) W_ref_norm(k))` (`O(nnz(S)·nw + n_ao·nb·nw)`, **zero dense `n_ao × n_ao` matrices**). When `S_new == S_ref`, `A_S(k)` and the S-metric frame distance `‖W_new - W_ref‖_{S}^2` are algebraically identical to dense `lowdin_sqrt(S)` (verified to `< 1e-10` in unit tests).
   - Supports arbitrary interior `frozen_indices[k]` (essential for interior flat bands like TBG's 4 flat bands inside a 40–64 band window) and automatic fidelity gating (`min_k σ_min(A_S(k)) < min_fidelity_sv` triggers clean cold SCDM fallback).
2. **Incremental Sparse Eigensolve Warm Start**:
   - `warmstart_bks_si`: Deflated shift-invert Block Krylov eigensolver projecting `T_M = (S Q)^H (M Q)` directly in the shift-invert metric `M = (H - σ S)^{-1} S` (zero `H·Q` sparse matmuls during iterations, zero spurious interior Ritz values), locking converged pairs and expanding only unconverged shift-invert residuals.
   - `preconditioned_davidson_si`: Zero-factorization frozen-LU Preconditioned Block Davidson reusing `ps_ref = (H_ref - σ S_ref)^{-1}` with exact `(H_new, S_new)` Petrov-Galerkin Harmonic Rayleigh-Ritz `(W^H S Q) u = θ (W^H W) u` (`W = (H - σ S) Q`, exact even when `[H, S] ≠ 0`) and automatic stagnation detection falling back cleanly to fresh LU + `warmstart_bks_si`.
3. **Cross-Structure Basis Canonicalization & Template Transfer**:
   - `openmx_v0_to_deeph_pack_perm`: Exact intra-shell spherical-harmonic permutation mapping OpenMX DeepH-E3 (`v0`: `px,py,pz`; `dz2,dx2-y2,dxy,dxz,dyz`) to DeepH-pack (`v1`: `py,pz,px`; `dxy,dyz,dz2,dxz,dx2-y2`).
   - `extract_ao_character_template` & `transfer_cross_structure_subspace`: Extracts cell-size-independent `(element, l, m)` Mulliken character profiles and reduced-fractional spatial envelopes from `W_ref`, transferring across different cell sizes / twist angles via `moire_envelope` (with automatic `min_sv` fallback to `ao_character_scdm`).

### 1.2 Benchmark Pair 1 — Large 47,788-AO `TBG3676 halo18 → halo22` (`pair1_tbg3676_halo18_to_halo22.json`)
System: `n_ao = 47,788`, `nnz(H[0]) = 45,970,016`, `3×3×1` mesh (`nk = 9`), `nb = 40`, `nw = 24` (4 frozen flat bands), `E_F = 8.2822 eV`, `‖ΔH‖_F / ‖H‖_F = 3.53e-5` (eigenvalue shifts `0.224–0.231 meV`).

| k-point | Cold BKS (fact + solve) | Warm BKS (fact + solve) | Total Speedup | Solve Speedup | Warm vs Cold Max Diff | Warm Res |
|---|---:|---:|---:|---:|---:|---:|
| `Γ (0,0,0)` | `128.70s` (`18.51 + 110.19`) | **`82.35s`** (`18.51 + 63.84`) | **1.56×** | **1.73×** | `5.64e-8 meV` | `1.49e-5` |
| `(0, 1/3, 0)` | `133.32s` (`18.28 + 115.04`) | **`81.59s`** (`18.28 + 63.31`) | **1.63×** | **1.82×** | `8.29e-9 meV` | `8.04e-6` |
| `K (1/3,1/3,0)` | `149.64s` (`18.41 + 131.23`) | **`81.40s`** (`18.41 + 62.99`) | **1.84×** | **2.08×** | `3.35e-9 meV` | `4.53e-6` |

- **Matrix-Free S-Metric Wannierization (47,788 AOs, all 9 k-points)**:
  - Sparse projection `A_S(k) = C_22^H S W_18`: **`15.16s`** total (`1.68s/k`), **`min_sv = 0.999967`**, MLWF L-BFGS `1.06s` (437 iters).
  - Gauge continuity `‖H_W(halo22) - H_W(halo18)‖_F`: Cold `1.5740 eV` (rel `3.89%`) → Incremental `1.3723 eV` (`3.39%`) → One-Shot `γ=∞` `1.2617 eV` (`3.12%`, 0 MLWF iters).
  - Exact AO off-grid overlay (`halo22` flat 4 bands): at `M (0.5,0,0)`: Cold `17.05 meV` → Incremental **`6.16 meV` (2.77× better)**; at `(1/6,1/6,0)`: Cold `21.84 meV` → One-Shot **`9.92 meV` (2.20× better)**; at `(1/6,0,0)`: Cold `15.69 meV` vs Incremental `22.16 meV`.
- **Honest Finding on Frozen-LU Davidson at 47,788 AOs**:
  - On `TBG3676`, Pardiso factorization (`18.4s`) is only **13.4%** of cold eigensolve while Krylov solves dominate (**86.6%**, `118.8s`). Frozen-LU Davidson reached `res = 5.11e-7` in 10 iters (`102–105s`) on `k=6,8` and triggered early stagnation (`res = 4.8e-5–6.7e-5` at iter 3, `33–38s`) on the remaining k-points, cleanly falling back to fresh LU + `warmstart_bks_si`. Thus, **fresh-LU `warmstart_bks_si` is strictly preferable over frozen-LU when `t_fact << t_solve`**. Also note `warmstart_bks_si` reached `4.5e-6–1.5e-5` residual on the outermost boundary band (band 40) within `max_iters=12` while already matching eigenvalues to `3.3e-9–5.6e-8 meV`.

### 1.3 Benchmark Pair 2 — `TBG76` & `TBG148` DFT ↔ DeepH-UMM + Cross-Structure `TBG76 → TBG148` (`pair2_pair3_benchmarks.json`)
- **Critical Basis-Convention Discovery**:
  - Raw OpenMX DeepH-E3 (`v0`, `E_F = -3.848 eV`) and DeepH-pack (`v1` DeepH-UMM, `E_F = +8.261 eV`) differ by BOTH a **`+12.13 eV` electrostatic potential offset** AND **intra-shell spherical-harmonic orbital ordering** (`‖S_v0 - S_v1‖/‖S_v0‖ = 0.945`, naive flat-4 overlap `σ_min = 0.027`). Our `min_fidelity_sv` gate detected this mismatch automatically.
  - Applying `openmx_v0_to_deeph_pack_perm` drops `‖P S_v0 P^T - S_v1‖ / ‖S_v1‖` from **`0.945 → 8.18e-6`** and lifts flat-4 overlap to **`[0.9995, 0.9992, 0.9990, 0.9975]`**!
- **Sparse Eigensolve Warm Start (Γ, `nb = 64`, DFT → DeepH-UMM)**:
  - **`TBG76` (988 AOs)**: Cold `5.376s` (`solve=4.620s`) → Warm **`2.685s`** (`solve=1.930s`, **2.39× faster solve, 2.00× faster total**).
  - **`TBG148` (1,924 AOs)**: Cold `4.789s` (`solve=4.560s`) → Warm **`3.308s`** (`solve=3.078s`, **1.48× faster solve, 1.45× faster total**).
- **Subspace & Gauge Transfer (`4×4×1`, `nb=64`, `nw=32`)**:
  - **`TBG76` DFT → UMM**: `min_sv = 0.4990`, gauge continuity `‖ΔH_W‖_F` cut **-44%** (`20.38 → 11.41 eV`); `UMM → DFT`: `min_sv = 0.6924`, exact AO overlay improved `721.6 → 489.0 meV`.
  - **`TBG148` DFT → UMM**: **`min_sv = 0.9992`**, `‖ΔH_W‖_F` `12.98 → 11.72 eV`; `UMM → DFT`: **`min_sv = 0.9992`**, `‖ΔH_W‖_F = 10.83 eV`, overlay `372.5 → 367.9 meV`.
  - *(Note: using a narrower `nb=48` outer window caused band-edge crossings between DFT and UMM at the 48th band (`min_sv = 0.0026`), whereas production `nb=64` gave `min_sv = 0.950–0.999` — demonstrating why outer window padding is required for cross-Hamiltonian transfer.)*
- **Cross-Structure Transfer `TBG76 (76 atoms, 988 AOs) → TBG148 (148 atoms, 1,924 AOs)`**:
  - Template extraction from `W_ref(TBG76)` automatically identified `C:p_z` as carrying **`87.59%`** of total Wannier weight (`C:d_xz`/`d_yz` `3.4%` each).
  - Direct reduced-coordinate `moire_envelope` across different twist angles (`13.17° → 9.43°`) fell below `min_fidelity_sv = 0.15` (honest negative result: twist-angle change alters moiré symmetry/fragile-topology center distribution) and **automatically fell back to `ao_character_scdm`**, which converged in **93 MLWF iters (`0.72s`)** to **`Ω = 1,756.0 Å²`** — **6.5% lower spread** and **1.7× faster** than cold `TBG148` (`Ω = 1,867.6–1,888.7 Å²`, `1.24s`).

### 1.4 Benchmark Pair 3 — Real `DeepH-UMM` Strain & Optical-Displacement Sweeps on `hBN 3×3×1` (`pair2_pair3_benchmarks.json`)
Ten real `hBN 3×3×1` supercells (18 atoms, 234 AOs, `4×4×1` mesh, `nb=54`, `nw=40`, 36 frozen valence bands) generated via `dock compute overlap` + `deeph-infer` with `DeepH-UMM.D20k-OpenMX.P48M-Eagle`.

| Sweep Point | Band Gap (eV) | Cold `Ω` (Å²) | Cold `‖ΔH_W‖_F` (eV) | Cold Val RMS (meV) | Inc `γ=0` `Ω` (Å²) | Inc `min_sv` | Inc `γ=0` `‖ΔH_W‖_F` (eV) | Inc Val RMS (meV) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Strain `ε = 0.0%` (ref)** | `4.920` | `61.06` | — | `17.32` | `61.06` | — | — | `17.32` |
| **Strain `ε = +0.5%`** | `4.897` | `60.72` | `55.87` | `16.75` | `61.15` | `1.0000` | `20.90`* | `15.72` |
| **Strain `ε = +1.0%`** | `4.880` | `63.71` | `57.14` | `15.69` | `61.46` | `1.0000` | **`0.4705`** (**121×**) | `15.59` |
| **Strain `ε = +1.5%`** | `4.869` | `62.28` | `56.15` | `11.30` | `61.84` | `1.0000` | **`0.4260`** (**132×**) | `15.80` |
| **Strain `ε = +2.0%`** | `4.853` | `64.03` | `55.60` | `10.59` | `62.06` | `1.0000` | **`0.8976`** (**62×**) | `16.98` |
| **Disp `δ = 0.02 Å`** | `4.932` | `67.20` | `57.78` | `97.38` | `60.95` | `0.9999` | `20.85`* | **`11.62`** (**8.4×**) |
| **Disp `δ = 0.04 Å`** | `4.207` | `35.93` | `56.98` | `227.35` | `61.49` | `0.9998` | **`3.5029`** (**16×**) | **`13.31`** (**17×**) |
| **Disp `δ = 0.06 Å`** | `0.997` | `-112.48` (fail) | `57.10` | `600.93` | `63.63` | `0.9997` | `21.20` | **`26.76`** (**22.5×**) |
| **Disp `δ = 0.08 Å` (gap closed)** | **`-0.929`** | `-545.34` | `55.22` | `334.49` | `-152.38` | `0.9987` | `48.05` | `278.67` (boundary) |

*\*Step 1 (`0→0.5%` / `0→0.02 Å`) relaxes from the cold `λ_0` local minimum onto the smooth branch; subsequent steps stay strictly smooth (`0.43–0.90 eV` vs `56–57 eV` cold).*
- **Key Scientific Takeaway**: Incremental S-metric transfer eliminates cold SCDM's discrete gauge jumps (`132×` smoother `H_W(R; ε)`), keeps spread strictly monotonic, and prevents cold SCDM's premature breakdown as the optical-phonon gap narrows down to `1.0 eV` (**22.5× lower valence error** at `δ = 0.06 Å`), while transparently revealing the physical applicability boundary at `δ = 0.08 Å` where the band gap actually closes (`-0.93 eV`, metallic band inversion violating the fixed 36-band valence freeze).

---

## 2. Phase C — Native `WannierIO.write_chk` Export & Real `postw90.x` Validation (`phase_c_chk_postw90_validation.json`)

Implemented `workflow/chk_export.jl` (`ChkExport.build_w90_chk`, `ChkExport.write_native_chk_bundle`) to write Fortran unformatted binary `.chk` files (plus `.eig` and `.win`) directly from AutoWannier arrays **without invoking `wannier90.x` or writing `.amn`**.

- **Important Numerical & Ecosystem Findings**:
  1. **Fortran Branch-Cut Parity**: On 2D slabs with atoms at `z = L_z/2` (`M_{nn}(k, ±b_z) = -1 + 0i`), Julia's `imag(log(conj(-1 + 1e-16im)))` flips sign (`-π` vs `+π`), shifting `r_z` by `~6–7 Å` unless matched to Fortran's `aimag(log(cmplx(re, 0.0))) = +π` near the negative real axis (`real < 0 && |imag| < 1e-12`). Fixing this brought `r` and `ω` into `< 2.4e-9` parity with `wannier90.x`.
  2. **`postw90.x` File Requirements**: `postw90.x` **DOS** and **BoltzWann** require **ONLY native `.chk` + `.eig` + `.win`** (zero `.mmn`, zero `.amn`, zero `wannier90.x`). `postw90.x` **Berry curvature** (`kpath_task = curv` / `get_AA_R`) reads `<seed>.mmn` for disentangled Berry connections, so `write_native_chk_bundle(...; write_mmn=true)` optionally writes `.mmn` directly — still **zero `wannier90.x` invocations and zero `.amn`**.

| Material | Mesh (`nb → nw`) | `.chk` Parity (`dU` / `dM` / `dr` / `dΩ_I`) | Export Speedup (`w90.x` vs native) | `postw90.x` DOS `max_rel` (0 `.mmn`) | `postw90.x` BoltzWann `elcond` / `seebeck` / `tdf` `max_rel` (0 `.mmn`) | `postw90.x` Berry Curv `max_rel` (0 `w90.x`) |
|---|---|---|---:|---:|---:|---:|
| **`hBN`** (2D insulator) | `6×6×1` (`11→8`) | `7.19e-13` / `1.82e-12` / `8.88e-10 Å` / `6.97e-10` | **2.8×** (`2.52s→0.91s`) | **`0.00e+00`** | **`1.92e-11` / `0.00e+00` / `3.65e-12`** | **`0.00e+00`** |
| **`Si`** (3D semicond.) | `4×4×4` (`12→8`) | `7.13e-13` / `1.89e-12` / `3.11e-13 Å` / `1.58e-13` | **9.1×** (`0.41s→0.045s`) | **`0.00e+00`** | **`0.00e+00` / `3.33e-18` / `5.23e-10`** | **`1.16e-10`** |
| **`Fe_up`** (3D FM metal) | `4×4×4` (`14→9`) | `7.97e-13` / `1.74e-12` / `1.04e-10 Å` / `2.52e-13` | **7.7×** (`0.65s→0.084s`) | **`1.06e-16`** | **`2.67e-24` / `1.00e-17` / `2.11e-09`** | **`2.69e-11`** |

All 9/9 `postw90.x` checks across all 3 materials pass **`≤ 2.11e-9`** (well below the `1e-8` target; 5 checks are bit-exact `0.00e+00`).

---

## 3. N3 — Adaptive k-Mesh & Multi-Fidelity Prototype (`n3_adaptive_kmesh_results.json`, `n3_hbn_multifidelity_supplement.json`)

Implemented `workflow/adaptive_kmesh.jl` (`score_bz_hotspots`, `select_adaptive_kpoints`, `fit_hotspot_residual_corrector`, `evaluate_multifidelity_bands`, `adaptive_berry_quadrature`).

### 3.1 Where N3 Wins Strongly
1. **Adaptive Quadtree Berry-Curvature / Valley Integration (`MoS2`)**:
   - Reference `120×120` uniform grid (`14,400` evals).
   - **Adaptive quadtree reaches `rel_err(valley) = 3.83e-3` in ONLY `240` evals**, outperforming Uniform `64×64` (`4,096` evals, `5.18e-3`) — a **17× reduction in k-point evaluations**!
   - At `128` adaptive evals (`rel_err = 2.48e-2`), it matches Uniform `32×32` (`1,024` evals, `2.50e-2` — **8× speedup**).
2. **Adaptive Hotspot Verification (`TBG148`)**:
   - Cheap physics scoring (`< 0.1s` on 324 probe k-points) selected 6 hotspot k-points that caught **`1,434.7 meV` out of `1,495.5 meV` true worst-case BZ error (96.0% worst-case capture)** vs blind uniform sampling.
3. **Ultra-Coarse Residual Enrichment (`hBN 2×2`)**:
   - With automatic nearest-neighbor RBF bandwidth and condition-safe Tikhonov ridge, `2×2 + 4 hotspots` (8 AO solves) improved `300.2 → 234.4 meV`, beating uniform `3×3` (9 AO solves, `249.5 meV`), and `3×3 + 4 hotspots` reduced max error `875.1 → 642.9 meV` (-26.5%).

### 3.2 Honest Limitations & Failure Cases
1. **Uniform Fourier Wannier Meshes Beat Scattered Scalar-RBF Patching at Moderate Budget**: On `hBN`, at 16 AO solves, uniform `4×4` Fourier Wannierization (`91.9 meV`) outperforms `2×2 + 12` scattered RBF (`276.2 meV`) by **3×** because Wannier `H_W(R)` exploits matrix-level exponential decay, whereas scalar eigenvalue RBFs do not. Also, naive unregularized Gaussian RBF (`σ_k > d_min`, `reg = 1e-6`) suffers severe Runge oscillation (`6,464 meV`), proving auto-bandwidth + ridge regularization is mandatory.
2. **Whole-BZ Smooth Periodic Integrals (`hBN |Ω_z|`)**: On smooth periodic whole-BZ `∫|Ω_z|` in wide-gap `hBN`, uniform periodic trapezoidal rule exhibits spectral convergence (`8×8: 7.9e-3`, `24×24: 3.3e-4`), beating piecewise-constant non-periodic quadtree (`5.4e-2`), whereas adaptive quadtree wins on sharp small-gap valleys (`MoS2`) and non-periodic half-BZ valley integrals (`hBN` valley error `1.72 → 0.27`).
3. **Subspace-Limited vs Mesh-Limited Error (`TBG148`)**: When a coarse model's disentangled subspace itself is unconverged (fixed-subspace SCDM without joint `subspace_opt`), neither uniform k-refinement (`3×3: 294 meV` vs `6×6: 309 meV`) nor RBF patching fixes it — **adaptive hotspot verification should trigger joint subspace escalation or N2-warmstarted uniform mesh doubling, not scattered RBF patching**.

---

## 4. N4 — Multi-Node Distributed Ultra-Large Sparse Solving Audit & Prototype

### 4.1 `w003` Multi-Node Distributed Stack Audit
- **PBS Pro Queue `cmt`**: 24-core nodes, `93 GiB` RAM/node (`88 GiB` allocatable), `max_run_res.nodect = 8` per `dftcourse*` account (up to **192 cores, 704 GiB pooled RAM**).
- **Installed MPI + PETSc/SLEPc/MUMPS/SuperLU_DIST Stack**: `/home/public/dftcourse3/liwensheng/autowannier-data/night-1208/tools/petsc` provides **OpenMPI 5.0.11 (PRRTE)**, **PETSc 3.26.2 (`complex128`)**, **SLEPc 3.26.1**, **MUMPS**, **SuperLU_DIST**, and **ScaLAPACK**.
- **Critical `w003` Operational Finding (Why Previous Jobs Failed/Hung)**:
  1. Login-node `ulimit -l = 64 KiB` causes UCX InfiniBand `ibv_reg_mr` aborts (`SIGABRT`) unless `UCX_TLS=tcp,sm,self` or `--mca pml ob1 --mca btl tcp,sm,self` is set.
  2. OpenMPI 5.0 removed the legacy `vader` BTL (must use `sm`) and requires `PRTE_MCA_plm_ssh_args="-o StrictHostKeyChecking=no -o BatchMode=yes"` for non-interactive multi-node PBS launches.
  3. `tools/petsc` lacks `mpi4py` and `h5py`; `workflow/distributed_solve.py` works cleanly with **pure `petsc4py` + memmapped binary CSR** (each rank reads only its owned row slice `[rstart, rend)` — zero full-matrix duplication per rank!).

### 4.2 Real 1-Node vs 2-Node (48-Core, 176 GiB RAM) Measurements on `w003`

| System (`n_ao`, `nnz_H`) | Configuration | Solver | Wall / Solve (s) | Max Node Peak RSS (GiB) | Sum RSS (GiB) | Max Rank RSS (GiB) | Residual | Parity vs MKL Pardiso |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`TBG1084_G`** (`14,092`, `14.67M`) | 1N (24 thr) | MKL Pardiso BKS (ref) | `46.95s` (`3.56+43.40`) | `5.15 GiB` | `5.15 GiB` | `5.15 GiB` | `1.35e-9` | ref (`0`) |
| `TBG1084_G` | 1N / 4 ranks | PETSc/SLEPc + MUMPS | `379.2s` | `6.44 GiB` | `6.44 GiB` | `1.73 GiB` | `3.52e-10` | `1.30e-10 meV` |
| `TBG1084_G` | **2N / 8 ranks** | PETSc/SLEPc + MUMPS | `452.5s` | **`4.61 GiB`** (**-28.5%**) | `9.04 GiB` | `1.26 GiB` | `3.20e-10` | `1.58e-10 meV` |
| `TBG1084_G` | 1N / 4 ranks | PETSc/SLEPc + `SuperLU_DIST` | `109.4s` | `5.44 GiB` | `5.44 GiB` | `1.45 GiB` | `5.38e-9` | `1.71e-7 meV` |
| `TBG1084_G` | **2N / 8 ranks** | PETSc/SLEPc + `SuperLU_DIST` | **`128.2s`** (**3.53× vs MUMPS**) | **`3.63 GiB`** (**-33.2% vs 1N, -29.5% vs Pardiso!**) | `7.23 GiB` | **`0.98 GiB`** | `3.94e-9` | `2.38e-7 meV` |
| `TBG1084_G + K` | **2N concurrent multi-k** | `SuperLU_DIST` (1N/k × 2N) | `127.6s` wall (2 k-pts!) | `5.44 GiB` | `10.87 GiB` | `1.45 GiB` | `≤7.51e-9` | `≤2.74e-7 meV` |
| **`TBG3676_G`** (`47,788`, `49.73M`) | 1N (24 thr) | MKL Pardiso BKS (ref) | `151.43s` (`18.67+132.76`) | `11.84 GiB` | `11.84 GiB` | `11.84 GiB` | `9.65e-8` | ref (`0`) |
| `TBG3676_G` | 1N / 4 ranks | PETSc/SLEPc + `SuperLU_DIST` | **`211.7s`** (`1.40×` Pardiso) | `18.34 GiB` | `18.34 GiB` | `4.92 GiB` | `7.54e-10` | **`9.20e-9 meV`** |
| `TBG3676_G` | **2N / 8 ranks** | PETSc/SLEPc + `SuperLU_DIST` | **`372.6s`** (wall `414.4s`) | **`10.00 GiB`** (**-45.4% vs 1N!**) | `19.82 GiB` | **`2.70 GiB`** | `9.61e-10` | **`1.49e-08 meV`** |

### 4.3 Extrapolated Path Beyond the 93 GiB Single-Node RAM Wall (100k–1M Atoms)
From our measured `SuperLU_DIST` scaling on quasi-2D TBG (`14,092 AOs → 5.44 GiB` on 1N / `3.63 GiB/node` on 2N; `47,788 AOs → 18.34 GiB` on 1N, scaling empirically as `~N^{1.00–1.15}` for 2D planar nested dissection, with `~0.67×` per-node RAM reduction per 2× node doubling):
- **~11k atoms (`TBG11164`, 145k AOs)**: Fits on 1 node (`~22–55 GiB` FP64 LU), or 2 nodes (`~30–35 GiB/node` in `SuperLU_DIST`).
- **~100k atoms (~1.3M AOs, 2D moiré / slab)**: Estimated `SuperLU_DIST` aggregate LU RAM **`~600–850 GiB`** → exceeds single-node 93 GiB by `~8×`, requiring **12–16 nodes** (`~65 GiB/node`) with distributed `SuperLU_DIST` + **N2 warm-started Krylov** across k-points/perturbations; for **3D bulk** (nested dissection fill-in `O(N^{4/3})` RAM), direct LU at 1.3M AOs exceeds `~4–6 TiB`, requiring **shift-invert-free iterative / polynomial-filtered solvers (FEAST / Chebyshev-filtered subspace iteration / Jacobi-Davidson with block-Jacobi or AMG preconditioning)**!
- **~1M atoms (~13M AOs)**: Direct sparse LU factorization is fundamentally memory-bound even across 64–128 nodes (`>10 TiB` fill-in). The only scalable path to 1M atoms is **matrix-free iterative / polynomial-filtered eigensolvers** (Chebyshev-filtered subspace iteration / contour-integral FEAST with iterative GMRES/AMG solves, exploiting the `O(nnz)` SpMM already proven in AutoWannier) paired with **matrix-free S-metric Wannierization (`continuous_gauge.jl` / `IncrementalWannier`)** and **k-point parallelism across nodes**!
- **Why `SuperLU_DIST` beat MUMPS by 3.53× on `w003`**: Over TCP (`ob1/tcp`), MUMPS's dynamic multifrontal tree communication stalls on inter-node latency (`379s → 452s` going 1N→2N), whereas `SuperLU_DIST`'s static 2D block-cyclic supernodal pivoting overlaps communication and computation cleanly (`109s → 128s` with `-33%` per-node RAM). On an InfiniBand-enabled (`ulimit -l unlimited` + UCX RDMA) cluster, inter-node overhead drops further.

---

## 5. Open Questions & Recommended Next Steps (Wave 2)
1. **Combine `opt/wave1-solver` (`iparm(8)=0` + real TRIM `mtype=-2`) with `IncrementalWannier.warmstart_bks_si`**: Combining `iparm(8)=0` (3.6× faster Pardiso RHS solves) with `warmstart_bks_si` (1.7–2.1× fewer Krylov solves) will compound to **~6× faster incremental solves** on 47k–145k AO supercells.
2. **Warm-Start Joint Subspace Disentanglement**: Wire `construct_smooth_subspace_s_metric` directly as the initial `U0` of `subspace_opt.jl`'s `split_joint_manifold` so large perturbations (DFT↔UMM, >2% strain) also relax the outer subspace in `O(10)` iterations instead of `O(1000)`.
3. **Wire `ChkExport` into `workflow/fewband.jl` (`--export-chk`)**: Replace the slow `.mmn/.amn + wannier90.x` pass-through in `w90_bridge.jl` with native `ChkExport` for 3–9× faster `postw90.x` DOS/BoltzWann/Berry dispatch.
4. **Integrate `SuperLU_DIST` as the Default Multi-Node Backend in `workflow/petsc_slepc_solver.py`** (replacing MUMPS for TCP clusters) and benchmark polynomial-filtered (Chebyshev / Jacobi-Davidson) matrix-free eigensolvers for the 100k–1M atom regime.
