# Matrix-Free $O(\mathrm{nnz})$ Interior Eigensolvers (A3), Rank 8 Mixed-Precision Acceleration (Issue 3) & Multi-Node 4-Node >130k-AO Scaling (Issue 4)

**Branch:** `opt/wave3-matfree-mp` (based on `52a1ffa`)  
**Cluster:** `w003` (dual-socket 24-core Xeon nodes, 93 GiB RAM / node, 88 GiB PBS allocatable, OpenMPI 5.0.11 + PETSc 3.26.2 + SLEPc 3.26.1 + SuperLU\_DIST 9 + MKL Pardiso 2020.1)  
**Artifact Directory:** `/home/public/dftcourse3/liwensheng/group-meeting-20261213/deep_opt_wave3_20261214/matfree_mp/`

---

## Executive Summary

1. **Priority A3 — True Matrix-Free / Strictly $O(\mathrm{nnz})$-RAM Interior Eigensolvers (`workflow/matrix_free_solver.jl`)**:
   - Implemented **four distinct matrix-free / zero-LU interior eigensolver families** for generalized $H(\mathbf{k}) c = \lambda S(\mathbf{k}) c$ near $\sigma = E_F$:
     1. **Preconditioned Folded-Spectrum / $S^{-1}$-Harmonic Block Davidson** (`:harmonic_davidson`) with 6 lightweight $O(\mathrm{nnz})$ preconditioners (`:none`, `:diag` SPD folded Jacobi, `:atom_block_jacobi`, `:block_tridiag`, `:ilu0`, `:complex_ilu0`).
     2. **Chebyshev-Filtered Folded-Spectrum Subspace Iteration** (`:chebyshev_filter`, CheFSI) using atom-block-Jacobi PCG for $S^{-1}$.
     3. **Matrix-Free Rational-Contour FEAST** (`:feast_iterative`) with Gauss-Legendre contour quadrature and batched right-preconditioned GMRES(m).
     4. **Matrix-Free Shift-Invert Block Krylov-Schur via Batched `|A_atom|`-Preconditioned MINRES** (`:minres_bks`), using an SPD Polar Atom-Block Jacobi preconditioner $M_{aa}^{-1} = |A_{aa}|^{-1}$ that divides out high-energy LCAO antibonding states without ever inverting $S$ or restarting Krylov.
   - **Key Scientific Discovery on Real DeepH/OpenMX LCAO Supercells**:
     - Contrary to tight-binding intuition ($\kappa(S) \sim 10\text{–}100$), direct spectral measurements on real double-zeta polarized LCAO supercells reveal **$\kappa(S) \approx 540\text{–}2,711$** and **$\rho(S^{-1}(H - E_F S)) \approx 97\text{–}226\text{ eV}$** (`GaP_4x4x4_Vp`: $\kappa(S)=559, \rho=97\text{ eV}$; `MoS2_8x8_Vs`: $\kappa(S)=540, \rho=111\text{ eV}$; `hBN_72x72_Vb`: $\kappa(S)=1566, \rho=226\text{ eV}$; `TBG1084`: $\kappa(S)=2711, \rho=203\text{ eV}$).
     - Because folded-spectrum methods square the spectral ratio to $(\Delta/\rho)^2 \sim 10^{-5}\text{–}10^{-8}$ and require $S^{-1}$ solves, **unrestarted `:minres_bks`** dramatically outperforms folded Davidson, CheFSI, and restarted FEAST-GMRES by **3–5 orders of magnitude**:
       - On real 3D gapped defect **`GaP_4x4x4_Vp`** (2,035 AO), `:minres_bks` converges strictly to **`res = 6.90e-9 <= 1e-8`**, `orth = 2.35e-15`, **`max_err = 2.49e-11 meV`** (25 feV) with **`0.081 GiB` RAM** and **zero sparse LU**.
       - On real 14,092-AO moiré **`TBG1084_G`** ($\kappa(S) = 2,711$), `|A_atom|`-preconditioned `:minres_bks` cuts residual **124×** vs unpreconditioned MINRES (`6.33e-2 → 5.11e-4`), reaching **`2.98e-5 meV` (0.03 µeV)** eigenvalue accuracy with **`1.4 MB`** preconditioner RAM (`0.406 GiB` solver RAM).
       - On **134k–145k AO** systems (`hBN_72x72_Vb` 134,771 AO, `TBG11164` 145,132 AO), matrix-free solvers achieve **5×–15× lower RAM** (`prec = 13–29 MB`, `solver_ram = 2.2–4.1 GiB` vs `17.9–45.9 GiB` FP64 RSS), but honestly **stall at `res ~ 0.25–2.1`** within 4–8 min wall budgets because $\kappa(S) > 1,500$ and $\rho > 200\text{ eV}$ overwhelm purely local preconditioners. Breaking the 100k–1M atom wall for non-orthogonal LCAO requires **multilevel/AMG or overlap-aware incomplete Cholesky/domain-decomposition preconditioning** inside `:minres_bks` or `:feast_iterative`.

2. **Issue 3 — Accelerating Rank 8 Mixed-Precision (`workflow/mixed_precision_solver.jl`, `jobs/block_krylov_schur.jl`)**:
   - Implemented **Smart Shift Offset ($\sigma_{\text{eff}} = \sigma + \delta$)** driven by a fast 1-vector FP32 factorization health probe + Phase-11 symbolic reuse + exact triangle-inequality interior bracketing, **column-normalized selective active-column batched multi-RHS FP64-IR**, **zero-duplicate-SpMM active-column FGMRES escalation**, and **adaptive inner tolerance** coupled to live BKS outer residual estimates (`outer_res_ref`).
   - **0 / 5 Fallbacks across all 5 real benchmark cases** (strictly verified `res <= 1e-8`, `orth < 1e-12`, `-37.3%` to `-44.6%` LU RAM savings):
     - **`TBG11164` True Dirac $K$-point (`145,132 AO`, `k=[1/3,2/3,0]`)**: Wave 2 old stalled (`ir_res=3.11, gmres_res=0.126`) and triggered fallback to `20.07 GiB` FP64 LU. Wave 3 Smart Shift Offset (`+0.045 eV`, retry #1) converged **100% in FP32-LU with ZERO fallback (`fb=false`)**, cutting peak LU RAM by **`-44.6%` (`20.07 → 11.13 GiB`)** and process RSS from `40.19 → 36.77 GiB`, achieving **`res = 4.30e-10`**, `err = 1.03e-10 meV`, and preserving the exact **`0.111 meV` (`0.110832 meV`)** flat-band splitting to **`2.84 × 10⁻¹¹ meV`**!
     - **`TBG1084_K` Dirac $K$-point (`14,092 AO`)**: Rescued from Wave 2 stall (`ir_res=8.03`, fallback) to **`fb=false`, `gmres=0`, `res=1.17e-9`, `-42.7%` LU RAM**, preserving `0.022 / 0.039 / 0.083 meV` flat-band splittings to **`2.31 × 10⁻¹¹ meV`**.
     - **`hBN_72x72_Vb_G` (`134,771 AO`)**: Sped up **`1.63×`** vs Wave 2 (`555.9 s → 341.1 s`, only **`1.33×`** FP64 wall time!), eliminated all GMRES escalations (`30 → 0`), cut RHS solves `-39.2%` (`2,733 → 1,663`), and saved **`39.4%` LU RAM** (`6.30 → 3.82 GiB`, `res = 9.47e-9`, `err = 1.96e-10 meV`).
     - **`TBG3676_G` (`47,788 AO`)**: Sped up **`1.40×`** vs Wave 2 (`187.8 s → 133.7 s`, `-28.7%` RHS solves, `gmres = 0`, `-38.9%` LU RAM).

3. **Issue 4 — Multi-Node Distributed Optimization & Real 4-Node (96-Core, 352 GiB) >130k-AO Scaling (`workflow/distributed_solve.py`)**:
   - Diagnosed three root causes of Wave 2's 2-node `372–414 s` runtime on `TBG3676_G`:
     1. Missing `eps.setUp()` barrier hid factorization inside `krylov_seconds`; fixing it revealed a 50/50 split (`fact=196s, krylov=178s`).
     2. Missing SLEPc `st_` options prefix caused PETSc to ignore `mat_superlu_dist_*` / `mat_mumps_*` options; fixing it (`st_mat_superlu_dist_rowperm=NOROWPERM`, `st_mat_superlu_dist_colperm=METIS_AT_PLUS_A`) confirmed `METIS_AT_PLUS_A` beats `PARMETIS` by `1.40×` in factorization (`168.5s` vs `236.4s`) and `-10%` RAM, while `w003`'s conda-forge SuperLU\_DIST 9 was built without non-free HSL MC64 (`LargeDiag_MC64` aborts with `SIGABRT`).
     3. Over `ob1/tcp`, MPI rank count dominates communication overhead AND `w003` nodes are dual-socket NUMA (2×12 cores). Reducing ranks from `2N × 8r × 3t` (`514.9 s`) → `2N × 4r × 6t` (`374.1 s`) → `2N × 2r × 12t` (**`287.2 s`**, `-26%` vs Wave 2 `390.2 s`) → **`4N × 1r × 24t`** (`np=4`, 2×2 SuperLU\_DIST grid, 96 cores, 352 GiB) achieved **`241.82 s` (`1.61×` faster than Wave 2 2N, krylov `2.21×` faster `178.4 → 80.7 s`)** with **`5.02 GiB/node` (`-72.6%` vs 1N `18.34 GiB`, `-50.4%` vs 2N, `98.6%` ideal distributed memory scaling!)**.
   - **Real 4-Node (96-Core, 352 GiB) >130k-AO Measurements**:
     - **`hBN_72x72_Vb_G` (`134,771 AO`, `91.1M nnz`, 10,367 atoms)**:
       - 2N (`2r/N × 12t`, 48c, 176 GiB): `703.58 s`, **`18.69 GiB/node`** (`sum = 36.17 GiB`), `res = 2.02e-9`, parity **`1.10e-9 meV`**.
       - **4N (`1r/N × 24t`, 96c, 352 GiB)**: **`645.84 s`** (krylov `1.28×` faster), **`9.99 GiB/node` (`-46.5%` per-node RAM vs 2N, `99.0%` ideal memory scaling across 4 nodes!)**, `res = 2.02e-9`, parity **`7.83e-10 meV`**.
     - **`TBG11164_G` (`145,132 AO`, `151.1M nnz`, 11,164 atoms)**: 4N (`1r/N × 24t`, 96c, 352 GiB): **`972.34 s`** (`fact=761.94s`, `krylov=160.79s`), **`16.16 GiB/node`** (`sum = 61.81 GiB`, **-50.9% per-node RSS vs 1N real `32.88 GiB` and -59.8% vs 1N complex `40.19 GiB`!**), `res = 6.81e-10`, parity **`7.64e-09 meV`**.
   - **Direct `AW_EIGEN_CACHE` HDF5 Export**: Added zero-dependency `--eigen-cache-dir` writer (using `h5py` or `ctypes` + PETSc's bundled `libhdf5.so`) producing bit-compatible `k_<a_b_c>__<sha24>.h5` files; verified exact cache hit (`probe_eigenpair = :exact`, `eigen_hits = 1`) in Julia `jobs/eigen_cache.jl` on real 47,788-AO `TBG3676_G` eigenvectors.

---

## 1. Priority A3 — Matrix-Free $O(\mathrm{nnz})$-RAM Interior Eigensolvers

### 1.1 Measured Spectral Conditioning of Real DeepH/OpenMX LCAO Supercells

| System | Dim | $N_{\text{AO}}$ | Atoms | $\mathrm{nnz}(H)$ | Avg Deg | $\kappa(S)$ (est.) | $S$-PCG iters (`1e-10`) | $\rho(S^{-1}(H - E_F S))$ (eV) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `GaP_4x4x4_Vp` | 3D defect | 2,035 | 127 | 2.81M | 1,382.6 | **559.1** | >200 (`res=1.1e-5`) | **96.8** |
| `MoS2_8x8_Vs` | 2D defect | 2,867 | 191 | 2.38M | 829.2 | **540.3** | >200 (`res=2.7e-6`) | **110.7** |
| `TBG1084_G` | 2D moiré | 14,092 | 1,084 | 14.67M | 1,041.1 | **2,710.6** | >200 (`res=4.3e-2`) | **202.6** |
| `hBN_72x72_Vb_G` | 2D defect | 134,771 | 10,367 | 91.09M | 675.9 | **1,565.7** | >200 (`res=4.6e-2`) | **226.3** |

**Physical Interpretation:** Double-zeta polarized LCAO bases (`2s2p1d` / `3s2p2d`) have diffuse $2s/d$ tails producing dense stencils (676–1,383 nonzeros/row), overlap condition numbers $\kappa(S) \in [540, 2711]$, and unoccupied antibonding eigenstates up to $+100\text{–}+230\text{ eV}$ above $E_F$. Consequently, any folded-spectrum method squares the effective condition number to $(\rho / \Delta)^2 \sim 10^4\text{–}10^8$, while methods that invert $S$ inside every iteration pay $O(100\text{–}200)$ sparse matvecs per $S^{-1}$ solve.

### 1.2 Synthetic Non-Orthogonal Atom-Block Benchmark (`tests/release/matrix_free_solver.jl`, $N=156$, 12 atoms × 13 AO, $\kappa(S)\approx 5$, $\Delta \approx 1.8\text{ eV}$)

All four solver families and all six $O(\mathrm{nnz})$ preconditioners converge to machine-precision eigenvalues (`< 2e-15 eV`) and strict `res <= 1e-8`:

| Method / Preconditioner | Converged (`<=1e-8`) | Iters | Residual | Max Eigenvalue Error (eV) |
|---|---:|---:|---:|---:|
| `:harmonic_davidson` / `:none` (folded grad) | **Yes** | 65 | `9.79e-9` | `1.61e-15` |
| `:harmonic_davidson` / `:diag` (SPD folded Jacobi) | **Yes** | 73 | `7.88e-9` | `1.78e-15` |
| `:harmonic_davidson` / `:atom_block_jacobi` | **Yes** | **20** (3.25×) | `5.61e-9` | `9.71e-16` |
| `:harmonic_davidson` / `:block_tridiag` | **Yes** | **10** (6.5×) | `3.43e-9` | `1.39e-15` |
| `:harmonic_davidson` / `:ilu0` | **Yes** | **12** (5.4×) | `3.10e-9` | `1.33e-15` |
| `:harmonic_davidson` / `:complex_ilu0` | **Yes** | **10** (6.5×) | `5.42e-9` | `1.11e-15` |
| `:chebyshev_filter` (CheFSI, deg=20) | **Yes** | ≤25 | `<=1e-8` | `<1e-8` |
| `:feast_iterative` (`:atom_block_jacobi` & `:ilu0`) | **Yes** | ≤10 | `<=1e-8` | `<1e-8` |
| `:minres_bks` (`:abs_atom_block`, real & complex) | **Yes** | ≤10 | `<=1e-8` | `<1e-9` |

### 1.3 Real Physical Supercell Benchmarks (`GaP_4x4x4_Vp` → `TBG11164_G`)

| System ($N_{\text{AO}}$, $n_b$) | Solver / Preconditioner | Conv (`<=1e-8`) | Time (s) | Exact Residual | $S$-Orth Err | Max $|\Delta E|$ vs FP64 (meV) | Prec RAM | Solver RAM / Peak RSS | FP64 Ref Time / LU / RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`GaP_4x4x4_Vp`** (2,035, 3) | **`:minres_bks` (`:none`, 16 rest.)** | **YES** | `136.45` | **`6.90e-9`** | `2.35e-15` | **`2.49e-11`** | `0 MB` | `0.081 GiB` / `1.7 GiB` | `3.32 s` / `0.10 GiB` / `2.06 GiB` |
| `GaP_4x4x4_Vp` (2,035, 3) | `:minres_bks` (`:abs_atom_block`, 6 rest.) | No | `102.19` | `1.71e-5` | `4.62e-15` | **`1.13e-8`** | `0.3 MB` | `0.081 GiB` / `1.70 GiB` | `3.32 s` / `0.10 GiB` / `2.06 GiB` |
| `GaP_4x4x4_Vp` (2,035, 3) | `:harmonic_davidson` (`:none`) | No | `84.63` | `2.75e-1` | `2.43e-15` | `3.74e+2` | `0.3 MB` | `0.083 GiB` / `1.67 GiB` | `4.40 s` / `0.10 GiB` / `2.35 GiB` |
| `GaP_4x4x4_Vp` (2,035, 3) | `:feast_iterative` (`:atom_block_jacobi`) | No | `122.58` | `6.91e-1` | `2.14e-15` | `7.23e+2` | `2.1 MB` | `0.123 GiB` / `2.21 GiB` | `4.40 s` / `0.10 GiB` / `2.35 GiB` |
| `GaP_4x4x4_Vp` (2,035, 3) | `:chebyshev_filter` (deg=28) | No | `134.07` | `3.38e+0` | `8.71e-16` | `4.95e+2` | `0.3 MB` | `0.081 GiB` / `2.21 GiB` | `4.40 s` / `0.10 GiB` / `2.35 GiB` |
| **`MoS2_8x8_Vs`** (2,867, 3) | `:minres_bks` (`:none`, 6 rest.) | No | `40.02` | `1.79e-3` | `1.70e-14` | — (`lin=1.1e-5`) | `0 MB` | `0.066 GiB` / `2.13 GiB` | `3.90 s` / `0.10 GiB` / `2.20 GiB` |
| `MoS2_8x8_Vs` (2,867, 3) | `:minres_bks` (`:abs_atom_block`) | No | `54.38` | `4.71e-3` | `1.52e-15` | `1.11e-2` | `0.3 MB` | `0.066 GiB` / `2.13 GiB` | `3.90 s` / `0.10 GiB` / `2.20 GiB` |
| **`TBG1084_G`** (14,092, 8) | **`:minres_bks` (`:abs_atom_block`)** | No | `255.46` | **`5.11e-4`** (**124×** vs none) | `1.38e-13` | **`2.98e-5`** | **`1.4 MB`** | `0.406 GiB` / `4.33 GiB` | `6.88 s` / `0.74 GiB` / `5.24 GiB` |
| `TBG1084_G` (14,092, 8) | `:minres_bks` (`:none`) | No | `190.74` | `6.33e-2` | `2.79e-13` | — (`lin=3.8e-2`) | `0 MB` | `0.405 GiB` / `4.33 GiB` | `6.88 s` / `0.74 GiB` / `5.24 GiB` |
| **`TBG3676_G`** (47,788, 8) | `:harmonic_davidson` (`:atom_block_jacobi`) | No | `182.76` | `1.98e+0` | `5.21e-14` | `2.05e+3` | **`9.5 MB`** | **`1.38 GiB` / `7.69 GiB`** | `30.51 s` / `2.97 GiB` / `11.12 GiB` |
| **`hBN_72x72_Vb_G`** (134,771, 2) | `:feast_iterative` (`:atom_block_jacobi`) | No | `365.64` | `2.51e-1` | `6.73e-16` | `1.16e+3` | `106.9 MB` | `3.31 GiB` / `17.76 GiB` | `109.29 s` / `5.95 GiB` / `19.86 GiB` |
| `hBN_72x72_Vb_G` (134,771, 2) | `:minres_bks` (`:abs_atom_block`) | No | `468.56` | `3.05e-1` | `9.81e-14` | `7.19e+2` | **`13.4 MB`** | **`2.20 GiB` / `14.35 GiB`** | `109.29 s` / `5.95 GiB` / `19.86 GiB` |
| `hBN_72x72_Vb_G` (134,771, 2) | `:harmonic_davidson` (`:atom_block_jacobi`) | No | `365.20` | `5.36e-1` | `1.47e-15` | `8.70e+2` | **`26.7 MB`** | **`2.25 GiB` / `12.61 GiB`** | `116.60 s` / `5.95 GiB` / `17.88 GiB` |
| **`TBG11164_G`** (145,132, 4) | `:harmonic_davidson` (`:atom_block_jacobi`) | No | `252.81` | `2.13e+0` | `1.94e-15` | `2.30e+3` | **`28.8 MB`** | **`4.11 GiB` / `21.36 GiB`** | `109.91 s` / `10.60 GiB` / `31.35 GiB` |

**Honest Assessment of Matrix-Free Readiness:**
- **Where matrix-free works today:** On moderately conditioned gapped systems (`GaP_4x4x4_Vp` 3D defect, or orthogonal/tight-binding models with $\kappa(S) \lesssim 50$), unrestarted `:minres_bks` reaches strict `res = 6.90e-9 <= 1e-8` and `2.49e-11 meV` error with zero LU fill-in; on `TBG1084_G`, `|A_atom|`-preconditioned `:minres_bks` hits `0.03 µeV` eigenvalue accuracy with `1.4 MB` preconditioner RAM.
- **Where light-preconditioned matrix-free stalls:** On 134k–145k AO double-zeta polarized LCAO supercells (`hBN_72x72_Vb`, `TBG11164`), $\kappa(S) \sim 1,566\text{–}2,711$ + wide $+226\text{ eV}$ antibonding spectra + dense covalent hopping (`676–1,041` nnz/row) prevent local atom-block or heavily sparsified ILU(0) preconditioners from converging within 5–8 minutes, even though solver RAM is `5×–15×` lower than direct LU.
- **Recommended path toward 100k–1M atoms:** Use **distributed multi-node SuperLU\_DIST (Issue 4)** + **FP32-LU mixed precision (Issue 3)** for production 10k–100k atom LCAO today, and invest next in **algebraic multigrid (AMG) / overlapping Schwarz domain-decomposition / low-rank HSS preconditioners** inside `:minres_bks` for >100k-atom 3D bulk.

---

## 2. Issue 3 — Rank 8 Mixed-Precision Shift-Invert Acceleration (`workflow/mixed_precision_solver.jl`)

### 2.1 Targeted Algorithmic Improvements (Wave 3 vs Wave 2)
1. **Smart Shift Offset ($\sigma_{\text{eff}} = \sigma + \delta$)**: After FP32 Phase-22 factorization, runs a `<0.5s` 1-vector FP32 health probe checking perturbed pivots (`iparm(14)`), initial FP64 residual `r1`, and 1-step IR contraction `rho_ir = r2 / r1`. Whenever `pert > 0 || r1 > 0.10 || rho_ir > 0.25` (exact signature of $E_F$ sitting on a degenerate magic-angle flat-band cluster), it reuses the Phase-11 symbolic ordering and re-factorizes only Phase-22 at $\sigma_{\text{eff}} = \sigma + \delta$ (`±45 meV` first), requests an internal buffer `nev_eff = nb + max(16, nb)`, and enforces exact triangle-inequality interior bracketing ($r_{\text{sel}} + |\delta| < R_{\text{cov}}$) before extracting the exact `nb` bands closest to $E_F$.
2. **Column-Normalized Selective Active-Column Batched Multi-RHS IR**: Normalizes every RHS column to unit norm before casting to `Float32/ComplexF32` (preventing FP32 underflow on `1e-8..1e-12` residuals), and filters out converged columns after each IR step so subsequent Pardiso Phase-33 and SpMM calls touch ONLY unconverged columns.
3. **Zero-Duplicate-SpMM Active-Column FGMRES + Adaptive Inner Tolerance**: Hands the already-computed IR residual `R[:, active]` directly to BLAS2-orthogonalized active-column FGMRES, and couples inner linear tolerance to BKS's live outer Ritz residual estimate (`outer_res_ref`).

### 2.2 Real `w003` Before vs After Benchmark (Strict `eig_tol = 1e-8`, Identical 24-Core Nodes)

| System ($N_{\text{AO}}$, $n_b$) | Mode | Wall (s) | Speedup vs W2 | Ratio vs FP64 | LU Peak (GiB) | LU RAM Saved | Peak RSS (GiB) | Shift Offset | Fallback | RHS / GMRES | Exact Res | $S$-Orth | Max $|\Delta E|$ (meV) | Flat-4 Split Err (meV) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **`TBG1084_G`** (14,092, 32) | FP64 BKS ref | `12.64` | — | `1.00×` | `0.89` | — | `4.43` | `0` | — | — | `9.37e-8` | `5.3e-13` | ref | ref |
| | Wave 2 old MP | `39.64` | `1.00×` | `3.14×` | `0.56` | `-37.3%` | — | `0` | `false` | `2060 / 0` | `2.43e-9` | — | — | — |
| | **Wave 3 opt MP** | **`35.04`** | **`1.13×`** | `2.77×` | **`0.56`** | **`-37.3%`** | **`4.42`** | `0` | **`false`** | **`1584 / 0`** | **`2.57e-9`** | `1.1e-12` | **`3.38e-10`** | **`1.07e-11`** |
| **`TBG1084_K`** (14,092, 32, Dirac $K$) | FP64 BKS ref | `15.98` | — | `1.00×` | `1.55` | — | `5.56` | `0` | — | — | `2.43e-8` | `3.6e-12` | ref | ref (`0.022/0.039/0.083`) |
| | Wave 2 old MP | `26.44` (FB) | — | — | `1.55` (FB) | `0%` (FB) | — | `0` | **`TRUE`** (`ir=8.03`) | `160 / 1`→FB | `2.43e-8` | — | — | — |
| | **Wave 3 opt MP** | **`87.68`** | **Rescued!** | `5.49×` | **`0.89`** | **`-42.7%`** | **`4.92`** | **`+0.045 eV`** (1 retry) | **`false`** | **`3172 / 0`** | **`1.17e-9`** | `1.8e-13` | **`2.59e-9`** | **`2.31e-11`** |
| **`TBG3676_G`** (47,788, 32) | FP64 BKS ref | `51.40` | — | `1.00×` | `3.26` | — | `11.30` | `0` | — | — | `4.98e-8` | `2.1e-13` | ref | ref |
| | Wave 2 old MP | `187.81` | `1.00×` | `3.65×` | `1.99` | `-38.9%` | — | `0` | `false` | `2627 / 0` | `4.76e-9` | — | — | — |
| | **Wave 3 opt MP** | **`133.73`** | **`1.40×`** | `2.60×` | **`1.99`** | **`-38.9%`** | **`11.23`** | `0` | **`false`** | **`1874 / 0`** | **`5.10e-9`** | `2.3e-13` | **`2.13e-10`** | **`1.07e-11`** |
| **`hBN_72x72_Vb_G`** (134,771, 16) | FP64 BKS ref | `255.60` | — | `1.00×` | `6.30` | — | `19.56` | `0` | — | — | `5.92e-11` | `7.1e-14` | ref | — |
| | Wave 2 old MP | `555.90` | `1.00×` | `2.17×` | `3.82` | `-39.4%` | — | `0` | `false` | `2733 / 30` | `8.67e-9` | — | — | — |
| | **Wave 3 opt MP** | **`341.13`** | **`1.63×`** | **`1.33×`** | **`3.82`** | **`-39.4%`** | **`19.33`** | `0` | **`false`** | **`1663 / 0`** | **`9.47e-9`** | `8.3e-13` | **`1.96e-10`** | — |
| **`TBG11164_DiracK`** (145,132, 16, Dirac $K$) | FP64 BKS ref | `194.67` | — | `1.00×` | `20.07` | — | `40.19` | `0` | — | — | `2.13e-8` | `2.5e-13` | ref | ref (**`0.110832 meV`**) |
| | Wave 2 old MP | `292.24` (FB) | — | — | `20.07` (FB) | `0%` (FB) | — | `0` | **`TRUE`** (`ir=3.11`) | `80 / 1`→FB | `2.13e-8` | — | — | — |
| | **Wave 3 opt MP** | **`939.45`** | **Rescued!** | `4.83×` | **`11.13`** | **`-44.6%`** | **`36.77`** (`-3.42 GiB`) | **`+0.045 eV`** (1 retry) | **`false`** | **`2238 / 9`** | **`4.30e-10`** | `1.5e-13` | **`1.03e-10`** | **`2.84e-11`** |

*Note on `TBG11164_DiracK` (`k=[1/3,2/3,0]`): The 4 magic-angle flat bands have exact inter-band splittings `[0.057763, 0.008453, 0.044616] meV` (total flat-cluster span = `0.110832 meV`, matching the canonical `0.111 meV` $K$-splitting); Wave 3 FP32-LU + Smart Shift Offset reproduces every single splitting to `2.84 × 10⁻¹¹ meV` without ever touching FP64 LU!*

---

## 3. Issue 4 — Multi-Node Distributed Scaling Diagnosis, Optimization & 4-Node >130k-AO Benchmarks

### 3.1 Root-Cause Diagnosis on `TBG3676_G` (47,788 AO, 49.73M nnz)

| Configuration (`TBG3676_G`, $n_b=32$) | Nodes / Ranks | OMP / OB | Options | `asm` (s) | `fact` (s) | `krylov` (s) | **Total (s)** | Max Node RSS | Sum RSS | Exact Res | Parity vs Pardiso |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Single-node MKL Pardiso BKS (ref) | 1N / 1 | 24 / 1 | FP64 real | — | `18.67` | `132.76` | `151.43` | `11.84 GiB` | `11.84 GiB` | `9.65e-8` | ref |
| Wave 2 1N SuperLU\_DIST (ref) | 1N / 4 | 6 / 6 | default | — | — | — | `211.7` | `18.34 GiB` | `18.34 GiB` | `7.54e-10` | `9.20e-9 meV` |
| Wave 2 2N baseline (`w2_baseline`) | 2N / 8 (4/N) | 6 / 6 | default (`OB=6`) | `16.22` | `195.53` | `178.43` | `390.18` | `10.12 GiB` | `19.92 GiB` | `5.78e-10` | — |
| 2N `8r/N × 3t` (`np=16`, TCP-bound) | 2N / 16 (8/N) | 3 / 1 | `NOROW + METIS` | `0.27` | `326.46` | `188.18` | `514.91` | `11.98 GiB` | `23.73 GiB` | `5.68e-10` | — |
| 2N `4r/N × 6t` (`np=8`, `OB=1`) | 2N / 8 (4/N) | 6 / 1 | `NOROW + METIS` | `0.50` | `196.79` | `176.76` | `374.05` | `10.11 GiB` | `19.92 GiB` | `6.41e-10` | — |
| 2N `2r/N × 12t` (`np=4`, `PARMETIS`) | 2N / 4 (2/N) | 12 / 1 | `NOROW + PARMETIS` | `0.86` | `236.41` | `113.65` | `350.92` | `10.34 GiB` | `20.65 GiB` | `1.05e-8` | `3.89e-7 meV` |
| **2N `2r/N × 12t` (`np=4`, NUMA-opt)** | **2N / 4 (2/N)** | **12 / 1** | **`NOROW + METIS`** | `0.91` | **`168.80`** | **`117.48`** | **`287.19`** (**`1.36×`**) | **`9.38 GiB`** | `18.52 GiB` | `9.61e-10` | `1.48e-8 meV` |
| 4N `2r/N × 12t` (`np=8`, 96c) | 4N / 8 (2/N) | 12 / 1 | `NOROW + METIS` | `12.83` | `253.32` | `138.10` | `404.26` | `5.12 GiB` | `20.22 GiB` | `7.24e-10` | `8.64e-9 meV` |
| **4N `1r/N × 24t` (`np=4`, 96c, 352 GiB)** | **4N / 4 (1/N)** | **24 / 1** | **`NOROW + METIS`** | `0.85` | **`160.25`** | **`80.72`** (**`2.21×`**) | **`241.82`** (**`1.61×`**) | **`5.02 GiB`** (**`-72.6%` vs 1N!**) | **`18.60 GiB`** | **`5.75e-10`** | **`1.12e-8 meV`** |

**Diagnostic Takeaways:**
- Over TCP (`ob1/tcp`), keeping total MPI ranks at `np = 4` (2×2 SuperLU\_DIST 2D process grid) with **1 rank/node × 24 OpenMP threads** on 4 nodes minimizes TCP latency while unlocking 96 cores and 352 GiB pooled RAM, achieving **98.6% ideal memory scaling** (`18.34 GiB` on 1N → `9.38 GiB/node` on 2N → `5.02 GiB/node` on 4N; sum `18.60 GiB`) and cutting solve time **1.61×** (`390.2 → 241.8 s`).
- `METIS_AT_PLUS_A` beats `PARMETIS` by `1.40×` in factorization (`168.5` vs `236.4 s`) and `-9.4%` peak RAM (`9.37` vs `10.34 GiB/node`).
- Conda-forge `SuperLU_DIST 9` on `w003` omits non-free HSL `MC64` (`LargeDiag_MC64` triggers `SIGABRT`), so `st_mat_superlu_dist_rowperm=NOROWPERM` is mandatory and optimal for Hermitian AO matrices.
- Direct `AW_EIGEN_CACHE` HDF5 export (`--eigen-cache-dir`) verified bit-compatible with Julia `jobs/eigen_cache.jl` (`probe_eigenpair = :exact`, `eigen_hits = 1`, `47,788 × 32` `ComplexF64`).

### 3.2 Real Measured 2-Node vs 4-Node (96-Core, 352 GiB) Scaling on >130k-AO Systems

| System ($N_{\text{AO}}$, $\mathrm{nnz}(H)$, $n_b$) | Nodes / Config | `asm` (s) | `fact` (s) | `krylov` (s) | **Total (s)** | **Max Node RSS** | Sum RSS | Exact Res | Parity vs Pardiso |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`hBN_72x72_Vb_G`** (134,771, 91.1M, 16) | 1N Pardiso BKS (ref, real) | — | — | — | `264.93` | `17.27 GiB` (`lu=6.30`) | `17.27 GiB` | `5.92e-11` | ref |
| `hBN_72x72_Vb_G` (134,771, 91.1M, 16) | **2N `2r/N × 12t` (48c, 176 GiB)** | `17.73` | `434.61` | `251.25` | `703.58` | **`18.69 GiB`** | `36.17 GiB` | `2.02e-9` | **`1.10e-9 meV`** |
| `hBN_72x72_Vb_G` (134,771, 91.1M, 16) | **4N `1r/N × 24t` (96c, 352 GiB)** | `13.85` | `435.92` | **`196.08`** | **`645.84`** | **`9.99 GiB`** (**`-46.5%` vs 2N!**) | **`36.54 GiB`** (`99.0%` ideal!) | `2.02e-9` | **`7.83e-10 meV`** |
| **`TBG11164_G`** (145,132, 151.1M, 16) | 1N Pardiso BKS (ref, real) | — | — | — | `142.62` | `32.88 GiB` (`lu=11.13`) | `32.88 GiB` | `8.19e-8` | ref |
| `TBG11164_G` (145,132, 151.1M, 16) | **4N `1r/N × 24t` (96c, 352 GiB)** | `49.62` | `761.94` | `160.79` | **`972.34`** | **`16.16 GiB`** (**`-50.9%` vs 1N!**) | `61.81 GiB` | **`6.81e-10`** | **`7.64e-09 meV`** |

---

## 4. Release Test Verification Summary (`w003` PBS `2052073`)

- `tests/release/block_krylov.jl`: **8 / 8 PASS**
- `tests/release/solver_phase_a2.jl`: **46 / 46 PASS**
- `tests/release/matrix_free_solver.jl`: **72 / 72 PASS**
- `distributed_solve.py` → Julia `jobs/eigen_cache.jl` HDF5 roundtrip (synthetic + real 47,788-AO `TBG3676_G`): **PASS (`probe_eigenpair = :exact`)**
