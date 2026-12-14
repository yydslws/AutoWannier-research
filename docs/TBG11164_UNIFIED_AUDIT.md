# Unified Apples-to-Apples Audit of `TBG11164` (145,132 AO) Wannier Models

## 1. Executive Summary

Prior reports compared two incompatible evaluations for magic-angle twisted bilayer graphene `TBG11164` (11,164 atoms, 145,132 atomic orbitals, $E_F = 8.3063\text{ eV}$, `6x6x1` mesh, `count:8` $\to$ globally gap-snapped 16-band target `[22323..22338]`, `nw = 32`):
- Prior best `TBG11164_snap12` (`p2_live_verify/tbg11164_snap12`) reported 16-band RMS **`0.5859 meV`** on **28 off-6x6-mesh points** using order-preserving 1-to-1 band matching on `[22323..22338]`.
- Phase B `TBG11164_smooth` (`deep_opt_20261214/physics_wave1/runs/TBG11164_smooth`) reported 16-band RMS **`1.3571 meV`** vs a **`3.7112 meV`** baseline on **25 off-grid points**.

This audit evaluates **all** existing and fresh `dev-lws @ 52a1ffa` models (plus the Wave 3 fixed smooth-freeze build from `opt/wave3-ops-soc`) on the **exact same 35-point dense exact 145,132-AO $\Gamma\text{--}M\text{--}K\text{--}\Gamma$ benchmark CSV** (`TBG11164_dense35_ao.csv`, both all-35 points and the exact same 28 off-6x6-mesh points) using exact order-preserving 1-to-1 matching across all four canonical scopes.

### Key Findings

1. **Phase B's `TBG11164_smooth` was NOT strictly better than `TBG11164_snap12`:**
   - Its `report.json` status was actually **`quality_failed`** (`ERR_QUALITY_FAILED`) due to **21 spurious ghost states** entering the target energy span (and `subspace_opt` did not converge: `grad_inf = 0.0757` at 2,000 iterations).
   - On the exact same 28 off-grid points, Phase B `TBG11164_smooth` **degraded the 4 magic-angle flat bands `[22327..22330]` by $2.93\times$** (`0.0283 -> 0.0829 meV` RMS; max `0.1064 -> 0.2419 meV`) and degraded the 8 requested bands `[22325..22332]` by **$2.36\times$** (`0.0407 -> 0.0959 meV`), while lowering `m_min_sv` (`0.8165 -> 0.7741`) and worsening real-space edge decay by $3.1\times$ (`1.39e-5 -> 4.28e-5`).
   - Its genuine strength was curing the lower-edge `KG_1_24` pinching error on band `22323` (`5.4047 -> 0.5190 meV`), which lowered the 12-band (`0.5752 -> 0.2019 meV`) and 16-band (`0.5859 -> 0.4499 meV`) RMS—but only at the unacceptable cost of 21 ghost states and a $3\times$ loss in flat-band precision.
2. **Exact origin of the `1.357` vs `3.711` vs `0.586 meV` discrepancy:**
   - **2-band index shift:** Phase B's ad-hoc JSON (`tbg11164_smooth_vs_old.json`) evaluated `16_snapped` as `rel_to_j4 = [-6..+9]` = **`[22321..22336]`**, which is shifted downward by 2 bands relative to the actual globally gap-snapped target **`[22323..22338]`** (`rel_to_j4 = [-4..+11]`). Because `snap12` never targeted bands `22321–22322`, it was penalized by `20.7–24.8 meV` on non-target bands, inflating its apparent 16-band RMS from `0.5859 meV` to `3.7112 meV` (nearest-eigenvalue) / `4.9523 meV` (1-to-1).
   - **Non-injective nearest-eigenvalue matching:** Phase B matched each AO band independently to the closest Wannier eigenvalue rather than 1-to-1, masking `snap12`'s `5.405 meV` `KG_1_24` band `22323` kink as `0.380 meV` and slightly understating `4_flat` errors (`0.0228` vs `0.0253 meV` on all 35 points).
   - **Point subset (`25` vs `28` off-grid points)** and **different optimizer mode** (`joint_manifold` with `lambda = 40.0` instead of default `split_joint_manifold`).
3. **Root cause in `subspace_opt.jl` (`select_k_selective_frozen_ids`) and verified Wave 3 fix:**
   - In `52a1ffa`, `subspace_opt.jl:236` contained a literal guard bypass (`elseif g_out < protect_core_gap_eV || true`), ignored `target_ids`, and peeled iteratively for `max_iter_peel = 3`, unfreezing **`540 / 576` (`93.75%`)** of all target states across all 36 $k$-points—including the 4 magic-angle flat bands! Running `k_selective_smooth_freeze = true` on `52a1ffa` reproduced the failure (`quality_failed`, **27 ghosts**, `4_flat = 0.1034 meV` [$3.65\times$ worse], `16_snapped max = 6.6239 meV`).
   - After coordinating with `@ops-soc-s23` (`opt/wave3-ops-soc`), fixing `select_k_selective_frozen_ids` to remove `|| true` and restrict peeling strictly to outer snapped boundaries (`max_peel_per_side = 2`, protecting the core interior manifold) unfroze only **`91 / 576` (`15.8%`)** boundary states and stayed cleanly inside `split_joint_manifold`:
     * **`status = passed`, 0 ghost states** (all 21–27 ghosts eliminated!)
     * **Internal 9-pt off-grid RMS = `0.0991 meV`** (beats `snap12`'s `0.1020 meV`)
     * **`m_min_sv = 0.8252`** (beats `snap12`'s `0.8165`), **`Omega/nw = 1048.87 Å²`**, real-space edge decay **`1.05e-5`** (cleaner than `snap12`'s `1.39e-5`)
     * **`4_flat` off-28 RMS = `0.0377 meV` / max `0.1103 meV`** (flat-band bandwidth `35.8512 meV` [`+0.0002 meV` exact], $K$-splitting `0.1108 meV` [`-0.0002 meV` exact])
     * **`8_requested` off-28 RMS = `0.0434 meV` / max `0.1221 meV`** (lower max than `snap12`'s `0.1462 meV`)
     * **`12_gamma` off-28 RMS = `0.4660 meV` / max `3.5031 meV`** (`-19%` RMS, `-35%` max vs `snap12`)
     * **`16_snapped` off-28 RMS = `0.5305 meV` / max `4.2381 meV`** (`-9.5%` RMS, `-22%` max vs `snap12`—lowest 16-band max error of every model tested, with zero ghosts!)
4. **Fresh `dev-lws @ 52a1ffa` default model + Gated MDR:**
   - Standard WS `wannier90_hr.dat` reproduces `TBG11164_snap12` to **all 4 decimal places** across every scope (`0.0283 / 0.0407 / 0.5752 / 0.5859 meV`).
   - Gated MDR (`wannier90_mdr_hr.dat`) passed all four physical gates, improved internal 9-pt RMS `0.1020 -> 0.0991 meV`, improved 16-band off-28 RMS `0.5859 -> 0.5710 meV`, and reduced real-space edge decay by **$10\times$** (`1.39e-5 -> 1.37e-6`), with a negligible `0.0027 meV` change on `4_flat` (`0.0283 -> 0.0310 meV`).

---

## 2. Unified Evaluation Protocol

- **Hamiltonian & Target:** `autowannier-data/diagA-1207/stitch-v2/halo18` (11,164 atoms, 145,132 AO, DeepH predicted), `phys11164.toml` ($E_F = 8.3063\text{ eV}$, $N_{\text{val}} = 44{,}656$), `6x6x1` $\Gamma$-centered mesh, `--target count:8` (auto-snapped by `snap_target_bands_to_gap` to 16 bands `[22323..22338]`), `nw = 32` (plus legacy 24W and 16W baselines for context).
- **Exact Reference Data:** `/home/public/dftcourse3/liwensheng/group-meeting-20261213/tbg11164_dense_kpath/TBG11164_dense35_ao.csv` — 35 high-symmetry $\Gamma\text{--}M\text{--}K\text{--}\Gamma$ points solved directly on the full 145,132-AO generalized eigenproblem (`res <= 1e-7`, median `~1e-12`), partitioned into **7 on-6x6-mesh points** (6 unique + duplicate `G_end`) and **28 off-6x6-mesh points** probing down to $\Delta k = 0.0233$ (`MK_15_16`) and $\Delta k = 0.0310$ (`KG_1_24`) around $K$.
- **Matching:** Exact optimal order-preserving 1-to-1 dynamic-programming match (`match_1to1_sorted`) between sorted reference AO bands and sorted Wannier eigenvalues at each $k$-point.
- **Canonical Band Scopes (1-based global AO band indices, anchored to `j4_idx` $\leftrightarrow$ `22327`):**
  - `4_flat`: `[22327..22330]` (4 magic-angle flat bands; exact bandwidth `35.8510 meV`, $K$-point 4-fold splitting `0.1110 meV`)
  - `8_requested`: `[22325..22332]` (user-requested `count:8` manifold)
  - `12_gamma`: `[22323..22334]` ($\Gamma$-isolated 12-band manifold; touches bands `22321–22322` by `0.011 meV` at $K$)
  - `16_snapped`: `[22323..22338]` (globally gap-snapped 16-band target; upper gap `3.411 meV` on `6x6`, lower gap `0.012 meV` at $K$)
  - Diagnostic shifted scope `shifted16`: `[22321..22336]` (`j4-6..j4+9`) included solely to reproduce Phase B's earlier misalignment.

---

## 3. Master Unified Apples-to-Apples Comparison Table

### 3.1 Model Quality, Continuity, Spread, Decay, and Flat-Band Observables

| Model | $n_w$ | Status (Ghosts) | Unfrozen States | Internal 9-pt RMS / Max (meV) | $m_{\min}(\text{SV})$ | $\Omega / n_w$ ($\text{\AA}^2$) | Decay $\|H_{\text{edge}}\|/\|H_0\|$ | Flat BW (ref `35.8510`) | $K$ 4-fold Split (ref `0.1110`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `out_conv` (legacy) | 24 | `quality_failed` (N/A) | — | — | — | 1294.46 | `2.43e-4` | `40.6065` (`+4.7555`) | `0.1108` (`-0.0002`) |
| `auto` (unsnapped `count:8`) | 16 | `passed` (N/A) | — | — | — | 1277.48 | `1.73e-5` | `35.8512` (`+0.0002`) | `0.1108` (`-0.0002`) |
| `TBG11164_snap12` (prior best) | 32 | **`passed` (0)** | 0 / 576 (0%) | `0.1020` / `0.5496` | `0.8165` | `1059.62` | `1.39e-5` | `35.8512` (`+0.0002`) | `0.1108` (`-0.0002`) |
| `TBG11164_smooth` (Phase B) | 32 | **`quality_failed` (21)** | 540 / 576 (93.8%) | `0.2407` / `1.8437` | `0.7741` | `999.61` | `4.28e-5` | `35.8570` (`+0.0060`) | `0.1108` (`-0.0002`) |
| `52a1ffa_default` (WS) | 32 | **`passed` (0)** | 0 / 576 (0%) | `0.1020` / `0.5496` | `0.8165` | `1059.62` | `1.39e-5` | `35.8512` (`+0.0002`) | `0.1108` (`-0.0002`) |
| `52a1ffa_default` (**Gated MDR**) | 32 | **`passed` (0)** | 0 / 576 (0%) | **`0.0991` / `0.5281`** | `0.8165` | `1059.62` | **`1.37e-6`** | `35.8512` (`+0.0002`) | `0.1108` (`-0.0002`) |
| `52a1ffa_sf_split` / `sf_joint` (buggy) | 32 | **`quality_failed` (27)** | 540 / 576 (93.8%) | `0.2610` / `2.14` | `0.8429` | `997.55` | `3.84e-5` | `35.8481` (`-0.0029`) | `0.1108` (`-0.0002`) |
| **`wave3_fixed_sf_split`** (`ops-soc-s23` fix) | 32 | **`passed` (0)** | **91 / 576 (15.8%)** | **`0.0991`** / `0.6846` | **`0.8252`** | `1048.87` | **`1.05e-5`** | **`35.8512` (`+0.0002`)** | **`0.1108` (`-0.0002`)** |

### 3.2 Exact 28 Off-6x6-Mesh Points — All 4 Canonical Scopes (RMS / Max in meV)

| Model | `4_flat` `[22327..22330]` | `8_requested` `[22325..22332]` | `12_gamma` `[22323..22334]` | `16_snapped` `[22323..22338]` | `KG_1_24` `b22323` | Diag Shifted `[22321..22336]` |
|---|---:|---:|---:|---:|---:|---:|
| `out_conv` (24W) | `2.0156` / `11.9222` | `8.3638` / `25.1031` | `12.8744` / `55.2714` | `17.5478` / `55.2714` | `34.3503` | `19.1156` / `55.2714` |
| `auto` (16W) | `0.1520` / `0.5770` | `0.6066` / `6.8788` | `8.2919` / `27.2676` | `58.1676` / `182.3264` | `41.4170` | `22.7940` / `88.7025` |
| `TBG11164_snap12` (32W) | **`0.0283` / `0.1064`** | **`0.0407`** / `0.1462` | `0.5752` / `5.4047` | `0.5859` / `5.4047` | `5.4047` | `4.9523` / `24.7900` |
| `TBG11164_smooth` (Phase B, **21 ghosts**) | `0.0829` / `0.2419` | `0.0959` / `0.3875` | `0.2019` / `2.0505` | `0.4499` / `5.1225` | `0.5190` | `2.3980` / `20.4537` |
| `52a1ffa_default` (32W WS) | **`0.0283` / `0.1064`** | **`0.0407`** / `0.1462` | `0.5752` / `5.4047` | `0.5859` / `5.4047` | `5.4047` | `4.9523` / `24.7900` |
| `52a1ffa_default` (32W **Gated MDR**) | `0.0310` / `0.1129` | `0.0414` / `0.1633` | `0.5703` / `5.3708` | `0.5710` / `5.3708` | `5.3708` | `4.9502` / `24.7520` |
| `52a1ffa_sf_split` (32W, **27 ghosts**) | `0.1034` / `0.2459` | `0.1337` / `0.5308` | `0.3231` / `2.4382` | `0.5835` / `6.6239` | `0.0138` (`b22324=2.187`) | `4.5137` / `37.2296` |
| **`wave3_fixed_sf_split`** (32W, **0 ghosts**) | `0.0377` / `0.1103` | `0.0434` / **`0.1221`** | **`0.4660` / `3.5031`** | **`0.5305` / `4.2381`** | **`3.5031`** | `5.8662` / `28.3285` |

### 3.3 Exact All-35 Dense Path Points — All 4 Canonical Scopes (RMS / Max in meV)

| Model | `4_flat` `[22327..22330]` | `8_requested` `[22325..22332]` | `12_gamma` `[22323..22334]` | `16_snapped` `[22323..22338]` |
|---|---:|---:|---:|---:|
| `TBG11164_snap12` / `52a1ffa_default` (WS) | **`0.0253` / `0.1064`** | **`0.0364`** / `0.1462` | `0.5144` / `5.4047` | `0.5240` / `5.4047` |
| `52a1ffa_default` (Gated MDR) | `0.0277` / `0.1129` | `0.0371` / `0.1633` | `0.5101` / `5.3708` | `0.5107` / `5.3708` |
| `TBG11164_smooth` (Phase B, 21 ghosts) | `0.0742` / `0.2419` | `0.0859` / `0.3875` | `0.1808` / `2.0505` | `0.4037` / `5.1225` |
| `52a1ffa_sf_split` (buggy, 27 ghosts) | `0.0926` / `0.2459` | `0.1197` / `0.5308` | `0.2891` / `2.4382` | `0.5294` / `6.6239` |
| **`wave3_fixed_sf_split`** (0 ghosts) | `0.0337` / `0.1103` | `0.0388` / **`0.1221`** | **`0.4169` / `3.5031`** | **`0.4746` / `4.2381`** |

---

## 4. Physical Tradeoff Analysis & Practical Recommendation

1. **Why the lower-edge `KG_1_24` pinch exists:** At $\Gamma$, `[22323..22334]` is isolated by $>159\text{ meV}$, but near $K$ bands `22323–22324` disperse down to `-102.75 meV` and touch `22321–22322` (`-102.77 meV`) with a gap of only **`0.011 meV`**. Strictly freezing band `22323` at $K$ while excluding `22321–22322` forces a sharp Bloch-subspace kink right next to $K$ (`5.405 meV` at `KG_1_24`, $\Delta k = 0.031$).
2. **Quantifying the boundary-vs-flat-band tradeoff:**
   - **Strict freeze (`52a1ffa_default`, `split_joint_manifold`, 0 unfrozen):** Achieves the tightest possible magic-angle flat bands (**`0.0283 meV`** off-28 RMS, **`0.1064 meV`** max) and `8_requested` (**`0.0407 meV`**) with 0 ghosts, accepting the `5.405 meV` single-band boundary kink at `KG_1_24 b22323` (`16_snapped` RMS `0.5859 meV`). Adding Gated MDR keeps 0 ghosts, lowers `16_snapped` to `0.5710 meV`, and tightens real-space decay $10\times$ (`1.37e-6`).
   - **Unprotected smooth-freeze (Phase B / buggy `52a1ffa`, 540/576 unfrozen):** Destroys core-band freezing, degrades `4_flat` by **$2.9\times$–$3.7\times$**, and introduces **21–27 ghost states** (`quality_failed`). Never acceptable for production.
   - **Core-protected boundary-only smooth-freeze (`wave3_fixed_sf_split`, 91/576 unfrozen):** Keeps **0 ghost states (`passed`)**, preserves exact flat-band bandwidth (`35.8512 meV`) and $K$-splitting (`0.1108 meV`), cuts `KG_1_24 b22323` by **35%** (`5.405 -> 3.503 meV`), improves `12_gamma` (`0.5752 -> 0.4660 meV`), improves `16_snapped` (`0.5859 -> 0.5305 meV`, lowest max `4.2381 meV`), and raises $m_{\min}(\text{SV})$ (`0.8165 -> 0.8252`), trading only `+0.0094 meV` on `4_flat` (`0.0283 -> 0.0377 meV`, still well below `0.04 meV`).
3. **Recommendation:**
   - Use **`52a1ffa_default` (`split_joint_manifold` + Gated MDR)** when maximum fidelity on the central 4 magic-angle flat bands (`0.028–0.031 meV`) and $10\times$ cleaner real-space decay (`1.37e-6`) are the priority.
   - Use **Wave 3 core-protected `k_selective_smooth_freeze` (`wave3_fixed_sf_split`)** when uniform accuracy across the full 12–16-band snapped manifold (including $K$-vicinity remote-band edges) is desired without sacrificing flat-band observables or allowing ghost states.

## 5. Provenance

- Evaluation script: `/home/public/dftcourse3/liwensheng/group-meeting-20261213/deep_opt_wave3_20261214/audit_s1/eval_tbg11164_unified.py`
- Full machine-readable audit JSON: `/home/public/dftcourse3/liwensheng/group-meeting-20261213/deep_opt_wave3_20261214/audit_s1/tbg11164_unified_final.json`
- Exact reference CSV: `/home/public/dftcourse3/liwensheng/group-meeting-20261213/tbg11164_dense_kpath/TBG11164_dense35_ao.csv`
