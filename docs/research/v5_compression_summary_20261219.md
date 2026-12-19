# V5 Precision-Constrained Dimensionality Compression & Performance Comparison (2026-12-19)

Comparison of automated zero-manual-parameter Wannier models before and after V5 constrained `choose_candidate(; tol_meV)` + low-cost AO/overlap-reusing `_step_nw_compress!`, alongside large-supercell Batch-2 V5 runs (`TBG3676`, `TBG3676_relaxed`, `Si_8x8x8_VSi`).

## Summary of Findings

1. **Significant Wannier dimension reduction & per-$k$ interpolation speedups**:
   - `TBG76` (`tol=5.0 meV`): compressed **`81 -> 54`** (`-33.3%`, compression ratio `12.2× -> 18.3×`), cutting per-$k$ interpolation time by **2.01×** (`0.622 ms -> 0.309 ms`, post-build speedup `4,491× -> 9,165×`) and build walltime by **1.68×** (`640.8 s -> 382.1 s`). Off-grid RMS (`2.6548 meV, 0/0`) satisfies `< 5.0 meV`.
   - `tMoS2_7p34` (`tol=2.0 meV`, pre-`0.85 * tol` margin): compressed **`38 -> 21`** (`-44.7%`), doubling per-$k$ interpolation speed (**1.99×**, `0.195 ms -> 0.098 ms`, post-build speedup `225,650×`), prompting the `0.85 * tol_loop` margin added in `76da484`.
   - `MoS2_MoSe2_3p91` (`tol=1.0 meV`): compressed **`62 -> 54`**, improving per-$k$ interpolation speed by **1.24×** (`0.364 ms -> 0.294 ms`) at `RMS = 0.0308 meV` (`0/1` missing).
   - `GaP_4x4x4_Vp` (`tol=2.0 meV`) and `aSi_216` (`tol=2.0 meV`): correctly rejected under-converged smaller `N_W` candidates (`nw=48` at `4.65 meV`; `nw=80/93` rejected by internal gate), holding `nw=64` (`0.8190 meV, 0/0`) and `nw=107` (`0.6216 meV, 0/0`).
2. **Large-supercell Batch-2 models achieve ultra-compact dimensions directly**:
   - `TBG3676` (`47,788` AO): **`nw=13`** (vs Exp-A `nw=40`, **3.1× smaller**), **`0.8793 meV (0/0)`**, `56.7 µs/kpt` (`1.37M×` post-build speedup, derived $N_k^* = 54.0$), `t_build = 4,179.6 s` (`0.68×` Exp-A).
   - `TBG3676_relaxed` (`47,788` AO): **`nw=13`** (vs Exp-A `nw=40`, **3.1× smaller**), **`0.5925 meV (0/0)`**, `52.0 µs/kpt` (`1.54M×` post-build speedup, derived $N_k^* = 50.4$), `t_build = 4,049.7 s` (`0.60×` Exp-A).
   - `Si_8x8x8_VSi` (`53,235` AO): **`nw=24`**, **`0.4474 meV (0/0)`**, `115.8 µs/kpt` (`6.12M×` post-build speedup, **$N_k^* = 12.72$**, 200-$k$ total speedup **`15.72×`**), `t_build = 9,015.3 s` (`0.49×` Exp-A).
3. **`TBG1084_relaxed` (`2.7943 meV` vs Exp-A `0.3227 meV`) Diagnostic**:
   - Inspection of `runs-expB-v4w4-20261219/TBG1084_relaxed/report.json` shows `refined_kmesh` (`[6,6,1]`) evaluated only `nw=8` (scoring internal selection `RMS = 1.8768 meV < tol = 2.0 meV, 0/0`), immediately terminating search without safety margin before off-grid error rose to `2.7943 meV` (whereas Exp-A used `nw=32`).

| System | Stage | AO | NW | Ratio | RMS (meV) | sp / ms | `t_build` (s) | MaxRSS (GB) | `t_AO,k` (s) | `t_interp,k` (ms) | Derived $N_k^*$ |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `TBG76` | before | 988 | 81 | 12.2× | 0.4917 | 0 / 0 | 640.84 | 15.74 | 2.793 | 0.622 | 229.4 |
| `TBG76` | after | 988 | **54** | **18.3×** | 2.6548 | 0 / 0 | **382.14** | **14.25** | 2.830 | **0.309** | **135.0** |
| `GaP_4x4x4_Vp` | before | 2035 | 64 | 31.8× | 0.9345 | 0 / 0 | 1140.20 | 9.02 | 8.705 | 0.391 | 131.0 |
| `GaP_4x4x4_Vp` | after | 2035 | 64 | 31.8× | **0.8190** | 0 / 0 | 1471.70 | 9.40 | 9.800 | 0.391 | 150.2 |
| `GaAs_4x4x4_VAs` | before | 9709 | 11 | 882.6× | 27.4490 | 0 / 0 | 1400.49 | 10.89 | 21.266 | 0.044 | 65.9 |
| `GaAs_4x4x4_VAs` | after | 9709 | **39** | 249.0× | **1.4356** | **0 / 0** | 4175.74 | 15.32 | 25.285 | 0.168 | 165.2 |
| `MoS2_MoSe2_3p91` | before | 14196 | 62 | 229.0× | 0.0294 | 0 / 0 | 2214.79 | 14.30 | 18.705 | 0.364 | 118.4 |
| `MoS2_MoSe2_3p91` | after | 14196 | **54** | **262.9×** | 0.0308 | 0 / 1 | **2141.32** | **13.96** | 18.923 | **0.294** | **113.2** |
| `tMoS2_7p34` | before | 5490 | 38 | 144.5× | 0.9304 | 0 / 0 | 789.04 | 7.11 | 21.602 | 0.195 | 36.5 |
| `tMoS2_7p34` | after | 5490 | **21** | **261.4×** | 2.8973 | 0 / 0 | 812.50 | 7.69 | 22.203 | **0.098** | 36.6 |
| `aSi_216` | before | 2808 | 107 | 26.2× | 0.5156 | 0 / 0 | 4125.75 | 28.28 | 12.719 | 1.254 | 324.4 |
| `aSi_216` | after | 2808 | 107 | 26.2× | 0.6216 | 0 / 0 | **3687.49** | **28.15** | 13.113 | 1.265 | **281.2** |
| `TBG3676` | V5-B2 | 47788 | **13** | **3676.0×** | **0.8793** | **0 / 0** | **4179.63** | 34.28 | 77.432 | **0.057** | **54.0** |
| `TBG3676_relaxed` | V5-B2 | 47788 | **13** | **3676.0×** | **0.5925** | **0 / 0** | **4049.68** | 33.29 | 80.283 | **0.052** | **50.4** |
| `Si_8x8x8_VSi` | V5-B2 | 53235 | **24** | **2218.1×** | **0.4474** | **0 / 0** | **9015.33** | 59.41 | 708.786 | **0.116** | **12.7** |
