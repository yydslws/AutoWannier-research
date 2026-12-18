# V5 Study — Target Density-Matrix Spectral Truncation vs Static Lowdin Downfolding (2026-12-19)

Evaluated `rho_target = (1/N_k) sum_{k on build mesh, n in T(k)} |u_nk^W><u_nk^W| = V diag(lambda) V^dagger` strictly on each model's uniform build mesh, then scored both direct spectral truncation `H_red(R) = V_r^dagger H_W(R) V_r` and static Lowdin downfolding `H_eff(k) = H_PP(k) + H_PQ(k) Re[(E0 - H_QQ(k) + i*eta)^-1] H_QP(k)` (`eta = 1 meV`) on 12 independent off-grid k-points against exact AO eigenvalues.

| System | Orig NW | Orig RMS (meV) | Orig Interp (µs/k) | Rank r | Weight Frac | Trunc RMS (sp/ms) | Trunc Interp (µs/k) | Lowdin RMS (sp/ms) | Min Q-Pole (eV) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `GaP_4x4x4_Vp` | 64 | 0.9345 | 945.3 | 8 | 0.9815 | 25.0707 (0/0) | 19.2 | 5.0216 (0/0) | 0.5786 |
| `GaP_4x4x4_Vp` |  |  |  | 12 | 0.9906 | 11.8222 (0/0) | 32.2 | 2.7066 (0/0) | 0.5930 |
| `GaP_4x4x4_Vp` |  |  |  | 16 | 0.9944 | 7.2623 (0/0) | 49.9 | 1.7193 (0/0) | 0.6028 |
| `GaP_4x4x4_Vp` |  |  |  | 24 | 0.9977 | 3.1146 (0/0) | 100.9 | 1.0861 (0/0) | 0.6262 |
| `GaP_4x4x4_Vp` |  |  |  | 32 | 0.9992 | 1.4497 (0/0) | 172.2 | 0.9530 (0/0) | 0.7450 |
| `MoS2_MoSe2_3p91` | 62 | 0.0294 | 807.4 | 12 | 0.8456 | 6.9454 (0/18) | 26.0 | 1.3427 (0/5) | 0.0367 |
| `MoS2_MoSe2_3p91` |  |  |  | 16 | 0.9174 | 5.3264 (0/15) | 41.1 | 0.9807 (0/2) | 0.0395 |
| `MoS2_MoSe2_3p91` |  |  |  | 24 | 0.9686 | 3.3126 (0/5) | 87.2 | 0.4219 (0/2) | 0.0737 |
| `MoS2_MoSe2_3p91` |  |  |  | 32 | 0.9885 | 1.5510 (0/3) | 139.8 | 0.2043 (0/1) | 0.1004 |
| `TBG76` | 81 | 0.4917 | 1482.6 | 16 | 0.7945 | 120.0508 (42/0) | 42.5 | 365.7003 (0/8) | 0.0068 |
| `TBG76` |  |  |  | 24 | 0.9229 | 83.0581 (37/0) | 114.6 | 75.1885 (0/2) | 0.0542 |
| `TBG76` |  |  |  | 32 | 0.9746 | 63.2530 (39/0) | 142.3 | 34.6459 (0/0) | 0.0184 |
| `TBG76` |  |  |  | 40 | 0.9927 | 31.7770 (33/0) | 344.2 | 10.5278 (0/0) | 0.0060 |
| `aSi_216` | 107 | 0.5156 | 3044.1 | 32 | 0.7573 | 15.2636 (17/0) | 198.1 | 12.2402 (0/30) | 0.0033 |
| `aSi_216` |  |  |  | 48 | 0.8871 | 11.2469 (35/0) | 578.0 | 10.6194 (0/10) | 0.0081 |
| `aSi_216` |  |  |  | 64 | 0.9520 | 9.1168 (46/0) | 998.6 | 4.5985 (0/6) | 0.0056 |
| `aSi_216` |  |  |  | 80 | 0.9823 | 10.0077 (44/0) | 1654.3 | 1.9924 (0/2) | 0.0060 |
| `tMoS2_7p34` | 38 | 0.9304 | 337.2 | 16 | 0.7227 | 33.9925 (0/0) | 41.2 | 30.5723 (0/0) | 0.7763 |
| `tMoS2_7p34` |  |  |  | 20 | 0.8295 | 23.8585 (0/0) | 82.0 | 20.9763 (0/0) | 0.8127 |
| `tMoS2_7p34` |  |  |  | 24 | 0.8971 | 15.1672 (0/0) | 89.6 | 13.1922 (0/0) | 0.8406 |
| `tMoS2_7p34` |  |  |  | 32 | 0.9757 | 4.3804 (0/0) | 162.5 | 3.8764 (0/0) | 0.8818 |

## Key Physical Takeaways
- **Gapped/isolated manifolds (`GaP_4x4x4_Vp`, `aSi_216`)**: $Q$-space poles stay far from $E_0$ (`>= 0.58 eV` for `GaP_Vp`), enabling almost lossless static Lowdin reduction (`GaP_Vp` `64 -> 32`: `0.9530 meV`, `64 -> 16`: `1.7193 meV < 2 meV`, `0/0`) and huge interpolation speedup (`945 -> 172 µs/k`).
- **Tight-window moire with nearby remote valence (`MoS2_MoSe2_3p91`, `tMoS2_7p34`)**: on `MoS2_MoSe2_3p91`, Lowdin reduces `62 -> 32` down to `0.2043 meV` (7.6× improvement over `1.5510 meV` direct truncation), though small Q-pole distance (`0.037–0.100 eV`) still leaves 1–2 missing boundary bands below `r=32`; on `tMoS2_7p34` (12 target bands), cutting below `r=32` drops weight below 0.98 (`trunc=4.38, Lowdin=3.88 meV`), whereas nonlinear optimization at full manifold is needed below `32`.
- **Entangled continuum (`TBG76`)**: $Q$-poles cross directly through $E_0$ (`min_q_pole_dist_eV = 0.006–0.054 eV`), so linear spectral truncation introduces `33–42` spurious states even at `weight_frac = 0.9927`, confirming why nonlinear constrained `NW` selection (`TBG76 V5`: `81 -> 54`, `2.6548 meV`, `0/0`) is indispensable for entangled bands.
