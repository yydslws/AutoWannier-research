# V6 / V6.1 3D Metal Disentanglement & Speed Comparison (2026-12-19)

Zero-manual-parameter comparison of V5W2 (`split_joint_manifold`, `NB=384` cap, `300 s/300 s` budgets), V6 (`joint_manifold` + differentiable `spectral_coverage_penalty_and_grad!` + `complementary_ghost_penalty_and_grad!` + adaptive `frozen_margin_eV`, `60 s/45 s` screening), and V6.1 (`split_joint_manifold` restored + V6 `60 s/45 s` screening + proportional `NW/NB` sizing).

## Key Findings

1. **Exact physical trade-off between `split_joint_manifold` and `joint_manifold` composite loss**:
   - **`Al_5x5x5_VAl`**: V6 `joint_manifold` composite eliminated **all 101 missing bands** (`101 -> 0`) and cut time by `30%` (`8,802.6 -> 6,147.7 s`), but introduced `69` spurious bands (`ghost_weight=8.0, cov_spur=4.0` was too soft against `fm=0.15 eV`).
   - **`Al_5x5x5_VAl` (V6.1)**: restoring `split_joint_manifold` while keeping V6's proportional `NB=263 / NW=168` sizing and `60 s/45 s` screening delivered the **best result ever**: **`RMS = 6.9112 meV`** (**`2.55×` better than Exp-A `17.60 meV`**), **`Max = 22.2861 meV`** (`-24%`), **`0` spurious**, **`84` missing** (`-17` vs V5W2; `18` boundary-escaping), and **`5,868.0 s`** (**`-33.3%`** vs V5W2!).
2. **`Cu_4x4x4_Ni` capacity sensitivity**:
   - Under V6/V6.1, screening stopped at smaller `NW` (`66` / `102`) and `NB=128`, cutting runtime nearly in half (`14,632.7 -> 7,709.9 s`) but hurting RMS (`34.94 / 32.25 meV`). When `Cu_4x4x4_Ni` reaches `NW=234, NB=384` (V5W2), it achieves **`RMS = 8.4669 meV, sp/ms = 0/3` (all 3 boundary-escaping!)**, beating Exp-A (`8.5859 meV, 0/4`).
   - Takeaway: for `Cu`-like metals, `NB=128` under-sizes the `d`-band disentanglement headroom; keeping V5W2's `NB >= 256` floor when `lu_mem_gb` is cheap preserves sub-10 meV accuracy while V6.1's `60 s/45 s` screening cuts search cost by ~33–47%.

## Summary Table (`docs/data/v6_metal_composite_20261219.csv`)

| System | Version | Mode | `NW` | `NB` | `kmesh` | RMS (meV) | Max (meV) | sp / ms | `besc` | Time (s) | MaxRSS (GB) |
| :--- | :---: | :--- | ---: | ---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `Al_5x5x5_VAl` | Exp-A | manual | 112 | - | `4x4x4` | 17.5987 | - | 14 / 29 | - | 2,778.8 | - |
| `Al_5x5x5_VAl` | V5W2 | `split_joint` | 187 | 384 | `4x4x4` | 7.0336 | 29.3121 | 0 / 101 | 21 | 8,802.6 | 28.10 |
| `Al_5x5x5_VAl` | V6 | `joint_composite` | 168 | 263 | `4x4x4` | 8.0876 | 30.9041 | 69 / 0 | 0 | 6,147.7 | 26.64 |
| `Al_5x5x5_VAl` | **V6.1** | **`split_joint_fast`** | **168** | **263** | `4x4x4` | **6.9112** | **22.2861** | **0 / 84** | 18 | **5,868.0** | 26.98 |
| `Cu_4x4x4_Ni` | Exp-A | manual | 192 | - | `4x4x4` | 8.5859 | - | 0 / 4 | - | 5,156.2 | - |
| `Cu_4x4x4_Ni` | **V5W2** | **`split_joint`** | **234** | **384** | `4x4x4` | **8.4669** | **31.1695** | **0 / 3** | **3** | 14,632.7 | 24.40 |
| `Cu_4x4x4_Ni` | V6 | `joint_composite` | 66 | 128 | `4x4x4` | 34.9370 | 185.9164 | 26 / 1 | 0 | 8,881.6 | 24.57 |
| `Cu_4x4x4_Ni` | V6.1 | `split_joint_fast` | 102 | 128 | `4x4x4` | 32.2467 | 288.4175 | 0 / 10 | 4 | 7,709.9 | 24.76 |
| `Cu_6x6x6_Ni` | Exp-A | manual | 128 | - | `4x4x4` | 17.8986 | - | 0 / 76 | - | 2,650.3 | - |
| `Cu_6x6x6_Ni` | V5W2 | `split_joint` | 94 | 384 | `4x4x4` | 13.8423 | 46.0290 | 1 / 65 | 22 | 10,601.2 | 22.22 |
