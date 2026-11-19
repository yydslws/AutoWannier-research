# Short/long MLWF proxy validation

Ten fixed initial candidates per material, plus three feasibility-only broad-weight supplements registered before long-run rankings. All attempts and failures are retained. Long error is the median of three independent 600-second MLWF initializations. Short errors use deterministic SCDM gauge. Correlations describe interpolation error rankings, not optimizer convergence.

## ZrS2

40 steps: paired=10, Spearman=0.16363636363636364, Kendall tau-b=0.1111111111111111, top-three overlap=1, passed=False.

| Candidate | Short RMS meV | Long RMS median meV | Short rank | Long rank | Long converged /3 | Actual short steps | Failure |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline | 38.81139539295092 | 26.31672492562623 | 3.0 | 6.0 | 0 | 40 | None |
| capacity3 | None | None | — | — | 0 | None | Frozen SCDM constraint/orthogonality failure |
| capacity6 | None | None | — | — | 0 | None | SCDM selected columns are numerically rank deficient |
| mu_low | 39.757932344096865 | 24.68025273135879 | 5.0 | 5.0 | 0 | 40 | None |
| mu_high | 43.91004621851133 | 28.920993372006976 | 8.0 | 9.0 | 0 | 40 | None |
| sigma_narrow | 41.10743727631461 | 20.39010463226942 | 7.0 | 4.0 | 0 | 40 | None |
| sigma_wide | 40.99157835696808 | 26.358657996756353 | 6.0 | 7.0 | 0 | 40 | None |
| freeze_narrow | 28.831157925657518 | 27.690695969970534 | 1.0 | 8.0 | 0 | 40 | None |
| semicore | 33.03967115105806 | 17.47740233217668 | 2.0 | 3.0 | 0 | 40 | None |
| gaussian | None | None | — | — | 0 | None | SCDM selected columns are numerically rank deficient |
| capacity3_broad | 75.39230593271058 | 8.09496146751058 | 9.0 | 1.0 | 2 | 40 | None |
| capacity6_broad | 39.189045768173145 | 14.194403076161281 | 4.0 | 2.0 | 0 | 40 | None |
| gaussian_broad | 7898.140967801941 | 7899.408184974619 | 10.0 | 10.0 | 0 | 40 | None |

120 steps: paired=10, Spearman=-0.006060606060606061, Kendall tau-b=-0.022222222222222223, top-three overlap=1, passed=False.

| Candidate | Short RMS meV | Long RMS median meV | Short rank | Long rank | Long converged /3 | Actual short steps | Failure |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline | 38.81942222173207 | 26.31672492562623 | 3.0 | 6.0 | 0 | 120 | None |
| capacity3 | None | None | — | — | 0 | None | Frozen SCDM constraint/orthogonality failure |
| capacity6 | None | None | — | — | 0 | None | SCDM selected columns are numerically rank deficient |
| mu_low | 39.754342509985094 | 24.68025273135879 | 4.0 | 5.0 | 0 | 120 | None |
| mu_high | 43.90972794794451 | 28.920993372006976 | 7.0 | 9.0 | 0 | 120 | None |
| sigma_narrow | 40.923631746115646 | 20.39010463226942 | 5.0 | 4.0 | 0 | 120 | None |
| sigma_wide | 40.95520746393143 | 26.358657996756353 | 6.0 | 7.0 | 0 | 120 | None |
| freeze_narrow | 28.831165072073556 | 27.690695969970534 | 1.0 | 8.0 | 0 | 120 | None |
| semicore | 33.03968858176887 | 17.47740233217668 | 2.0 | 3.0 | 0 | 120 | None |
| gaussian | None | None | — | — | 0 | None | SCDM selected columns are numerically rank deficient |
| capacity3_broad | 91.2296617118912 | 8.09496146751058 | 9.0 | 1.0 | 2 | 120 | None |
| capacity6_broad | 44.8223202392052 | 14.194403076161281 | 8.0 | 2.0 | 0 | 120 | None |
| gaussian_broad | 7898.352790392216 | 7899.408184974619 | 10.0 | 10.0 | 0 | 120 | None |

## GaS

40 steps: paired=9, Spearman=0.6, Kendall tau-b=0.4444444444444444, top-three overlap=1, passed=False.

| Candidate | Short RMS meV | Long RMS median meV | Short rank | Long rank | Long converged /3 | Actual short steps | Failure |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline | 20.247134328936152 | 19.54153254670018 | 4.0 | 2.0 | 0 | 40 | None |
| capacity3 | None | None | — | — | 0 | None | SCDM selected columns are numerically rank deficient |
| capacity6 | None | None | — | — | 0 | None | SCDM selected columns are numerically rank deficient |
| mu_low | 20.03814076553262 | 19.56858667604262 | 2.0 | 3.0 | 0 | 40 | None |
| mu_high | 20.03073924073255 | 20.131923066267657 | 1.0 | 4.0 | 0 | 40 | None |
| sigma_narrow | 33.468671883350744 | 28.34467955656806 | 7.0 | 7.0 | 0 | 40 | None |
| sigma_wide | 20.17594175405481 | 23.541278012233498 | 3.0 | 6.0 | 0 | 40 | None |
| freeze_narrow | 25.454644529899102 | 22.852722908531128 | 5.0 | 5.0 | 0 | 40 | None |
| semicore | 181.2892592175854 | 29.060202587499607 | 8.0 | 8.0 | 0 | 40 | None |
| gaussian | None | None | — | — | 0 | None | SCDM selected columns are numerically rank deficient |
| capacity3_broad | None | None | — | — | 0 | None | Frozen SCDM gauge alignment is rank deficient |
| capacity6_broad | 27.057114038376554 | 16.3321058292091 | 6.0 | 1.0 | 0 | 40 | None |
| gaussian_broad | 6878.837654453266 | 6880.381985000798 | 9.0 | 9.0 | 0 | 40 | None |

