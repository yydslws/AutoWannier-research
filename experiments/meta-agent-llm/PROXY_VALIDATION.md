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

240 steps: paired=10, Spearman=-0.006060606060606061, Kendall tau-b=-0.022222222222222223, top-three overlap=1, passed=False.

| Candidate | Short RMS meV | Long RMS median meV | Short rank | Long rank | Long converged /3 | Actual short steps | Failure |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline | 38.82408955662437 | 26.31672492562623 | 3.0 | 6.0 | 0 | 240 | None |
| capacity3 | None | None | — | — | 0 | None | Frozen SCDM constraint/orthogonality failure |
| capacity6 | None | None | — | — | 0 | None | SCDM selected columns are numerically rank deficient |
| mu_low | 39.75274612648879 | 24.68025273135879 | 4.0 | 5.0 | 0 | 240 | None |
| mu_high | 43.90951844500515 | 28.920993372006976 | 7.0 | 9.0 | 0 | 240 | None |
| sigma_narrow | 40.923631746115866 | 20.39010463226942 | 5.0 | 4.0 | 0 | 240 | None |
| sigma_wide | 40.95520746393184 | 26.358657996756353 | 6.0 | 7.0 | 0 | 240 | None |
| freeze_narrow | 28.83116808329106 | 27.690695969970534 | 1.0 | 8.0 | 0 | 240 | None |
| semicore | 33.03969475536428 | 17.47740233217668 | 2.0 | 3.0 | 0 | 240 | None |
| gaussian | None | None | — | — | 0 | None | SCDM selected columns are numerically rank deficient |
| capacity3_broad | 90.40527567631825 | 8.09496146751058 | 9.0 | 1.0 | 2 | 240 | None |
| capacity6_broad | 46.307983628269426 | 14.194403076161281 | 8.0 | 2.0 | 0 | 240 | None |
| gaussian_broad | 7898.353574293712 | 7899.408184974619 | 10.0 | 10.0 | 0 | 240 | None |

480 steps: paired=10, Spearman=-0.006060606060606061, Kendall tau-b=-0.022222222222222223, top-three overlap=1, passed=False.

| Candidate | Short RMS meV | Long RMS median meV | Short rank | Long rank | Long converged /3 | Actual short steps | Failure |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline | 38.824089556623505 | 26.31672492562623 | 3.0 | 6.0 | 0 | 480 | None |
| capacity3 | None | None | — | — | 0 | None | Frozen SCDM constraint/orthogonality failure |
| capacity6 | None | None | — | — | 0 | None | SCDM selected columns are numerically rank deficient |
| mu_low | 39.75274612648865 | 24.68025273135879 | 4.0 | 5.0 | 0 | 480 | None |
| mu_high | 42.01832455702867 | 28.920993372006976 | 7.0 | 9.0 | 0 | 480 | None |
| sigma_narrow | 40.923631746116186 | 20.39010463226942 | 5.0 | 4.0 | 0 | 480 | None |
| sigma_wide | 40.95520746393242 | 26.358657996756353 | 6.0 | 7.0 | 0 | 480 | None |
| freeze_narrow | 28.831168645818565 | 27.690695969970534 | 1.0 | 8.0 | 0 | 480 | None |
| semicore | 33.04437842977919 | 17.47740233217668 | 2.0 | 3.0 | 0 | 480 | None |
| gaussian | None | None | — | — | 0 | None | SCDM selected columns are numerically rank deficient |
| capacity3_broad | 90.40527567631754 | 8.09496146751058 | 9.0 | 1.0 | 2 | 480 | None |
| capacity6_broad | 46.340336422111264 | 14.194403076161281 | 8.0 | 2.0 | 0 | 480 | None |
| gaussian_broad | 7898.353601135414 | 7899.408184974619 | 10.0 | 10.0 | 0 | 480 | None |

Long-run variation across the three initializations (meV):

| Candidate | Three long RMS values | Range | Converged /3 |
|---|---|---:|---:|
| baseline | [30.449028655915324, 26.31672492562623, 18.947557876751826] | 11.501470779163498 | 0 |
| capacity3 | [None, None, None] | None | 0 |
| capacity6 | [None, None, None] | None | 0 |
| mu_low | [18.508174960449022, 36.517940603748656, 24.68025273135879] | 18.009765643299634 | 0 |
| mu_high | [15.553393242774668, 28.920993372006976, 35.080753962593334] | 19.527360719818667 | 0 |
| sigma_narrow | [18.399531879577086, 20.39010463226942, 22.331197630527843] | 3.9316657509507564 | 0 |
| sigma_wide | [18.53542592685712, 26.942288719167987, 26.358657996756353] | 8.406862792310868 | 0 |
| freeze_narrow | [28.769250809162365, 27.690695969970534, 22.171424660257575] | 6.59782614890479 | 0 |
| semicore | [17.47740233217668, 16.564193444325575, 18.06122855045921] | 1.4970351061336338 | 0 |
| gaussian | [None, None, None] | None | 0 |
| capacity3_broad | [8.095598233205058, 8.094921734561387, 8.09496146751058] | 0.0006764986436706977 | 2 |
| capacity6_broad | [14.835689827981053, 14.194403076161281, 12.697926418565043] | 2.13776340941601 | 0 |
| gaussian_broad | [7898.638848447413, 7899.933112300179, 7899.408184974619] | 1.2942638527665622 | 0 |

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

120 steps: paired=9, Spearman=0.6833333333333333, Kendall tau-b=0.5555555555555556, top-three overlap=2, passed=False.

| Candidate | Short RMS meV | Long RMS median meV | Short rank | Long rank | Long converged /3 | Actual short steps | Failure |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline | 20.266546990480933 | 19.54153254670018 | 2.0 | 2.0 | 0 | 120 | None |
| capacity3 | None | None | — | — | 0 | None | SCDM selected columns are numerically rank deficient |
| capacity6 | None | None | — | — | 0 | None | SCDM selected columns are numerically rank deficient |
| mu_low | 20.254364977074264 | 19.56858667604262 | 1.0 | 3.0 | 0 | 120 | None |
| mu_high | 20.415460443828856 | 20.131923066267657 | 4.0 | 4.0 | 0 | 120 | None |
| sigma_narrow | 33.4865927110569 | 28.34467955656806 | 7.0 | 7.0 | 0 | 120 | None |
| sigma_wide | 20.38336433989932 | 23.541278012233498 | 3.0 | 6.0 | 0 | 120 | None |
| freeze_narrow | 25.452688723917635 | 22.852722908531128 | 5.0 | 5.0 | 0 | 120 | None |
| semicore | 183.16679906599597 | 29.060202587499607 | 8.0 | 8.0 | 0 | 120 | None |
| gaussian | None | None | — | — | 0 | None | SCDM selected columns are numerically rank deficient |
| capacity3_broad | None | None | — | — | 0 | None | Frozen SCDM gauge alignment is rank deficient |
| capacity6_broad | 30.44254526722235 | 16.3321058292091 | 6.0 | 1.0 | 0 | 120 | None |
| gaussian_broad | 6878.967447207223 | 6880.381985000798 | 9.0 | 9.0 | 0 | 120 | None |

240 steps: paired=9, Spearman=0.6833333333333333, Kendall tau-b=0.5555555555555556, top-three overlap=2, passed=False.

| Candidate | Short RMS meV | Long RMS median meV | Short rank | Long rank | Long converged /3 | Actual short steps | Failure |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline | 20.376279471311992 | 19.54153254670018 | 2.0 | 2.0 | 0 | 240 | None |
| capacity3 | None | None | — | — | 0 | None | SCDM selected columns are numerically rank deficient |
| capacity6 | None | None | — | — | 0 | None | SCDM selected columns are numerically rank deficient |
| mu_low | 20.364501340447404 | 19.56858667604262 | 1.0 | 3.0 | 0 | 240 | None |
| mu_high | 20.518517236457615 | 20.131923066267657 | 4.0 | 4.0 | 0 | 240 | None |
| sigma_narrow | 33.4865925024003 | 28.34467955656806 | 7.0 | 7.0 | 0 | 240 | None |
| sigma_wide | 20.39082263870807 | 23.541278012233498 | 3.0 | 6.0 | 0 | 240 | None |
| freeze_narrow | 25.452679648401777 | 22.852722908531128 | 5.0 | 5.0 | 0 | 240 | None |
| semicore | 183.1667990659962 | 29.060202587499607 | 8.0 | 8.0 | 0 | 240 | None |
| gaussian | None | None | — | — | 0 | None | SCDM selected columns are numerically rank deficient |
| capacity3_broad | None | None | — | — | 0 | None | Frozen SCDM gauge alignment is rank deficient |
| capacity6_broad | 30.442545267222588 | 16.3321058292091 | 6.0 | 1.0 | 0 | 240 | None |
| gaussian_broad | 6878.972926847229 | 6880.381985000798 | 9.0 | 9.0 | 0 | 240 | None |

480 steps: paired=9, Spearman=0.5666666666666667, Kendall tau-b=0.4444444444444444, top-three overlap=2, passed=False.

| Candidate | Short RMS meV | Long RMS median meV | Short rank | Long rank | Long converged /3 | Actual short steps | Failure |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline | 20.451039951041096 | 19.54153254670018 | 3.0 | 2.0 | 0 | 480 | None |
| capacity3 | None | None | — | — | 0 | None | SCDM selected columns are numerically rank deficient |
| capacity6 | None | None | — | — | 0 | None | SCDM selected columns are numerically rank deficient |
| mu_low | 20.442756469811926 | 19.56858667604262 | 2.0 | 3.0 | 0 | 480 | None |
| mu_high | 20.617114069826787 | 20.131923066267657 | 4.0 | 4.0 | 0 | 480 | None |
| sigma_narrow | 33.108196960647234 | 28.34467955656806 | 7.0 | 7.0 | 0 | 480 | None |
| sigma_wide | 20.39088942172749 | 23.541278012233498 | 1.0 | 6.0 | 0 | 480 | None |
| freeze_narrow | 25.452679648401883 | 22.852722908531128 | 5.0 | 5.0 | 0 | 244 | None |
| semicore | 183.16679906599686 | 29.060202587499607 | 8.0 | 8.0 | 0 | 480 | None |
| gaussian | None | None | — | — | 0 | None | SCDM selected columns are numerically rank deficient |
| capacity3_broad | None | None | — | — | 0 | None | Frozen SCDM gauge alignment is rank deficient |
| capacity6_broad | 30.442545267223185 | 16.3321058292091 | 6.0 | 1.0 | 0 | 480 | None |
| gaussian_broad | 6878.972930360558 | 6880.381985000798 | 9.0 | 9.0 | 0 | 480 | None |

Long-run variation across the three initializations (meV):

| Candidate | Three long RMS values | Range | Converged /3 |
|---|---|---:|---:|
| baseline | [19.92139510065781, 19.475279428055824, 19.54153254670018] | 0.44611567260198726 | 0 |
| capacity3 | [None, None, None] | None | 0 |
| capacity6 | [None, None, None] | None | 0 |
| mu_low | [20.101972541233796, 19.56858667604262, 19.402713462104398] | 0.6992590791293978 | 0 |
| mu_high | [20.029615244332806, 20.421543373539148, 20.131923066267657] | 0.3919281292063417 | 0 |
| sigma_narrow | [28.34467955656806, 25.216700115371687, 32.403913004152265] | 7.187212888780579 | 0 |
| sigma_wide | [19.861691405728653, 23.541278012233498, 35.57294258796875] | 15.711251182240094 | 0 |
| freeze_narrow | [22.81473032437717, 22.852722908531128, 33.36642473150711] | 10.55169440712994 | 0 |
| semicore | [27.334510701017976, 29.09189931845231, 29.060202587499607] | 1.7573886174343336 | 0 |
| gaussian | [None, None, None] | None | 0 |
| capacity3_broad | [None, None, None] | None | 0 |
| capacity6_broad | [16.3321058292091, 17.381421546252103, 15.40986031011539] | 1.9715612361367132 | 0 |
| gaussian_broad | [6882.649649686662, 6879.819398726403, 6880.381985000798] | 2.830250960259036 | 0 |

