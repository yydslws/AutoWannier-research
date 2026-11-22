# Development-only convergence and seed stability

All errors are on the same 224 development points (meV); log objective. No holdout scoring. Configurations were frozen by saved single-search-seed development loss before this campaign. All eight native 600 s seeds were rerun because the backend-entry code version changed.

|Material|Selected arm|Run|Converged|Failed|Mean MLWF s|Mean dev RMS|Worst dev max|
|---|---|---|---:|---:|---:|---:|---:|
|hBN|J|historical-native600|3/3|0|71.46526|21.38023|739.0077|
|hBN|J|native600|3/3|0|75.98438|21.38023|739.0077|
|hBN|J|native3600|3/3|0|75.4842|21.38023|739.0077|
|hBN|J|lbfgs600|3/3|0|145.4912|7.507568|85.89779|
|HfS2|E|historical-native600|0/3|0|607.1082|3.826064|58.32904|
|HfS2|E|native600|0/3|0|607.9737|3.832383|58.70742|
|HfS2|E|native3600|3/3|0|1758.747|3.837168|58.59775|
|HfS2|E|lbfgs600|0/3|0|608.7283|3.962763|57.75085|
|SnS2|J|historical-native600|3/3|0|283.0932|1.953409|42.48984|
|SnS2|J|native600|3/3|0|292.726|1.953409|42.48984|
|SnS2|J|native3600|3/3|0|293.7973|1.953409|42.48984|
|SnS2|J|lbfgs600|3/3|0|346.133|1.950886|42.48439|
|GaS|J|historical-native600|0/3|0|607.0645|2.487483|30.28323|
|GaS|J|native600|0/3|0|607.9505|2.486537|30.28943|
|GaS|J|native3600|3/3|0|1782.968|2.488009|30.28752|
|GaS|J|lbfgs600|1/3|0|607.9034|2.495628|30.46685|
|WSe2|G|historical-native600|3/3|0|377.8443|1.091187|17.37262|
|WSe2|G|native600|3/3|0|398.0945|1.091187|17.37262|
|WSe2|G|native3600|3/3|0|404.5741|1.091187|17.37262|
|WSe2|G|lbfgs600|2/3|0|500.8319|1.091221|17.37285|

## Eight-seed selection

|Material|Valid / 8|Min Ω seed|Its dev RMS|Min dev seed|Its dev RMS|Regret meV|Spearman Ω/error|Midrange groups separated by lower Ω|
|---|---:|---|---:|---|---:|---:|---:|---|
|hBN|8|2026112314|7.881222|2026112316|6.604644|1.276578|0.1666667|False|
|HfS2|8|2026112314|3.681114|2026112317|3.667457|0.01365674|0.6428571|True|
|SnS2|8|2026112211|2.042239|2026112317|1.775796|0.2664434|-0.1666667|False|
|GaS|8|2026112317|2.47634|2026112316|2.384122|0.09221765|0.0952381|False|
|WSe2|8|2026112212|1.091182|2026112317|1.086948|0.004234277|-0.6904762|False|

The minimum-dev choice is an in-sample oracle. Midrange separation is descriptive (threshold halfway between minimum/maximum observed dev RMS); raw per-seed values and all pairwise Ω/error inversions are in summary.json and receipts.json.gz. Optimizer stop flags alone do not establish convergence: the common projected-gradient infinity norm must be ≤1e-6.

## Every fresh endpoint

|Material|Run|Seed|Dev RMS|Ω log|Gradient ∞|MLWF s|Iterations|Converged|Stop / error|
|---|---|---|---:|---:|---:|---:|---:|---|---|
|hBN|native3600|2026112211|48.85052|20.34047|9.922048e-07|81.57493|1176|True|optimizer_criterion|
|hBN|native3600|2026112212|7.409216|16.7083|9.968293e-07|58.01592|790|True|optimizer_criterion|
|hBN|native3600|2026112213|7.880955|16.70828|9.764521e-07|86.86173|1252|True|optimizer_criterion|
|hBN|lbfgs600|2026112211|7.232716|16.81401|8.86501e-07|197.8758|1871|True|optimizer_criterion|
|hBN|lbfgs600|2026112212|7.40901|16.7083|8.869003e-07|86.4719|777|True|optimizer_criterion|
|hBN|lbfgs600|2026112213|7.880977|16.70828|9.759106e-07|152.1258|1424|True|optimizer_criterion|
|hBN|native600|2026112211|48.85052|20.34047|9.922048e-07|82.78224|1176|True|optimizer_criterion|
|hBN|native600|2026112212|7.409216|16.7083|9.968293e-07|58.7438|790|True|optimizer_criterion|
|hBN|native600|2026112213|7.880955|16.70828|9.764521e-07|86.4271|1252|True|optimizer_criterion|
|hBN|native600|2026112314|7.881222|16.70827|8.145687e-07|87.933|1276|True|optimizer_criterion|
|hBN|native600|2026112315|7.445671|16.70827|7.278638e-07|91.97325|1378|True|optimizer_criterion|
|hBN|native600|2026112316|6.604644|16.81401|9.383742e-07|119.238|1871|True|optimizer_criterion|
|hBN|native600|2026112317|7.444277|16.70828|9.766404e-07|88.55164|1330|True|optimizer_criterion|
|hBN|native600|2026112318|17.87402|20.57633|9.475596e-07|101.6418|1643|True|optimizer_criterion|
|HfS2|native3600|2026112211|3.720745|91.8552|9.492582e-07|2300.644|9287|True|optimizer_criterion|
|HfS2|native3600|2026112212|3.715698|91.29513|9.317088e-07|2089.08|8480|True|optimizer_criterion|
|HfS2|native3600|2026112213|4.075063|92.70168|9.15696e-07|886.5176|3380|True|optimizer_criterion|
|HfS2|lbfgs600|2026112211|4.070577|92.7035|0.0002174613|608.6259|1491|False|time_limit|
|HfS2|lbfgs600|2026112212|3.74122|91.29957|0.0002700154|608.5583|1526|False|time_limit|
|HfS2|lbfgs600|2026112213|4.076492|92.70397|0.000170441|609.0007|1438|False|time_limit|
|HfS2|native600|2026112211|3.72443|91.85576|3.387213e-05|608.0314|2284|False|time_limit|
|HfS2|native600|2026112212|3.698495|91.29892|0.0001644888|607.8625|2337|False|time_limit|
|HfS2|native600|2026112213|4.074223|92.70172|3.859788e-05|608.0273|2280|False|time_limit|
|HfS2|native600|2026112314|3.681114|91.29541|9.892093e-05|608.0565|2313|False|time_limit|
|HfS2|native600|2026112315|4.077341|92.71196|4.290866e-05|608.0565|2331|False|time_limit|
|HfS2|native600|2026112316|59.96579|95.90282|4.648725e-05|608.0174|2308|False|time_limit|
|HfS2|native600|2026112317|3.667457|92.31122|2.897053e-05|608.0387|2290|False|time_limit|
|HfS2|native600|2026112318|3.67419|92.31188|0.0001111636|608.0209|2380|False|time_limit|
|SnS2|native3600|2026112211|2.042239|25.4269|9.526184e-07|183.1191|2201|True|optimizer_criterion|
|SnS2|native3600|2026112212|2.041888|25.4269|9.361113e-07|394.7764|4932|True|optimizer_criterion|
|SnS2|native3600|2026112213|1.776099|25.4269|9.997695e-07|303.4962|3742|True|optimizer_criterion|
|SnS2|lbfgs600|2026112211|2.042257|25.4269|8.022595e-07|207.8758|1560|True|optimizer_criterion|
|SnS2|lbfgs600|2026112212|2.042624|25.4269|9.705643e-07|508.6759|4024|True|optimizer_criterion|
|SnS2|lbfgs600|2026112213|1.767777|25.42701|8.872299e-07|321.8474|2453|True|optimizer_criterion|
|SnS2|native600|2026112211|2.042239|25.4269|9.526184e-07|183.1336|2201|True|optimizer_criterion|
|SnS2|native600|2026112212|2.041888|25.4269|9.361113e-07|394.1054|4932|True|optimizer_criterion|
|SnS2|native600|2026112213|1.776099|25.4269|9.997695e-07|300.939|3742|True|optimizer_criterion|
|SnS2|native600|2026112314|1.932627|25.4269|9.344444e-07|178.1187|2130|True|optimizer_criterion|
|SnS2|native600|2026112315|1.848638|25.4269|9.521029e-07|353.3621|4469|True|optimizer_criterion|
|SnS2|native600|2026112316|1.776211|25.42701|8.86227e-07|268.9789|3289|True|optimizer_criterion|
|SnS2|native600|2026112317|1.775796|25.4269|9.967062e-07|251.6737|3192|True|optimizer_criterion|
|SnS2|native600|2026112318|1.947027|25.4269|9.53625e-07|356.3347|4748|True|optimizer_criterion|
|GaS|native3600|2026112211|2.502932|87.28023|9.943654e-07|795.228|3716|True|optimizer_criterion|
|GaS|native3600|2026112212|2.480111|87.27902|9.577256e-07|2157.707|10253|True|optimizer_criterion|
|GaS|native3600|2026112213|2.480985|87.27688|9.122105e-07|2395.969|11564|True|optimizer_criterion|
|GaS|lbfgs600|2026112211|2.518613|87.27952|7.160727e-06|608.5301|1845|False|time_limit|
|GaS|lbfgs600|2026112212|2.481031|87.27991|1.508817e-05|608.3593|1854|False|time_limit|
|GaS|lbfgs600|2026112213|2.487239|87.28085|9.783517e-07|606.8209|1844|True|optimizer_criterion|
|GaS|native600|2026112211|2.503127|87.28027|1.754486e-05|607.8523|2842|False|time_limit|
|GaS|native600|2026112212|2.477971|87.27946|4.60953e-05|607.8899|2815|False|time_limit|
|GaS|native600|2026112213|2.478513|87.27972|0.0001210757|608.1093|2831|False|time_limit|
|GaS|native600|2026112314|2.432951|87.33439|2.014556e-05|607.9429|2722|False|time_limit|
|GaS|native600|2026112315|2.483778|87.27795|8.085229e-05|607.9276|2847|False|time_limit|
|GaS|native600|2026112316|2.384122|87.28962|6.044293e-05|607.9769|2798|False|time_limit|
|GaS|native600|2026112317|2.47634|87.27743|4.635116e-05|607.9446|2859|False|time_limit|
|GaS|native600|2026112318|2.527806|87.33947|0.0002978302|607.9795|2836|False|time_limit|
|WSe2|native3600|2026112211|1.091195|11.77888|9.026057e-07|294.9391|2861|True|optimizer_criterion|
|WSe2|native3600|2026112212|1.091182|11.77888|9.967107e-07|405.216|3917|True|optimizer_criterion|
|WSe2|native3600|2026112213|1.091183|11.77888|9.34181e-07|513.5672|5076|True|optimizer_criterion|
|WSe2|lbfgs600|2026112211|1.091247|11.77896|4.559737e-06|608.1123|3828|False|time_limit|
|WSe2|lbfgs600|2026112212|1.091228|11.7789|9.877676e-07|398.2232|2447|True|optimizer_criterion|
|WSe2|lbfgs600|2026112213|1.091186|11.77888|9.581894e-07|496.1603|3062|True|optimizer_criterion|
|WSe2|native600|2026112211|1.091195|11.77888|9.026057e-07|290.6429|2861|True|optimizer_criterion|
|WSe2|native600|2026112212|1.091182|11.77888|9.967107e-07|397.0528|3917|True|optimizer_criterion|
|WSe2|native600|2026112213|1.091183|11.77888|9.34181e-07|506.5878|5076|True|optimizer_criterion|
|WSe2|native600|2026112314|1.087319|11.77941|9.524343e-07|396.018|3925|True|optimizer_criterion|
|WSe2|native600|2026112315|1.087115|11.77944|9.880017e-07|350.1473|3417|True|optimizer_criterion|
|WSe2|native600|2026112316|1.087077|11.77943|9.789322e-07|395.0547|3963|True|optimizer_criterion|
|WSe2|native600|2026112317|1.086948|11.77942|9.467996e-07|355.4082|3549|True|optimizer_criterion|
|WSe2|native600|2026112318|1.087136|11.77944|9.647261e-07|214.6807|2135|True|optimizer_criterion|

## Historical hBN/J confirmation

|Seed|Dev RMS|Ω log|Gradient ∞|
|---|---:|---:|---:|
|2026112211|48.85052|20.34047|9.922048e-07|
|2026112212|7.409216|16.7083|9.968293e-07|
|2026112213|7.880955|16.70828|9.764521e-07|

## GaSe A rank diagnosis

One-based training-grid k indices and fractional coordinates below; full singular spectra, selected AO columns and per-k ranks are in GaSe-diagnosis.json. No model was repaired or optimized.

### original_A

Relative frozen bounds: [-2.0, 2.0]; nw=16; frozen count range 0–7; 2/256 failing k points.

|k index|Fractional k|Frozen count|Raw column rank|Alignment rank|Min alignment singular|Failure|
|---:|---|---:|---:|---:|---:|---|
|115|[0.4375, 0.125, 0.0]|2|16|15|5.518616e-13|frozen_alignment_rank|
|159|[0.5625, 0.875, 0.0]|2|16|15|5.534894e-13|frozen_alignment_rank|

Every rejected point has frozen count ≤ nw and full-rank original selected columns. Rank is lost after projecting those columns into the frozen-completed subspace: Q′X is singular under the original solver threshold. Thus the failure is frozen gauge alignment, not excess frozen-state count or pre-completion selected-column dependence.
### lower_extended_A

Relative frozen bounds: [-14.425484080981757, 2.0]; nw=16; frozen count range 9–11; 6/256 failing k points.

|k index|Fractional k|Frozen count|Raw column rank|Alignment rank|Min alignment singular|Failure|
|---:|---|---:|---:|---:|---:|---|
|100|[0.375, 0.1875, 0.0]|11|16|15|8.280097e-13|frozen_alignment_rank|
|115|[0.4375, 0.125, 0.0]|11|16|15|5.625801e-13|frozen_alignment_rank|
|116|[0.4375, 0.1875, 0.0]|11|16|15|1.610235e-13|frozen_alignment_rank|
|158|[0.5625, 0.8125, 0.0]|11|16|15|1.61401e-13|frozen_alignment_rank|
|159|[0.5625, 0.875, 0.0]|11|16|15|5.64394e-13|frozen_alignment_rank|
|174|[0.625, 0.8125, 0.0]|11|16|15|8.26281e-13|frozen_alignment_rank|

Every rejected point has frozen count ≤ nw and full-rank original selected columns. Rank is lost after projecting those columns into the frozen-completed subspace: Q′X is singular under the original solver threshold. Thus the failure is frozen gauge alignment, not excess frozen-state count or pre-completion selected-column dependence.

## Validation

Archived source commit, registration and development-file hashes are recorded. Every valid endpoint passes frozen-projector, subspace-preservation and orthonormality errors <1e-8. Six workers per node; MLWF seconds measure the optimizer call, while receipts retain preparation, request and total wall time. Historical timing is from the earlier allocation and is not a controlled timing comparison.
