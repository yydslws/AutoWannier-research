# Structured supplementary controls

Post-hoc extension after prior holdout disclosure. Same 1000-point test set reused; development-only selection. RMS values are arithmetic means over three seeds; meV. One search trajectory per arm/material.

|Material|Method|Dev RMS|Test RMS|Test Ef±2|Test max|Converged / 3|Failed / 3|
|---|---|---:|---:|---:|---:|---:|---:|
|hBN|baseline|41.9497|30.6099|NA|659.194|3|0|
|hBN|E|14.4866|12.9953|NA|153.864|3|0|
|hBN|R|41.9497|30.6099|NA|659.194|3|0|
|hBN|G|15.8626|13.9654|NA|137.704|3|0|
|hBN|J|21.3802|16.2634|NA|681.587|3|0|
|HfS2|baseline|5.71234|8.47542|2.69652|320.436|1|0|
|HfS2|E|3.82606|4.43214|2.33411|66.5159|0|0|
|HfS2|R|5.71234|8.47542|2.69652|320.436|1|0|
|HfS2|G|3.82684|4.43191|2.34091|66.5232|0|0|
|HfS2|J|3.70058|4.32285|2.29435|48.3277|0|0|
|SnS2|baseline|1.88348|1.51247|0.415592|41.8059|2|0|
|SnS2|E|1.88348|1.51247|0.415592|41.8059|2|0|
|SnS2|R|1.88348|1.51247|0.415592|41.8059|2|0|
|SnS2|G|1.88348|1.51247|0.415592|41.8059|2|0|
|SnS2|J|1.95341|1.55496|0.516192|41.3495|3|0|
|GaS|baseline|9.1524|6.80707|3.72023|187.886|0|0|
|GaS|E|2.81207|3.2974|1.66515|49.2833|1|0|
|GaS|R|9.1524|6.80707|3.72023|187.886|0|0|
|GaS|G|3.07463|3.76267|1.85778|52.5608|0|0|
|GaS|J|2.48748|2.52902|1.66429|32.7679|0|0|
|WSe2|baseline|1.08856|1.03884|0.21155|22.5195|3|0|
|WSe2|E|1.08856|1.03884|0.21155|22.5195|3|0|
|WSe2|R|1.08856|1.03884|0.21155|22.5195|3|0|
|WSe2|G|1.09119|1.04059|0.213873|22.5189|3|0|
|WSe2|J|1.08856|1.03884|0.21155|22.5195|3|0|

## Seven A lower-window checks (development only)

Same original solver and seed pairing, only frozen lower bound changed. Delta = new minus old.

|Material|Old A RMS|New A RMS|Delta|Old Ef±2|New Ef±2|New converged / 3|New failed / 3|
|---|---:|---:|---:|---:|---:|---:|---:|
|ZrS2|11.1579|11.1587|0.000839913|1.37062|1.3706|3|0|
|MoTe2|0.323723|0.323723|1.28068e-07|0.272102|0.272103|3|0|
|MoS2|0.0381854|0.0381854|-1.92907e-08|0.0348138|0.0348139|3|0|
|SnSe2|0.154268|0.154267|-1.04884e-06|0.0446522|0.0446514|3|0|
|ZrSe2|46.1915|6.24743|-39.9441|2.50823|1.99011|1|0|
|InSe|24.7271|5.96356|-18.7636|1.08238|1.92743|0|0|
|GaSe|NA|NA|NA|NA|NA|0|3|

G = simple grid; J = local random. Baseline/E/R are saved preceding-campaign results, not reruns.
All attempts, failures, shell toggles, seed metrics and convergence are preserved in JSON and Excel.
No new model API requests. No historical formal coordinates read.
