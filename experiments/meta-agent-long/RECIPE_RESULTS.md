# Fixed recipe verification and GaS transfer

Three fresh initializations 2026111921/22/23, fixed 600-second MLWF cap; no configuration search or blind evaluation.

| Material/recipe | Development all-target RMS median (meV) | Ef±2 median (meV) | Gradient converged |
|---|---:|---:|---:|
| ZrS2 frozen winner | 3.441926 | 1.584169 | 3/3 |
| GaS original baseline | 19.661714 | 3.578737 | 0/3 |
| GaS transferred recipe | 12.004568 | 4.972971 | 2/3 |

ZrS2 reproduced: individual RMS 3.443123 / 3.441926 / 3.441844 meV.
GaS full-target improvement is 38.9445%, but near-Ef worsens 38.959% and fails
max(1.2*baseline,baseline+0.2meV) protection. This is an exploratory full-band
benefit with an accuracy tradeoff, not general success and not agent attribution.

All three seeds appear separately in each plot; black reference and dashed red
Wannier share the same physical Ef, without fitted shifts. Additional model bands
are faint blue and excluded from the common target metric. Gamma-M-K-Gamma path
is only a visualization; scores above use the established development set.

Figures, complete numerical plot data, per-seed metrics, gradients, configs and
raw solver logs: /home/public/dftcourse3/liwensheng/autowannier-data/fixed-recipe-20261119
PNG/PDF: ZrS2-bands.*, GaS-bands.*. recipe-configs.json freezes full settings.
Initial archived job failed before science because Git metadata were unavailable;
retry recorded AW_CODE_COMMIT explicitly. No configuration was tuned on rerun.
