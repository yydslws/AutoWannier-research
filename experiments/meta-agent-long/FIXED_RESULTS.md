# Fixed winner rerun and GaS recipe transfer

Three new initialization seeds1921/22/23, unchanged fixed recipes registered before execution; development224points, not a new blind certification. Nine receipts completed without solver/constraint failures. Gamma–M–K–Gamma reference overlays inspected for all initializations: no obvious target-band index shift or missing branch; common physical Ef, no fitted energy shift. Light blue extra model bands are not substituted into the fixed target score. Full numerical plots, PDF/PNG and receipts remain in `$AW_DATA/fixed-recipe-20261119`.

| Setting | Three development all-target RMS (meV) | Median |
|---|---|---:|
| ZrS2 fixed20 | 3.443123, 3.441926, 3.441844 | 3.441926 |
| GaS original16 | 19.661714, 20.216959, 19.647360 | 19.661714 |
| GaS transferred22 | 12.004905, 12.004568, 11.708957 | 12.004568 |

GaS median improves ~38.9% on development. This supports an exploratory capacity/weighting/freezing/pool recipe transfer; it does not identify which changed parameter is causal and does not prove agent judgment. ZrS2 rerun reproduces the previous DEVELOPMENT score near3.44; previous3.40was a different blind point set, so those are not expected to be identical.

The transfer is now a separately fixed strong reference in formal E/B; no parameter was modified after observing these reruns. The fresh formal blind remains closed. E/B search can proceed under committed SUMMARY, six candidates, three complete long initializations each and unchanged paired success guards.

Near-Ef tradeoff: Zr Ef±2 median1.58417meV, outside median3.78246meV. GaS transfer Ef±2 median4.97264meV versus baseline3.57874meV (~39% worse); outside median12.53115 versus20.67250meV. The transfer fails the baseline near-Ef protection (max(1.2*3.57874,3.57874+.2)=4.29449meV). Thus it improves full/outer targets but is not uniformly better, and does not automatically qualify as an E/B search winner. All nine endpoint diagnostics are in fixed-diagnostics.json. Zr3/3, Ga transfer2/3, Ga baseline0/3 converge. Unconverged endpoints remain reported.
