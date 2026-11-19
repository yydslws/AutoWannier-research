# Fixed recipe rerun, exploratory transfer — 2026-11-19

User authorized this rerun independently of the proposed E/B search. No further
proxy calibration. Exact immutable settings are recipe-configs.json. ZrS2 uses
old short-campaign D/search1902 winner (selected using old development errors,
not a new blind score). GaS applies +6 capacity, removes every Ga first-radial s
AO shell, sets mu=U+.05W and sigma=.2W from its existing fixed target training
energy extrema, and copies Zr relative freezing bounds. No parameter search,
no trial-dependent repair or fallback. GaS original baseline is rerun separately.
All three configurations get three NEW seeds 2026111921/22/23, 600-second MLWF
soft cap, 770-second process cap, single-threaded, all endpoints reported. Fixed
physical targets and no energy shifts/matching. Report errors on the established
development set; this is verification/transfer, not fresh blind certification.
Plot all three seeds against input AO reference on Gamma-M-K-Gamma (fractional
coordinates in recipe-configs.json, check B metric); same physical Ef for both.
Additional six bands shown faintly; never substituted into target errors.
Original targets: Zr raw bands[4,18), Ga[12,28), model first14/16. Failures remain;
no choosing a prettier initialization. Numerical plot data and PDF/PNG saved in
$AW_DATA/fixed-recipe-20261119. This file and exact configs commit before run.
Nine solves hard upper1.925 single-core hours, plus preprocessing/plot costs.
E/B full-long search remains a proposal requiring confirmation (PLAN.md).
