# Execution record

Scientific source: `10a4979` (immutable run archive). Protocol and all 120
candidate configurations were committed and pushed successfully to both dev-lws
repositories before submitting any scientific solver jobs.

Three protocol tests passed: candidate replay/training capacity/shell locality,
seven paired configs changing only the lower frozen bound, and failed-slot
counting with baseline fallback. Python imports/compilation and Julia syntax
parsing passed. All candidates passed column-pool capacity preflight; physical
construction/convergence remains an experimental outcome.

Five control jobs 2012907–2012911.w003 are running, ordered as
hBN/HfS2/SnS2/GaS/WSe2. Each runs G/J (12 attempts each), freezes both choices,
then confirms with three seeds. Seven lower-window jobs 2012912–2012918.w003
are dependency-chained behind them, ordered as ZrS2/MoTe2/MoS2/SnSe2/ZrSe2/InSe/GaSe.
Final audit/report/reused-test scoring job is 2012919.w003. Dependency structure
limits simultaneous scientific allocations to five nodes.

Run root: `/home/public/dftcourse3/liwensheng/autowannier-data/structured-controls-20261122`.
`search/<material>/<G|J>/progress.json` preserves every attempt.
`choices/<material>.json` freezes choices before confirmation.
`confirm/<material>/complete.json` and `seven/<material>/complete.json` preserve
seed results. `publication-status.json` tracks the bounded login-node publisher.

The previous R arm is retained as a broad-space search diagnostic. The new G/J
arms provide the requested structured comparisons; no prior score is supplied
to a new selection decision except the shared development-selected A/B baseline.
No additional paid API requests are made. Test points from the completed
five-material campaign will be reused only after the supplementary choices and
confirmations are frozen. The seven A checks use development points only.
