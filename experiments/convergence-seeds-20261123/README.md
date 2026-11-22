# Development-only convergence, seed stability and GaSe rank diagnosis

User-authorized follow-up on dev-lws. No holdout evaluation, coordinates, reference
arrays, model selection, or finalization from any prior holdout campaign.
Only the saved 224 development points are extracted into separate development-only
files. Previously disclosed test results cannot select any configuration here.

Freeze one configuration per material by minimum saved **single search-seed**
development RMS among the frozen baseline/E/R/G/J winners, retaining the earlier
arm on exact ties. This selects hBN/J, HfS2/E, SnS2/J, GaS/J and WSe2/G.
No new hyperparameter search. Keep log form, input matrices, 16x16x1 mesh,
semicore exclusions, targets, frozen window, columns, gauge and stopping tolerance.

Compare native 600 s, native 3600 s, wannierjl LBFGS 600 s with paired seeds
2026112211/12/13. Every run starts fresh from the identical seed-specific gauge;
3600 s does not resume a 600 s endpoint. Iteration cap 10000000, projected
gradient infinity tolerance 1e-6; f_tol 0, no restarts. Report projected-gradient
convergence separately from optimizer stopping flags, wall time and dev RMS/max.
Wannierjl uses the existing log objective/gradient and LBFGS/Stiefel-SVD adapter.
The SCDM job now forwards reciprocal lattice/kpoints required by that adapter.
Native and LBFGS audit records are persisted. This solver-code version differs
from old receipts, so **all eight native 600 s seeds are rerun**. Old three-seed
development receipts are separately reported as historical context, never pooled.

Stability uses the three paired seeds plus 2026112314/15/16/17/18, native 600 s.
Compare the dev RMS of the minimum-Omega endpoint with the minimum-dev-RMS
endpoint. Report every seed, Omega, residual and stop reason, ranks/correlation,
absolute and relative selection regret, and whether any bad endpoint has lower
Omega than a better endpoint. The dev-minimum is an in-sample oracle, not an
unbiased generalization estimate. A descriptive bad/good threshold is halfway
between minimum and maximum observed dev RMS; report all pairwise inversions
without relying on this threshold. Explicitly locate the earlier hBN J
confirmation's roughly 48.9/7.4/7.9 RMS outcomes in the historical receipt table.

GaSe: diagnose both original A frozen bounds [-2,2] and its prior lower-bound
extension. Use the original solver snapshot, input matrices, column-selection
rule and training mesh. No optimization or repair. At every training k point,
record frozen count, raw selected-column singular values/rank, projected completion
rank and singular values/rank of Q'*X used by frozen polar alignment. Report every
failing one-based k index and fractional coordinate, distinguishing excess frozen
count, initial column rank, completion rank, and alignment rank. Use exactly the
solver threshold 1e-12*max(1,smax). Diagnostic construction may disable alignment
only to inspect Q; it does not generate/evaluate a repaired model.

At most five allocated compute nodes, one per material, six solver workers per
node (single BLAS/Julia thread); GaSe diagnosis runs on the hBN allocation.
Archive committed code before submission; freeze all registrations before running.
Persist endpoint input/config/report hashes and constraint checks. Finalizer only
reads this campaign's development-only files/receipts. Publisher commits experiment
artifacts and normally pushes dev-lws separately to both requested repositories.
