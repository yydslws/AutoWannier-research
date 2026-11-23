# Frozen alignment SVD unitary completion: development-only repair validation

Registered before evaluation. No holdout points, reference spectra or holdout
finalizers are accessed. Use existing training meshes and the saved 224 development
points only. Solver switch scdm_frozen_allow_rank_deficient_alignment defaults false.
Only the frozen-completed square alignment matrix Q'*X can bypass the numerical
rank rejection. Its existing square SVD U*V' supplies a unitary completion in null
singular directions, preserving the completed projector. All other failures and
constraint checks remain enforced. Full-rank operations are unchanged.

GaSe A: reuse the exact original and lower-extended frozen-window configurations
from convergence-seeds-20261123 registration. Run seeds 2026111921/22/23, native
log 600 s, 10000000 iterations, projected-gradient tolerance 1e-6, f_tol 0.
Check construction with switch off first (expected rejection), then run on.
Report construction, alignment-completion k points, frozen/projector constraints,
convergence, stop, Omega, timing and development all-target/near-Ef/max errors.
No window, column, threshold or seed tuning; failures remain failures.

Other eleven materials: the five frozen configurations from the preceding campaign
(hBN/J,HfS2/E,SnS2/J,GaS/J,WSe2/G), plus the six prior lower-window A configurations
(ZrS2,MoTe2,MoS2,SnSe2,ZrSe2,InSe). Three paired seeds per material, matching their
saved three-seed confirmations. Fresh runs with the same current solver version.
For every pair first construct both off and on, assert bitwise identical U and
subspace, and confirm no unitary completion used. Run off with the original
600 s cap; then run on with exactly the off endpoint's actual iteration count
and a 1800 s safety cap. This replays the identical trajectory without wall-clock
termination jitter masquerading as a switch effect. This verification is not a
new fixed-budget comparison: the on replay's budget differs solely to ensure it
can reach the identical iteration. Require bitwise equality of final U, H and
W_AO, matched iteration count, Omega, gradient, convergence and development errors.
Report all deviations rather than claiming unchanged from rounded errors.

At most five compute nodes concurrently, three single-threaded paired workers
per material; chain additional materials/GaSe behind first five allocations.
Archive committed solver/experiment files, verify input/development hashes, preserve
all fresh receipts and model hashes. Finalizer reads development files only.

The prospective method rule is updated separately: four independent fixed seeds
2026112211/12/13 and 2026112314 per configuration; select lowest final Omega_log
among valid finite endpoints, ties by seed order, no convergence/error prefilter;
all failures consume seed slots. Do not rewrite historical protocols. This repair
validation intentionally retains the requested three seeds per GaSe window.
