# Five-material agent / random comparison — preregistered 2026-11-22

This is a separate round reusing meta-agent-fair-20261120's development-only
observations, shared-file API broker, locked reservation ledger, structured
failures, fixed-target scoring, and freeze-before-blind protocol. Historical
trajectories and holdout scores are not supplied to the agent. Public solvers,
overlaps, gradients, optimizer and data inputs are not modified.

## Fixed design (written before running)

Materials, in fixed order: hBN, HfS2, SnS2, GaS, WSe2. All runs use log,
16×16×1, midpoint overlaps, Lowdin SCDM, optimal anchor, legacy frozen gauge,
one-shot frozen completion followed by fixed-subspace native MLWF. Each run has
600 MLWF seconds, 10000000 iterations, gradient threshold 1e-6 and f_tol=0;
1800-second per-evaluation outer limit. Startup, shared preparation and I/O are
separate from MLWF time. Nonconvergence is reported independently of validity.

Before either search, run A and B once each with seed 2026111921. Recipes come
from plus-six-gate's seven-material registration, or spread-form-formal's
log/16 GaS registration. Preserve their dimension, shell pool and erfc mu/sigma.
For both recipes set the frozen lower bound to L−0.1 eV, where L is the minimum
common-target energy on the training mesh. A upper is Ef+2 eV. B upper starts
at Ef+3.6 eV and decreases by 0.2 eV until its maximum training frozen count
fits n0+6. No repair of rank/gauge failures. Select the valid A/B with smaller
224-point development all-target RMS; exact ties choose A. One valid arm is an
availability fallback; two failures leave no valid baseline. Report both A/B
outcomes before launching either search. These two shared baseline evaluations
are outside each search's twelve slots.

Each material has one agent search E and one random search R, twelve new
candidate evaluations per arm, one initialization seed 2026111921 per candidate.
The common chosen baseline is an incumbent for both arms, without consuming a
candidate slot. A failed baseline does not prevent a search from finding a
valid configuration. Invalid proposals, rank/constraint failures and timeouts
consume their candidate slot and are never silently replaced. All candidates
are rebuilt. There is no short proxy, early screening or winner extension.

The sole objective is development all-target RMS in meV on the fixed original
224 points. Common targets and excluded semicore counts stay fixed. Score the
first n0 model eigenvalues against the predeclared DFT target bands. Extra high
bands never enter the target; no energy shift, k-dependent band matching or
deletion. Ef±2 and outside-Ef±2 RMS/max, per-band RMS, log Omega, gradient,
frozen counts, gauge conditioning and training shell projections are diagnostic
only. Empty energy masks are NA. There is no inherited near-Ef protection gate.

## Identical legal space

Only these fields are tunable: num_wann=n0+extra, removed complete AO shells,
erfc mu/sigma, and two frozen bounds. extra is an integer from 0 through 12,
also limited by input manifold size. Shells are grouped by element, angular
momentum and radial index across equivalent atoms, exactly as in the registered
input. Keep enough AO columns for num_wann. All subsets meeting this dimension
condition are legal. No semicore restoration, Gaussian/mixture weights, overlap,
gauge, optimizer, objective, mesh, seed or solver changes are permitted.

With Ef physical, U the training target maximum and W=U−L:

- mu: [min(Ef−40,L−W), max(Ef+20,U+W)] eV, absolute.
- sigma: [0.05,max(20,2W)] eV.
- frozen lower, relative to Ef: [min(−12,L−0.1−Ef), −0.1] eV.
- frozen upper, relative to Ef: [0.1,12] eV.

E receives the exact numerical ranges, training energies, per-target-band shell
projections, both fresh A/B baseline observations, and only its own subsequent
history. It cannot see R's draws, observations, any holdout scores or files.
Responses API model is exactly gpt-6.1-sol, reasoning effort medium, store=false,
with no previous_response_id, conversation state or external tools. Each answer
must contain concise diagnosis/hypothesis/reason and a complete config.

R uses numpy.default_rng(2026112200+material_index), extra uniform over legal
integers, independent fair shell-keep bits conditional on enough AO columns,
mu and both frozen limits independent uniform, sigma log-uniform. Structural
shell rejection sampling uses no solver or error labels and is recorded;
physical failures still consume a slot. E and R share the exact joint legal
space; R's sampling distribution is explicit rather than an adaptive optimizer.
Candidate index is the tie breaker (the incumbent baseline precedes index 0).

After twelve slots, each arm freezes its best valid single-seed config, including
the common baseline as fallback. Freeze both choices before any confirmation.
Confirm the chosen baseline, E and R configurations on three NEW fixed seeds
2026112211/12/13. Confirmation never changes the chosen config, and failures are
retained. Identical config/seed confirmations may be computed once and explicitly
referenced by both methods. No best-seed picking. Final material numbers are
the arithmetic mean of three RMS values, available only if all three succeed.
There is one search trajectory per arm/material, not three independent searches;
three initialization confirmations do not establish search-level significance.

## Budget and execution

A new round-specific locked API ledger has a hard $40 cap and a conservative
$39 pre-request stop threshold. Up to sixty proposal calls, max 8192 output
tokens, max 100000 request bytes. Before each paid call verify gateway rates,
reserve a worst-case amount using UTF-8 bytes plus framing as a token bound,
and refuse if it would cross the stop threshold. Cache discounts are ignored
for the upper bound; unknown usage retains its reservation. Save usage,
reasoning tokens, returned model, pricing snapshots and matched billed amounts.
No fallback model or automatic paid retry. API failures consume a search slot;
a budget stop blocks further search and final blind opening. Credentials remain
on the login host broker and are never copied into nodes, code or logs.
Read-only pricing preflight verified 2.8/14.0 USD per million input/output tokens
as the gateway upper rates; recheck every call. Official documentation fetches
returned HTTP 403, so availability/cost are established by this provider's
verified metadata and returned usage, not claimed as official OpenAI prices.

At most five 24-CPU/48GB allocations, one material each. A/B baselines may run
concurrently; E and R each run one single-thread candidate at a time. Three
confirmations may run concurrently. At most 10 baseline + 120 search + 45
confirmation evaluations before identical-confirmation deduplication: 175 slots,
29.167 single-core MLWF hours reserved at 600 seconds per slot. Failures do not
refund slots. Actual compute, I/O/startup, API time and allocated idle cores are
reported separately. Persistent Julia preprocessing reuses the same fixed
H/S eigensystems; it never reuses a candidate's fitted gauge or subspace.

## One final holdout opening

Register a fresh 1000-point uniform 2D holdout with seed 2026112251, excluding
periodic duplicates of the development and 12/16 training grids. Its coordinates
and hash are frozen before scientific runs; no holdout Hamiltonian evaluation
occurs until the end. Do not reopen or modify historical formal point sets or
scores. The broker payload allowlist never includes holdout coordinates/labels.

After all five materials' 12+12 attempts and three-seed confirmations finish,
freeze inputs, source, trajectories, choices, API ledger and final model hashes.
Audit all actual model requests for model/effort, own-history isolation, attempt
counts and cost. Only then evaluate the frozen baseline/E/R confirmations once
on the new holdout. Save opened/complete receipts; a partial scoring failure
does not authorize a second opening or reselecting. Report development and
holdout all-target/near/far/per-band/max errors, absolute/relative improvement
against baseline and R, failures and convergence, actual costs, seeds and hashes.
No post-hoc pass threshold or claim of general agent superiority is introduced.

README, code, input/range registration and fresh point hash must be committed
and successfully pushed to both dev-lws destinations before baselines start.
