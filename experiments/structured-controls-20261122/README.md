# Structured supplementary controls and seven A lower-window checks

Registered before any supplementary solver evaluation. This is a post-hoc
extension requested after the five-material agent results and new holdout scores
were disclosed. The reused 1000-point holdout is therefore a reused test set,
not an untouched prospective test. No historical formal points are accessed.
No new LLM requests or agent optimization are performed.

## Five-material controls

hBN, HfS2, SnS2, GaS, WSe2. Common targets, semicore exclusions, physical Ef,
16x16x1 mesh, midpoint/Lowdin/optimal, legacy frozen gauge and native log solver
match meta-agent-five-20261122. MLWF cap 600 s, 10000000 iterations, g_tol 1e-6,
f_tol 0; outer request cap 1800 s. Endpoint constraint tolerance 1e-8.
Objective: all-target RMS on the same 224 development points. No shifts,
band matching, near-Ef gate or holdout feedback. Failed attempts consume slots.
Each arm uses exactly 12 single-seed attempts (2026111921) per material and
shares the previously selected A/B baseline as incumbent. Exact ties retain the
earlier incumbent. A candidate identical to an earlier candidate is still run.

G: deterministic Cartesian grid, extra in [0,1,2,4,6,9] (outer loop),
mu in [U-0.1W,U+0.05W] (inner loop), sigma=0.2W, where L/U are the fixed
training-target extrema and W=U-L. The column pool is exactly the material's
registered B pool, preserving its shell-removal rule. Frozen lower L-0.1;
upper starts at Ef+3.6 and decreases by 0.2 until maximum frozen count over
training k is <= num_wann. No target truncation or column-pool repair. If no
nonempty window exists or pool capacity fails, count a failed slot.

J: local random around the selected fresh A/B baseline, RNG seed 2026112300
plus the index in the material list above. For each slot draw extra uniformly
from integers 0..12. Toggle exactly one registered complete shell relative to
the baseline (add one previously removed shell or remove one retained shell),
uniformly among toggles with enough columns for num_wann. No additional shell
changes. If none are feasible, count a failure. Then independently draw
mu=baseline_mu*Uniform(0.5,2), sigma=baseline_sigma*Uniform(0.5,2), and frozen
upper=baseline_upper+Uniform(-2,2) eV. Multipliers apply to the stored absolute
mu, including its sign. Lower remains baseline lower. No capacity repair of
the local frozen upper, no clipping, and physical failures consume slots.
All 120 proposals are persisted and hashed before solver execution.

Freeze both winners before confirmation; confirm each using the same three
seeds 2026112211/12/13 as the preceding campaign, without reselecting. Reuse
previous baseline confirmation receipts only for exactly identical configs;
otherwise run all three seeds. Config-identical G/J winners may share results.
After all searches, choices and confirmations pass audit, score all new
confirmed endpoints together once on the preceding campaign's new 1000-point
coordinates. Never reopen the old campaign's scoring directory. Report per-seed
RMS, arithmetic mean of the three RMS values, maximum error, convergence and
failures. Compare with saved baseline/E/R summaries; comparisons cannot tune
any candidate. One trajectory per material/arm, no search-level significance.

## Seven A window checks (development only)

ZrS2, MoTe2, MoS2, SnSe2, ZrSe2, InSe, GaSe. Reuse each original A config,
original solver snapshot and original experiment wrapper. Only replace frozen
lower Ef-2 by training-target L-0.1; upper remains Ef+2. Keep all other settings
and seeds 2026111921/22/23 unchanged. Run three endpoints per material and
compare the 224-point development scores with saved original A scores,
including paired seed deltas and mean, near-Ef and outside errors. No selection
and no holdout scoring for these seven. Old endpoint/input hashes are checked.
A changed window that is numerically equal is still run and reported as such.

At most five allocated nodes concurrently: five controls jobs each run G/J
independently, then freeze and confirm within the same allocation. Seven window
jobs are chained behind these five jobs (then two behind the first two window
jobs). A dependent final job audits receipts, freezes model hashes, scores the
reused test set once, produces the report and Excel. Missing receipts block
scoring; no retries, additional slots, or automatic reopening on failure.

A bounded 12-hour login-node publisher waits for scientific completion, copies
reports, Excel and compressed receipts into this experiment directory, commits
only those artifacts and normally pushes dev-lws to both repositories. It never
reruns scientific steps or force pushes. Failures remain visible in run metadata.
