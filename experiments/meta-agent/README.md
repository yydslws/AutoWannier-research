# SCDM meta-agent (v3)

Read SUMMARY.md before changing the experiment. It replaces the stopped SMV
campaign with weighted SCDM, frozen completion and optional square MLWF rotations.
All run matrices/logs stay in `$AW_DATA/meta-agent-scdm-20261119`.

The registered catalogs fix target bands, complete AO shell pools and candidate
Wannier dimensions. `scdm_column_pool` actually constrains QR column selection;
`scdm_frozen_bounds=[lo,hi]` gives inclusive bounds relative to physical Ef.
Default APIs remain unrestricted columns and Ef±2 through the historical halfwidth.

`campaign.py MATERIAL SEARCH_SEED` runs paired A/B/C/D searches, freezes each
winner before MLWF, and reports all three localization seeds. Search policy and
solver server have no blind point inputs. A is a fixed current recipe, B is DE
on continuous parameters, C randomly proposes discrete actions, D uses the
registered diagnostics-only policy. Both use identical DE and allowed actions.
The policy `propose` seam can later host a model adapter, but currently calls no API.

`submit.py` creates a Git archive and a finite PBS task. Each scientific child is
single-threaded; the twelve final children (four arms × three seeds) may run
concurrently within the allocated 24 CPUs, each capped at 770 seconds including
startup. Their durations are summed, not discounted by concurrency. Search stops
at 1250 seconds, leaving a small buffer under the registered 3600 second ceiling.
No constant configuration is rerun merely to exhaust A's allocation.

After all six paired jobs finish and complete receipts pass budget/constraint
checks, run `finalize.py freeze`, then `finalize.py evaluate` exactly once from the
frozen code snapshot. `report.py` emits conclusions. Neither gradients nor blind
scores trigger retries or parameter reselection. Changing the registered protocol
requires explicit user approval.
