# Execution parallelism amendment

User requested 12 concurrent searches × three parallel initializations. Six
original jobs have already begun B and use an immutable archived serial-B/E
runner. Preserve their running B. Launch six separate E-only jobs using the SAME
metadata and settings, reserving their E output directories before B finishes.
Original jobs then finish B and stop at the existing-E directory guard, before
any E solve or request. Their nonzero exit at that guard is expected engineering
control, not scientific failure. No B evaluation is repeated or discarded.
Six new E jobs create full E receipts, candidate order/seed/inputs/budget unchanged.
New completion job uses afterany for original B jobs, afterok for E and reference
jobs, and explicitly checks all B/E complete records and budgets before freeze.
Pair completion receipts are assembled only after both arms complete. No scientific
criterion/prompt/target or SUMMARY changes. Additional node reservations count as
idle allocated capacity; scientific costs still sum actual subprocess walls.
Each job reserves 24 cores due to cmt minimum; at most three science threads.
