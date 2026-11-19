# Broker outage recovery before blind opening

After the desktop interaction was interrupted by a user status request, the API
broker launched as an interactive exec session stopped. The batch clients
incorrectly consumed their remaining candidate slots on heartbeat-expired
exceptions, without requesting an API proposal or running MLWF. All six E runs
were affected; B and already completed E model proposals/MLWF are unchanged.
No blind freeze or score has run. Original per-slot directories, complete/progress
records and stale queue requests are retained under engineering-broker-outage.

Repair: cancel stale UNSENT queue requests (no matching API ledger tag), then
continue from the first heartbeat-expired slot, only if all later slots have that
same error, no config and no API ledger entry. No completed API response, malformed
model proposal, rank failure, capacity failure or MLWF solve is retried. Total
local cost including the outage is retained. Six actual scientific proposal slots,
three initialization slots, 14400s per-arm cap, model/parameters/prompt/criterion
and USD50 shared ledger are unchanged. This is recovery of unexecuted slots,
not extra candidate budget. No free scientific retries.

Use a detached, bounded login broker process with logfile and PID, same exclusive
lock/shared ledger, at most6h, explicit shutdown after scoring. No credential is
copied to compute nodes. Queue cancellation preserves unknown-use reservations;
prepare-resume refuses any outage slot already present in the API ledger.
Old dependent scorer job is cancelled because its afterok dependency was held
and the pre-recovery candidate records were incomplete. Score is submitted only
after all six resumed searches are verified complete and within budget.
