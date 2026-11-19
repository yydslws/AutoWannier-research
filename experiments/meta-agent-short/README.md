# Round v4: short-MLWF candidate scoring and A+ capacity control

SUMMARY.md records both changes; the old v3 results remain in experiments/meta-agent.
Every candidate now uses at most 40 MLWF iterations / 15 seconds before its
DE objective, diagnostic observation and near-Ef guard are evaluated. Short runs
start from the deterministic frozen SCDM frame. Actual iteration/time/gradient
metadata are stored. Finalists are rebuilt with the unchanged three seeds and
600-second MLWF cap; short endpoints are never used as final initializations.

A+ keeps A's full AO column pool and continuous parameters, evaluates nw=n0,n0+3,
n0+6, and chooses by the same short-MLWF development objective and A-based guard.
It has the same 3600-second ceiling, without filling unused budget artificially.
B/C/D, allowed actions, DE, policy, common targets, input hashes and success rules
are unchanged. Outputs are under `$AW_DATA/meta-agent-short-20261119`.

Run submit.py for each of the six material/search-seed pairs, then score-job.py
only after verified completion. The latter freezes all 30 winners and 90 repeat
receipts before opening the newly registered 1000-point blind set once. No policy
or search script takes blind coordinates as input. report.py writes all results.
Push dev-lws to both repositories as required by the root AGENTS.md.
