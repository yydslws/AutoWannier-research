# Repaired fair comparison, 2026-11-20

SUMMARY.md is the preregistered source of truth. This is a new round with isolated
outputs and blind points. No old recipe, score, result or trajectory enters E.

Run test_protocol.py and structured/release tests, register-blind.py, commit and
push SUMMARY/code/points, then run submit.py. It archives the committed source,
queues metadata, six nodes each running independent B and E searches together,
two independent reference nodes, and receipt-verified automatic scoring. Twelve
searches and their three initialization processes can run concurrently on at
most eight nodes. API broker credentials remain on the login host.

The 600-second MLWF opportunity and six candidate slots remain unchanged.
Startup/compilation/I/O no longer reduce science opportunity: process hard limit
is 1800 seconds, timings and structured failure receipts are recorded separately.
Mixture is accepted end to end and uses the existing Julia convex-combination
kernel. Failure excerpts reach E, with paths redacted and no old task context.
