# LLM Wannier meta-agent

`PILOT.md` registers the development-only proxy validation. `pilot.py` runs fixed
candidate short runs and three 600-second final initializations per candidate.
`pilot-report.py` records all attempted schedules, ranks, failures and hashes.
Do not run the formal campaign until both materials pass the preregistered proxy
threshold; `SUMMARY.md` is a draft until the selected schedule and pilot evidence
are committed with `configs/protocol.json` and a fresh blind registration.

`campaign.py` compares fixed A, capacity-only A+, mixed-variable DE B, unchanged
legacy RuleAgent D, and full-configuration Responses agent E. `space.py` validates
complete physical proposals and refuses illegal configurations without repair.
Semicore bands included below the common target are mandatory frozen and skipped
by their fixed count when scoring. All candidates use short MLWF before scoring;
finalists are reconstructed and localized from three independent initializations.

`llm_api.py` reads existing host credentials at runtime, records credential-free
full request/response bodies and token usage, and enforces a globally locked
conservative $45 stop threshold below the user's $50 cap. `llm_broker.py` runs on
the login host so compute nodes never need access to or copies of credentials.
Start the broker from the same immutable committed code snapshot before submitting
formal jobs with `submit.py`. `score-job.py` verifies all six searches finished,
then `finalize.py` freezes all 30 winners/90 receipts and opens blind only once.
`report.py` writes all material/seed/arm/repeat results and accounting.

Scientific outputs: `$AW_DATA/meta-agent-llm-20261119`. No keys are stored in the
repository or transcripts. API-returned content is complete; unavailable internal
reasoning is not claimed to be captured. Failed/unknown-usage requests retain
cost reservations rather than being charged as zero.
