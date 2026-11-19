# Proxy validation preregistration — 2026-11-19

User approved a pilot before the final campaign SUMMARY freeze. No blind data or
LLM decisions in this pilot. Exactly ten deterministic candidates per ZrS2/GaS:
baseline; +3/+6 capacity; mu +/-0.5 sigma; sigma x0.7/x1.4; freeze [-1.5,1.5];
one extra complete semicore block with matching added capacity; Gaussian kernel.
No candidates selected using prior errors. Included semicore lower bands are
mandatory frozen; score skips their fixed count, without matching or shifts.
Pilot final seeds equal campaign seeds 2026111911/12/13, every candidate gets all
three 600-second long MLWF runs. Compare 40 steps/15 seconds development RMS to
median long-run development RMS using Spearman rho and Kendall tau-b. Report
individual ranks, failures, convergence, elapsed steps/time and top-three overlap.
Failures remain recorded; correlations use paired valid candidates, require >=8.
Accept a proxy only if both materials have Spearman >=0.7, Kendall >=0.5 and
at least two common top-three candidates. Otherwise test the SAME candidates at
120 steps/45 seconds then 240/90 then 480/180; never choose by blind scores.
Select the first passing schedule, report all tried schedules. If none passes,
do not launch the formal campaign; report that the proxy has not been validated.
Pilot is separate cost, not charged to the paired formal search budget. Candidate
identities, code and this file are committed before pilot execution. Final
SUMMARY must record pilot outcomes, chosen schedule and final budget before run.

## Feasibility supplement, registered before long-run rankings are available

Both materials' original capacity3, capacity6 and Gaussian proposals failed
rank/orthogonality validation before MLWF. Preserve these three failures. Add
exactly three counterparts with sigma multiplied by 3 (capacity3_broad,
capacity6_broad, gaussian_broad), changing nothing else. This uses only binary
feasibility feedback, no long-run error/rank. All 13 attempted configurations and
all long-run receipts will be reported; correlations require >=8 valid pairs
as before. The same augmented fixed set is used for any longer proxy schedule.
