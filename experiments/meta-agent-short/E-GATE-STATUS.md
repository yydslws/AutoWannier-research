# E prerequisite status — 2026-11-19

User confirmed ZrS2 target remains raw AO bands 5–18 (14). Winner verification is in WINNER-AUDIT.md. Both GitHub dev-lws branches were independently verified at 904290c, which contains f510dcd and the audit commits; no force push or branch rollback was performed.

The already approved E implementation/pilot is running in the parallel LLM-agent task in the same checkout. No duplicate E campaign or API ledger was created here. All pilot computations have finished. Per the committed `experiments/meta-agent-llm/PILOT.md`, **do not launch formal E**: no registered schedule passed both-material proxy gates (>=8 pairs, Spearman >=0.7, Kendall >=0.5, top3 overlap >=2).

| Material | Steps | Valid pairs | Spearman | Kendall tau-b | Top3 overlap | Pass |
|---|---:|---:|---:|---:|---:|---|
| ZrS2 | 40 | 10 | 0.163636 | 0.111111 | 1 | no |
| ZrS2 | 120 | 10 | -0.006061 | -0.022222 | 1 | no |
| ZrS2 | 240 | 10 | -0.006061 | -0.022222 | 1 | no |
| ZrS2 | 480 | 10 | -0.006061 | -0.022222 | 1 | no |
| GaS | 40 | 9 | 0.600000 | 0.444444 | 1 | no |
| GaS | 120 | 9 | 0.683333 | 0.555556 | 2 | no |
| GaS | 240 | 9 | 0.683333 | 0.555556 | 2 | no |
| GaS | 480 | 9 | 0.566667 | 0.444444 | 2 | no |

Detailed preserved receipts and correlations are under `$AW_DATA/meta-agent-llm-20261119/pilot/`. Thirteen preregistered attempts per material include three feasibility-only supplements; failed candidates were retained. Three long initializations per candidate were used, no best-seed selection. Short runs start from deterministic SCDM gauge; long runs use the registered random global gauges. This mismatch remains a plausible reason for proxy rank failure, not a demonstrated causal conclusion. No alternative initialization, threshold or objective is introduced here; any protocol revision requires user approval.

API ledger at this checkpoint: one connectivity test only, conservative USD 0.0001792 (gateway charge USD 0.000128); zero formal E decision calls. The existing shared ledger and USD45 stop / USD50 cap remain the sole budget source. No formal blind set was opened. No further job is launched by this status record.
