# Repository collaboration instructions

Integrate on yydslws/AutoWannier-research (remote research), branch
dev-lws. Mirror the same commit to RJ-Xue/AutoWannier (remote rj), dev-lws.
Use separate single-URL remotes. Never force-push or update either main.
For legacy origin checkouts inspect all fetch and push URLs before using them.
See docs/version-map.md for the integration and recovery procedure.
Verify and report both remote heads separately after each update.

## Before acting

Read `docs/workflow.md` (general rules: what needs the advisor's approval,
research principles, repository layout) and `docs/STATUS.md`.

## Parallel development (since 2026-12-11)

Two agents currently commit to `dev-lws` in parallel (Claude for automation,
agy-physics for physics capability). Before starting work, read
`docs/multi-agent/parallel-dev.md` (who owns which files, branch and merge rules,
benchmark rules) and `docs/multi-agent/board.md` (claim your task there).

## Multi-agent group mode (optional)

Only when the advisor (李文盛) runs a MausBot group with Claude, Gemini and Codex
also read `docs/multi-agent/README.md` and your role card there
(`docs/multi-agent/codex.md` for Codex). Its hand-off and reporting rules do not
apply outside group mode.
