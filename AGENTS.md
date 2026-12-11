# Repository collaboration instructions

Work on `dev-lws` in RJ-Xue/AutoWannier. Also push every `dev-lws` update to
`https://github.com/yydslws/AutoWannier-research.git`, branch `dev-lws`.
The user explicitly requested both destinations on 2026-11-19. Verify and report
both outcomes separately; do not force-push or update either repository's main.
This checkout configures origin with both push URLs; research is also available
as a named remote. Fetch/pull from yydslws/AutoWannier-research (origin's
fetch URL since 2026-12-10): new commits land there first, and RJ-Xue may lag.
After pushing, check that both repositories' `dev-lws` point to the same commit
(`git ls-remote` on each). If one has fallen behind, fast-forward it and report;
RJ-Xue had silently lagged 65 commits until 2026-12-10.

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
