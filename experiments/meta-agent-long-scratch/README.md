# Independent baseline-start E / random B comparison

SUMMARY.md is the preregistered source of truth. Unlike meta-agent-long, no known
recipe or prior experimental result enters the prompt. Each independent search
starts with the common baseline. Six configurations × three full initializations,
three paired search seeds and two materials. API credentials remain in existing
host configuration and the prior global dollar ledger is reused.

Run test_protocol.py before commit. register-blind.py registers fresh seed1975.
Commit SUMMARY/prompt/code/points first. Start detached bounded broker from the
immutable snapshot, submit both references and all six searches, then queue
submit-completion.py. It audits all 30 real API requests before freeze/open/report.
API/infrastructure failures stop the batch and do not consume scientific slots.
Old results remain separate; no prior recipe/score/history enters E's context.
