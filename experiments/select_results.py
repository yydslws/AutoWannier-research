#!/usr/bin/env python3
"""List small result files (summaries, logs, job scripts, figures) under an
experiment directory, skipping code checkouts and bulk matrix data."""
import os, sys
EXT = {".json", ".csv", ".tsv", ".log", ".pbs", ".py", ".jl", ".sh", ".png",
       ".md", ".txt", ".diff", ".id", ".toml", ".npz", ".out", ".err"}
SKIP_DIRS = {"raw", "preprocessed", "deeph-new", "__pycache__", ".git", "mpl"}
MAXB = int(sys.argv[2]) if len(sys.argv) > 2 else 1_000_000
root = sys.argv[1]
for d, dirs, files in os.walk(root):
    if d != root and ("Project.toml" in files or "autowannier.py" in files):
        dirs[:] = []; continue          # code checkout copy
    dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS and x != "code")
    for f in sorted(files):
        p = os.path.join(d, f)
        if os.path.splitext(f)[1] in EXT and f != "Manifest.toml" and not os.path.islink(p) \
           and os.path.getsize(p) <= MAXB:
            print(os.path.relpath(p, root))
