# AutoWannier — Agent Guide

AutoWannier constructs compact, high-accuracy low-energy Wannier effective models from large-scale DeepH-UMM atomic-orbital (AO) Hamiltonians (`./autowannier`). This stage answers four questions: accuracy, speed/memory, scale, and material breadth.

## Hard Rules

- **File size hook**: If a commit is rejected by the pre-commit file-size hook (`> 20 KB` / `~5,000` tokens), split the file by feature/responsibility before committing.
- **No duplicate rules**: Before writing a new helper or domain rule, search the codebase for an existing implementation and reuse it.
- **Single source of truth**: `docs/data/results.csv` holds all verified off-grid accuracy and speed metrics. Keep `docs/STATUS.md` synchronized (`tests/test_docs_consistency.py` enforces sync, blocks refuted claims, and checks links).
- **No pass/fail thresholds**: Report raw off-grid metrics honestly (no global shift, `E_F = 0`, 1-to-1 band-index matching; full `E_F` window for metals). Stop after two failures on the same issue/system and record the boundary.

## Cluster & Git Hygiene (`w003`)

- **Never run heavy compute on the login node** — submit PBS jobs obeying `w003` node limits. Record kernel `VmHWM`/MaxRSS (PBS `resources_used.mem` only reports parent-shell RSS ~13 MB).
- **Dual-remote sync**: Integrate on `dev-lws` and push the same commit to separate single-URL remotes `research` (`yydslws/AutoWannier-research`) and `rj` (`RJ-Xue/AutoWannier`) using `git -c http.version=HTTP/1.1`. Never force-push or touch `main`. Verify and report both remote heads separately (`docs/version-map.md`).
- **Missing `E_F` pitfall**: `info.json` with `fermi_energy_eV == 0.0` is a missing-`E_F` sentinel — determine true `E_F` via Sylvester inertia before building.

## Key Docs

- `docs/STATUS.md` — current verified off-grid accuracy (synced 1-to-1 from `results.csv`), accuracy protocol, and known boundaries (`< 20 KB`)
- `docs/PERFORMANCE.md` — T1/T2/T3 speed/memory benchmark (measured vs extrapolated/reconstructed) and 3D memory-wall diagnosis (`< 20 KB`)
- `docs/roadmap.md` — 4-stage execution plan and Priority 1–3 material extensions
- `docs/workflow.md` — general research rules and what requires advisor approval
- `docs/multi-agent/parallel-dev.md` — parallel development ownership and branch/test workflow
- `docs/version-map.md` — dual-remote integration procedure
