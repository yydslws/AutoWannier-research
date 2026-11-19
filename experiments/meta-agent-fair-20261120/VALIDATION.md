# Validation before formal submission

- Structured public SCDM configuration tests: 4 passed, including mixture
  coefficients 0/.35/1 and invalid/nonfinite coefficients.
- Structured switch regression tests: 9 passed.
- New protocol tests: 6 passed, covering finite six-candidate budget, request
  isolation, preserved failed slots, actual solver-message extraction/path
  redaction, and passing failure diagnostics to the next E observation.
- Julia release suite: passed, including real mixture fixed-subspace MLWF,
  convex-combination kernels/endpoints, exact freezing, and existing regressions.
- Compute-node public CLI preflight PBS 2007964: passed. A common-baseline
  mixture (.9999 erfc fraction) completed two iterations; public normalization
  retained its mixture and coefficient, exported model passed endpoint checks,
  all ten timing phases and compilation counters were recorded. This is a
  smoke test without API calls, scientific selection or blind access.

The first preflight (2007963) caught a timing-output open-mode error before any
formal search; it was fixed and retried in a separate directory. Both logs are
retained in AW_DATA. Successful preflight total process wall was 62.556 seconds;
module loading 32.532, input/assembly 7.805, preparation 7.633, SCDM 2.828,
MLWF setup .345, MLWF 7.208, postprocessing .629, model output 1.536,
endpoint diagnostics .563, report output .371 seconds. Compilation inclusive
26.617 seconds is nested in these walls; it is not added to them. This short
preflight does not estimate or certify long-run convergence.

New blind seed 2026112075 has 1000 points and excludes 6851 unique prior/grid/
development points. Input registration also hashes the existing sparse JLD
cache actually read by the CLI, in addition to the original HDF5/geometry files.

Formal searches require committed source, matching SUMMARY/prompt/config/points
hashes, and a fresh output directory. Scientific receipts and request isolation
are audited again before the automatic blind opening.
