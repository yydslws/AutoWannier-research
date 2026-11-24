# Projectability-based SCDM parameters on development data

This experiment replaces the registered μ/σ and Wannier-dimension scan with the erfc prescription specified for Vitale et al., npj Computational Materials (2020). It does not change the default `autowannier.py select` command or overwrite historical validation results.

For each material, the minimal valence AO shells are those recorded in `tools/ao_target_coverage.py`: main-group s+p, transition-metal valence s+d, including every atom and magnetic component. Zr/Mo/Hf use the second s radial shell because the first is semicore. The Wannier dimension is the number of these AOs. The registered final-validation target interval stays fixed; MoS2/MoTe2 therefore retain 11 target bands with 14 Wannier functions. This experiment includes metal valence s.

On the 16×16×1 training mesh, normalized generalized eigenstates satisfy C†SC=1. Their projectability into the chosen original, nonorthogonal AO span I is

`p = (SC)_I† S_II⁻¹ (SC)_I`.

The fit uses every state after the registered semicore offset, with equal state/k weights and no binning, energy cutoff, or development-dependent weighting. It minimizes squared residuals to `0.5 erfc((ε−μ_fit)/σ_fit)`, enforces σ>0, and selects the lowest training residual from nine deterministic optimization starts. An optimum on the generous numerical parameter bounds is rejected. Saved NPZ arrays contain the full spectrum and projectabilities, including the excluded semicore states; only the retained manifold enters the scatter plot and fit.

The three predetermined recipes are `scdm_mu = μ_fit − κ σ_fit`, `scdm_sigma = σ_fit`, κ=3 (primary), 2 and 4 (sensitivity). All energies passed to these SCDM fields are absolute eV. Development error never selects a fit start, κ, or seed.

The original expanded preset supplies the candidate column pool, Löwdin SCDM basis and optimal-anchor procedure. The minimum AO span defines the fit and dimension; the SCDM column pool remains the original expanded pool. No development-selected preset or μ/σ enters the recipe. Frozen lower bound remains L−0.1 eV, and the upper bound follows the original Ef+3.6 eV, −0.2 eV capacity schedule for the new dimension. Native log MLWF uses the original four confirmation seeds and 3600 s limit. Each κ independently selects the smallest finite, constraint-valid Ω among its four endpoints, including finite unconverged endpoints as in the existing protocol.

Each material saves the fit and optimizer diagnostics, PNG/PDF plots, full training arrays, effective configurations, constraints, scores, timings and endpoint status. Comparison uses the original 224 development coordinates and physical-reference Ef±2 mask. The main table compares against the original model selected by full-target development RMS; JSON also includes the original model selected by Ef±2 RMS. No holdout coordinates or score artifacts enter either runner or reporter.

Run from an immutable source snapshot with the existing environment:

```bash
"$AW_PYTHON" tools/vitale_development.py ZrS2 \
  --base "$AW_DATA/final-validation-20261123" \
  --output "$AW_DATA/vitale-projectability-dev-20261124" --workers 8
"$AW_PYTHON" tools/report_vitale_development.py \
  --base "$AW_DATA/final-validation-20261123" \
  --output "$AW_DATA/vitale-projectability-dev-20261124"
```

The output directory contains `submission.json`, per-material PBS logs and receipts, and `RESULTS.md`/`comparison.csv`/`comparison.json`. Failed endpoints are excluded and remain recorded; κ groups are never silently replaced by other configurations.
