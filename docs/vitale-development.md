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

## Completed development experiment (2026-11-24)

All 192 receipts are accounted for. Primary κ=3 is valid for 2/16 materials; κ=2 for 12/16; κ=4 for 0/16. There are 104 frozen constraint/orthogonality failures and 32 initial SCDM numerical rank failures. All selected valid endpoints converge. Failures are retained, without relaxing constraints or substituting a different recipe.

On the 12 valid κ=2 materials, equal-material mean target RMS is 8.225745 meV versus 2.923978 meV for the scan on the same subset; Ef±2 mean (excluding hBN’s empty mask) is 1.881851 versus 1.024304 meV. These partial-coverage averages do not establish performance on all 16 materials. The specified recipe is unsuitable as a direct replacement with the current frozen implementation.

|材料|nw / 目标带数|扫描全目标最优 RMS / Ef±2|κ=3 RMS / Ef±2|κ=2 RMS / Ef±2|κ=4 RMS / Ef±2|
|---|---|---:|---:|---:|---:|
|ZrS2|14 / 14|1.356943 / 0.727324|失败|失败|失败|
|MoTe2|14 / 11|0.323799 / 0.272077|失败|失败|失败|
|MoS2|14 / 11|0.038187 / 0.034822|失败|失败|失败|
|SnSe2|12 / 12|0.154067 / 0.044809|0.154233 / 0.044696|0.154285 / 0.044629|失败|
|GaS|16 / 16|3.100482 / 1.399473|失败|失败|失败|
|hBN|8 / 8|15.962010 / NA|33.758179 / NA|32.290627 / NA|失败|
|HfS2|14 / 14|3.675064 / 2.121912|失败|15.288377 / 3.144623|失败|
|SnS2|12 / 12|1.882545 / 0.365178|失败|1.888078 / 0.361484|失败|
|WSe2|14 / 14|1.091182 / 0.252627|失败|1.091215 / 0.252598|失败|
|ZrSe2|14 / 14|1.123136 / 1.316523|失败|5.183319 / 1.348133|失败|
|InSe|16 / 16|2.049849 / 1.775794|失败|6.005417 / 1.892958|失败|
|GaSe|16 / 16|2.081256 / 1.314145|失败|13.194208 / 4.664628|失败|
|MoSe2|14 / 14|2.536424 / 1.407329|失败|6.541963 / 3.376470|失败|
|HfSe2|14 / 14|1.686510 / 1.139407|失败|6.344010 / 1.903978|失败|
|GaTe|16 / 16|2.186515 / 1.018035|失败|9.194583 / 3.254561|失败|
|PtSe2|14 / 14|0.659183 / 0.511588|失败|1.532855 / 0.456293|失败|

Raw results, plots and effective configurations: `/home/public/dftcourse3/liwensheng/autowannier-data/vitale-projectability-dev-20261124/`. `verification.json` records input-hash, μ/σ formula, four-seed minimum-Ω and endpoint-constraint checks. `projectability-overview.pdf` contains all 16 training fits.
