# ZrS2 D winner verification (2026-11-19)

Independent read-only reconstruction of the already-opened 1000-point blind scores reproduces every saved D score to <1e-9 meV. No configuration or selection was changed. Run `audit-winners.py` with the AW environment; detailed per-band diagnostics are saved to `$AW_DATA/meta-agent-short-20261119/ZrS2-winner-audit.json`.

The registered ZrS2 target is **14** bands: raw AO indices 5–18 inclusive (zero-based `[4,18)`). Eleven is the registered MoTe2 count, not this ZrS2 experiment. This audit does not claim a separately specified eleven-band target was tested.

All candidates exclude the same four lower bands before SCDM. The model uses energy-sorted eigenvalues 1–14 against raw AO 5–18, including expanded models; no energy shift, k-dependent assignment, dropped target or best match. Additional capacity is 15–20 and is outside the score. This ordered spectral definition is fixed; it is not a claim that individual orbital-character labels remain unique across entangled band crossings. Wrong ordered eigenvalues would contribute to the error.

| Search seed suffix | nw | Eligible AO columns (1-based) | mu (absolute eV) | sigma (eV) | Frozen bounds relative Ef (eV) |
|---|---:|---|---:|---:|---|
| 1901 | 20 | 2–45 | 4.149832 | 4.419338 | [-3.871033, 2.128287] |
| 1902 | 20 | 2–45 | 4.357913 | 3.648982 | [-2.000000, 3.621412] |
| 1903 | 14 | 1–45 | 1.155447 | 1.108017 | [-2, 2] |

Both expanded winners use `without-Z40-l0-r1-n20`: remove only column 1, the first radial Zr s shell; retain the other 44 AO column candidates. These are eligible QR columns, not a claim that every Wannier orbital is a single selected AO. All use erfc, Lowdin orthogonal AO coefficients and optimal anchor. Ef is -5.643869859 eV; mu is NOT quoted relative to Ef.

| Search seed suffix | Init 1911 blind RMS | Init 1912 blind RMS | Init 1913 blind RMS | Median (meV) |
|---|---:|---:|---:|---:|
| 1901 | 3.373108 | 3.373167 | 3.373081 | 3.373108 |
| 1902 | 3.400883 | 3.400845 | 3.400764 | 3.400845 |
| 1903 | 31.853536 | 32.070773 | 22.011477 | 31.853536 |

The headline 3.400845 meV is the median of the three search representatives, not three equally successful searches. The two expanded winners' initialization spread is <0.0002 meV; seed 1903 returned to baseline and is unstable. Final development medians differ from these blind scores (3.449, 3.442, 26.317 meV); these must not be mixed.

On training points, the expanded winners' all-14 RMS is 0.417591 and 0.077552 meV; the lowest model eigenvalue minus raw band 5 has minimum about -2.84e-14 and +1.11e-12 eV respectively. Together with fixed four-band exclusion this supports the intended lower-band alignment; no newly included semicore state can shift the slice. Final frozen-projector errors are ≤7.36e-11 and orthogonality errors ≤1.05e-10. The expanded models' blind per-band RMS (raw bands 5–18) is approximately 0.75–9.78 meV, so the small aggregate is not produced by silently excluding the worst target band.

This verification validates the registered ordered 14-band score, not a new eleven-band claim. The original campaign still fails its full success criterion because candidate failures exceed A; GaS has no stable gain. No new tuning on these opened blind points is authorized by this audit.
