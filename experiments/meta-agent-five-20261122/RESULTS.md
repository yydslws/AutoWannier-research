# Five-material log agent / random results

All energy errors are meV. Choices were frozen before three-seed confirmation and fresh holdout scoring. No historical formal points/scores were read. One search trajectory per method/material; confirmation seeds assess initialization variability, not search-level significance.

## Fresh A/B baseline screening

|Material|A dev RMS|B dev RMS|Chosen|A status|B status|
|---|---:|---:|---|---|---|
|hBN|24.03194|NA|A|valid|failed|
|HfS2|15.26747|4.013902|B|valid|valid|
|SnS2|1.882601|60.78097|A|valid|valid|
|GaS|17.91645|10.84954|B|valid|valid|
|WSe2|1.087035|4.220691|A|valid|valid|

## Frozen three-seed confirmations

|Material|Method|Dev all|Holdout all|Holdout Ef±2|Holdout other|Holdout max|Converged / 3|
|---|---|---:|---:|---:|---:|---:|---:|
|hBN|baseline|41.94971|30.60991|NA|30.60991|659.194|3|
|hBN|E|14.48659|12.9953|NA|12.9953|153.864|3|
|hBN|R|41.94971|30.60991|NA|30.60991|659.194|3|
|HfS2|baseline|5.712337|8.475423|2.696516|9.329636|320.4361|1|
|HfS2|E|3.826064|4.432139|2.334112|4.794013|66.51589|0|
|HfS2|R|5.712337|8.475423|2.696516|9.329636|320.4361|1|
|SnS2|baseline|1.883484|1.512466|0.4155924|1.754341|41.80585|2|
|SnS2|E|1.883484|1.512466|0.4155924|1.754341|41.80585|2|
|SnS2|R|1.883484|1.512466|0.4155924|1.754341|41.80585|2|
|GaS|baseline|9.152395|6.807072|3.720234|7.030549|187.886|0|
|GaS|E|2.812072|3.297395|1.665151|3.414311|49.28329|1|
|GaS|R|9.152395|6.807072|3.720234|7.030549|187.886|0|
|WSe2|baseline|1.08856|1.038844|0.2115502|1.178054|22.51947|3|
|WSe2|E|1.088557|1.038844|0.2115498|1.178055|22.51949|3|
|WSe2|R|1.08856|1.038844|0.2115502|1.178054|22.51947|3|

## Costs and audit

API calls: 60/60; conservative charged upper bound $2.239059 / $40. Matched billed sum $1.173548 across 60 calls; unmatched usage remains covered by the upper bound.

Every E/R arm used 12 slots; invalid proposals and physical failures remained in the denominator. All actual API payloads were checked for exact requested model/medium, baseline identity and own-history isolation. R proposals were replayed from the frozen RNG seed. No near-Ef guard or post-hoc pass criterion was used.

See registration.json, choices.json, audit.json, freeze.json, API transcripts, per-evaluation receipt.json and holdout-evaluation/results.json for per-band diagnostics, configurations, failures, gradients, seeds and hashes.
