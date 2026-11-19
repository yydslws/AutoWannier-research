# Full-long-MLWF meta-agent proposal (pending user confirmation)

2026-11-19. No new scientific run or API decision is launched by this draft.
The failed short/long proxy is removed rather than recalibrated. Targets remain
ZrS2 raw bands 5–18 (14), GaS raw bands 13–28 (16); all ordered slices and mandatory
semicore-prefix checks remain. Prior opened blind points are not reused.

## Fixed recipe verification and transfer (exploratory)

ZrS2: freeze search winner 2026111902, nw20, eligible AO2–45 (remove Zr first
radial s shell), erfc/Lowdin/optimal, exclude4, mu4.357912644807682 eV absolute,
sigma3.648982312605865 eV, frozen relative Ef[-2,3.621412002484341] eV. Three new
initialization seeds 2026111921/22/23. Overlay raw AO5–18 and ordered model1–14
along fractional Gamma(0,0,0)-M(.5,0,0)-K(1/3,1/3,0)-Gamma, 100 intervals per leg;
report target errors, Ef±2, outer-region, maxima, gradient/stop and per-band errors.
Extra six modelbands are dashed and never scored as replacement targets. Plot
reference as E-Ef, use SAME Ef for model; no fitted energy shift. The path is a
visual diagnostic, not formal selection/evaluation. Save figures and numerical
plot data to AW_DATA, link from report.

GaS: freeze one analogous transfer and compare original baseline, each with the
same three new seeds. Transfer nw22 (+6), remove first radial s shell of EVERY Ga
atom, keep all other AO candidates, erfc/Lowdin/optimal, exclude12; mu=U+.05W,
sigma=.20W using fixed target training energy extrema L/U and W=U-L; frozen
[-2,3.621412002484341] eV relative Ef. State input hashes, exact Ga shell columns,
L/U/W and derived absolute parameters before run. This is a recipe transfer,
not numerical reuse of Zr absolute mu. Any capacity/rank/constraint failure is
reported without tuning/retrying other shells/widths. This transfer is exploratory
and cannot itself establish agent contribution. Use the same fractional path;
inspect reciprocal geometry in the figure labels. Total 9 long solves.

## Formal E versus B (new preregistration after approval)

2 materials x 3 paired search seeds x 2 arms x 6 candidates. Each candidate uses
THREE full MLWF solves with common paired initialization seeds1911/12/13 (600s
MLWF soft cap, 770s whole-process hard cap EACH), from independently rebuilt
frozen SCDM and registered global random unitary gauges. Candidate objective is
development all-target RMS MEDIAN of the three endpoints. Failures count infinity;
nonconvergence is separate. This replaces the proxy and matches final statistics.
Winner uses the same long endpoints on fresh blind points; no second optimization,
seed selection, extra finalist repeats or continuing the best trajectory.

Both arms candidate1 is baseline; five remaining candidates are adaptive E vs
seeded mixed-space random B. Recommend random rather than DE with population4:
six evaluations allow only two DE trials after initialization and cannot reasonably
characterize numerical optimizer convergence. If DE is requested instead, preregister
population4/rand1bin/.8/.7, six total and report its severe finite-budget limitation;
do not mix/randomly choose the better B after results.

B/E use identical pre-existing broad legal physical space from meta-agent-llm,
including shells/semicore/nw/erfc/gaussian/mixture/frozen/mu/sigma. E remains
registered gpt-6.1-sol medium, full transcript/diagnostics, no blind access.
Each malformed/illegal or solver-failed proposal uses one of six slots; no free
repair/retry. All three initialization receipts remain even on failure. The fixed
transfer configuration is separately evaluated with1911/12/13 as a descriptive
strong reference for both materials, never silently inserted as E's independent
discovery or selected after new blind results. Report prior experiment knowledge
in E prompt; the experiment is not blind discovery of the existing Zr recipe.

Development nearEf protection uses median of candidate three long endpoints and
baseline long median: <=max(1.2*A,A+0.2meV). Winner smallest qualified development
all-target median; ties earliest. Fixed target ordering, no matching/shifts/drop.
New1000 uniform2D blind points exclude old/test/train/dev, committed hash before
formal search; all12 selections and36 selected endpoints/failure slots frozen
before one opening. E never receives old or new blind results.

Primary preregistered success: E versus B all-target median across3 paired search
representatives reduced >=30%, >=2/3 materially improved paired searches (require
both relative >=1e-6 and absolute >=1e-6 meV to suppress floating noise; this is a
numerical comparison tolerance, not a 1meV improvement hurdle), each paired blind
nearEf guard, candidate invalid fraction and final failure count no higher than B.
Both materials must pass for two-material success. Report all per-seed metrics,
maxima, outer/nearEf, selected capacities/pools/semicore, convergence and costs.
Compare separately to baseline and fixed transfer; if E beats weak random but not
fixed transfer, do not claim scientific superiority to the known recipe. No causal
LLM claim from an E/D search-space mismatch; D/A+ not rerun under six-slot budget.
These changes to the previous E/A+/D criterion require user confirmation.

## Budget

Actual successful long solve median ~636s Zr /645s Ga, maxima651/656s. Keep600/770s;
'full long' means this fixed common limit, not guaranteed gradient convergence.
216 solves =2materials*3searches*2arms*6candidates*3initializations. Expected
~38.4 single-core hours; whole-process hard maximum46.2 core-hours. Per arm/search
cap14400 single-core seconds (6*3*770=13860 plus540 local diagnostics overhead),
shared AO/reference preprocessing separately charged. Twelve blocks ceiling48h.
Six fixed-transfer formal reference solves add max1.283h; exploratory9 add1.925h.
Total scientific hard ceilings including local-overhead blocks about51.21h,
excluding separately disclosed common preprocessing and PBS reserved idle capacity.
Three repeats of ONE candidate may parallelize at1thread/child within PBS;
B/E decisions remain serial and compute billing uses summed child times. Suggest
4cores/16GB/job, walltime05:00 for6 candidates, check actual node policies first.

API: five decisions*2materials*3searches=30 model calls, optional one connectivity
call already charged; no extra corrective calls. Reuse sole shared locked ledger
including previous0.0001792USD conservative charge. Existing live pricing lookup
and pre-reservation remain; stop before45USD conservative bound, hard cap50USD.
Use max8192 output tokens/call and100kB request cap. Estimate actual dollars from
live provider rates/token usage before final SUMMARY; no invented fixed quote.
API wait/cost separate from science allowance. Budget stop preserves checkpoints
and prevents partial formal blind opening. Save every returned response/request
without headers/credentials. No persistent monitoring service.

After user confirmation: freeze actual transfer parameters, fresh seeds/points,
input/prompt/protocol hashes and SUMMARY commit before running; push both repos.

## Execution freeze (user confirmation received 2026-11-19)

This SUMMARY supersedes the proposal's pending-confirmation wording: the user
approved random B, three full initializations per candidate, new comparison
criteria, and fixed verification/transfer BEFORE formal E/B. Stage1 configs
are in configs/*-fixed.json, including GaS training L=-12.857602123414198,
U=5.210422090893057, W=18.068024214307254 eV; transfer mu=6.11382330160842,
sigma=3.613604842861451 eV. Ga first radial s columns1/19 removed. No data-dependent
transfer retries. Stage1 development/path diagnostics are exploratory. No formal
point set or outcome is opened before final protocol registration.
Formal B sampling is the previous identical mixed-space normalized uniform
vector sampler (shell bits>=.5, integer/categorical interval decoding); no free
repair/rejection sampling. Illegal points use a slot; zero-cost validation
failures receive three failed receipt slots. Initial baseline evaluation is
paired but executed independently in B/E for equal timing and accounting.
API model requests use the existing shared ledger, maximum30 new decision calls.
Known prior recipe/configurations are disclosed symmetrically in the report;
E may receive the fixed transferred recipe and its DEVELOPMENT diagnostics,
never historical blind metrics. Such reuse is explicitly informed optimization.
A/B fixed-transfer descriptive reference will have1911/12/13 long evaluations;
the baseline reference is each arm's candidate0, not an extra search.
Any candidate where >=2/3 initialization slots fail has infinite median and cannot
win; a one-of-three failed slot remains in statistics. Final failure guard counts
selected endpoint failures. Candidates count invalid if any initialization fails,
with validation/solver failures separately classified. No gradient convergence
requirement for endpoint validity, but all endpoints require finite objective,
orthogonality, fixed-subspace and frozen-projector errors<1e-8.

## Formal execution details

Search seed pairs1901/1902/1903 and long initialization1911/1912/1913 are reused
for common-random-number pairing, not selected from previous performance. Fresh
blind seed2026111974 (1000points). New output meta-agent-long-20261119; exploratory
fixed outputs already live in fixed-recipe-20261119. Reference runs use exactly
configs/*-fixed.json and1911/12/13 without tuning after exploratory observations.
Each B/E arm6attempts, first baseline+5random/proposals; at most30E calls in total.
Random proposals are uniform independent normalized mixed-space vectors using
space.decode; no feasibility repair or resampling, no free extra evaluation.
All attempted endpoints and validation failures freeze before blind opening;
baseline models also freeze, since post-freeze descriptive baseline scoring is
reported on the SAME new points. Selected candidate uses existing three long
models; no extra final reoptimization. Each selected failure slot remains null
plus failed=true; no winner implies all three failed slots. A one-of-three failed
candidate can have a finite median but retains the failure rate penalty.
Each initialization600ssoft/770shard inclstartup; no time extension. Candidate
local validation/diagnostic overhead plus sum process walls counts toward14400s.
Metadata AO shared startup separate. 4CPU/16GB PBS,03concurrent sciencechildren,
1thread/child,05hwall search. Score with at most4CPU, no persistent service.
Shared-file API broker runs on login host for bounded <=6h and shuts down after
requests complete; reads original host config/key, never distributes credential.
Broker ledger explicitly stays at meta-agent-llm-20261119/api, including existing
connectivity charges. Queue is separate meta-agent-long-20261119/api-queue.
No second ledger resets the USD50 cap. E has the recipe DEVELOPMENT results and
config plus all candidate diagnostics; neither old nor new blind scores sent.
The finite E/B success criterion in PLAN is approved: BOTHmaterials EvsB30%,
2/3paired with1e-6relative AND1e-6meV numeric tolerance, paired nearEf protection,
candidateinvalid/finalfailure rates no greater than B. Report comparison against
baseline/fixed transfer descriptively; do not claim stronger-than-known recipe if
E fails that comparison. Fixed-transfer blind reference has3models/material,
so42selected/reference blind rows (36E/B+6reference),12selections. NoA+/Dnewruns.

Engineering reservation amendment before any formal run: cmt queue reports
resources_min.ncpus=24; rejected4CPUsubmissions performed no science. PBS now
reserves24CPU/48GB, while actual science still3single-thread processes maximum.
Failed submission scripts retained as rejected-resource.pbs; logical budgets and
all scientific settings unchanged. Registration SUMMARY hash updated and committed
before accepted submissions. PBS idle allocation is separately reported.
