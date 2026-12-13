# Data Engine (`experiments/data-engine`)

Unified inventory, frozen blind-test split, dataset batch definition, and search-record extraction tool (`extract.py`) for the AutoWannier data engine (Discriminating Experiment X3).

## Files

| File | Description |
|---|---|
| `inventory.json` | Read-only deduplicated inventory of all DeepH v0/v1 DFT input directories found under w003 `/home/public/dftcourse3/liwensheng/autowannier-data/`, separating unused candidates, excluded dev/blind systems, and raw OpenMX directories not yet preprocessed to DeepH. |
| `blind-new-1211.json` | Stratified 40% new blind-test set (seed `20261211`, `norb <= 2048`), frozen with per-file SHA256 hashes and freeze timestamp. **Do not run or inspect results during development.** |
| `dataset-batch1.json` | Remaining 60% of eligible unused systems selected for the batch-1 data-engine run (`--target auto --tolerance-meV 5`). |
| `extract.py` | Pure-stdlib Python CLI that converts AutoWannier `report.json` outputs (plus sibling `reference.json` / `candidates/*/scdm_config.json` and DeepH input metadata when available) into unified JSONL search records (one line per evaluated candidate). |
| `README.md` | This document (usage and JSONL schema reference). |

## Usage (`extract.py`)

```bash
python3 experiments/data-engine/extract.py \
    /path/to/out/*/report.json \
    -o records.jsonl \
    --group x3-batch1 \
    --stats-json stats.json
```

Options:
- `inputs`: One or more `report.json` files or directories searched recursively (skipping `candidates/`).
- `-o, --output`: Output JSONL file path (one JSON object per line).
- `--group`: Optional explicit `source_group` label; otherwise inferred from `_K`/`_M`/`_V` directory suffixes or parent run directory name.
- `--glob`: Custom glob pattern when passing directories (default `**/report.json`).
- `--input-alias OLD=NEW`: Optional path prefix rewrite when a historical DFT input directory has moved or been removed.
- `--stats-json`: Optional path to write per-field non-null completeness statistics.

## JSONL Record Schema

Each line corresponds to one evaluated candidate in `report["controller"]["results"]` (`record_type: "candidate"`). If a run crashed before evaluating any candidate, one row with `record_type: "system_error"` and `candidate_index: null` is emitted so failures are preserved.

### 1. Identification & System Features

| Field | Type | Description |
|---|---|---|
| `record_type` | `string` | `"candidate"` for evaluated candidates, `"system_error"` if run failed prior to candidate evaluation. |
| `run_id` | `string` | Unique run identifier (`"<source_group>/<run_dir_name>"`). |
| `source_group` | `string \| null` | Experiment / dataset batch label (e.g., `"K"`, `"M"`, `"V"`, `"x3-batch1"`). |
| `system_name` | `string` | Material / case name (with `_K`/`_M`/`_V` suffix stripped when present). |
| `report_path` | `string` | Path to the source `report.json`. |
| `input_path` | `string \| null` | Path to the DeepH input directory recorded in `report.json`. |
| `input_format` | `string \| null` | DeepH input layout detected at `input_path`: `"v0"` (`lat.dat`/`overlaps.h5`) or `"v1"` (`POSCAR`/`overlap.h5`). |
| `elements` | `object \| null` | Element composition map `{symbol: atom_count}`, e.g. `{"Cu": 4, "Sc": 2}`. |
| `formula` | `string \| null` | Canonical alphabetical chemical formula (e.g. `"Cu4Sc2"`). |
| `orbital_basis` | `object \| null` | Per-element angular-momentum zeta counts `{symbol: {"0": n_s, "1": n_p, "2": n_d, ...}}`. |
| `natoms` | `int \| null` | Number of atoms in the unit cell. |
| `norb_raw` | `int \| null` | Total AO basis size in the raw input (includes spin doubling if spinful). |
| `norb` | `int \| null` | Active AO dimension passed to the solver (`report["input_dimension"]`, i.e., per-channel for collinear spin). |
| `dimension` | `int \| null` | Detected periodicity dimension (`1`, `2`, or `3`) from `input_validation.dimension`. |
| `periodic_axes` | `list[bool] \| null` | Periodicity along lattice axes `[a1, a2, a3]`. |
| `spin_mode` | `string \| null` | `"spinless"`, `"collinear"`, or `"noncollinear"`. |
| `spin_channel` | `string \| null` | `"up"` or `"dn"` for collinear spin-polarized runs; `null` otherwise. |
| `material_class` | `string \| null` | Auto-classified electronic type (e.g. `"metal"`, `"semiconductor_or_insulator"`). |
| `fermi_energy_eV` | `float \| null` | Fermi level $E_F$ in eV. |
| `target_window_eV` | `list[float] \| null` | Target energy window `[E_min, E_max]` in eV. |
| `target_window_width_eV` | `float \| null` | Target window width `E_max - E_min` in eV. |
| `target_policy` | `string \| null` | Target enforcement policy (e.g. `"frozen_window"`, `"isolated"`). |
| `nf` | `int \| null` | Maximum number of target bands inside the target window across k-points (`max_target_count`). |
| `outer_nb_system` | `int \| null` | Outer-window band count of the delivered model (`report["outer_nb"]`). |
| `semicore_excluded_bands` | `int \| null` | Number of low-lying semicore bands excluded before Wannierization. |
| `ill_conditioned_virtual_excluded_bands` | `int \| null` | Number of high-lying ill-conditioned virtual bands excluded. |
| `has_semicore_or_virtual_excluded` | `bool \| null` | `true` if either semicore or ill-conditioned virtual bands were excluded. |
| `overlap_mode` | `string \| null` | Overlap matrix mode (`"exact_pao"` or `"midpoint"`). |
| `overlap_max_sv` | `float \| null` | Maximum singular value across overlap blocks $M^{(\mathbf{k},\mathbf{b})}$. |
| `dos_at_ef_per_eV` | `float \| null` | Gaussian-broadened ($\sigma = 0.1\text{ eV}$) density of states at $E_F$ (states/eV/cell) computed from sibling `reference.json`, if available. |
| `ef2_mean_dos_per_eV` | `float \| null` | Mean band density in $[E_F - 2, E_F + 2]\text{ eV}$ computed directly from `report.json` (`ef2_matched_targets / (validation_points * 4.0)`). |

### 2. Candidate Parameters

| Field | Type | Description |
|---|---|---|
| `candidate_index` | `int \| null` | 0-based index of the candidate inside `controller.results`. |
| `phase` | `string \| null` | Pipeline phase that generated this candidate (e.g. `"default"`, `"recovery_pdwf"`, `"recovery_pdwf_full"`, `"recovery_pdwf_joint"`, `"polished_winner"`, `"refined_kmesh"`). |
| `init_method` | `string \| null` | Initializer used (`"scdm"`, `"pdwf"`, `"pdwf_seed"`), read from candidate `scdm_config.json` or inferred from `phase`. |
| `nw` | `int \| null` | Number of Wannier functions (`num_wann`) for this candidate. |
| `outer_nb` | `int \| null` | Outer-window band count for this candidate. |
| `effective_nb` | `int \| null` | Effective band count used in optimization/budgeting (present in post-K runs). |
| `kmesh` | `list[int] \| null` | Training k-point mesh `[nk1, nk2, nk3]`. |
| `subspace_opt_mode` | `string \| null` | Subspace optimization mode (e.g. `"none"`, `"damped_smv"`, `"split_joint_manifold"`, `"joint_manifold"`). |
| `frozen_settings` | `object \| null` | Frozen-window configuration: `frozen_margin_eV`, `target_policy`, `scdm_frozen`, `scdm_frozen_policy`, `sparse_frozen_fallback`. |

### 3. Candidate Evaluation Results

| Field | Type | Description |
|---|---|---|
| `selection_rms_meV` | `float \| null` | Band-interpolation RMS error (meV) on the selection validation k-set. |
| `selection_max_meV` | `float \| null` | Maximum target band error (meV) on the selection validation k-set. |
| `selection_ef2_rms_meV` | `float \| null` | Selection RMS error (meV) restricted to $E_F \pm 2\text{ eV}$ (`null` when no target bands lie in $E_F \pm 2\text{ eV}$). |
| `selection_ghosts` | `int \| null` | Number of spurious/ghost states in the target window on the selection set. |
| `selection_unmatched_targets` | `int \| null` | Number of unmatched target states on the selection set. |
| `Omega` | `float \| null` | Total Wannier spread $\Omega$ ($\text{\AA}^2$). |
| `stages` | `object \| null` | Per-stage convergence dict keyed by `subspace_opt`, `pre_joint_smv`, `pre_mlwf`, `post_mlwf`; each holds `performed`, `converged`, `stop_reason`, `iterations`, `seconds` (plus `mode` and `warmstart_iterations` for `subspace_opt`). |
| `candidate_elapsed_seconds` | `float \| null` | Total optimization wall time (seconds) summed across performed stages (including warmstart). |

### 4. System-Level Outcome

| Field | Type | Description |
|---|---|---|
| `is_chosen` | `bool` | `true` for the single candidate ultimately delivered by the controller. |
| `chosen_phase` | `string \| null` | Phase of the delivered candidate. |
| `chosen_nw` | `int \| null` | `num_wann` of the delivered candidate. |
| `chosen_candidate_index` | `int \| null` | Index of the delivered candidate in `controller.results`. |
| `holdout_rms_meV` | `float \| null` | Final hold-out off-grid band RMS error (meV) of the delivered model. |
| `holdout_max_meV` | `float \| null` | Final hold-out maximum target error (meV). |
| `holdout_ghosts` | `int \| null` | Final hold-out ghost state count. |
| `tolerance_meV` | `float \| null` | Target tolerance threshold (meV) for pass/fail acceptance. |
| `status` | `string \| null` | Overall run outcome (`"passed"`, `"failed"`, etc.). |
| `system_elapsed_seconds` | `float \| null` | Total wall time (seconds) for the full `./autowannier` invocation. |
| `error_code` | `string \| null` | Exit/error code string (`"OK"`, `"ERR_RUNTIME"`, etc.). |
| `error_reason` | `string \| null` | Failure reason string from `process.reason`, if any. |
