# AutoWannier Level 3 Performance & Scaling Benchmarks

Real local Level 3 runtime (`time.perf_counter`) and peak Python heap (`tracemalloc`) measurements collected with [`tools/property_benchmark.py`](../tools/property_benchmark.py), together with usage instructions for the reproducible HPC server scripts under [`scripts/`](../scripts/server_run_dft_properties.sh).

See also: [Development Plan](property_development_plan.md) · [Validation Report](property_validation.md) · [Limitations & Blockers](property_limitations.md) · [Progress Log](property_progress.md)

## 1. Benchmark Environment & Reproducibility

- **Command (full local mode)**:
  ```bash
  autowannier_prototype/.venv/bin/python tools/property_benchmark.py --out-json bench.json --out-md bench.md
  ```
- **Command (compact `--quick` mode)**:
  ```bash
  autowannier_prototype/.venv/bin/python tools/property_benchmark.py --quick
  ```
- **Measured host**: `macOS-15.7.7-arm64-arm-64bit` · Python `3.12.8` · 10 CPUs · Git commit `732e79b` (`--quick` total wall time: `~30 s`; full mode total wall time: `~65 s`).

## 2. Bloch Interpolation & Generalized $S$-Metric Eigensolver Scaling

Measured across synthetic 2D orthonormal ($S = I$) and non-orthogonal ($S(\mathbf{k}) \ne I$) models (`num_wann` $\in \{4, 16, 36, 64\}$, `kmesh` $\in \{6\times 6\times 1, 12\times 12\times 1, 24\times 24\times 1\}$) plus repository `MoTe2` ($n_{\text{ao}} = 52 \to n_w = 11$ Wannier) and `MoTe2_soc` ($n_{\text{ao}} = 114$):

| Model | `num_wann` | `S != I` | `kmesh` | `nk` | `bloch_H` (s) | `solve_k` (s) | `eval_E_vel` (s) | Peak `solve_k` (MiB) |
|---|---:|:---:|---|---:|---:|---:|---:|---:|
| `synth_nw4_wann_I` | 4 | no | `[6, 6, 1]` | 36 | 0.0001 | 0.0002 | 0.0004 | 0.06 |
| `synth_nw4_wann_I` | 4 | no | `[12, 12, 1]` | 144 | 0.0001 | 0.0003 | 0.0007 | 0.23 |
| `synth_nw4_wann_I` | 4 | no | `[24, 24, 1]` | 576 | 0.0002 | 0.0013 | 0.0022 | 0.89 |
| `synth_nw4_ao_S` | 4 | yes | `[6, 6, 1]` | 36 | 0.0001 | 0.0027 | 0.0028 | 0.07 |
| `synth_nw4_ao_S` | 4 | yes | `[12, 12, 1]` | 144 | 0.0001 | 0.0093 | 0.0103 | 0.26 |
| `synth_nw4_ao_S` | 4 | yes | `[24, 24, 1]` | 576 | 0.0001 | 0.0374 | 0.0401 | 1.03 |
| `synth_nw16_wann_I` | 16 | no | `[6, 6, 1]` | 36 | 0.0001 | 0.0008 | 0.0022 | 0.84 |
| `synth_nw16_wann_I` | 16 | no | `[12, 12, 1]` | 144 | 0.0006 | 0.0030 | 0.0083 | 2.97 |
| `synth_nw16_wann_I` | 16 | no | `[24, 24, 1]` | 576 | 0.0010 | 0.0126 | 0.0343 | 11.49 |
| `synth_nw16_ao_S` | 16 | yes | `[6, 6, 1]` | 36 | 0.0001 | 0.0036 | 0.0065 | 0.98 |
| `synth_nw16_ao_S` | 16 | yes | `[12, 12, 1]` | 144 | 0.0002 | 0.0139 | 0.0239 | 3.53 |
| `synth_nw16_ao_S` | 16 | yes | `[24, 24, 1]` | 576 | 0.0010 | 0.0561 | 0.0979 | 13.74 |
| `synth_nw36_wann_I` | 36 | no | `[6, 6, 1]` | 36 | 0.0003 | 0.0049 | 0.0171 | 3.69 |
| `synth_nw36_wann_I` | 36 | no | `[12, 12, 1]` | 144 | 0.0014 | 0.0194 | 0.0705 | 14.41 |
| `synth_nw36_wann_I` | 36 | no | `[24, 24, 1]` | 576 | 0.0056 | 0.0781 | 0.2818 | 57.28 |
| `synth_nw36_ao_S` | 36 | yes | `[6, 6, 1]` | 36 | 0.0004 | 0.0096 | 0.0354 | 4.41 |
| `synth_nw36_ao_S` | 36 | yes | `[12, 12, 1]` | 144 | 0.0014 | 0.0374 | 0.1439 | 17.26 |
| `synth_nw36_ao_S` | 36 | yes | `[24, 24, 1]` | 576 | 0.0065 | 0.1521 | 0.5503 | 68.67 |
| `synth_nw64_wann_I` | 64 | no | `[6, 6, 1]` | 36 | 0.0010 | 0.0185 | 0.0928 | 11.40 |
| `synth_nw64_wann_I` | 64 | no | `[12, 12, 1]` | 144 | 0.0051 | 0.0735 | 0.3742 | 45.21 |
| `synth_nw64_wann_I` | 64 | no | `[24, 24, 1]` | 576 | 0.0239 | 0.3165 | 1.3526 | 180.45 |
| `synth_nw64_ao_S` | 64 | yes | `[6, 6, 1]` | 36 | 0.0010 | 0.0265 | 0.1591 | 13.65 |
| `synth_nw64_ao_S` | 64 | yes | `[12, 12, 1]` | 144 | 0.0097 | 0.1114 | 0.6436 | 54.21 |
| `synth_nw64_ao_S` | 64 | yes | `[24, 24, 1]` | 576 | 0.0164 | 0.4475 | 2.6319 | 216.45 |
| `MoTe2_AO_52` | 52 | yes | `[6, 6, 1]` | 36 | 0.0008 | 0.0197 | 0.1080 | 9.06 |
| `MoTe2_AO_52` | 52 | yes | `[12, 12, 1]` | 144 | 0.0088 | 0.0833 | 0.3934 | 35.87 |
| `MoTe2_Wannier_11` | 11 | no | `[6, 6, 1]` | 36 | 0.0003 | 0.0006 | 0.0015 | 0.43 |
| `MoTe2_Wannier_11` | 11 | no | `[12, 12, 1]` | 144 | 0.0002 | 0.0016 | 0.0036 | 1.56 |
| `MoTe2_soc_AO_114` | 114 | yes | `[6, 6, 1]` | 36 | 0.0044 | 0.0905 | 0.8195 | 43.02 |

**Scaling observations**:
- Runtime scales linearly with $N_k$ and roughly $O(n_w^3)$ for eigensolving/velocities once $n_w \ge 16$.
- On `MoTe2` ($12\times 12\times 1$, 144 $k$-points), compressing $52$ non-orthogonal AOs down to $11$ orthonormal Wannier functions speeds up `solve_k` by **$52\times$** (`0.0833 s -> 0.0016 s`) and `eval_E_vel_batch` by **$109\times$** (`0.3934 s -> 0.0036 s`), while lowering peak heap by **$23\times$** (`35.87 MiB -> 1.56 MiB`).

## 3. `tools/exact_overlaps.py` `--format csr` vs `--format dense` Scaling

Measured on sparse 1D synthetic Gaussian PAO chains (`n_ao = 24, 60`, `n_bvecs = 12`, `--workers 1 --no-cache`, quality `[72, 44, 24]`):

| `n_ao` | `n_bvecs` | Format | Blocks | Quality | Wall (s) | Peak Heap (MiB) | HDF5 Size (KiB) | `b=0` Pass |
|---:|---:|---|---:|---|---:|---:|---:|:---:|
| 24 | 12 | `dense` | 120 | `[72, 44, 24]` | 1.3495 | 656.76 | 372.9 | True |
| 24 | 12 | `csr` | 120 | `[72, 44, 24]` | 1.3130 | 656.37 | 41.4 | True |
| 60 | 12 | `dense` | 300 | `[72, 44, 24]` | 1.2742 | 658.60 | 2286.5 | True |
| 60 | 12 | `csr` | 300 | `[72, 44, 24]` | 1.4446 | 656.39 | 90.6 | True |

**Scaling observations**:
- `--format csr` reduces on-disk HDF5 size by **$9.0\times$** at $n_{\text{ao}} = 24$ (`372.9 KiB -> 41.4 KiB`) and **$25.2\times$** at $n_{\text{ao}} = 60$ (`2286.5 KiB -> 90.6 KiB`) because zero non-overlapping atom pairs are never stored.
- At $n_{\text{ao}} \le 60$, peak Python heap (`~656 MiB`) is dominated by the on-site (`dist == 0`) `(300, 160, 64)` Gauss-Legendre lens quadrature grid in `tools/exact_overlaps.py:block`. For server-scale supercells ($n_{\text{ao}} > 256$), dense `(nb, nR, n_ao, n_ao)` allocation scales as $O(n_b n_R n_{\text{ao}}^2)$ and overflows memory, whereas `--format csr` streams blocks directly to HDF5 in $O(\text{nnz})$ space.

## 4. Core Property Calculator Timings

Measured on `make_massive_dirac_2d` ($n_w = 2$) and `tests/MoTe2/preprocessed` (`MoTe2_AO_52`, $n_{\text{ao}} = 52$):

| Model | `num_wann` | Property | `kmesh` | Wall (s) | Peak Heap (MiB) | Execution | Operator Quality |
|---|---:|---|---|---:|---:|---|---|
| `massive_dirac_2d` | 2 | `bands` | `None` | 0.0538 | 2.04 | `computed` | `computed` |
| `massive_dirac_2d` | 2 | `dos` | `[18, 18, 1]` | 0.0028 | 2.74 | `computed` | `computed` |
| `massive_dirac_2d` | 2 | `boltzmann_crta` | `[18, 18, 1]` | 0.0036 | 0.41 | `computed` | `computed` |
| `massive_dirac_2d` | 2 | `berry_curvature_grid` | `[16, 16, 1]` | 0.1136 | 0.39 | `computed` | `computed` |
| `massive_dirac_2d` | 2 | `ahc` | `[16, 16, 1]` | 0.3381 | 0.70 | `computed` | `computed` |
| `massive_dirac_2d` | 2 | `linear_optics` | `[16, 16, 1]` | 0.3049 | 1.66 | `computed` | `computed` |
| `massive_dirac_2d` | 2 | `quantum_metric_qgt` | `[16, 16, 1]` | 0.6464 | 6.64 | `computed` | `computed` |
| `MoTe2_AO_52` | 52 | `bands` | `None` | 0.0287 | 12.56 | `computed` | `computed` |
| `MoTe2_AO_52` | 52 | `dos` | `[10, 10, 1]` | 0.0878 | 46.76 | `computed` | `computed` |
| `MoTe2_AO_52` | 52 | `boltzmann_crta` | `[10, 10, 1]` | 0.8222 | 84.73 | `computed` | `computed` |
| `MoTe2_AO_52` | 52 | `berry_curvature_grid` | `[6, 6, 1]` | 0.0522 | 15.05 | `computed` | `missing_operators` |
| `MoTe2_AO_52` | 52 | `linear_optics` | `[6, 6, 1]` | 0.3036 | 74.12 | `computed` | `missing_operators` |
| `MoTe2_AO_52` | 52 | `quantum_metric_qgt` | `[6, 6, 1]` | 0.2438 | 41.49 | `computed` | `missing_operators` |

## 5. Reproducible HPC Server Scripts

Three executable server-ready scripts under `scripts/` automate workloads that require remote cluster datasets, `.pao` files, or external HPC binaries:

1. **End-to-End DFT/DeepH $\to$ Exact CSR Overlaps $\to$ Property-Aware Wannierization $\to$ Strict Property Suite**:
   [`scripts/server_run_dft_properties.sh`](../scripts/server_run_dft_properties.sh) (includes PBS `#PBS` and SLURM `#SBATCH` headers, `docs/data-locations.json` lookup via `--material`, and `AW_PAO_DIR` support):
   ```bash
   export AW_PAO_DIR=/opt/openmx/DFT_DATA19/PAO
   scripts/server_run_dft_properties.sh \
     --material MoTe2 \
     --openmx-dat /path/to/openmx.dat \
     --out-dir /scratch/aw_mote2 \
     --target-property boltzmann_crta \
     --kmesh 12,12,1
   ```
   Use `--dry-run` locally to inspect resolved paths and planned commands without executing heavy jobs.

2. **Server-Scale Supercell / TBG / Moire Wannierization & Compression Sweeps**:
   [`scripts/server_run_large_supercell.py`](../scripts/server_run_large_supercell.py) runs sparse-eigensolver Wannierization, `flat_band_analysis`, `quantum_metric_qgt`, `form_factors`, optional `band_unfolding`, and `moire_compression` sweeps:
   ```bash
   python3 scripts/server_run_large_supercell.py \
     --deeph-dir /path/to/TBG_deeph \
     --out-dir /scratch/tbg_sweep \
     --target-bands 4 \
     --kmesh 3,3,1 \
     --band-sweep 4,8,12 \
     --auto-refine
   ```

3. **External Backend & Dual AO-vs-Wannier Cross-Validation**:
   [`scripts/server_cross_validate_backends.py`](../scripts/server_cross_validate_backends.py) probes `wannier90`, `postw90`, `wannierberri`, `wanniertools`, `hoptb`, and `z2pack` (cleanly skipping missing tools with `execution="unsupported"` locally) and runs `cross_validate_ao_vs_wannier()`:
   ```bash
   python3 scripts/server_cross_validate_backends.py \
     --model-dir /scratch/aw_mote2/wannier \
     --deeph-dir /path/to/MoTe2/preprocessed \
     --out-dir /scratch/aw_mote2/xval
   ```
