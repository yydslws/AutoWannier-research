# AutoWannier 调研分析、软件化方案与原型验证报告

- **工作区根目录**：`/Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace`
- **参考仓库基线**：`AutoWannier-research`（分支 `dev-lws`，提交 `a681d6a`，`w003` 不可达回退模式下保持只读未改动）
- **验证日期**：2026-12-12
- **验证环境**：macOS（Apple Silicon `aarch64`），`python3` 3.12.8（`/Library/Frameworks/Python.framework/Versions/3.12/bin/python3`，系统环境无 `h5py`、无 `julia`、无 `MKL Pardiso`），原型虚拟环境 `autowannier_prototype/.venv`（由 `uv` 管理，含 `numpy`、`scipy`、`h5py`、`pytest`、`aw_next`）。

---

## 1. 验证结论总览

| 验证项 | 结果 | 关键观测与退出码 |
|---|---|---|
| **1. 参考仓库只读与基线校验** | **通过** | `git status --porcelain` 输出为空；`check_repository.py` 退出码 `0`；`test_check_repository.py` 3/3 通过（退出码 `0`） |
| **2. 文档索引真实性核查（`docs/*.md`）** | **通过** | 55 处 `文件:行号` 引用与 22 个核心符号全部在 `AutoWannier-research` 中实证存在；`docs/04_verification_checklist.md` 覆盖 R1/R2/R3、指标、求解器/后端、跨体系通用性、`deeph` 与可执行验证命令 |
| **3. 原型自动化测试套件（`.venv`）** | **通过** | `pytest -v` 全部 **19/19 通过**（耗时 63.43s，退出码 `0`） |
| **4. 无 `h5py` 环境 `.npz` 回退链路** | **通过** | 使用系统 `python3`（无 `h5py`）直接执行 `DeepHAdapter.load` + `aw_next validate/build/check`，全程未导入 `h5py`，退出码均为 `0` |
| **5. 端到端 CLI 黑盒冒烟测试** | **通过** | 基于仓库 `fewband_fixture.py` 与合成 DeepH v1：`validate`（`0`）、`build` 通过（`0`）、`build` 严格容差 `1e-6` meV（`3`）、非法参数（`2`）、缺失/损坏输入（`1`）、完整输出 `check`（`0`）、缺失 `wannier90_hr.dat` 后执行 `check`（`4` `ERR_FILES_INCOMPLETE`）全部符合契约 |

---

## 2. 可复现验证命令与实际输出记录

### 2.1 参考仓库只读保护与基线测试（R3）

```sh
git -C /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/AutoWannier-research status --porcelain
cd /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/AutoWannier-research
python3 tools/check_repository.py
python3 -m unittest discover -s tests/cli -p 'test_check_repository.py' -v
```
实际输出（均为退出码 `0`）：
```text
(git status --porcelain 为空)
Checked 17 experiment groups and 127 Markdown documents.
test_existing_and_new_files (test_check_repository.RepositoryChecks.test_existing_and_new_files) ... ok
test_missing_and_unknown (test_check_repository.RepositoryChecks.test_missing_and_unknown) ... ok
test_nested_links_images_and_fragments (test_check_repository.RepositoryChecks.test_nested_links_images_and_fragments) ... ok

----------------------------------------------------------------------
Ran 3 tests in 0.005s

OK
```

### 2.2 架构文档与 `AutoWannier-research` 源码映射审计（R1 / R2）

通过脚本核查 `docs/*.md` 中引用的 `AutoWannier-research` 源码位置与符号：
- 核验 55 处 `file:line` / `file:L1-L2` 行号引用：越界或缺失数 `0`；
- 核验 22 个核心符号（`_auto_select_target`, `_propose_norm_cliff_cuts`, `_contract_overlaps`, `write_tb`, `_openmx_input_for`, `judge_quality`, `choose_candidate`, `DETERMINISTIC_BUDGET_MODELS`, `ALLOWED_PATCH_KEYS`, `propose_rules_action`, `linear_sum_assignment`, `occupied_below`, `MKLPardisoSolver`, `position_matrix.h5`, `dock`, `trs_breaking_norm`, `select_columns`, `kramers_J`, `openmx_to_wiki`, `kubo_berry_z`, `fhs_chern_2d`, `class AO`）：缺失数 `0`；
- 核对 `docs/04_verification_checklist.md`：完整覆盖 R1、R2、R3、五维评价指标（`CHK-R1-03..05`）、去 MKL 求解器与流形优化器（`CHK-R1-06..09`）、跨体系与跨 DFT 通用性（`CHK-R1-01..02, CHK-R1-06..09, CHK-R2-04`）、`deeph` 生态（`CHK-R2-01..05`）及可执行验证命令集（`§2`）。

### 2.3 原型自动化测试套件（`autowannier_prototype`）

```sh
/Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python \
  -m pytest -v /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/tests
```
实际输出（退出码 `0`）：
```text
============================= test session starts ==============================
platform darwin -- Python 3.12.8, pytest-9.2.0, pluggy-1.7.0 -- .../autowannier_prototype/.venv/bin/python
collected 19 items

tests/test_adapters_and_backends.py::test_deeph_v0_hdf5_and_compound_complex PASSED [  5%]
tests/test_adapters_and_backends.py::test_deeph_v1_csr_position_matrix_and_spinful_overlaps PASSED [ 10%]
tests/test_adapters_and_backends.py::test_split_hkb_shard_detection_raises_structured_error PASSED [ 15%]
tests/test_adapters_and_backends.py::test_npz_fallback_works_without_h5py PASSED [ 21%]
tests/test_adapters_and_backends.py::test_validation_catches_non_hermitian_and_non_pd_and_spin_modes PASSED [ 26%]
tests/test_adapters_and_backends.py::test_dock_bridge_protocol_mock_and_errors PASSED [ 31%]
tests/test_adapters_and_backends.py::test_eigensolver_backends_ldl_sparse_and_subprocess PASSED [ 36%]
tests/test_adapters_and_backends.py::test_sparse_backend_spectral_edge_windows_and_real_H_no_warning PASSED [ 42%]
tests/test_adapters_and_backends.py::test_large_n_ao_overlap_pd_check_catches_indefinite_1030 PASSED [ 47%]
tests/test_cli_and_pipeline.py::test_cli_validate_and_exit_codes PASSED [ 52%]
tests/test_cli_and_pipeline.py::test_cli_build_and_check_end_to_end_exit_0_and_3 PASSED [ 57%]
tests/test_cli_and_pipeline.py::test_cli_build_v1_exact_position_collinear_and_soc PASSED [ 63%]
tests/test_cli_and_pipeline.py::test_exit_code_4_files_incomplete_and_from_dft_pipeline PASSED [ 68%]
tests/test_cli_and_pipeline.py::test_gamma_only_kmesh_111_and_truncated_spectrum_global_indexing PASSED [ 73%]
tests/test_wannier_numerical.py::test_b_stencils_1d_2d_3d_completeness PASSED [ 78%]
tests/test_wannier_numerical.py::test_spread_analytical_gradient_fd_parity[standard] PASSED [ 84%]
tests/test_wannier_numerical.py::test_spread_analytical_gradient_fd_parity[log] PASSED [ 89%]
tests/test_wannier_numerical.py::test_frozen_exactness_entangled_disentanglement_and_hr_roundtrip PASSED [ 94%]
tests/test_wannier_numerical.py::test_pdwf_shells_tb_position_and_evaluator PASSED [100%]

======================== 19 passed in 63.43s (0:01:03) =========================
```

### 2.4 无 `h5py` 环境 `.npz` 管线实测（系统 `python3`）

在未安装 `h5py` 的系统 `/Library/Frameworks/Python.framework/Versions/3.12/bin/python3` 下设置 `PYTHONPATH=.../autowannier_prototype`，构造 4 轨道 1D 绝缘体 `.npz` 紧束缚输入目录并执行 `DeepHAdapter.load`、`aw_next validate`、`aw_next build --target count:2 --kmesh 4,4,4 --tolerance-meV 50`、`aw_next check`：
- `'h5py' not in sys.modules` 断言通过；
- `DeepHAdapter.load` 返回 `n_ao=4`；
- `validate` 退出码 `0`，`build` 退出码 `0`（`target_rms_meV=1.2275e-12`），`check` 退出码 `0`。
- *(注：`export.py` 第 56/177/290 行在 macOS Accelerate BLAS 下偶发 `RuntimeWarning: divide by zero/overflow/invalid value encountered in matmul`，不影响数值正确性。)*

### 2.5 端到端 CLI 黑盒冒烟测试（`fewband_fixture.py` 与合成 DeepH v1）

在临时目录中分别使用 `AutoWannier-research/tests/cli/fewband_fixture.py` 与合成 DeepH v1 数据调用 `.venv/bin/python -m aw_next`：

1. **`validate`（`fewband_fixture.py`）**：退出码 `0`，`source_format="deeph_v0"`, `n_ao=8`, `dim=2`。
2. **`build` 正常通过（`--target auto:valence --tolerance-meV 50.0 --kmesh 6,6,1`）**：退出码 `0`，`status="passed"`，`target_rms_meV=0.7165`，`ghosts_total=0`；`REQUIRED_FILES`（`wannier90_hr.dat`, `wannier90_tb.dat`, `wannier90_centres.xyz`, `reference.json`, `metrics.json`）及 `report.json`, `report.md` 均存在且非空。
3. **`build` 严格容差未达标（`--target count:2 --tolerance-meV 1e-6 --kmesh 4,4,1`）**：退出码 `3`，`status="quality_failed"`、`error_code="ERR_QUALITY_FAILED"`。
4. **非法 CLI 参数（`--nonexistent-flag`）**：退出码 `2`（`usage`）。
5. **缺失目录与损坏 `info.json` 目录**：`build <missing_dir>` 退出码 `1`；`validate <corrupt_dir>` 退出码 `1`。
6. **`check` 完整输出目录（`--kgrid 12`）**：退出码 `0`，写出 `physics_check.json`（`electronic_phase="insulator_or_semiconductor"`, `position_operator="finite_diff_fallback"`）。
7. **`check` 缺失 `wannier90_hr.dat` 的不完整目录**：退出码 `4`，输出 `"status": "files_incomplete"`, `"error_code": "ERR_FILES_INCOMPLETE"`, `"missing_files": ["wannier90_hr.dat"]`。
8. **合成 DeepH v1（含 `position_matrix.h5`）**：`validate` 退出码 `0`，`build` 退出码 `0`（`position_operator_quality="exact"`），`check` 退出码 `0`。

---

## 3. 工作区交付物清单

- **蓝图文档（`docs/`）**：
  - `docs/README.md`
  - `docs/01_current_diagnosis.md`
  - `docs/02_evaluation_and_solver_redesign.md`
  - `docs/03_software_architecture_and_deeph.md`
  - `docs/04_verification_checklist.md`
- **Python 软件原型（`autowannier_prototype/`）**：
  - `autowannier_prototype/pyproject.toml`、`autowannier_prototype/README.md`
  - `autowannier_prototype/aw_next/`（`ir.py`, `config.py`, `cli.py`, `pipeline.py`, `search.py`, `metrics.py`, `adapters/deeph.py`, `backends/eigensolver.py`, `wannier/{kmesh,init,spread,optimize,export}.py`）
  - `autowannier_prototype/tests/`（`fixtures.py`, `test_adapters_and_backends.py`, `test_cli_and_pipeline.py`, `test_wannier_numerical.py`）
- **独立验证报告**：
  - `/Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/VERIFICATION_REPORT.md`
- **参考仓库（只读未修改）**：
  - `/Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/AutoWannier-research`（`dev-lws` @ `a681d6a`）
