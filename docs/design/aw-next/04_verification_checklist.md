# 04. 逐项对照检查清单与可执行验证方案

本清单将 `ORIGINAL_REQUEST.md` 的三项核心需求（**R1** 项目剖析与软件化改进、**R2** `deeph` 生态支持、**R3** 本地回退与只读保护）以及在 `AutoWannier-research`（`dev-lws` @ `a681d6a`）中实证发现的每一类缺陷，逐项映射到：
1. **目标设计章节**（`docs/01`–`03`）；
2. **实现落点**（Stage 2 原型 `autowannier_prototype/aw_next/` vs 后续 Julia/HPC 迁移目标）；
3. **可执行验证命令与通过判据**（可在当前 Apple Silicon macOS 环境无 MKL/无 `w003` 独立运行，退出码为 `0`）。

---

## 1. 需求与缺陷逐项追踪对照表

| 编号 | 需求/已诊断缺陷（原始代码索引） | 目标设计章节 | 实现落点（原型 vs 未来迁移） | 可执行验证命令与通过判据 |
|---|---|---|---|---|
| **CHK-R1-01** | **双入口分裂与解包漂移**：`./autowannier` vs `autowannier.py`；`sparse_calc_scdm_frozen_band.jl:39` 与 `deeph_v1.jl:105-106` 返回值不匹配；`./autowannier:34-35` 无 Julia 时错误返回 `127` 而非 `2` | `docs/01 §1.1`、`docs/03 §1, §4` | **原型已落地**：`aw_next/cli.py`, `aw_next/pipeline.py` 统一唯一入口 `python3 -m aw_next` | `.venv/bin/python -m pytest -v tests -k cli`；非法参数返回退出码 `2`，不依赖外部 Julia |
| **CHK-R1-02** | **八阶段硬编码瀑布级联与脆弱开关**：`workflow/fewband.jl:1655-2217`（PDWF-first、`sparse_frozen` L1418、`is_soc_trs` L1505、`pd_strong` L1820、`skip_bad_primary` L1824、`propose_rules_action` `agent_tuner.py:172`） | `docs/01 §2.1–2.3`、`docs/02 §2.2` | **原型已落地**：`aw_next/search.py`（`CandidateGenerator` + `SuccessiveHalvingScheduler` + `search_log.jsonl`） | `.venv/bin/python -m pytest -v tests -k search`；验证多保真度逐次减半剪枝日志完整、不跳过有效候选路径 |
| **CHK-R1-03** | **唯能带三指标盲区 & 指标/门控分离**：`judge_quality`（`fewband_lib.jl:602-614`）与 `choose_candidate`（L591-596）忽略展宽、衰减与轨道特征；`feat/six-metrics-1212` 未合入 | `docs/01 §3.1`、`docs/02 §1.1–1.2` | **原型已落地**：`aw_next/metrics.py` 输出五维指标（`raw_rmse`, `eta2_meV`, `weighted_rmse`, `spread_mean`/`spread_max`, `edge_to_origin_ratio`, 轨道特征投影误差, `hr_roundtrip_max_diff_eV`） | `.venv/bin/python -m pytest -v tests -k metrics`；验证选优与输出包含全部五维字段且 Selection/Holdout 严格隔离 |
| **CHK-R1-04** | **匈牙利匹配无上限与边界特判**：`workflow/fewband_score.py:45, 84-91` 无距离阈值允许跨 eV 错配 | `docs/02 §1.1–1.2` | **原型已落地**：`aw_next/metrics.py` 两阶段受限匹配 `max_match_delta_meV` + `match_sensitivity` | `.venv/bin/python -m pytest -v tests -k match`；验证受限匹配先最大化合法对数再最小化平方误差 |
| **CHK-R1-05** | **位置算符质量未纳入下游适用性门控**：`write_tb`（`fewband.jl:94-104, 1203`）缺少位置矩阵退化仍返回 `passed`；`tools/physics_check.py` 永退 `0` | `docs/02 §1.2 (维度4-5)` | **原型已落地**：`aw_next/pipeline.py` 与 `aw_next/metrics.py` 记录 `position_operator_quality`（`"exact"` / `"finite_diff_fallback"`），`run_physics_check`（`n_mc = 2000`）随 `check` 返回 `0`（`build` 缺 `REQUIRED_FILES` 时返回 `4`）；**未来迁移（完整生产目标）**：细化 `exact_ao_position_matrix` / `finite_difference_approx_only` 命名、输出 `applicability_scope`、升级 `4000` MC 点与结构化 `pass`/`warn`/`fail` 物理门控阈值 | `.venv/bin/python -m pytest -v tests -k "position or check"`；验证无 `position_matrix.h5` 时标记 `"finite_diff_fallback"`（有则 `"exact"`），`check` 正常写出 `physics_check.json` 并返回 `0` |
| **CHK-R1-06** | **MKL Pardiso 硬锁定（Apple Silicon / ARM 失败）**：`workflow/inertia.jl:25`、`jobs/near_fermi.jl:34` 无便携回退 | `docs/01 §3.2`、`docs/02 §2.1` | **原型已落地**：`aw_next/backends/eigensolver.py`（`DenseScipyBackend` 用 `eigvalsh`/`ldl` 计算精确惯性；`SparseShiftInvertBackend` 用 `splu`+`eigsh` 自适应包络，无界 `count:N` 抛 `ERR_INERTIA_UNAVAILABLE`） | `.venv/bin/python -m pytest -v tests -k backend`；Apple Silicon 无 MKL 下全通过，且大体系 `count:N` 明确返回能力错 |
| **CHK-R1-07** | **外部 PETSc/SLEPc 协议支持与长程 Worker 演进**：`workflow/petsc_slepc_solver.py` 逐点进程开销 | `docs/02 §2.1`、`docs/03 §1` | **原型协议已落地**：`ExternalSubprocessBackend` 对接 JSON/HDF5/NPZ 协议；**未来迁移**：常驻 MPI Worker 池 | `.venv/bin/python -m pytest -v tests -k external_subprocess`；Mock/子进程协议测试输入输出张量与残差检验通过 |
| **CHK-R1-08** | **非正交重叠病态与连续初始化/Stiefel 梯度**：`fewband.jl:1190`（$\sigma_{\max} \gg 1$）、`scdm_entanglement.jl:176`（秩亏）、`continuous_gauge.jl` | `docs/01 §3.2`、`docs/02 §2.3` | **原型已落地**：`aw_next/wannier/`（Cauchy-Schwarz SVD 压缩、SCDM 秩亏 SVD 完备、PDWF 完整壳层、Stiefel CG/L-BFGS）；**未来迁移**：接入 Julia `FastPowerStiefel` & QO 初始化 | `.venv/bin/python -m pytest -v tests -k wannier`；验证 FD 梯度误差 $< 10^{-5}$、冻结子空间误差 $\|(I-UU^\dagger)F\|_F \le 10^{-8}$、$\Omega_{\text{final}} < \Omega_{\text{init}}$、`hr.dat` 往返差 $< 10^{-8}$ eV |
| **CHK-R1-09** | **非磁 SOC Kramers 辛流形与 $H_W(\mathbf{R})$ 尾部正则**：`maximally_localized.jl:108`、`fewband.jl:1505` 禁用恢复；`agy/tail-objective` FD 梯度差 `1.18e-6` | `docs/02 §2.3` | **原型部分落地**：`spinless`/`collinear`/`noncollinear` 输入 + TRIM/离网格 TRS 审计；**未来迁移**：`FastTRSSymplecticPowerManifold` 与梯度修正后的实空间尾部正则 | `.venv/bin/python -m pytest -v tests -k trs`；验证非磁 SOC 输入可正常解析并输出 `kramers_trim_max_splitting_meV` 与离网格 $\mathbf{k}\leftrightarrow -\mathbf{k}$ 偏差 |
| **CHK-R1-10** | **CLI 五态退出码与结构化报告契约**：`workflow/fewband_lib.jl:9-15, 703-735` | `docs/03 §4` | **原型已落地**：`aw_next/pipeline.py` 实现退出码 `0/1/2/3/4`、全部 `REQUIRED_FILES` 及 `report.json` + `report.md` | 端到端冒烟命令验证 `0` (`passed`), `1` (`failed`), `2` (`usage`), `3` (`quality_failed`), `4` (`files_incomplete`) |
| **CHK-R2-01** | **DeepH v0 原生加载（含复合 `{'r','i'}` 复数类型）**：`workflow/solver_inputs.jl:4-21`、`tools/evaluation.py:10` | `docs/03 §2.2` | **原型已落地**：`aw_next/adapters/deeph.py` 加载真实 HDF5 DeepH v0（含 `{'r','i'}` 复合 dtype 及 spinful `overlaps.h5` 块扩展）与 `.npz`/JSON 回退 | `.venv/bin/python -m pytest -v tests -k deeph_v0`；在真实 `.h5` 与 `.npz` fixture 上通过 |
| **CHK-R2-02** | **DeepH v1 / DeepH-pack 加载与 spinful 重叠变体 + `position_matrix.h5`**：`workflow/deeph_v1.jl:1-107` | `docs/03 §2.2` | **原型已落地**：`aw_next/adapters/deeph.py` 解析 CSR 分块，兼容预倍增/未倍增 spinful `overlap.h5` 与 `(N,3)`/`(3,N)` `position_matrix.h5` | `.venv/bin/python -m pytest -v tests -k deeph_v1`；覆盖 spinless、spinful 未倍增、spinful 预倍增与含 `position_matrix.h5` 真实 `.h5` 测试 |
| **CHK-R2-03** | **`split_hkb` 分片检测与流式合并规划**：`workflow/deeph_v1.jl:96-97` | `docs/03 §2.2` | **原型已落地**：检测 `hamiltonian*_part*.h5` 并返回结构化 `ERR_INPUT_FORMAT` 错误与合并指引；**未来迁移**：流式按 $\mathbf{R}$ 合并 | `.venv/bin/python -m pytest -v tests -k split_hkb`；验证触发 `ERR_INPUT_FORMAT` 与退出码 `1` |
| **CHK-R2-04** | **`DeepH-dock` (`--from-dft`) 与跨 DFT 轨道序映射**：`workflow/dock_bridge.jl:1-41`、`tools/exact_overlaps.py:93-102` | `docs/03 §2.2` | **原型已落地**：`--from-dft` 协议桥接（支持 `AW_DOCK`/`PATH` 覆盖，去除个人路径硬编码）；**未来迁移**：完整 `OrbitalOrderMapper` 注册表 | `.venv/bin/python -m pytest -v tests -k dock`；Mock `dock` 子进程命令参数与 symlink 升级路径验证通过 |
| **CHK-R2-05** | **输入物理校验（厄米/正定/维度/自旋）**：`workflow/input_validate.jl`、`workflow/spin_mode.jl` | `docs/03 §2.3` | **原型已落地**：`aw_next/adapters/deeph.py` + `aw_next validate` 命令 | `.venv/bin/python -m pytest -v tests -k validate`；验证 `ERR_NON_HERMITIAN`、`ERR_S_NOT_PD`、跨层 2D slab 维度检测与 4 种自旋模式分类 |
| **CHK-R3-01** | **参考仓库只读保护与独立工作区产物隔离**：R3 `w003` 不可达回退规则 | `docs/README.md` | 蓝图位于 `docs/`，原型位于 `autowannier_prototype/`，`AutoWannier-research/` 零改动 | `git -C AutoWannier-research status --porcelain` 输出为空；`python3 AutoWannier-research/tools/check_repository.py` 退出码 `0` |

---

## 2. 标准可执行验证命令集

### 2.1 参考仓库只读与基线校验（Gate 1）
```sh
# 1. 验证 AutoWannier-research 工作树完全干净（只读未改动）
git -C /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/AutoWannier-research status --porcelain

# 2. 验证原仓库文档链接与目录规范基线检查（无需 Julia/MKL，应返回 exit 0）
python3 /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/AutoWannier-research/tools/check_repository.py
```

### 2.2 原型自动化测试套件（Gate 3a）
```sh
# 运行全部单元、数值精度、HDF5 DeepH v0/v1、后端能力与 CLI 契约测试（应 100% 通过，exit 0）
/Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python \
  -m pytest -v /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/tests
```

### 2.3 端到端 CLI 契约冒烟测试（Gate 3b）
在独立临时目录中执行完整 CLI 闭环（以 `autowannier_prototype/.venv/bin/python -m aw_next` 运行）：
1. **`validate`**：对 DeepH v0/v1 样例运行 `validate <dir> --out validate.json`，核实退出码 `0` 及维度、自旋、$S(\Gamma)$ 正定性字段。
2. **`build`（通过用例，退出码 `0`）**：对孤立/纠缠样例运行 `build <dir> -o <out_ok> --target auto --tolerance-meV 50`，核实生成全部 `REQUIRED_FILES`（`wannier90_hr.dat`, `wannier90_tb.dat`, `wannier90_centres.xyz`, `reference.json`, `metrics.json`）及 `report.json`, `report.md`, `search_log.jsonl`，且 `status == "passed"`、`exit_code == 0`。
3. **`build`（质量未达标，退出码 `3`）**：设置严格容差 `--tolerance-meV 1e-6`，核实模型文件仍完整输出，`report.json` 中 `status == "quality_failed"`、`error_code == "ERR_QUALITY_FAILED"`、退出码 `3`。
4. **`build`（用法错误，退出码 `2`）与 `build`（输入失败，退出码 `1`）**：缺少必需参数返回 `2`；输入非厄米 / 非正定 $S(\Gamma)$ / `split_hkb` 分片目录返回 `1` 且 `report.json` 记录对应错误码。
5. **`check`（下游物理检查，退出码 `0`）**：对 `<out_ok>` 运行 `check <out_ok> --out physics_check.json`，核实输出能隙/有效质量/DOS/Drude/衰减与位置算符适用域声明。
