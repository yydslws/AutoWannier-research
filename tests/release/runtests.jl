using Test,LinearAlgebra,SparseArrays,Random
include("../../kmesh.jl")
using .kmesh
Random.seed!(20261108)
include("phase.jl")
include("midpoint.jl")
include("../../spread_functional.jl")
include("gradient.jl")
include("spread_form.jl")
include("../../scdm2hoptb/ft_transform.jl")
include("nyquist.jl")
include("orthogonal.jl")
include("../../selection_rules.jl")
include("selection.jl")
using HDF5

using JSON
include("../../maximally_localized.jl")
include("multistart.jl")

include("erfc_window.jl")
include("gram_roundoff.jl")
include("rectangular_backend.jl")
include("three_dimensional.jl")
include("geometry_errors.jl")
include("configuration.jl")


include("../../spinor_rules.jl")
include("spin_double.jl")

include("transport.jl")


include("eigenpairs.jl")
import Optim
include("../../subspace_opt.jl")
using .subspace_opt
include("scdm_entanglement.jl")
include("subspace_opt.jl")
include("../../continuous_gauge.jl")
using .continuous_gauge
include("continuous_gauge.jl")
include("kmesh_3d_connectivity.jl")

using DelimitedFiles
include("soc_scdm.jl")

include("fewband_status.jl")
include("deterministic_budget.jl")
include("eigen_cache.jl")

include("spin_mode.jl")
include("input_validate.jl")
include("p2_bridge.jl")
include("p3_generality.jl")
include(joinpath(@__DIR__, "block_krylov.jl"))
include(joinpath(@__DIR__, "p3_cli_pos_soc.jl"))
include(joinpath(@__DIR__, "exact_overlap.jl"))
include(joinpath(@__DIR__, "solver_phase_a2.jl"))
include(joinpath(@__DIR__, "perf_wave1.jl"))

# Wave 1 & Wave 2 release tests
isdefined(Main, :IncrementalWannier) || include(joinpath(@__DIR__, "..", "..", "workflow", "incremental_wannier.jl"))
isdefined(Main, :ChkExport) || include(joinpath(@__DIR__, "..", "..", "workflow", "chk_export.jl"))
isdefined(Main, :AdaptiveKMesh) || include(joinpath(@__DIR__, "..", "..", "workflow", "adaptive_kmesh.jl"))
include(joinpath(@__DIR__, "incremental_wannier.jl"))
include(joinpath(@__DIR__, "chk_export.jl"))
include(joinpath(@__DIR__, "adaptive_kmesh.jl"))
module _ReleaseTestPhaseB
    include(joinpath(@__DIR__, "phase_b_connectivity_spin.jl"))
end
module _ReleaseTestArchWave2
    include(joinpath(@__DIR__, "arch_wave2.jl"))
end
include(joinpath(@__DIR__, "unfold_defect.jl"))

isdefined(Main, :ConfigDerivatives) || include(joinpath(@__DIR__, "..", "..", "workflow", "config_derivatives.jl"))
include(joinpath(@__DIR__, "config_derivatives.jl"))
include(joinpath(@__DIR__, "s1_perf_parity.jl"))
include(joinpath(@__DIR__, "ops_soc_wave3.jl"))
include(joinpath(@__DIR__, "matrix_free_solver.jl"))
