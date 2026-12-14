using Test, Random, LinearAlgebra, SparseArrays, StaticArrays, Wannier, WannierIO

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
include(joinpath(ROOT, "kmesh.jl"))
include(joinpath(ROOT, "spread_functional.jl"))
include(joinpath(ROOT, "maximally_localized.jl"))
include(joinpath(ROOT, "continuous_gauge.jl"))
include(joinpath(ROOT, "workflow", "incremental_wannier.jl"))
include(joinpath(ROOT, "workflow", "chk_export.jl"))
include(joinpath(ROOT, "workflow", "adaptive_kmesh.jl"))

using .continuous_gauge
using .IncrementalWannier
using .ChkExport
using .AdaptiveKMesh

@testset "Wave 1 Next-Gen R&D & Phase C Test Suite" begin
    include(joinpath(@__DIR__, "continuous_gauge.jl"))
    include(joinpath(@__DIR__, "incremental_wannier.jl"))
    include(joinpath(@__DIR__, "chk_export.jl"))
    include(joinpath(@__DIR__, "adaptive_kmesh.jl"))
end
