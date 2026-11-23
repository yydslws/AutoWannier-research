using Test,LinearAlgebra,SparseArrays,Random
const ROOT=normpath(joinpath(@__DIR__,"../.."))
include(joinpath(ROOT,"kmesh.jl"));using .kmesh
include(joinpath(ROOT,"spread_functional.jl"))
include(joinpath(ROOT,"maximally_localized.jl"))
include(joinpath(ROOT,"tests/release/spread_form.jl"))
include(joinpath(ROOT,"tests/release/rectangular_backend.jl"))
include(joinpath(ROOT,"tests/release/scdm_entanglement.jl"))
include(joinpath(ROOT,"tests/release/gram_roundoff.jl"))
