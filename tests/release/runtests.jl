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

include("../../disentangle.jl")
include("disentangle.jl")
using JSON
include("../../window_search.jl")
include("window_search.jl")
include("pipeline.jl")
include("multistart.jl")

include("erfc_window.jl")
include("gram_roundoff.jl")
include("rectangular_backend.jl")
include("three_dimensional.jl")
include("geometry_errors.jl")
include("window_errors.jl")
include("configuration.jl")

include("soc.jl")

include("spin_double.jl")

include("transport.jl")

include("search_random.jl")

include("eigenpairs.jl")
include("scdm_entanglement.jl")
