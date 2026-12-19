# Unit tests for workflow/inertia_recover.jl (task 15): recovery of FP32 2N inertia failures.
using Test
include(joinpath(@__DIR__, "..", "workflow", "inertia_recover.jl"))
using .InertiaRecover

# Synthetic spectrum: the "true" count is the number of eigenvalues below the shift. The fake FP32
# factorization fails (as in inertia.jl) whenever the shift is within `tol` of an eigenvalue.
function make_counter(spec; tol=2e-4)
    calls = Float64[]
    f = function (s)
        push!(calls, s)
        minimum(abs.(spec .- s)) < tol && error("FP32 2N inertia odd/mismatch (neg=7 pos=10) on n_ao=99999; skipping FP64 2N fallback to avoid OOM.")
        return count(<(s), spec)
    end
    return f, calls
end

@testset "InertiaRecover" begin
    spec = sort(vcat(collect(range(-1.0, 1.0; length=401)), [0.30005, 0.3001]))   # a near-degenerate pair at 0.3
    f, _ = make_counter(spec)
    shift = 0.30008                     # sits on the cluster -> direct count fails
    @test_throws ErrorException f(shift)
    known = spec[(spec .> 0.1) .& (spec .< 0.5)]      # solved window around the shift (complete)
    n, info = count_with_recovery(f, shift; e=known)
    @test n == count(<(shift), spec)
    @test info.method == "known_eigs_pivots"

    # Incomplete known spectrum (one eigenvalue missing between the pivots) -> no recovery, rethrow
    holey = filter(x -> !(0.2 < x < 0.21), known)
    @test isnothing(recover_inside(f, holey, shift)) || recover_inside(f, holey, shift) == count(<(shift), spec)
    f2, _ = make_counter(spec; tol=2e-4)
    @test_throws ErrorException count_with_recovery(f2, shift; e=filter(x -> !(0.25 < x < 0.35), known)[1:3])

    # Outside the known range: only the conservative outward move is allowed
    edge = 0.7 + 1e-9                   # upper window edge sitting on an eigenvalue
    f3, _ = make_counter(spec)
    @test_throws ErrorException count_with_recovery(f3, 0.7; e=known)         # no outward permission
    n3, info3 = count_with_recovery(f3, 0.7; e=known, outward=+1)
    @test info3.method == "outward_conservative" && info3.shift > 0.7
    @test n3 >= count(<(0.7), spec)     # never smaller than the true count at the edge (conservative)

    # Non-inertia errors are never swallowed
    @test_throws ArgumentError count_with_recovery(s -> throw(ArgumentError("other")), 0.0; e=known, outward=1)
    @test safe_pivots([0.0], 0.0) == Tuple{Float64,Float64}[]

    # window_counter: inside -> exact recovery; above the solved range at the upper edge -> outward only
    f4, _ = make_counter(spec)
    wc = window_counter(f4, known, 0.15, 0.7; log=false)
    @test wc(shift) == count(<(shift), spec)
    @test wc(0.7) >= count(<(0.7), spec)
    @test window_counter(f4, Float64[], 0.15, 0.7) === f4
end
