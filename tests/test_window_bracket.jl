using Test, LinearAlgebra, SparseArrays, Random

const REPO_ROOT = dirname(@__DIR__)
include(joinpath(REPO_ROOT, "workflow", "inertia.jl"))
include(joinpath(REPO_ROOT, "workflow", "window_bracket.jl"))

using .WindowBracket

"""Build a real sparse generalized eigenproblem (H, S) with exact eigenvalues `spec`."""
function _make_generalized_problem(spec::Vector{Float64}; seed::Int=20261216)
    rng = MersenneTwister(seed)
    n = length(spec)
    # Construct SPD non-orthogonal overlap S = L * L' and H = L * Diag(spec) * L'
    A = randn(rng, ComplexF64, n, n) * 0.08
    L = Matrix{ComplexF64}(I, n, n) + tril(A, -1)
    S = sparse(Hermitian(L * L'))
    H = sparse(Hermitian(L * Diagonal(spec) * L'))
    return H, S
end

@testset "WindowBracket Sylvester inertia gap-edge certification" begin
    # Spectrum mimicking tMoSe2_3p89: dense valence manifold up to VBM=8.29 eV,
    # 1.03 eV empty band gap, conduction manifold starting at CBM=9.32 eV.
    val_spec = collect(range(7.40, 8.18; length=16))
    flat_val = [8.207, 8.232, 8.244, 8.289]
    cond_spec = collect(range(9.32, 10.10; length=10))
    full_spec = sort(vcat(val_spec, flat_val, cond_spec))
    n_ao = length(full_spec)
    H, S = _make_generalized_problem(full_spec)
    real_inertia = shift -> occupied_below(H, S, shift)

    @testset "1. Upper window edge in empty band gap (tMoSe2_3p89 regression)" begin
        # Partial solve captures 20 valence bands ending at VBM=8.289 < whi=8.34
        e_val = vcat(val_spec, flat_val)
        @test last(e_val) < 8.34
        @test first(e_val) < 8.20
        # Passes both when shift is inside e_val (8.27) and when shift is in-gap (8.40 / 8.80)
        @test brackets_window(e_val, 8.20, 8.34, n_ao, 8.27, real_inertia)
        @test brackets_window(e_val, 8.20, 8.34, n_ao, 8.40, real_inertia)
        @test brackets_window(e_val, 8.20, 8.34, n_ao, 8.80, real_inertia)
        # Window edge extending almost to CBM (9.30 < 9.32) still certifies cleanly
        @test brackets_window(e_val, 8.20, 9.30, n_ao, 8.40, real_inertia)
    end

    @testset "2. Lower window edge in empty band gap (conduction-only window)" begin
        # Partial solve captures conduction bands starting at CBM=9.32 > wlo=9.00
        e_cond = cond_spec
        @test first(e_cond) > 9.00
        @test last(e_cond) > 9.80
        @test brackets_window(e_cond, 9.00, 9.80, n_ao, 9.40, real_inertia)
        @test brackets_window(e_cond, 8.50, 9.80, n_ao, 8.80, real_inertia)
    end

    @testset "3. Both edges inside band gaps (isolated manifold & 1-band/degenerate defect)" begin
        # Isolated 4-band manifold in a gap (wlo=8.19, whi=8.34)
        e_iso = copy(flat_val)
        calls = Ref(0)
        counting_inertia = s -> (calls[] += 1; real_inertia(s))
        @test brackets_window(e_iso, 8.19, 8.34, n_ao, 8.27, counting_inertia)
        # Memoization: wlo, whi, and shared pivot -> exactly 3 inertia calls (not 4)
        @test calls[] == 3

        # Isolated single defect band & 2-fold degenerate defect state in a 1 eV gap
        defect_spec = vcat(collect(range(-2.0, -0.5; length=8)), [0.0], collect(range(0.6, 2.0; length=8)))
        Hd, Sd = _make_generalized_problem(defect_spec; seed=7)
        dinertia = s -> occupied_below(Hd, Sd, s)
        @test brackets_window([0.0], -0.2, 0.2, length(defect_spec), 0.0, dinertia)

        deg_spec = vcat(collect(range(-2.0, -0.5; length=8)), [0.0, 0.0], collect(range(0.6, 2.0; length=8)))
        Hg, Sg = _make_generalized_problem(deg_spec; seed=8)
        ginertia = s -> occupied_below(Hg, Sg, s)
        @test brackets_window([0.0, 0.0], -0.2, 0.2, length(deg_spec), 0.0, ginertia)
        # Missing one state from the degenerate pair MUST fail!
        @test !brackets_window([0.0], -0.2, 0.2, length(deg_spec), 0.0, ginertia)
    end

    @testset "4. Negative cases: genuinely unbracketed bands MUST fail" begin
        # Missing the top flat band 8.289 inside [8.20, 8.34]
        e_miss_hi = vcat(val_spec, flat_val[1:3])
        @test !brackets_window(e_miss_hi, 8.20, 8.34, n_ao, 8.22, real_inertia)

        # Window extends past CBM=9.32 to 9.40 while only valence bands were solved
        e_val = vcat(val_spec, flat_val)
        @test !brackets_window(e_val, 8.20, 9.40, n_ao, 8.40, real_inertia)

        # Missing a lower band inside [8.20, 8.34]
        e_miss_lo = flat_val[2:4]
        @test !brackets_window(e_miss_lo, 8.20, 8.34, n_ao, 8.25, real_inertia)

        # Spectrum-boundary trap: N(wlo)=0 / N(whi)=n_ao MUST NOT short-circuit when bands are missed!
        @test !brackets_window(cond_spec, 7.0, 9.80, n_ao, 9.40, real_inertia)
        @test !brackets_window(val_spec, 7.50, 11.0, n_ao, 7.80, real_inertia)
    end

    @testset "5. Fast paths perform zero inertia calls" begin
        calls = Ref(0)
        counting_inertia = s -> (calls[] += 1; real_inertia(s))
        # Literally bracketed on both sides
        @test brackets_window(full_spec[5:25], 7.80, 9.40, n_ao, 8.50, counting_inertia)
        @test calls[] == 0
        # Full spectrum solved
        @test brackets_window(full_spec, 0.0, 20.0, n_ao, 8.50, counting_inertia)
        @test calls[] == 0
    end
end
