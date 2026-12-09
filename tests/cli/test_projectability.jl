using Test
include("../../workflow/fewband.jl")

@testset "PDWF in a nonorthogonal AO basis" begin
    overlap = [1.0 0.2; 0.2 1.0]
    coeff = inv(cholesky(overlap).U)
    cfg = Dict("pdwf_projector_ids"=>[1], "num_wann"=>1, "pdwf_pmin"=>0.01,
               "pdwf_pmax"=>0.95, "pdwf_froz_max_eV"=>-2.)
    U, audit, frozen, outer, _ = job.pdwf_init([[-1.,1.]], [coeff], [overlap], cfg)
    @test frozen == [[1]]
    @test outer == [[1]]
    @test U[1]' * U[1] ≈ ones(1,1)
    @test audit["kpoints_frozen_capped"] == 0
end

@testset "Full shell with non-diagonal projector overlap" begin
    S = [1.0 .3 .1; .3 1.0 .2; .1 .2 1.0]
    C = inv(cholesky(S).U)
    cfg = Dict{String,Any}("pdwf_projector_ids"=>[1,2], "num_wann"=>2,
                           "pdwf_pmin"=>0.01, "pdwf_pmax"=>0.95,
                           "pdwf_froz_max_eV"=>-10., "pdwf_frozen_window_eV"=>[0.9,1.1])
    _, audit, frozen, _, A = job.pdwf_init([[-1.,0.,1.]], [C], [S], cfg)
    X = (S*C)[1:2,:]
    @test A[1]*A[1]' ≈ X'*(S[1:2,1:2] \ X)
    @test 3 in only(frozen)
    @test audit["kpoints_frozen_capped"] == 1
end
