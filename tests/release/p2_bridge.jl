@testset "Stage 2: solver backend slot, WannierIO tb readback & Wannier.jl WS/MDRS" begin
    include(joinpath(@__DIR__, "..", "..", "workflow", "solver_backend.jl"))
    include(joinpath(@__DIR__, "..", "..", "workflow", "fewband_lib.jl"))
    using .FewbandLib

    # 1. Unified solver backend resolution
    @test resolve_eigensolver_backend(Dict(), 100) == "dense_interior"
    @test resolve_eigensolver_backend(Dict(), 512) == "dense_interior"
    @test resolve_eigensolver_backend(Dict(), 513) == "sparse_interior"
    @test resolve_eigensolver_backend(Dict("eigensolver_backend" => "dense_interior"), 1000) == "dense_interior"
    @test resolve_eigensolver_backend(Dict("eigensolver_backend" => "sparse_interior"), 100) == "sparse_interior"
    err_msg = try
        withenv("AW_PETSC_SOLVER" => "") do
            resolve_eigensolver_backend(Dict("eigensolver_backend" => "petsc_slepc"), 1000)
        end
        ""
    catch e
        sprint(showerror, e)
    end
    @test occursin("ERR_BACKEND_UNAVAILABLE", err_msg)
    @test FewbandLib.classify_error_code("failed", err_msg) == "ERR_BACKEND_UNAVAILABLE"

    # 2. WannierIO.read_w90_tbdat + Wannier.jl WS & MDRS R-vectors
    using Wannier, WannierIO, LinearAlgebra
    mktempdir() do tmp
        a = 3.0
        lattice = Wannier.Mat3([a 0.0 0.0; 0.0 a 0.0; 0.0 0.0 15.0])
        R_ws = redirect_stdout(devnull) do
            Wannier.get_Rvectors_ws(lattice, [4, 4, 1])
        end
        @test size(R_ws.R, 2) >= 16
        centers = [0.0 1.5; 0.0 1.5; 7.5 7.5]
        R_mdrs = redirect_stdout(devnull) do
            Wannier.get_Rvectors_mdrs(lattice, [4, 4, 1], centers)
        end
        n_mdrs = size(R_mdrs.Rvectors.R, 2)
        @test n_mdrs >= 16
    end
end
