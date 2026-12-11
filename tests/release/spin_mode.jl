using Test, SparseArrays, LinearAlgebra
include("../../workflow/spin_mode.jl")

function toy(; coupling=0.0)
    counts = [4, 2]                      # atom 1: 2 orbitals x 2 spins, atom 2: 1 x 2
    n = sum(counts)
    up, dn = spin_indices(counts)
    H0 = zeros(ComplexF64, n, n)
    H0[up, up] = Diagonal([1.0, 2.0, 3.0]); H0[dn, dn] = Diagonal([1.5, 2.5, 3.5])
    H0[up[1], dn[2]] = coupling; H0[dn[2], up[1]] = conj(coupling)
    S0 = Matrix{ComplexF64}(I, n, n)
    (; spinful=true, counts, n, H=Dict([0,0,0]=>sparse(H0)), S=Dict([0,0,0]=>sparse(S0)),
       pos=reduce(hcat, [[i, 0.0, 0.0] for i in 1:n]), fermi_energy_eV=0.0)
end

@testset "spin mode" begin
    @test spin_indices([4, 2]) == ([1, 2, 5], [3, 4, 6])
    @test_throws ErrorException spin_indices([3])
    @test detect_spin_mode((; spinful=false))[1] == "spinless"
    @test detect_spin_mode(toy())[1] == "collinear"
    mode, c = detect_spin_mode(toy(coupling=0.01im))
    # up/dn on-site energies differ (exchange splitting), so TRS is broken: noncollinear_magnetic since ade1d54
    @test mode == "noncollinear_magnetic" && c ≈ 0.01
    d = channel_inputs(toy(), "dn")
    @test !d.spinful && d.n == 3 && d.counts == [2, 1]
    @test real(diag(Matrix(d.H[[0,0,0]]))) == [1.5, 2.5, 3.5]
    @test d.pos[1, :] == [3.0, 4.0, 6.0]
    @test_throws ErrorException channel_inputs(toy(), "both")
end
