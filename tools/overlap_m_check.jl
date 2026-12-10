# Usage: julia --project=. tools/overlap_m_check.jl <deeph_v1_dir_with_position_matrix> [mesh]
# 1) Determine the position_matrix.h5 convention; 2) compare max singular value of M(k,b)
# for the midpoint approximation vs. the first-order position-matrix correction.
const AW_ROOT = get(ENV, "AW_ROOT", normpath(joinpath(@__DIR__, "..")))
include(joinpath(AW_ROOT, "workflow", "fewband.jl"))
using LinearAlgebra, SparseArrays, Printf

pre = ARGS[1]; n_mesh = parse(Int, get(ARGS, 2, "6"))
d = solver_inputs(pre)
isnothing(d.R_pos) && error("no position_matrix.h5")
lat = 2π * inv(d.B)'                     # columns = lattice vectors (Angstrom)
tau = d.pos                              # 3 x n orbital centres
S0 = Matrix(d.S[[0, 0, 0]])
X0 = [Matrix(d.R_pos[a][[0, 0, 0]]) for a in 1:3]
println("diag X(0) - tau  (abs-r convention => ~0): ", maximum(maximum(abs.(real(diag(X0[a])) .- tau[a, :])) for a in 1:3))
println("max |diag X(0)| (rel-r convention => ~0): ", maximum(maximum(abs.(diag(X0[a]))) for a in 1:3))
# X(R) = <mu 0| r |nu R>  =>  X(R) - X(-R)^dagger = R S(R)
errA = 0.0; errB = 0.0; nrm = 0.0
for (R, SR) in d.S
    haskey(d.R_pos[1], -R) || continue
    Rc = lat * R
    for a in 1:3
        Xr = Matrix(d.R_pos[a][R]); Xm = Matrix(d.R_pos[a][-R])
        global errA = max(errA, maximum(abs.(Xr - Xm' - Rc[a] * Matrix(SR))))
        global errB = max(errB, maximum(abs.(Xr - Xm' + Rc[a] * Matrix(SR))))
        global nrm = max(nrm, maximum(abs.(Xr)))
    end
end
@printf("X(R)-X(-R)'-R S(R): %.3e   X(R)-X(-R)'+R S(R): %.3e   (max|X| %.2f)\n", errA, errB, nrm)

# D_a(R) = X_a(R) - (tau_mu + tau_nu + R)_a / 2 * S(R)
D = [Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}() for _ in 1:3]
for (R, SR) in d.S
    Rc = lat * R
    for a in 1:3
        Xr = get(d.R_pos[a], R, spzeros(ComplexF64, d.n, d.n))
        Ta = Diagonal(tau[a, :])
        D[a][R] = sparse(Xr - 0.5 * (Ta * SR + SR * Ta) - 0.5 * Rc[a] * SR)
    end
end
mesh = [n_mesh, n_mesh, n_mesh]
ks = kmesh.constructmeshkpts(mesh)
bloch(blocks, k) = sum(cis(2π * dot(k, R)) * Matrix(v) for (R, v) in blocks)
C = Matrix{ComplexF64}[]; E = Vector{Float64}[]
for k in eachcol(ks)
    Hk = Hermitian(0.5 * (bloch(d.H, k) + bloch(d.H, k)')); Sk = Hermitian(0.5 * (bloch(d.S, k) + bloch(d.S, k)'))
    F = eigen(Hk, Sk); push!(C, F.vectors); push!(E, F.values)
end
b_vecs, _ = kmesh.get_w_b(mesh, d.B, "non_orthogonal")
ef = something(d.fermi_energy_eV, 0.0)
function kernel(ik, b, first_order)
    delta = d.B \ b
    mid = ks[:, ik] .+ delta ./ 2
    P = Diagonal(cis.(-(tau' * b) ./ 2))
    Smid = bloch(d.S, mid); Smid = 0.5 * (Smid + Smid')
    K = Smid
    if first_order
        Dm = sum(b[a] * bloch(D[a], mid) for a in 1:3); Dm = 0.5 * (Dm + Dm')
        K = Smid - SIGN[] * im * Dm
    end
    return P * K * P
end
SIGN = Ref(1.0)
for (label, fo, sg) in (("midpoint", false, 1.0), ("first-order", true, 1.0), ("first-flip", true, -1.0))
    SIGN[] = sg
    sv_all = 0.0; sv_win = 0.0
    for ik in 1:size(ks, 2), b in b_vecs
        kt = ks[:, ik] .+ d.B \ b
        jk = findfirst(j -> norm(mod.(kt .- ks[:, j] .+ 0.5, 1.0) .- 0.5) < 1e-8, 1:size(ks, 2))
        M = C[ik]' * kernel(ik, b, fo) * C[jk]
        sv_all = max(sv_all, opnorm(M))
        wi = findall(e -> abs(e - ef) <= 2.0, E[ik]); wj = findall(e -> abs(e - ef) <= 2.0, E[jk])
        (isempty(wi) || isempty(wj)) || (sv_win = max(sv_win, opnorm(M[wi, wj])))
    end
    @printf("%-12s max sv (all bands) %.4f   (Ef+-2 block) %.4f\n", label, sv_all, sv_win)
end
