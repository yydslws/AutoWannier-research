module AnalyticVelocity

using LinearAlgebra

export eval_delivered_H_and_dH, analytic_group_velocities, ao_analytic_velocities

# Conversion: 1 eV * Angstrom / hbar  (in 1e5 m/s or Angstrom/fs; keep eV*Angstrom unless divided by hbar)
const HBAR_EV_FS = 0.6582119569  # eV * fs

"""Task 151: Exact analytic derivative ∂_j w_a(k) of the shifted-mesh weight
`w_a(k) = 2 α_a s_a [1 - β(s_b + s_c)/2]` with `s_a = sin^2(π L_a k_a)`,
`∂_{k_a} s_a = π L_a sin(2π L_a k_a)` (fractional coordinates)."""
@inline function _axis_weight_and_grad(
    ax::Int,
    k::AbstractVector{<:Real},
    axis_L::AbstractDict{Int,Int},
    alphas::NTuple{3,Float64},
    beta::Float64,
)
    L1 = get(axis_L, 1, 0); L2 = get(axis_L, 2, 0); L3 = get(axis_L, 3, 0)
    s1 = L1 == 0 ? 0.0 : sin(Float64(pi) * L1 * k[1])^2
    s2 = L2 == 0 ? 0.0 : sin(Float64(pi) * L2 * k[2])^2
    s3 = L3 == 0 ? 0.0 : sin(Float64(pi) * L3 * k[3])^2
    ds1 = L1 == 0 ? 0.0 : Float64(pi) * L1 * sin(2.0 * Float64(pi) * L1 * k[1])
    ds2 = L2 == 0 ? 0.0 : Float64(pi) * L2 * sin(2.0 * Float64(pi) * L2 * k[2])
    ds3 = L3 == 0 ? 0.0 : Float64(pi) * L3 * sin(2.0 * Float64(pi) * L3 * k[3])
    s = (s1, s2, s3); ds = (ds1, ds2, ds3)
    sa = s[ax]
    aa = alphas[ax]
    if beta == 0.0
        w = 2.0 * aa * sa
        dw = (ax == 1 ? 2.0 * aa * ds1 : 0.0,
              ax == 2 ? 2.0 * aa * ds2 : 0.0,
              ax == 3 ? 2.0 * aa * ds3 : 0.0)
        return w, dw
    end
    b = ax == 1 ? 2 : 1
    c = ax == 3 ? 2 : 3
    sb = s[b]; sc = s[c]
    w = 2.0 * aa * sa * (1.0 - 0.5 * beta * (sb + sc))
    g1 = 0.0; g2 = 0.0; g3 = 0.0
    # ∂_a w_a = 2 α_a (∂_a s_a) [1 - β(s_b + s_c)/2]
    ga = 2.0 * aa * ds[ax] * (1.0 - 0.5 * beta * (sb + sc))
    # ∂_b w_a = -α_a β s_a (∂_b s_b),  ∂_c w_a = -α_a β s_a (∂_c s_c)
    gb = -aa * beta * sa * ds[b]
    gc = -aa * beta * sa * ds[c]
    g = MVector3(0.0, 0.0, 0.0)
    g[ax] = ga; g[b] = gb; g[c] = gc
    return w, (g[1], g[2], g[3])
end

mutable struct MVector3
    x::Float64; y::Float64; z::Float64
end
@inline Base.getindex(v::MVector3, i::Int) = i == 1 ? v.x : (i == 2 ? v.y : v.z)
@inline function Base.setindex!(v::MVector3, val::Float64, i::Int)
    if i == 1; v.x = val; elseif i == 2; v.y = val; else; v.z = val; end
end

"""Task 151: Evaluate delivered Hermitian `H(k)` and exact analytic fractional derivatives
`∂_{k_1} H(k), ∂_{k_2} H(k), ∂_{k_3} H(k)` directly from the delivered operator (`:factored` or `:hr`),
retaining BOTH product-rule terms `∂_j H = ∂_j H_0 + Σ_a [(∂_j w_a) F_a + w_a ∂_j F_a]`.
If `A_lat` (3×3 matrix with direct lattice vectors as columns, in Å, so `k_cart = B k_frac` with
`B = 2π (A_lat^{-1})^T`, hence `∂_{k_cart} H = (A_lat / 2π) ∂_{k_frac} H`) is supplied, also returns
Cartesian derivatives `dH_cart` (in eV·Å)."""
function eval_delivered_H_and_dH(
    deliv,
    ks::AbstractVector{<:AbstractVector{<:Real}};
    A_lat::Union{Nothing,AbstractMatrix{<:Real}}=nothing,
)
    nk = length(ks); nw = deliv.nw
    Hs = Vector{Matrix{ComplexF64}}(undef, nk)
    dH_frac = Vector{NTuple{3,Matrix{ComplexF64}}}(undef, nk)
    twopi = 2.0 * Float64(pi)
    K = reduce(hcat, [Float64.(k) for k in ks]) # 3 × nk

    if deliv.mode == :factored
        op = deliv.op; nR = op.nR; R = op.R_mat # nR × 3
        RK = R * K
        ph = cis.(twopi .* RK)
        dph = ntuple(j -> (im * twopi) .* (R[:, j] .* ph), 3)
        H0_k = op.H0_flat * ph
        dH0_k = ntuple(j -> op.H0_flat * dph[j], 3)
        has_ridx = hasproperty(op, :F_ridx)
        F_k = Dict{Int,Matrix{ComplexF64}}()
        dF_k = Dict{Int,NTuple{3,Matrix{ComplexF64}}}()
        for (ax, Fa) in op.F_axes
            ridx = has_ridx ? op.F_ridx[ax] : collect(1:nR)
            if isempty(ridx)
                F_k[ax] = zeros(ComplexF64, nw * nw, nk)
                dF_k[ax] = ntuple(_ -> zeros(ComplexF64, nw * nw, nk), 3)
            elseif length(ridx) == nR
                F_k[ax] = Fa * ph
                dF_k[ax] = ntuple(j -> Fa * dph[j], 3)
            else
                F_k[ax] = Fa * ph[ridx, :]
                dF_k[ax] = ntuple(j -> Fa * dph[j][ridx, :], 3)
            end
        end
        for ik in 1:nk
            Hvec = copy(@view(H0_k[:, ik]))
            dvecs = ntuple(j -> copy(@view(dH0_k[j][:, ik])), 3)
            k = @view(K[:, ik])
            for (ax, Fka) in F_k
                deliv.alphas[ax] == 0.0 && continue
                w, dw = _axis_weight_and_grad(ax, k, op.axis_L, deliv.alphas, deliv.beta)
                Fv = @view(Fka[:, ik])
                w != 0.0 && LinearAlgebra.axpy!(w, Fv, Hvec)
                for j in 1:3
                    dw[j] != 0.0 && LinearAlgebra.axpy!(dw[j], Fv, dvecs[j])
                    w != 0.0 && LinearAlgebra.axpy!(w, @view(dF_k[ax][j][:, ik]), dvecs[j])
                end
            end
            Hm = Matrix{ComplexF64}(reshape(Hvec, nw, nw)); Hm .= 0.5 .* (Hm .+ Hm')
            Hs[ik] = Hm
            dH_frac[ik] = ntuple(j -> begin
                dm = Matrix{ComplexF64}(reshape(dvecs[j], nw, nw))
                0.5 .* (dm .+ dm')
            end, 3)
        end
    else
        hr = deliv.hr; R = hr.R_mat
        RK = R * K
        ph = cis.(twopi .* RK)
        dph = ntuple(j -> (im * twopi) .* (R[:, j] .* ph), 3)
        H0_k = hr.H0_flat * ph
        dH0_k = ntuple(j -> hr.H0_flat * dph[j], 3)
        for ik in 1:nk
            Hm = Matrix{ComplexF64}(reshape(@view(H0_k[:, ik]), nw, nw)); Hm .= 0.5 .* (Hm .+ Hm')
            Hs[ik] = Hm
            dH_frac[ik] = ntuple(j -> begin
                dm = Matrix{ComplexF64}(reshape(@view(dH0_k[j][:, ik]), nw, nw))
                0.5 .* (dm .+ dm')
            end, 3)
        end
    end

    dH_cart = if isnothing(A_lat)
        nothing
    else
        M = Matrix{Float64}(A_lat) ./ twopi # ∂_{k_cart, α} = Σ_j (A_lat[α, j] / 2π) ∂_{k_frac, j}
        [ntuple(α -> M[α, 1] .* dH_frac[ik][1] .+ M[α, 2] .* dH_frac[ik][2] .+ M[α, 3] .* dH_frac[ik][3], 3)
         for ik in 1:nk]
    end
    return (; Hs, dH_frac, dH_cart)
end

"""Task 151: Compute analytic group velocities `v_α = (1/ħ) ∂_{k_α} E_n(k)` (in eV·Å if `divide_hbar=false`,
else Å/fs) from Hermitian `H` and derivative matrices `dH = (dH_1, dH_2, dH_3)`.
Non-degenerate states use Hellmann-Feynman expectation values; degenerate clusters (`|E_i - E_j| < deg_tol`)
diagonalize the projected cluster velocity matrix `U_c' dH_α U_c` along each axis α."""
function analytic_group_velocities(
    H::AbstractMatrix{ComplexF64},
    dH::NTuple{3,<:AbstractMatrix{ComplexF64}};
    deg_tol::Float64=1e-4,
    divide_hbar::Bool=false,
)
    F = eigen(Hermitian(0.5 .* (H .+ H')))
    evals = Float64.(F.values); U = F.vectors
    nw = length(evals)
    scale = divide_hbar ? (1.0 / HBAR_EV_FS) : 1.0
    vel = Matrix{Float64}(undef, nw, 3)
    # Partition into degenerate clusters
    i = 1
    while i <= nw
        j = i
        while j < nw && (evals[j + 1] - evals[j]) < deg_tol
            j += 1
        end
        if i == j
            u = @view(U[:, i])
            for α in 1:3
                vel[i, α] = scale * real(dot(u, dH[α] * u))
            end
        else
            Uc = @view(U[:, i:j])
            for α in 1:3
                M = Uc' * (dH[α] * Uc)
                vel[i:j, α] .= scale .* eigvals(Hermitian(0.5 .* (M .+ M')))
            end
        end
        i = j + 1
    end
    return (; evals, vel, evecs=U)
end

"""Task 151: Non-orthogonal AO generalized Hellmann-Feynman velocities using `∂H - E ∂S`
for eigenpairs `(evals, C)` satisfying `H C = S C diag(evals)` and `C' S C = I`."""
function ao_analytic_velocities(
    evals::AbstractVector{<:Real},
    C::AbstractMatrix{ComplexF64},
    dH::NTuple{3,<:AbstractMatrix{ComplexF64}},
    dS::NTuple{3,<:AbstractMatrix{ComplexF64}};
    deg_tol::Float64=1e-4,
    divide_hbar::Bool=false,
)
    nb = length(evals)
    scale = divide_hbar ? (1.0 / HBAR_EV_FS) : 1.0
    vel = Matrix{Float64}(undef, nb, 3)
    i = 1
    while i <= nb
        j = i
        while j < nb && (evals[j + 1] - evals[j]) < deg_tol
            j += 1
        end
        ec = 0.5 * (Float64(evals[i]) + Float64(evals[j]))
        if i == j
            c = @view(C[:, i])
            for α in 1:3
                vel[i, α] = scale * real(dot(c, (dH[α] - ec * dS[α]) * c))
            end
        else
            Cc = @view(C[:, i:j])
            for α in 1:3
                M = Cc' * ((dH[α] - ec * dS[α]) * Cc)
                vel[i:j, α] .= scale .* eigvals(Hermitian(0.5 .* (M .+ M')))
            end
        end
        i = j + 1
    end
    return (; evals=Float64.(evals), vel)
end

end # module AnalyticVelocity
