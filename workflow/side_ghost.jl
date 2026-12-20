# Task 32: side-assigned complement constraint for Joint spurious levels.
#
# Q (nu x nr) spans the non-frozen directions kept at one k, D = diag(e_unfrz) the AO energies of
# those rows. The extra levels are the eigenvalues lambda_1 <= ... <= lambda_nr of Q'DQ. With
# every target state frozen and q extra dimensions that belong BELOW the window at this k
# (q = nrv(k) of the index-consistent global slice, SubspacePolicy), only the part that crosses
# the corresponding edge is penalised:
#
#   L_k = [ sum_{i<=q} max(0, lambda_i - E_lo)^2 + sum_{i>q} max(0, E_hi - lambda_i)^2 ]
#         / (max(1, nr) * (E_hi - E_lo)^2)
#
# so a lower-side level sitting at the window centre is pushed down (the symmetric ghost
# potential has zero slope there), and mixing of lower/upper orbitals is left free: only the
# position of the mixed extra levels is constrained.
# Gradient (same real inner-product convention as complementary_ghost_penalty_and_grad!):
#   dL/dQ = 2 D Q V diag(dL/dlambda) V'.

module SideGhost

using LinearAlgebra

export side_ghost_penalty_and_grad!

function side_ghost_penalty_and_grad!(
    GQ::Union{Nothing,AbstractMatrix{ComplexF64}},
    Q::AbstractMatrix{ComplexF64},
    e_unfrz::AbstractVector{Float64},
    wlo::Float64,
    whi::Float64,
    q::Int,
    coeff::Float64,
)::Float64
    (coeff <= 0.0 || isempty(Q)) && return 0.0
    nu, nr = size(Q)
    (nr == 0 || whi <= wlo) && return 0.0
    q = clamp(q, 0, nr)
    DQ = e_unfrz .* Q
    B = Q' * DQ
    F = eigen(Hermitian(0.5 .* (B .+ B')))
    lam, V = F.values, F.vectors
    norm_ = 1.0 / (max(1, nr) * (whi - wlo)^2)
    val = 0.0
    dl = zeros(Float64, nr)
    @inbounds for i in 1:nr
        if i <= q
            x = max(0.0, lam[i] - wlo)
            val += x * x
            dl[i] = 2.0 * x * norm_
        else
            x = max(0.0, whi - lam[i])
            val += x * x
            dl[i] = -2.0 * x * norm_
        end
    end
    if !isnothing(GQ) && any(!=(0.0), dl)
        P = (V .* transpose(dl)) * V'
        mul!(GQ, DQ, P, ComplexF64(2.0 * coeff), ComplexF64(1.0))
    end
    return coeff * val * norm_
end

end # module SideGhost
