# Spin handling for the few-band CLI.
#  spinless     : one channel, as before.
#  collinear    : spinful layout whose up/down blocks never couple (H and S block
#                 diagonal in spin). Each channel is an independent spinless problem;
#                 choose it with `spin_channel = "up" | "dn"` in the configuration.
#  noncollinear : spin blocks couple (SOC or noncollinear magnetism).
# Spinful DeepH blocks are ordered per atom as [orbitals up; orbitals dn]
# (see solver_inputs, which expands S the same way).
using SparseArrays

"""Global AO indices of the up and down components for per-atom spinful counts."""
function spin_indices(counts)
    up, dn = Int[], Int[]
    start = 0
    for c in counts
        iseven(c) || error("Spinful atom block of odd size $c")
        h = c ÷ 2
        append!(up, start .+ (1:h)); append!(dn, start .+ (h+1:c))
        start += c
    end
    return up, dn
end

function _max_coupling(blocks, up, dn)
    m = 0.0
    for v in values(blocks)
        a, b = v[up, dn], v[dn, up]
        m = max(m, isempty(nonzeros(a)) ? 0.0 : maximum(abs, nonzeros(a)),
                   isempty(nonzeros(b)) ? 0.0 : maximum(abs, nonzeros(b)))
    end
    return m
end

"""Max real-space time-reversal symmetry breaking ||H(R) - (-i sigma_y) H^*(R) (i sigma_y)||_inf in eV.
In the per-atom [up; dn] spinor basis, TRS requires H_uu(R) == conj(H_dd(R)) and H_ud(R) == -conj(H_du(R)).
Non-magnetic SOC satisfies this to < 1e-6 eV; magnetic SOC (exchange/Zeeman splitting) breaks it by ~0.1-3 eV."""
function trs_breaking_norm(d)
    d.spinful || return 0.0
    up, dn = spin_indices(d.counts)
    m = 0.0
    for v in values(d.H)
        huu = v[up, up]
        hdd = v[dn, dn]
        hud = v[up, dn]
        hdu = v[dn, up]
        d1 = huu - conj(hdd)
        d2 = hud + conj(hdu)
        isempty(nonzeros(d1)) || (m = max(m, maximum(abs, nonzeros(d1))))
        isempty(nonzeros(d2)) || (m = max(m, maximum(abs, nonzeros(d2))))
    end
    return m
end

"""Classify the input as spinless, collinear, noncollinear (TRS-preserving SOC), or
noncollinear_magnetic (broken-TRS spinor magnetism + SOC). `tol` and `trs_tol` in eV."""
function detect_spin_mode(d; tol=1e-8, trs_tol=1e-4)
    d.spinful || return "spinless", 0.0
    up, dn = spin_indices(d.counts)
    c = max(_max_coupling(d.H, up, dn), _max_coupling(d.S, up, dn))
    c <= tol && return "collinear", c
    trs_err = trs_breaking_norm(d)
    return (trs_err > trs_tol ? "noncollinear_magnetic" : "noncollinear"), c
end

"""Restrict a collinear spinful input to one spin channel (a spinless problem)."""
function channel_inputs(d, channel)
    channel in ("up", "dn") || error("spin_channel must be \"up\" or \"dn\"")
    up, dn = spin_indices(d.counts)
    ids = channel == "up" ? up : dn
    H = Dict(r => v[ids, ids] for (r, v) in d.H)
    S = Dict(r => v[ids, ids] for (r, v) in d.S)
    R_pos = (hasproperty(d, :R_pos) && !isnothing(d.R_pos)) ?
        Tuple(Dict(r => v[ids, ids] for (r, v) in comp) for comp in d.R_pos) : nothing
    return merge(d, (; spinful=false, counts=d.counts .÷ 2, n=length(ids), H, S, pos=d.pos[:, ids], R_pos))
end
