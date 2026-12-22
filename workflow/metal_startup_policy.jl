module MetalStartupPolicy

export decide_startup_kmesh

"""
    decide_startup_kmesh(mesh; ...)

Task 78: Decide the initial k-mesh BEFORE the first full `job.prepare` for 3D metallic supercells,
retaining existing low-cost metallicity, memory (`lu_mem_gb <= 0.15 * ram_budget_gb`), and NB
feasibility probes.

Routes:
- `:direct_444` (Route B, default): promotes large entangled 3D metallic supercells directly to
  `[4,4,4]` before the first `job.prepare`, skipping wasted `2^3`/`3^3` solves and coarse-mesh
  subspace optimization. Small/simple 3D metals (`n_ao < 2048` or `max(nf_probe, n_span_probe) < 48`
  with `lu_mem_gb > 0.02 * ram_budget_gb`) stay at `3^3` so systems that pass on `3^3` are never
  forced to upgrade.
- `:light_333_to_444` (Route C): keeps `3^3` only for lightweight spectrum/NB planning without
  running coarse-mesh subspace optimization.
- `:legacy_333_to_444` (Route A): historical post-prepare `lu_mem_gb <= 0.02 * ram ? 4 : 3`.
"""
function decide_startup_kmesh(
    mesh::AbstractVector{<:Integer};
    periodic_axes::AbstractVector{Bool},
    user_specified_kmesh::Bool=false,
    is_dense_cell::Bool=false,
    metal_active::Bool=false,
    n_ao::Int=0,
    nf_probe::Int=0,
    n_span_probe::Int=0,
    lu_mem_gb::Float64=Inf,
    ram_budget_gb::Float64=0.0,
    route::Symbol=:direct_444,
    large_n_ao_thr::Int=2048,
    large_span_thr::Int=48,
)
    out_mesh = Int[Int(x) for x in mesh]
    if user_specified_kmesh
        return (; mesh=out_mesh, promoted=false, route, target_min_m=0,
                  skip_coarse_opt=false, reason="user_specified_kmesh")
    end
    if is_dense_cell || count(Bool, periodic_axes) != 3 || !metal_active
        return (; mesh=out_mesh, promoted=false, route, target_min_m=0,
                  skip_coarse_opt=false, reason="not_3d_entangled_metal")
    end
    if !(isfinite(lu_mem_gb) && ram_budget_gb > 0.0 && lu_mem_gb <= 0.15 * ram_budget_gb)
        return (; mesh=out_mesh, promoted=false, route, target_min_m=0,
                  skip_coarse_opt=false, reason="lu_mem_exceeds_budget_frac")
    end

    small_lu = (lu_mem_gb <= 0.02 * ram_budget_gb)
    large_entangled = (n_ao >= large_n_ao_thr) && (max(nf_probe, n_span_probe) >= large_span_thr)

    if route == :legacy_333_to_444
        target_min_m = small_lu ? 4 : 3
        reason = small_lu ? "legacy_small_lu_444" : "legacy_coarse_333"
        skip_coarse_opt = false
    elseif route == :light_333_to_444
        target_min_m = small_lu ? 4 : 3
        reason = small_lu ? "light_small_lu_444" : "light_333_probe_only"
        skip_coarse_opt = !small_lu && large_entangled
    else # :direct_444 (Route B)
        if small_lu
            target_min_m = 4
            reason = "direct_444_small_lu"
        elseif large_entangled
            target_min_m = 4
            reason = "direct_444_large_3d_entangled_metal"
        else
            target_min_m = 3
            reason = "keep_333_for_small_or_sparse_metal"
        end
        skip_coarse_opt = false
    end

    promoted = false
    for ax in 1:3
        if Bool(periodic_axes[ax]) && out_mesh[ax] < target_min_m
            out_mesh[ax] = target_min_m
            promoted = true
        end
    end
    return (; mesh=out_mesh, promoted, route, target_min_m, skip_coarse_opt, reason)
end

end # module MetalStartupPolicy
