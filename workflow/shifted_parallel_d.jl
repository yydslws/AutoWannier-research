# Task 74: Same-node-quota multi-axis shifted-D builder (:sequential vs :parallel shared worker pool).

"""Compute all 3 shifted axes under the SAME node quota:
- `mode = :sequential`: one axis at a time, `max_threads` within each axis.
- `mode = :parallel`: ONE shared bounded worker pool of `max_threads` across all independent
  `(axis, b)` tasks to eliminate inter-axis tail stragglers. Always reuses `precomputed_axis1`."""
function compute_all_shift_axes(
    m::BaseWannierModel,
    W::Array{ComplexF64,3},
    d_solver,
    bloch_sparse_fn,
    work_dir::AbstractString;
    trs_half::Bool=false,
    precomputed_axis1::Union{Nothing,AbstractDict{Int,Matrix{ComplexF64}}}=nothing,
    mode::Symbol=:parallel,
    max_threads::Int=8,
    save_h5::Bool=true,
)
    t0 = time()
    save_h5 && mkpath(work_dir)
    nt = clamp(max_threads, 1, max(1, Threads.nthreads()))
    if mode == :sequential || nt <= 1
        items = Any[]; paths = String[]
        for ax in 1:3
            p = save_h5 ? joinpath(work_dir, "D_axis$(ax).h5") : nothing
            it = compute_shift_axis(m, W, d_solver, bloch_sparse_fn, ax, p;
                                    trs_half=trs_half, precomputed_deltas=(ax == 1 ? precomputed_axis1 : nothing),
                                    max_threads=max_threads)
            push!(items, it); push!(paths, isnothing(p) ? "" : p)
        end
        return (; items, paths, mode=:sequential, threads=nt, wall_s=time() - t0)
    end

    kkey(kv) = ntuple(i -> mod(round(Int, kv[i] * 2 * m.mesh_L[i]), 2 * m.mesh_L[i]), 3)
    ks_ax = Vector{Vector{Vector{Float64}}}(undef, 3)
    partner_ax = Vector{Vector{Int}}(undef, 3)
    computed_ax = [Dict{Int,Matrix{ComplexF64}}() for _ in 1:3]
    reused_ax = zeros(Int, 3)
    if !isnothing(precomputed_axis1)
        for (idx, M) in precomputed_axis1
            computed_ax[1][idx] = M
        end
    end
    tasks = Tuple{Int,Int}[]
    for ax in 1:3
        L = m.mesh_L[ax]
        delta = zeros(Float64, 3); delta[ax] = 1.0 / (2.0 * L)
        ks = [m.kb[b] .+ delta for b in 1:m.nk]
        ks_ax[ax] = ks
        k2i = Dict{NTuple{3,Int},Int}(kkey(ks[b]) => b for b in 1:m.nk)
        pt = zeros(Int, m.nk)
        if trs_half
            for b in 1:m.nk; pt[b] = get(k2i, kkey(-ks[b]), 0); end
        end
        partner_ax[ax] = pt
        for b in 1:m.nk
            if haskey(computed_ax[ax], b)
                reused_ax[ax] += 1; continue
            end
            trs_half && pt[b] > 0 && pt[b] < b && continue
            push!(tasks, (ax, b))
        end
    end

    sem = Channel{Nothing}(nt)
    for _ in 1:nt; put!(sem, nothing); end
    res_arr = Vector{Tuple{Int,Int,Matrix{ComplexF64},Float64,Float64}}(undef, length(tasks))
    @sync for (ti_idx, (ax, b)) in enumerate(tasks)
        take!(sem)
        Threads.@spawn begin
            try
                Dk, ti, ta = _eval_delta_at_k(ks_ax[ax][b], m, W, d_solver, bloch_sparse_fn)
                res_arr[ti_idx] = (ax, b, Dk, ti, ta)
            finally
                put!(sem, nothing)
            end
        end
    end

    t_ao_ax = zeros(Float64, 3); t_int_ax = zeros(Float64, 3); comp_ax = zeros(Int, 3)
    for (ax, b, Dk, ti, ta) in res_arr
        computed_ax[ax][b] = Dk; t_int_ax[ax] += ti; t_ao_ax[ax] += ta; comp_ax[ax] += 1
    end
    nr = length(m.Rs); inv_2nk = 1.0 / (2.0 * m.nk)
    R_mat = Matrix{Float64}(undef, 3, nr)
    for i in 1:nr; R_mat[1, i] = m.Rs[i][1]; R_mat[2, i] = m.Rs[i][2]; R_mat[3, i] = m.Rs[i][3]; end
    items = Any[]; paths = String[]
    for ax in 1:3
        L = m.mesh_L[ax]; ks = ks_ax[ax]; pt = partner_ax[ax]
        D = zeros(ComplexF64, m.nw, m.nw, nr); nrm = zeros(Float64, m.nk)
        for b in 1:m.nk
            k = ks[b]
            Dk = haskey(computed_ax[ax], b) ? computed_ax[ax][b] : conj.(computed_ax[ax][pt[b]])
            nrm[b] = opnorm(Dk)
            for i in 1:nr
                r = m.Rs[i]
                ph = cis(-2π * (k[1] * r[1] + k[2] * r[2] + k[3] * r[3])) * inv_2nk
                @views D[:, :, i] .+= Dk .* ph
            end
        end
        out_p = save_h5 ? joinpath(work_dir, "D_axis$(ax).h5") : ""
        if save_h5
            h5open(out_p, "w") do f
                f["D_re"] = real.(D); f["D_im"] = imag.(D); f["R"] = R_mat; f["deg"] = m.degs
                f["axis"] = ax; f["L"] = L; f["delta_norm_eV"] = nrm
                f["t_ao_s"] = t_ao_ax[ax]; f["t_interp_s"] = t_int_ax[ax]; f["t_total_s"] = time() - t0
                f["n_samples_computed"] = comp_ax[ax]; f["n_samples_reused"] = reused_ax[ax]
                f["trs_half"] = trs_half ? 1 : 0
            end
        end
        Dmap = hermitianize_d_map(D, m.Rs, m.degs)
        push!(items, (; axis=ax, L=L, Dmap=Dmap, nw=m.nw, t_ao_s=t_ao_ax[ax], t_interp_s=t_int_ax[ax],
                        t_total_s=time() - t0, n_samples_computed=comp_ax[ax], n_samples_reused=reused_ax[ax],
                        trs_half=trs_half, max_delta_eV=maximum(nrm), path=out_p))
        push!(paths, out_p)
    end
    wall = time() - t0
    @printf("done all 3 axes (parallel pool, threads=%d, trs_half=%s): computed=%s reused=%s wall=%.1fs\n",
            nt, string(trs_half), string(comp_ax), string(reused_ax), wall)
    flush(stdout)
    return (; items, paths, mode=:parallel, threads=nt, wall_s=wall)
end
