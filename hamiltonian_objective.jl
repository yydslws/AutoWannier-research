# The even-mesh Nyquist coefficient is split between its two periodic images,
# exactly as in the checkpoint band evaluator.
function probe_kernel(mesh, ks, probes)
    kernel = ones(length(probes), size(ks, 2))
    for d in 1:3
        n = mesh[d]
        for (p, point) in enumerate(probes), k in axes(ks, 2)
            delta = point[d] - ks[d,k]
            m = (n-1) ÷ 2
            factor = 1 + 2sum(cospi(2*r*delta) for r in 1:m; init=0.0)
            iseven(n) && (factor += cospi(n*delta))
            kernel[p,k] *= factor/n
        end
    end
    return kernel
end

function hamiltonian_term!(GU, U, energies, K, probe)
    nk = length(K)
    EU = [energies[k] .* view(U,:,:,k) for k in 1:nk]
    H = [view(U,:,:,k)' * EU[k] for k in 1:nk]
    derivatives = isnothing(GU) ? nothing : [zero(h) for h in H]
    value = 0.0
    if isnothing(probe)
        for k in 1:nk, neighbor in K[k].neighbors
            j = neighbor.k_index
            diff = H[k] - H[j]
            value += neighbor.weight * sum(abs2, diff)
            if derivatives !== nothing
                derivatives[k] .+= (2*neighbor.weight) .* diff
                derivatives[j] .-= (2*neighbor.weight) .* diff
            end
        end
    else
        kernel, targets = probe
        count = size(targets, 1)
        # Each column contains one vectorized Hermitian matrix.
        packed = reduce(hcat, vec.(H))
        interpolated = packed * transpose(kernel)
        adjoint_probe = isnothing(GU) ? nothing : similar(interpolated)
        for p in axes(kernel,1)
            matrix = reshape(view(interpolated,:,p), size(H[1]))
            eig = eigen(Hermitian(matrix))
            residual = eig.values[1:count] - targets[:,p]
            value += sum(abs2,residual)/length(targets)
            if derivatives !== nothing
                V = eig.vectors[:,1:count]
                adjoint_probe[:,p] .= vec(V * Diagonal(2 .* residual ./ length(targets)) * V')
            end
        end
        if derivatives !== nothing
            adjoint_grid = adjoint_probe * kernel
            for k in 1:nk
                derivatives[k] .= reshape(view(adjoint_grid,:,k), size(H[k]))
            end
        end
    end
    if derivatives !== nothing
        for k in 1:nk
            GU[:,:,k] .= 2 .* (EU[k] * Hermitian(derivatives[k]))
        end
    end
    return value
end
