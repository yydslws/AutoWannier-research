module maximally_localized

using LinearAlgebra
using Optim
using ..kmesh:KPoints
import ..spread_functional
using ..spread_functional: get_Omega, get_d_Omega_matrix


function native_optimize(kpoints::KPoints, U_vec_0::Vector{Matrix{ComplexF64}};iterations=500,g_tol=1e-5,f_tol=1e-5,seconds=Inf,spread_form="standard")
    spread_functional.validate_spread_form(spread_form)
    num_k = length(U_vec_0)
    num_band = size(U_vec_0[1], 1)
    num_wann = size(U_vec_0[1], 2)

    @info "Starting optimization on Stiefel manifold..."
    @info "Parameters: num_k = $num_k, num_band = $num_band, num_wann = $num_wann"
    @info "Initial Omega value: ", get_Omega(kpoints, U_vec_0;spread_form)

    # 将U_vec转换为3D数组形式 [num_band, num_wann, num_k]
    function pack_U_to_array(U_vec::Vector{Matrix{ComplexF64}})
        U_array = zeros(ComplexF64, num_band, num_wann, num_k)
        for ik in 1:num_k
            U_array[:, :, ik] = U_vec[ik]
        end
        return U_array
    end
    
    function unpack_array_to_U(U_array::Array{ComplexF64, 3})
        U_vec = Vector{Matrix{ComplexF64}}(undef, num_k)
        for ik in 1:num_k
            U_vec[ik] = U_array[:, :, ik]
        end
        return U_vec
    end
    
    # 目标函数：最小化Omega
    @views function f(U_array)
        U_vec = unpack_array_to_U(U_array)
        return get_Omega(kpoints, U_vec;spread_form)
    end
    
    # 梯度函数
    @views function g!(grad_storage, U_array)
        U_vec = unpack_array_to_U(U_array)
        d_Omega = get_d_Omega_matrix(kpoints, U_vec;spread_form)
        
        # 将梯度转换为3D数组形式
        for ik in 1:num_k
            grad_storage[:, :, ik] = d_Omega[ik]
        end
        return grad_storage
    end
    
    # 使用PowerManifold，每个"页"都是一个Stiefel流形
    # PowerManifold(base_manifold, array_dimensions)
    manifold = Optim.PowerManifold(Optim.Stiefel(), (num_band, num_wann), (num_k,))
    
    # 初始值转换为3D数组
    x0 = pack_U_to_array(U_vec_0)
    
    # 优化设置
    options = Optim.Options(
        iterations = iterations,
        time_limit = seconds,
        g_tol = g_tol,
        f_tol = f_tol,
        show_trace = true,
        show_every = 10,
        extended_trace = false
    )
    
    # 运行优化
    result = Optim.optimize(f, g!, x0, 
                           Optim.ConjugateGradient(manifold = manifold),
                           options)
    
    # 提取优化结果
    optimized_array = Optim.minimizer(result)
    optimized_U_vec = unpack_array_to_U(optimized_array)

    @info "Optimization complete!"
    @info "Converged: ", Optim.converged(result)
    @info "Iterations: ", Optim.iterations(result)
    @info "Final Omega value: ", get_Omega(kpoints, optimized_U_vec;spread_form)
    @info "Function calls: ", Optim.f_calls(result)
    @info "Gradient calls: ", Optim.g_calls(result)
    return optimized_U_vec, result
end

include("mlwf_backend.jl")

end # module maximally_localized