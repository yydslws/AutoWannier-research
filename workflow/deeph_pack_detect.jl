# Single source of truth for DeepH-pack directory & Hamiltonian filename detection.

const DEEPH_PACK_H_FILES = ("hamiltonian_pred.h5", "hamiltonian.h5")

"""Return the DeepH-pack Hamiltonian filename (`hamiltonian_pred.h5` preferred over
`hamiltonian.h5`) if present in `pre`, or `nothing` if neither exists."""
function deeph_hamiltonian_file(pre::AbstractString)
    for name in DEEPH_PACK_H_FILES
        isfile(joinpath(pre, name)) && return name
    end
    return nothing
end

"""Return true if `pre` uses the standard DeepH-pack layout (`POSCAR`, `hamiltonian*.h5`)."""
function is_deeph_pack_dir(pre::AbstractString)
    return isfile(joinpath(pre, "POSCAR")) && !isnothing(deeph_hamiltonian_file(pre))
end
