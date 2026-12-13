# Subprocess-only bridge to DeepH-dock (`dock convert ...`) to preserve MIT licensing of core AutoWannier.

function resolve_dock_exe()
    if haskey(ENV, "AW_DOCK")
        env_dock = strip(ENV["AW_DOCK"])
        return (!isempty(env_dock) && isfile(env_dock)) ? env_dock : nothing
    end
    found = Sys.which("dock")
    !isnothing(found) && return found
    default_venv = expanduser("~/liwensheng/software/autowannier-research/dock-venv/bin/dock")
    isfile(default_venv) && return default_venv
    return nothing
end

"""Convert a raw DFT directory or legacy DeepH-v0 directory into DeepH-pack (v1) via `dock convert` subprocess.
Supported `fmt`: `"deeph-v0"`, `"openmx"`, `"abacus"`, `"fhi-aims"`, `"qe"`, `"siesta"`, `"vasp"`."""
function dock_convert_to_deeph(src::AbstractString, dst::AbstractString, fmt::AbstractString; export_r::Bool=false)
    dock = resolve_dock_exe()
    isnothing(dock) && error("[ERR_DOCK_UNAVAILABLE] DeepH-dock executable not found; install deeph-dock or set AW_DOCK")
    mkpath(dst)
    f = lowercase(strip(fmt))
    if f == "deeph-v0" || f == "deeph"
        # DeepH-dock expects `hamiltonians.h5`; stage symlinks if source only has `hamiltonians_pred.h5`
        if !isfile(joinpath(src, "hamiltonians.h5")) && isfile(joinpath(src, "hamiltonians_pred.h5"))
            mktempdir() do stage_src
                for name in readdir(src)
                    symlink(abspath(joinpath(src, name)), joinpath(stage_src, name))
                end
                symlink(abspath(joinpath(src, "hamiltonians_pred.h5")), joinpath(stage_src, "hamiltonians.h5"))
                run(`$dock convert deeph upgrade -t -1 --force $stage_src $dst`)
            end
        else
            run(`$dock convert deeph upgrade -t -1 --force $src $dst`)
        end
        return abspath(dst)
    elseif f in ("openmx", "abacus", "fhi-aims", "qe", "siesta", "vasp")
        cmd = export_r ? `$dock convert $f to-deeph $src $dst --export-r` : `$dock convert $f to-deeph $src $dst`
        run(cmd)
        return abspath(dst)
    else
        error("[ERR_USAGE] Unsupported --from-dft format '$fmt'")
    end
end
