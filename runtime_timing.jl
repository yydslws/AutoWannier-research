"""Opt-in phase walls and nested Julia compilation counters, persisted at boundaries."""
module RunTiming
using JSON
const phase_rss = get(ENV,"AW_PHASE_RSS","0")=="1" && Sys.islinux()
const enabled = haskey(ENV, "AW_TIMING_FILE")
const started = Ref(UInt64(0))
const boundary = Ref(UInt64(0))
const counters = Ref((UInt64(0),UInt64(0)))
const current = Ref("module_loading")
const phases = Dict{String,Any}[]
const status = Ref("running")

function write_snapshot()
    enabled || return
    now=time_ns();compiled=Base.cumulative_compile_time_ns()
    data=Dict("status"=>status[],"current_phase"=>current[],
        "snapshot_epoch_seconds"=>time(),
        "elapsed_seconds"=>(now-started[])/1e9,
        "compile_seconds_inclusive"=>compiled[1]/1e9,
        "recompile_seconds_subset"=>compiled[2]/1e9,
        "phases"=>phases,
        "semantics"=>"Phase wall times are disjoint. Compile counters are nested within phase walls; do not add them to walls. Input/output I/O phases include serialization and filesystem operations, not pure blocked I/O.")
    path=ENV["AW_TIMING_FILE"];tmp=path*".tmp"
    open(f->JSON.print(f,data,2),tmp,"w");mv(tmp,path;force=true)
end
function start!(origin)
    enabled || return
    phase_rss && write("/proc/self/clear_refs","5")
    started[]=origin;boundary[]=origin;write_snapshot()
end
function phase!(name)
    enabled || return
    now=time_ns();compiled=Base.cumulative_compile_time_ns()
    push!(phases,Dict("name"=>current[],"wall_seconds"=>(now-boundary[])/1e9,
        "compile_seconds_inclusive"=>(compiled[1]-counters[][1])/1e9,
        "recompile_seconds_subset"=>(compiled[2]-counters[][2])/1e9))
    if phase_rss
        line = only(filter(x->startswith(x,"VmHWM:"),readlines("/proc/self/status")))
        phases[end]["process_peak_bytes"] = parse(Int,split(line)[2])*1024
        write("/proc/self/clear_refs","5")
    end
    current[]=name;boundary[]=now;counters[]=compiled;write_snapshot()
end
function finish!(state)
    enabled || return
    phase!("finished");status[]=state;write_snapshot()
end
end
