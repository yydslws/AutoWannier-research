path = abspath("code/workflow/solver.jl")
source = read(path, String)
marker = "sprint(showerror,ex)"
occursin(marker, source) || error("missing exception handler")
Base.include_string(Main, replace(source, marker => "sprint(showerror,ex,catch_backtrace())"), path)
