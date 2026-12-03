from pathlib import Path
import shutil, subprocess
r=Path.cwd()
old=r.parent/'r4'
for v in ('base','new','before'):
    dst=r/v
    shutil.copytree(old/v,dst,symlinks=True)
    p=dst/'subspace_opt.jl'
    assert not p.is_symlink()
    s=p.read_text().replace('using Serialization','using Serialization, Random').replace('save_ref = ENV["AW_VARIANT"] == "base"','save_ref = false')
    a=s.index('    g = similar(x0)',s.index('    save_ref = false'))
    b=s.index('    init_obj =',a)
    s=s[:a]+'''    if ENV["AW_VARIANT"] == "perturb"
        rng = MersenneTwister(20261202)
        for k in 1:nk
            q = _view_Q(M,x0,k)
            isempty(q) && continue
            noise = randn(rng,ComplexF64,size(q))
            trial = q + (1e-12 * norm(q) / norm(noise)) * noise
            u,_,vt = svd(trial)
            q .= u * vt'
        end
        @info "relative Q perturbation after reorthogonalization" sqrt(sum(norm(_view_Q(M,x0,k)-Q0[k])^2 for k in 1:nk)/sum(norm(q)^2 for q in Q0))
    end
    tracefile = ENV["AW_TRACE"]
    write(tracefile,"step,omega,objective,alpha,trials\\n")
    function record(st)
        open(tracefile,"a") do io
            println(io,join((st.iteration,omega_by_value[st.value],st.value,alpha[],trials[]),","))
        end
        return false
    end
'''+s[b:]
    pos=s.index('    function fg!',s.index('    save_ref = false'))
    s=s[:pos]+'''    omega_by_value = Dict{Float64,Float64}()
    alpha = Ref(0.0)
    trials = Ref(0)
    searching = Ref(false)
'''+s[pos:]
    pos=s.index('        return F !== nothing ? val : nothing',pos)
    s=s[:pos]+'''        if F !== nothing
            omega_by_value[val] = omega_val
            searching[] && (trials[] += 1)
        end
'''+s[pos:]
    s=s.replace('show_trace=false, callback=stall)', 'show_trace=false, callback=record)').replace('allow_f_increases=false, show_trace=false)','allow_f_increases=false, show_trace=false, callback=record)')
    pos=s.index('    res = Optim.optimize(Optim.only_fg!(fg!), x0, method, opts)',pos)
    s=s[:pos]+'''    @assert optimizer == "cg"
    original = method
    function guess(ls,args...)
        trials[] = 0
        searching[] = true
        return original.alphaguess!(original.linesearch!,args...)
    end
    function search(args...)
        try
            result = original.linesearch!(args...)
            alpha[] = first(result)
            return result
        finally
            searching[] = false
        end
    end
    method = Optim.ConjugateGradient(original.eta, original.P, original.precondprep!, guess, search, M)
'''+s[pos:]
    p.write_text(s)
for case,n in [('tbg',10),('inpd',50)]:
    lines=(old/(case+'.pbs')).read_text().splitlines()
    for v in ('base','new','before','perturb'):
        key=case+'-'+v
        ver='base' if v=='perturb' else v
        body=lines[:11]+['cd '+str(r/ver),f'export PYTHONPATH="$PWD" AW_REF_DIR={old}/{case}-ref AW_VARIANT={v} AW_TRACE={r}/{key}.csv',lines[13].replace(str(old/(case+'-base')),str(r/key)).replace(' || true',''),f'''python3 -c 'import json,csv; assert json.load(open("{r}/{key}/bench.json"))["success"]; assert [int(x["step"]) for x in csv.DictReader(open("{r}/{key}.csv"))]==list(range({n+1}))' ''']
        body[1]='#PBS -N r5-'+key
        body[6]='#PBS -o '+str(r/(key+'.log'))
        f=r/(key+'.pbs')
        f.write_text('\n'.join(body)+'\n')
        print(key,subprocess.check_output(['qsub',str(f)],text=True).strip(),flush=True)
