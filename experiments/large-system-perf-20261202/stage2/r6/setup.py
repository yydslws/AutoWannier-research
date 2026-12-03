from pathlib import Path
import shutil,subprocess
r=Path.cwd()
old=r.parent/'r5'
names='U_init frozen_ids target_ids energies outer_pad_eV spread_form lambda prox iters seconds g_tol optimizer lbfgs_m use_grassmann fallback_frozen_ids U_c frz_c tgt_c act_union Q0 W0_gauge unfrozen_ids init_proj_err_max target_freeze_fallback target_freeze_rejected_err nk nb_orig nw nb_c'.split()
block='''
    refdir = ENV["AW_REF_DIR"]
    dumping = ENV["AW_MODE"] == "dump"
    if ENV["AW_MODE"] != "native"
        mkpath(refdir)
        transfer(name, x) = if dumping
            serialize(joinpath(refdir,name*".bin"), x)
            x
        else
            deserialize(joinpath(refdir,name*".bin"))
        end
        NAMES
        for (label,mesh) in (("K",K),("M",K_c))
            for (k,kp) in enumerate(mesh)
                kp.k_index = transfer("$label-$k-index",kp.k_index)
                kp.n_neighbors = transfer("$label-$k-count",kp.n_neighbors)
                for (j,e) in enumerate(kp.neighbors)
                    id,b,w,A = transfer("$label-$k-$j",(e.k_index,e.b_vector,e.weight,Matrix(e.overlap)))
                    if !dumping
                        kp.neighbors[j] = kmesh.Neighbor(id,b,w,A)
                    end
                end
            end
        end
        if dumping
            write(joinpath(refdir,"complete"),"ok")
            exit(0)
        end
    end
'''.replace('NAMES','\n        '.join(f'{x} = transfer("{x}",{x})' for x in names))
for v in ('base','before','new'):
    shutil.copytree(old/v,r/v,symlinks=True)
    p=r/v/'subspace_opt.jl'
    s=p.read_text()
    a=s.index('    refdir = ENV')
    b=s.index('    ut_local =',a)
    p.write_text(s[:a]+block+s[b:])
compare=r/'compare.jl'
compare.write_text('''using Serialization
a,b = ARGS
function delta(x,y)
    if x isa Union{Integer,String,Nothing} || y === nothing
        return x == y
    elseif x isa Number
        return abs(x-y)
    elseif size(x) != size(y)
        return Inf
    elseif eltype(x) <: Integer
        return x == y
    elseif eltype(x) <: Number
        return maximum((abs(u-v) for (u,v) in zip(x,y));init=0.0)
    else
        vals=map(delta,x,y)
        return all(v->v isa Bool,vals) ? all(vals) : maximum(vals;init=0.0)
    end
end
@assert readdir(a)==readdir(b)
for f in readdir(a)
    endswith(f,".bin") || continue
    x=deserialize(joinpath(a,f)); y=deserialize(joinpath(b,f))
    if x isa Tuple
        for (name,u,v) in zip(("index","b","weight","overlap"),x,y)
            println(f,".",name," ",delta(u,v))
        end
    else
        println(f," ",delta(x,y))
    end
end
''')
def lines(v,tag,mode):
    s=(old/f'tbg-{v}.pbs').read_text().replace(str(old),str(r)).splitlines()
    s[12]=f'export PYTHONPATH="$PWD" AW_REF_DIR={r}/input-{v if mode=="dump" else "before"} AW_VARIANT={v} AW_MODE={mode} AW_TRACE={r}/{tag}.csv'
    s[13]=s[13].replace(f'/tbg-{v} 10',f'/out-{tag} 10')
    s[14]=f'test -s {r}/input-{v}/complete' if mode=='dump' else s[14].replace(f'/tbg-{v}/bench',f'/out-{tag}/bench').replace(f'/tbg-{v}.csv',f'/{tag}.csv')
    return s
ids=[]
for tag,v,mode in [('dump-base','base','dump'),('dump-before','before','dump'),('cross-new','base','cross')]:
    s=lines(v,tag,mode)
    s[1]='#PBS -N r6-'+tag
    s[6]='#PBS -o '+str(r/(tag+'.log'))
    args=[]
    if mode=='cross':
        s+=lines('new','native-new','native')[11:]
        s+=['"$AW_JULIA" '+str(compare)+f' {r}/input-base {r}/input-before > {r}/differences.txt']
        args=['-W','depend=afterok:'+':'.join(ids)]
    f=r/(tag+'.pbs')
    f.write_text('\n'.join(s)+'\n')
    job=subprocess.check_output(['qsub',*args,str(f)],text=True).strip()
    ids.append(job)
    print(tag,job,flush=True)
subprocess.run(['qstat',*ids])
