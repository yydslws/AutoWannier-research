from pathlib import Path
import subprocess,shutil
r=Path.cwd()
s=r.parent
diag=r/'diag'
shutil.copytree(s/'r6/base',diag,symlinks=True)
p=diag/'subspace_opt.jl'
src=p.read_text().replace('    ut_local = _ut_local_indices(unfrozen_ids, tgt_c)','''    if ENV["ROTATE"] == "1"
        rng = MersenneTwister(20261202)
        err = 0.0
        for k in eachindex(Q0)
            q = Q0[k]
            @assert size(q,2)==2
            R = Matrix(qr(randn(rng,ComplexF64,2,2)).Q)
            tail = view(W0_gauge[k], nw-1:nw, :)
            initial = q * tail
            Q0[k] = q * R
            tail .= R' * tail
            err = max(err, maximum(abs, Q0[k]*tail-initial))
        end
        println("initial U maximum absolute difference = ",err)
        @assert err < 1e-12
    end
    ut_local = _ut_local_indices(unfrozen_ids, tgt_c)''').replace('_retract_buf!(_view_Q(M, x, k), M.A_q[k])','''Q = _view_Q(M,x,k)
            if ENV["POLAR"] == "1"
                F = svd(Q)
                Q .= F.U * F.Vt
            else
                _retract_buf!(Q, M.A_q[k])
            end''')
p.write_text(src)
def submit(tag,lines):
    lines[1]='#PBS -N r7-'+tag
    lines[6]='#PBS -o '+str(r/(tag+'.log'))
    f=r/(tag+'.pbs')
    f.write_text('\n'.join(lines)+'\n')
    print(tag,subprocess.check_output(['qsub',str(f)],text=True).strip(),flush=True)
for tag,rot,pol in [('a',0,0),('b',1,0),('c',0,1),('d',1,1)]:
    lines=(s/'r6/cross-new.pbs').read_text().splitlines()[:15]
    lines[11]='cd '+str(diag)
    lines[12]+=' ROTATE='+str(rot)+' POLAR='+str(pol)
    lines=[v.replace('r6/input-before','r6/input-base').replace('r6/out-cross-new','r7/out-'+tag).replace('r6/cross-new.csv','r7/'+tag+'.csv') for v in lines]
    submit(tag,lines)
bench=(s.parents[1]/'thread-bench-20261201/bench.py').read_text()
a=bench.index('cfg.update(')
b=bench.index('out.mkdir',a)
bench=bench[:a]+'''cfg.update(mlwf_seconds=1e8, subspace_opt_seconds=1e8, subspace_opt_post_mlwf_seconds=1e8,
           mlwf_initial_global_seed=cfg.get("mlwf_initial_global_seed") or 2026112211, pre_joint_out=str(out / "l6" / "model"))
'''+bench[b:]
bench=bench.replace('timeout=40000','timeout=86000').replace('report={k: r.get(k) for k in keys}','report=r')
(r/'convergence.py').write_text(bench)
for tag,code in [('inpd-base',s.parent/'base'),('inpd-work',s/'work')]:
    lines=(s/'r3/inpd-work-0.pbs').read_text().replace('00:30:00','24:00:00').replace(str(s/'r3/probe-work'),str(code)).replace(str(s/'r3/inpd-work-0'),str(r/tag)).replace(str(s.parents[1]/'thread-bench-20261201/bench.py'),str(r/'convergence.py')).splitlines()
    submit(tag,lines)
